using System.Buffers;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.ML.OnnxRuntime;
using NAudio.Wave;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;

namespace VoiceLockStudio.Services.Backends;

/// <summary>
/// Precomputed target-speaker verification profile combining full/short-window CAM++ embeddings
/// and voiced acoustic statistics (log-F0 and 16-D Mel-cepstrum) for sub-100 ms acoustic pre-screening.
/// </summary>
public sealed class SpeakerVerificationProfile
{
    public SpeakerVerificationProfile(
        float[] fullEmbedding192,
        float[] enrollMelMean80,
        float logF0Mean,
        float logF0Std,
        bool hasPitchProfile,
        float[] cepstrum16)
    {
        FullEmbedding192 = fullEmbedding192;
        EnrollMelMean80 = enrollMelMean80;
        LogF0Mean = logF0Mean;
        LogF0Std = logF0Std;
        HasPitchProfile = hasPitchProfile;
        Cepstrum16 = cepstrum16;
    }

    public float[] FullEmbedding192 { get; }
    public float[] EnrollMelMean80 { get; }
    public float LogF0Mean { get; }
    public float LogF0Std { get; }
    public bool HasPitchProfile { get; }
    public float[] Cepstrum16 { get; }
}

/// <summary>
/// Thread-safe, CPU-only 3D-Speaker CAM++ (<c>campplus_zh_en.onnx</c>) speaker embedding extractor
/// with exact Kaldi 80-bin log-Mel filterbank + global-mean CMN, voiced pitch/cepstrum profiling,
/// and binary profile caching.
/// </summary>
public sealed class CampPlusEmbedder : IDisposable
{
    public const string DefaultModelKey = "campplus_zh_en.onnx";
    public const int ExpectedSampleRate = 16000;
    public const int WinLength = 400;
    public const int HopLength = 160;
    public const int NFft = 512;
    public const int FreqBins = 257;
    public const int NumMelBins = 80;
    public const int EmbeddingDim = 192;
    public const int CepstrumDim = 16;

    // Kaldi FLT_EPSILON floor before log(); never use C# float.Epsilon (1.4e-45f) or CMN distorts.
    private const float KaldiEnergyFloor = 1.1920929e-7f;
    private const float PreemphCoeff = 0.97f;
    private const float VoicedMinRms = 0.006f;
    private const float VoicedMinAutocorr = 0.48f;
    private const int MinPitchLag = 44;  // ~363 Hz @ 16 kHz
    private const int MaxPitchLag = 246; // ~65 Hz @ 16 kHz

    private const string ProfileCacheMagic = "VXSVPRF1";
    private const uint ProfileCacheVersion = 2;

    private readonly ReaderWriterLockSlim _sessionLock = new(LockRecursionPolicy.NoRecursion);

    private OnnxSessionResult? _sessionResult;
    private RunOptions? _runOptions;
    private string _inputName = "x";
    private string _outputName = "embedding";
    private string _modelSha256 = string.Empty;

    private float[] _poveyWindow = [];
    private int[] _melStartBin = [];
    private float[][] _melWeights = [];
    private float[] _dctMatrix = []; // [CepstrumDim * NumMelBins]

    private int _fftHalf;
    private int[] _bitRev = [];
    private float[][] _stageCos = [];
    private float[][] _stageSin = [];
    private float[] _realTwiddleCos = [];
    private float[] _realTwiddleSin = [];

    private bool _isInitialized;
    private volatile bool _disposed;

    public bool IsInitialized => Volatile.Read(ref _isInitialized);
    public string ModelSha256 => _modelSha256;
    public string ActiveProviderName => _sessionResult?.ActiveProviderName ?? string.Empty;

    public void Initialize(string? modelsRootDirectory = null, ModelManifest? manifest = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        _sessionLock.EnterWriteLock();
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ReleaseResourcesLocked();

            try
            {
                string root = string.IsNullOrWhiteSpace(modelsRootDirectory)
                    ? AppContext.BaseDirectory
                    : modelsRootDirectory;

                ModelManifest resolvedManifest = manifest ?? ModelManifest.LoadDefault(root);
                ModelEntry entry = resolvedManifest.FindByFilename(DefaultModelKey)
                    ?? resolvedManifest.Models.FirstOrDefault(m =>
                        m.Filename.Contains("campplus", StringComparison.OrdinalIgnoreCase))
                    ?? throw new FileNotFoundException("CAM++ model entry not found in model_manifest.json.", DefaultModelKey);

                _modelSha256 = entry.Sha256;

                IReadOnlyList<TensorDescriptor> inputs = entry.GetEffectiveInputs();
                IReadOnlyList<TensorDescriptor> outputs = entry.GetEffectiveOutputs();
                _inputName = inputs.Count > 0 ? inputs[0].Name : "x";
                _outputName = outputs.Count > 0 ? outputs[0].Name : "embedding";

                // Always keep CAM++ on CPU with 2 intra-op threads and no spinning so it never stalls CUDA or games.
                _sessionResult = OnnxSessionFactory.CreateSession(
                    resolvedManifest,
                    entry.Filename,
                    root,
                    ComputeBackend.Cpu,
                    intraOpNumThreads: 2,
                    allowSpinning: false);

                _runOptions = new RunOptions();

                BuildKaldiFeatureTables();
                BuildFftTables(NFft);
                WarmupCoreLocked();

                Volatile.Write(ref _isInitialized, true);
            }
            catch
            {
                ReleaseResourcesLocked();
                throw;
            }
        }
        finally
        {
            _sessionLock.ExitWriteLock();
        }
    }

    public static string GetProfileCachePath(string svModelSha256)
    {
        string safe = string.IsNullOrWhiteSpace(svModelSha256)
            ? "default"
            : VoiceprintStorage.SanitizeHashToken(svModelSha256);
        return Path.Combine(VoiceprintStorage.AppDataDirectory, $"sv_cache_{safe}.bin");
    }

    /// <summary>
    /// Computes an L2-normalized 192-dimensional speaker embedding from 16 kHz mono float PCM samples.
    /// Thread-safe across concurrent callers sharing this <see cref="CampPlusEmbedder"/>.
    /// </summary>
    public bool ComputeEmbedding(
        ReadOnlySpan<float> mono16k,
        Span<float> embedding192Out,
        ReadOnlySpan<float> enrollMelMean80 = default,
        Span<float> capturedMelMean80Out = default)
    {
        if (_disposed || !Volatile.Read(ref _isInitialized) || embedding192Out.Length < EmbeddingDim || mono16k.IsEmpty)
        {
            return false;
        }

        _sessionLock.EnterReadLock();
        try
        {
            if (_disposed || !Volatile.Read(ref _isInitialized))
            {
                return false;
            }

            OnnxSessionResult? sessionRes = _sessionResult;
            RunOptions? runOpts = _runOptions;
            if (sessionRes is null || runOpts is null)
            {
                return false;
            }

            int numFrames = GetNumFbankFrames(mono16k.Length);
            int fbankCount = checked(numFrames * NumMelBins);
            float[] fbankBuf = ArrayPool<float>.Shared.Rent(fbankCount);
            float[] embBuf = ArrayPool<float>.Shared.Rent(EmbeddingDim);

            try
            {
                ExtractKaldiFbank(
                    mono16k,
                    applyCmn: true,
                    fbankBuf.AsSpan(0, fbankCount),
                    numFrames,
                    enrollMelMean80,
                    capturedMelMean80Out);
                Array.Clear(embBuf, 0, EmbeddingDim);

                long[] inShape = [1L, numFrames, NumMelBins];
                long[] outShape = [1L, EmbeddingDim];

                using OrtValue ovIn = OrtValue.CreateTensorValueFromMemory<float>(
                    OrtMemoryInfo.DefaultInstance,
                    fbankBuf.AsMemory(0, fbankCount),
                    inShape);
                using OrtValue ovOut = OrtValue.CreateTensorValueFromMemory<float>(
                    OrtMemoryInfo.DefaultInstance,
                    embBuf.AsMemory(0, EmbeddingDim),
                    outShape);

                sessionRes.Session.Run(
                    runOpts,
                    [_inputName],
                    [ovIn],
                    [_outputName],
                    [ovOut]);

                Span<float> rawEmb = embBuf.AsSpan(0, EmbeddingDim);
                if (!NormalizeInPlace(rawEmb))
                {
                    return false;
                }

                rawEmb.CopyTo(embedding192Out);
                return true;
            }
            catch
            {
                return false;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(fbankBuf);
                ArrayPool<float>.Shared.Return(embBuf);
            }
        }
        finally
        {
            _sessionLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Analyzes a 512-sample (32 ms) frame for voiced periodicity (65–363 Hz) and computes its
    /// unit-normalized 16-D log-Mel cepstrum for sub-100 ms acoustic pre-screening.
    /// </summary>
    public bool TryAnalyzeVoicedFrame(ReadOnlySpan<float> samples512, out float logF0, Span<float> cepstrum16Out)
    {
        logF0 = 0f;
        if (_disposed || !Volatile.Read(ref _isInitialized) ||
            samples512.Length < NFft || cepstrum16Out.Length < CepstrumDim)
        {
            return false;
        }

        double energy = 0.0;
        for (int i = 0; i < NFft; i++)
        {
            float s = samples512[i];
            if (float.IsFinite(s))
            {
                energy += s * s;
            }
        }

        float rms = MathF.Sqrt((float)(energy / NFft));
        if (!float.IsFinite(rms) || rms < VoicedMinRms)
        {
            return false;
        }

        int bestLag = 0;
        float bestCorr = 0f;
        for (int lag = MinPitchLag; lag <= MaxPitchLag; lag++)
        {
            int len = NFft - lag;
            double num = 0.0;
            double e1 = 0.0;
            double e2 = 0.0;
            for (int i = 0; i < len; i++)
            {
                float a = samples512[i];
                float b = samples512[i + lag];
                if (float.IsFinite(a) && float.IsFinite(b))
                {
                    num += a * b;
                    e1 += a * a;
                    e2 += b * b;
                }
            }

            double denom = Math.Sqrt(e1 * e2);
            if (denom > 1e-12)
            {
                float corr = (float)(num / denom);
                if (corr > bestCorr)
                {
                    bestCorr = corr;
                    bestLag = lag;
                }
            }
        }

        if (bestLag == 0 || bestCorr < VoicedMinAutocorr)
        {
            return false;
        }

        logF0 = MathF.Log((float)ExpectedSampleRate / bestLag);

        _sessionLock.EnterReadLock();
        try
        {
            if (_disposed || !Volatile.Read(ref _isInitialized) || _dctMatrix.Length < CepstrumDim * NumMelBins)
            {
                return false;
            }

            Span<float> mel80 = stackalloc float[NumMelBins];
            ExtractSingleFrameLogMel(samples512.Slice(0, WinLength), mel80);

            float[] dct = _dctMatrix;
            for (int k = 0; k < CepstrumDim; k++)
            {
                int rowOff = k * NumMelBins;
                float sum = 0f;
                for (int m = 0; m < NumMelBins; m++)
                {
                    sum += mel80[m] * dct[rowOff + m];
                }
                cepstrum16Out[k] = sum;
            }
        }
        finally
        {
            _sessionLock.ExitReadLock();
        }

        return NormalizeInPlace(cepstrum16Out.Slice(0, CepstrumDim));
    }

    public SpeakerVerificationProfile BuildProfile(ReadOnlySpan<float> enrollMono16k)
    {
        if (_disposed || !Volatile.Read(ref _isInitialized))
        {
            throw new InvalidOperationException("CampPlusEmbedder must be initialized before building a profile.");
        }

        // Trim leading/trailing silence and clamp to at most 10s so enrollment cost stays tiny.
        ReadOnlySpan<float> activeSpan = TrimAndLimitEnrollmentSpan(enrollMono16k, ExpectedSampleRate * 10);

        float[] fullEmb = new float[EmbeddingDim];
        float[] enrollMelMean80 = new float[NumMelBins];
        if (!ComputeEmbedding(activeSpan, fullEmb, default, enrollMelMean80))
        {
            throw new InvalidDataException("CAM++ failed to extract speaker embedding from enrollment audio.");
        }

        // Extract voiced acoustic pitch (log-F0) and cepstrum statistics.
        var logF0Values = new List<float>(128);
        float[] cepAccum = new float[CepstrumDim];
        Span<float> frameCep = stackalloc float[CepstrumDim];

        for (int off = 0; off + NFft <= activeSpan.Length; off += 256)
        {
            if (TryAnalyzeVoicedFrame(activeSpan.Slice(off, NFft), out float lf0, frameCep))
            {
                logF0Values.Add(lf0);
                for (int i = 0; i < CepstrumDim; i++)
                {
                    cepAccum[i] += frameCep[i];
                }
            }
        }

        bool hasPitch = logF0Values.Count >= 6 && NormalizeInPlace(cepAccum);
        float logF0Mean = 0f;
        float logF0Std = 0.16f;

        if (hasPitch)
        {
            double sum = 0.0;
            for (int i = 0; i < logF0Values.Count; i++)
            {
                sum += logF0Values[i];
            }
            logF0Mean = (float)(sum / logF0Values.Count);

            double varSum = 0.0;
            for (int i = 0; i < logF0Values.Count; i++)
            {
                double diff = logF0Values[i] - logF0Mean;
                varSum += diff * diff;
            }
            logF0Std = MathF.Max(0.16f, MathF.Sqrt((float)(varSum / logF0Values.Count)));
        }
        else
        {
            Array.Clear(cepAccum);
        }

        return new SpeakerVerificationProfile(
            fullEmbedding192: fullEmb,
            enrollMelMean80: enrollMelMean80,
            logF0Mean: logF0Mean,
            logF0Std: logF0Std,
            hasPitchProfile: hasPitch,
            cepstrum16: cepAccum);
    }

    public SpeakerVerificationProfile LoadOrBuildProfileForWav(string wavFilePath, bool forceRebuild = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(wavFilePath);
        if (!File.Exists(wavFilePath))
        {
            throw new FileNotFoundException($"Voiceprint WAV file '{wavFilePath}' was not found.", wavFilePath);
        }

        string wavSha = VoiceprintStorage.ComputeFileSha256Hex(wavFilePath);
        string cachePath = GetProfileCachePath(_modelSha256);

        if (!forceRebuild &&
            TryLoadProfileCache(cachePath, wavSha, out SpeakerVerificationProfile? cached) &&
            cached is not null)
        {
            return cached;
        }

        float[] mono16k = LoadMono16kWav(wavFilePath);
        if (mono16k.Length == 0)
        {
            throw new InvalidDataException($"WAV file '{wavFilePath}' contains no audio samples.");
        }

        SpeakerVerificationProfile built = BuildProfile(mono16k);
        try
        {
            SaveProfileCache(cachePath, wavSha, built);
        }
        catch
        {
            // Non-fatal if cache write fails.
        }

        return built;
    }

    public void SaveProfileCache(string cachePath, string sourceWavSha256, SpeakerVerificationProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);

        string? dir = Path.GetDirectoryName(cachePath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string tempPath = $"{cachePath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tempPath, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var writer = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false))
            {
                writer.Write(Encoding.ASCII.GetBytes(ProfileCacheMagic));
                writer.Write(ProfileCacheVersion);
                writer.Write(_modelSha256);
                writer.Write(sourceWavSha256);
                writer.Write(profile.LogF0Mean);
                writer.Write(profile.LogF0Std);
                writer.Write(profile.HasPitchProfile);
                writer.Write(MemoryMarshal.AsBytes(profile.FullEmbedding192.AsSpan()));
                writer.Write(MemoryMarshal.AsBytes(profile.EnrollMelMean80.AsSpan()));
                writer.Write(MemoryMarshal.AsBytes(profile.Cepstrum16.AsSpan()));
                writer.Flush();
            }

            File.Move(tempPath, cachePath, overwrite: true);
        }
        catch
        {
            try
            {
                if (File.Exists(tempPath))
                {
                    File.Delete(tempPath);
                }
            }
            catch
            {
            }
            throw;
        }
    }

    public bool TryLoadProfileCache(string cachePath, string expectedWavSha256, out SpeakerVerificationProfile? profile)
    {
        profile = null;
        if (string.IsNullOrWhiteSpace(cachePath) || !File.Exists(cachePath))
        {
            return false;
        }

        try
        {
            using var fs = new FileStream(cachePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);

            byte[] magic = reader.ReadBytes(ProfileCacheMagic.Length);
            if (magic.Length != ProfileCacheMagic.Length ||
                !Encoding.ASCII.GetString(magic).Equals(ProfileCacheMagic, StringComparison.Ordinal))
            {
                return false;
            }

            uint version = reader.ReadUInt32();
            if (version != ProfileCacheVersion)
            {
                return false;
            }

            string modelSha = reader.ReadString();
            string wavSha = reader.ReadString();
            if (!string.Equals(modelSha, _modelSha256, StringComparison.OrdinalIgnoreCase) ||
                !string.Equals(wavSha, expectedWavSha256, StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }

            float logF0Mean = reader.ReadSingle();
            float logF0Std = reader.ReadSingle();
            bool hasPitch = reader.ReadBoolean();
            if (!float.IsFinite(logF0Mean) || !float.IsFinite(logF0Std) || logF0Std <= 0f)
            {
                return false;
            }

            float[] fullEmb = new float[EmbeddingDim];
            float[] enrollMelMean80 = new float[NumMelBins];
            float[] cep16 = new float[CepstrumDim];

            if (!ReadExactFloats(reader, fullEmb) ||
                !ReadExactFloats(reader, enrollMelMean80) ||
                !ReadExactFloats(reader, cep16))
            {
                return false;
            }

            if (fs.Position != fs.Length ||
                !AreAllFinite(fullEmb) ||
                !AreAllFinite(enrollMelMean80) ||
                !AreAllFinite(cep16))
            {
                return false;
            }

            profile = new SpeakerVerificationProfile(fullEmb, enrollMelMean80, logF0Mean, logF0Std, hasPitch, cep16);
            return true;
        }
        catch
        {
            return false;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = Math.Min(a.Length, b.Length);
        float sum = 0f;
        for (int i = 0; i < len; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ComputeRms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
        {
            return 0f;
        }

        double energy = 0.0;
        for (int i = 0; i < samples.Length; i++)
        {
            float s = samples[i];
            if (float.IsFinite(s))
            {
                energy += s * s;
            }
        }
        return MathF.Sqrt((float)(energy / samples.Length));
    }

    private static int GetNumFbankFrames(int sampleCount) =>
        sampleCount < WinLength ? 1 : 1 + (sampleCount - WinLength) / HopLength;

    private void ExtractKaldiFbank(
        ReadOnlySpan<float> samples,
        bool applyCmn,
        Span<float> fbankDest,
        int numFrames,
        ReadOnlySpan<float> enrollMelMean80 = default,
        Span<float> capturedMelMean80Out = default)
    {
        float[] frameBuf = ArrayPool<float>.Shared.Rent(WinLength);
        float[] fftReal = ArrayPool<float>.Shared.Rent(_fftHalf);
        float[] fftImag = ArrayPool<float>.Shared.Rent(_fftHalf);
        float[] powerSpec = ArrayPool<float>.Shared.Rent(FreqBins);

        try
        {
            Span<float> melMean = stackalloc float[NumMelBins];
            melMean.Clear();

            for (int t = 0; t < numFrames; t++)
            {
                int start = t * HopLength;
                int avail = Math.Max(0, Math.Min(WinLength, samples.Length - start));
                Span<float> frame = frameBuf.AsSpan(0, WinLength);
                if (avail > 0)
                {
                    samples.Slice(start, avail).CopyTo(frame);
                }
                if (avail < WinLength)
                {
                    frame.Slice(avail).Clear();
                }

                ComputeFramePowerSpectrum(frame, fftReal, fftImag, powerSpec);

                Span<float> row = fbankDest.Slice(t * NumMelBins, NumMelBins);
                for (int m = 0; m < NumMelBins; m++)
                {
                    int binStart = _melStartBin[m];
                    float[] weights = _melWeights[m];
                    float energy = 0f;
                    for (int j = 0; j < weights.Length; j++)
                    {
                        energy += powerSpec[binStart + j] * weights[j];
                    }

                    float logVal = MathF.Log(MathF.Max(energy, KaldiEnergyFloor));
                    row[m] = logVal;
                    melMean[m] += logVal;
                }
            }

            if (numFrames > 0)
            {
                float invT = 1f / numFrames;
                for (int m = 0; m < NumMelBins; m++)
                {
                    melMean[m] *= invT;
                }

                if (capturedMelMean80Out.Length >= NumMelBins)
                {
                    melMean.CopyTo(capturedMelMean80Out.Slice(0, NumMelBins));
                }

                if (applyCmn)
                {
                    if (enrollMelMean80.Length >= NumMelBins)
                    {
                        float selfGlobal = 0f, enrollGlobal = 0f;
                        for (int m = 0; m < NumMelBins; m++)
                        {
                            selfGlobal += melMean[m];
                            enrollGlobal += enrollMelMean80[m];
                        }
                        float gainOffset = (enrollGlobal - selfGlobal) / NumMelBins;
                        float alpha = Math.Clamp(numFrames / 120.0f, 0f, 1f);
                        Span<float> effMean = stackalloc float[NumMelBins];
                        for (int m = 0; m < NumMelBins; m++)
                        {
                            effMean[m] = alpha * melMean[m] + (1f - alpha) * (enrollMelMean80[m] - gainOffset);
                        }

                        for (int t = 0; t < numFrames; t++)
                        {
                            Span<float> row = fbankDest.Slice(t * NumMelBins, NumMelBins);
                            for (int m = 0; m < NumMelBins; m++)
                            {
                                row[m] -= effMean[m];
                            }
                        }
                    }
                    else
                    {
                        for (int t = 0; t < numFrames; t++)
                        {
                            Span<float> row = fbankDest.Slice(t * NumMelBins, NumMelBins);
                            for (int m = 0; m < NumMelBins; m++)
                            {
                                row[m] -= melMean[m];
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(frameBuf);
            ArrayPool<float>.Shared.Return(fftReal);
            ArrayPool<float>.Shared.Return(fftImag);
            ArrayPool<float>.Shared.Return(powerSpec);
        }
    }

    private void ExtractSingleFrameLogMel(ReadOnlySpan<float> samples400, Span<float> mel80Out)
    {
        Span<float> frame = stackalloc float[WinLength];
        samples400.Slice(0, WinLength).CopyTo(frame);

        Span<float> fftReal = stackalloc float[_fftHalf];
        Span<float> fftImag = stackalloc float[_fftHalf];
        Span<float> powerSpec = stackalloc float[FreqBins];

        ComputeFramePowerSpectrum(frame, fftReal, fftImag, powerSpec);

        for (int m = 0; m < NumMelBins; m++)
        {
            int binStart = _melStartBin[m];
            float[] weights = _melWeights[m];
            float energy = 0f;
            for (int j = 0; j < weights.Length; j++)
            {
                energy += powerSpec[binStart + j] * weights[j];
            }
            mel80Out[m] = MathF.Log(MathF.Max(energy, KaldiEnergyFloor));
        }
    }

    private void ComputeFramePowerSpectrum(
        Span<float> frame400,
        Span<float> fftReal,
        Span<float> fftImag,
        Span<float> powerSpec257)
    {
        // 1. Sanitize & remove DC mean.
        double dcSum = 0.0;
        for (int i = 0; i < WinLength; i++)
        {
            float s = frame400[i];
            if (!float.IsFinite(s))
            {
                s = 0f;
                frame400[i] = 0f;
            }
            dcSum += s;
        }
        float dcMean = (float)(dcSum / WinLength);
        for (int i = 0; i < WinLength; i++)
        {
            frame400[i] -= dcMean;
        }

        // 2. Kaldi pre-emphasis (0.97) in-place backward + Povey window.
        float[] povey = _poveyWindow;
        for (int i = WinLength - 1; i >= 1; i--)
        {
            frame400[i] = (frame400[i] - PreemphCoeff * frame400[i - 1]) * povey[i];
        }
        frame400[0] = (frame400[0] * (1f - PreemphCoeff)) * povey[0];

        // 3. Pack 400 windowed samples + 112 zero-pad samples into 256 complex bins.
        int halfFft = _fftHalf;
        int packPairs = WinLength >> 1; // 200 pairs -> samples 0..399
        for (int i = 0; i < packPairs; i++)
        {
            int evenIdx = i << 1;
            fftReal[i] = frame400[evenIdx];
            fftImag[i] = frame400[evenIdx + 1];
        }
        for (int i = packPairs; i < halfFft; i++)
        {
            fftReal[i] = 0f;
            fftImag[i] = 0f;
        }

        // 4. Unscaled 256-pt complex FFT + real-to-Hermitian unpack -> power spectrum [0..256].
        TransformComplexInPlace(fftReal, fftImag);

        float dcRe = fftReal[0] + fftImag[0];
        float nyqRe = fftReal[0] - fftImag[0];
        powerSpec257[0] = dcRe * dcRe;
        powerSpec257[halfFft] = nyqRe * nyqRe;

        int quarter = halfFft >> 1;
        float[] realCos = _realTwiddleCos;
        float[] realSin = _realTwiddleSin;
        for (int k = 1; k < quarter; k++)
        {
            int mk = halfFft - k;
            float ar = fftReal[k];
            float ai = fftImag[k];
            float br = fftReal[mk];
            float bi = fftImag[mk];

            float er = 0.5f * (ar + br);
            float ei = 0.5f * (ai - bi);
            float or_ = 0.5f * (ai + bi);
            float oi = 0.5f * (br - ar);

            float c = realCos[k];
            float s = realSin[k];
            float tr = or_ * c + oi * s;
            float ti = oi * c - or_ * s;

            float rk = er + tr;
            float ik = ei + ti;
            powerSpec257[k] = rk * rk + ik * ik;

            float rmk = er - tr;
            float imk = ti - ei;
            powerSpec257[mk] = rmk * rmk + imk * imk;
        }

        float qRe = fftReal[quarter];
        float qIm = -fftImag[quarter];
        powerSpec257[quarter] = qRe * qRe + qIm * qIm;
    }

    private void BuildKaldiFeatureTables()
    {
        _poveyWindow = new float[WinLength];
        double twoPiOverNm1 = 2.0 * Math.PI / (WinLength - 1);
        for (int n = 0; n < WinLength; n++)
        {
            double hann = 0.5 - 0.5 * Math.Cos(twoPiOverNm1 * n);
            _poveyWindow[n] = (float)Math.Pow(Math.Max(0.0, hann), 0.85);
        }

        static double HzToMel(double hz) => 1127.0 * Math.Log(1.0 + hz / 700.0);

        double melLow = HzToMel(20.0);
        double melHigh = HzToMel(8000.0);
        double[] melPts = new double[NumMelBins + 2];
        for (int i = 0; i < melPts.Length; i++)
        {
            melPts[i] = melLow + (melHigh - melLow) * i / (NumMelBins + 1);
        }

        double[] binMels = new double[FreqBins];
        double binHzStep = (double)ExpectedSampleRate / NFft;
        for (int k = 0; k < FreqBins; k++)
        {
            binMels[k] = HzToMel(k * binHzStep);
        }

        _melStartBin = new int[NumMelBins];
        _melWeights = new float[NumMelBins][];
        for (int m = 0; m < NumMelBins; m++)
        {
            double left = melPts[m];
            double center = melPts[m + 1];
            double right = melPts[m + 2];

            int first = -1;
            int last = -1;
            for (int k = 0; k < FreqBins; k++)
            {
                double bm = binMels[k];
                double up = (bm - left) / (center - left + 1e-12);
                double dn = (right - bm) / (right - center + 1e-12);
                double w = Math.Max(0.0, Math.Min(up, dn));
                if (w > 0.0)
                {
                    if (first < 0) first = k;
                    last = k;
                }
            }

            if (first < 0)
            {
                _melStartBin[m] = 0;
                _melWeights[m] = [];
            }
            else
            {
                _melStartBin[m] = first;
                float[] weights = new float[last - first + 1];
                for (int k = first; k <= last; k++)
                {
                    double bm = binMels[k];
                    double up = (bm - left) / (center - left + 1e-12);
                    double dn = (right - bm) / (right - center + 1e-12);
                    weights[k - first] = (float)Math.Max(0.0, Math.Min(up, dn));
                }
                _melWeights[m] = weights;
            }
        }

        _dctMatrix = new float[CepstrumDim * NumMelBins];
        for (int k = 0; k < CepstrumDim; k++)
        {
            int coeffIdx = k + 1; // c[1..16], skip c0 energy
            int rowOff = k * NumMelBins;
            for (int m = 0; m < NumMelBins; m++)
            {
                _dctMatrix[rowOff + m] = (float)Math.Cos(Math.PI * coeffIdx * (m + 0.5) / NumMelBins);
            }
        }
    }

    private void BuildFftTables(int nFft)
    {
        int m = nFft >> 1;
        _fftHalf = m;

        int bits = 0;
        for (int v = m; v > 1; v >>= 1)
        {
            bits++;
        }

        _bitRev = new int[m];
        for (int i = 0; i < m; i++)
        {
            int rev = 0;
            int x = i;
            for (int b = 0; b < bits; b++)
            {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            _bitRev[i] = rev;
        }

        int halfM = m >> 1;
        var twiddleCos = new float[halfM];
        var twiddleSin = new float[halfM];
        double twoPiOverM = 2.0 * Math.PI / m;
        for (int k = 0; k < halfM; k++)
        {
            double angle = twoPiOverM * k;
            twiddleCos[k] = (float)Math.Cos(angle);
            twiddleSin[k] = (float)Math.Sin(angle);
        }

        _realTwiddleCos = new float[halfM];
        _realTwiddleSin = new float[halfM];
        double twoPiOverN = 2.0 * Math.PI / nFft;
        for (int k = 0; k < halfM; k++)
        {
            double angle = twoPiOverN * k;
            _realTwiddleCos[k] = (float)Math.Cos(angle);
            _realTwiddleSin[k] = (float)Math.Sin(angle);
        }

        int stageCount = 0;
        for (int len = 2; len <= m; len <<= 1)
        {
            stageCount++;
        }

        _stageCos = new float[stageCount][];
        _stageSin = new float[stageCount][];
        int sIdx = 0;
        for (int len = 2; len <= m; len <<= 1)
        {
            int half = len >> 1;
            int step = m / len;
            var sc = new float[half];
            var ss = new float[half];
            for (int j = 0; j < half; j++)
            {
                int tw = j * step;
                sc[j] = twiddleCos[tw];
                ss[j] = twiddleSin[tw];
            }
            _stageCos[sIdx] = sc;
            _stageSin[sIdx] = ss;
            sIdx++;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void TransformComplexInPlace(Span<float> real, Span<float> imag)
    {
        int n = _fftHalf;
        int[] bitRev = _bitRev;

        for (int i = 0; i < n; i++)
        {
            int j = bitRev[i];
            if (i < j)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imag[i], imag[j]) = (imag[j], imag[i]);
            }
        }

        int sIdx = 0;
        for (int len = 2; len <= n; len <<= 1, sIdx++)
        {
            int half = len >> 1;
            float[] stageCos = _stageCos[sIdx];
            float[] stageSin = _stageSin[sIdx];

            for (int i = 0; i < n; i += len)
            {
                for (int j = 0; j < half; j++)
                {
                    float wr = stageCos[j];
                    float wi = -stageSin[j];

                    int u = i + j;
                    int v = u + half;

                    float tr = wr * real[v] - wi * imag[v];
                    float ti = wr * imag[v] + wi * real[v];

                    float ur = real[u];
                    float ui = imag[u];

                    real[u] = ur + tr;
                    imag[u] = ui + ti;
                    real[v] = ur - tr;
                    imag[v] = ui - ti;
                }
            }
        }
    }

    private void WarmupCoreLocked()
    {
        if (_sessionResult is null || _runOptions is null)
        {
            return;
        }

        const int warmupFrames = 98;
        float[] dummyIn = new float[warmupFrames * NumMelBins];
        float[] dummyOut = new float[EmbeddingDim];

        using OrtValue ovIn = OrtValue.CreateTensorValueFromMemory<float>(
            OrtMemoryInfo.DefaultInstance,
            dummyIn.AsMemory(),
            [1L, warmupFrames, NumMelBins]);
        using OrtValue ovOut = OrtValue.CreateTensorValueFromMemory<float>(
            OrtMemoryInfo.DefaultInstance,
            dummyOut.AsMemory(),
            [1L, EmbeddingDim]);

        _sessionResult.Session.Run(
            _runOptions,
            [_inputName],
            [ovIn],
            [_outputName],
            [ovOut]);
    }

    private static ReadOnlySpan<float> TrimAndLimitEnrollmentSpan(ReadOnlySpan<float> src, int maxSamples)
    {
        if (src.IsEmpty)
        {
            return src;
        }

        const int hop = 160;
        int totalFrames = src.Length / hop;
        if (totalFrames <= 0)
        {
            return src.Slice(0, Math.Min(src.Length, maxSamples));
        }

        float peakRms = 0f;
        for (int f = 0; f < totalFrames; f++)
        {
            float r = ComputeRms(src.Slice(f * hop, hop));
            if (r > peakRms) peakRms = r;
        }

        if (peakRms <= 1e-4f)
        {
            return src.Slice(0, Math.Min(src.Length, maxSamples));
        }

        float thresh = MathF.Max(0.004f, peakRms * 0.10f);
        int firstActive = -1;
        int lastActive = -1;
        for (int f = 0; f < totalFrames; f++)
        {
            if (ComputeRms(src.Slice(f * hop, hop)) >= thresh)
            {
                if (firstActive < 0) firstActive = f;
                lastActive = f;
            }
        }

        if (firstActive < 0 || lastActive < firstActive)
        {
            return src.Slice(0, Math.Min(src.Length, maxSamples));
        }

        int start = Math.Max(0, firstActive - 2) * hop;
        int end = Math.Min(src.Length, (lastActive + 3) * hop);
        int len = end - start;
        if (len < ExpectedSampleRate / 2)
        {
            return src.Slice(0, Math.Min(src.Length, maxSamples));
        }

        return src.Slice(start, Math.Min(len, maxSamples));
    }

    private static float[] LoadMono16kWav(string wavFilePath)
    {
        using var reader = new WaveFileReader(wavFilePath);
        int srcRate = reader.WaveFormat.SampleRate;
        int channels = reader.WaveFormat.Channels;
        if (srcRate <= 0 || channels <= 0)
        {
            throw new InvalidDataException($"Invalid WAV format in '{wavFilePath}'.");
        }

        ISampleProvider sampleProvider = reader.ToSampleProvider();
        // Bound read length to 60s so accidentally huge WAV files cannot exhaust memory before trimming to 10s.
        int maxSrcFrames = (int)Math.Min(int.MaxValue / 2, (long)srcRate * 60);
        int initialCap = (int)Math.Min(maxSrcFrames, Math.Max(0L, reader.SampleCount) + 1024L);
        var monoList = new List<float>(initialCap);
        float[] readChunk = new float[4096 * channels];

        while (monoList.Count < maxSrcFrames)
        {
            int samplesRead = sampleProvider.Read(readChunk, 0, readChunk.Length);
            if (samplesRead <= 0)
            {
                break;
            }

            if (channels == 1)
            {
                int take = Math.Min(samplesRead, maxSrcFrames - monoList.Count);
                for (int i = 0; i < take; i++)
                {
                    monoList.Add(float.IsFinite(readChunk[i]) ? readChunk[i] : 0f);
                }
            }
            else
            {
                float invCh = 1f / channels;
                int frames = Math.Min(samplesRead / channels, maxSrcFrames - monoList.Count);
                for (int f = 0; f < frames; f++)
                {
                    float sum = 0f;
                    int baseIdx = f * channels;
                    for (int ch = 0; ch < channels; ch++)
                    {
                        float s = readChunk[baseIdx + ch];
                        if (float.IsFinite(s)) sum += s;
                    }
                    monoList.Add(sum * invCh);
                }
            }
        }

        float[] mono = monoList.ToArray();
        if (srcRate == ExpectedSampleRate || mono.Length == 0)
        {
            return mono;
        }

        var resampler = new StreamingResampler(srcRate, ExpectedSampleRate);
        int estOut = (int)Math.Ceiling((double)mono.Length * ExpectedSampleRate / srcRate) + 64;
        float[] resampled = new float[estOut];
        int totalOut = 0;
        int offset = 0;
        while (offset < mono.Length)
        {
            int take = Math.Min(2048, mono.Length - offset);
            resampler.Process(mono.AsSpan(offset, take), resampled.AsSpan(totalOut), out int consumed, out int written);
            offset += consumed;
            totalOut += written;
            if (consumed == 0 && written == 0)
            {
                break;
            }
        }

        return resampled.AsSpan(0, totalOut).ToArray();
    }

    private static bool NormalizeInPlace(Span<float> vec)
    {
        double sumSq = 0.0;
        for (int i = 0; i < vec.Length; i++)
        {
            float v = vec[i];
            if (!float.IsFinite(v))
            {
                return false;
            }
            sumSq += v * v;
        }

        double norm = Math.Sqrt(sumSq);
        if (norm <= 1e-9)
        {
            return false;
        }

        float invNorm = (float)(1.0 / norm);
        for (int i = 0; i < vec.Length; i++)
        {
            vec[i] *= invNorm;
        }
        return true;
    }

    private static bool ReadExactFloats(BinaryReader reader, float[] dst)
    {
        Span<byte> bytes = MemoryMarshal.AsBytes(dst.AsSpan());
        int total = 0;
        while (total < bytes.Length)
        {
            int read = reader.Read(bytes.Slice(total));
            if (read <= 0) return false;
            total += read;
        }
        return true;
    }

    private static bool AreAllFinite(ReadOnlySpan<float> data)
    {
        for (int i = 0; i < data.Length; i++)
        {
            if (!float.IsFinite(data[i])) return false;
        }
        return true;
    }

    public void Dispose()
    {
        _sessionLock.EnterWriteLock();
        try
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            ReleaseResourcesLocked();
        }
        finally
        {
            _sessionLock.ExitWriteLock();
        }
    }

    private void ReleaseResourcesLocked()
    {
        Volatile.Write(ref _isInitialized, false);
        _runOptions?.Dispose();
        _runOptions = null;
        _sessionResult?.Dispose();
        _sessionResult = null;
        _modelSha256 = string.Empty;
    }
}

/// <summary>
/// Asynchronous progressive speaker-verification gate attached downstream of VoxLock.
/// Adds 0 ms latency to the audio hot path while cutting off solo non-target speakers
/// via dual-buffer (pre/post-VoxLock) sliding-window CAM++ verification (~224–320 ms)
/// without ducking or clipping the target speaker's 2nd or final syllables.
/// </summary>
public sealed class SpeakerVerificationGate : IDisposable
{
    private const int ActiveHistoryCapacity = 16000; // 1.0 s @ 16 kHz
    private const int RingCapacity = 32768;          // 2.048 s @ 16 kHz (in sample pairs)
    private const int SilenceResetSamples = 3200;    // 200 ms continuous silence resets utterance state
    private const float BaseActivePostMinRms = 0.0010f;
    private const float BaseActivePreMinRms = 0.004f;
    private const float InitialNoiseFloorRms = 0.0005f;
    private const int PreAlignDelaySamples = 384;    // 24 ms VoxLock STFT OLA delay @ 16 kHz for phase-aligned high-pitch rescue
    private const float AttackStep = 1f / 128f;      // ~8 ms fade-in @ 16 kHz
    private const float ReleaseStep = 1f / 160f;     // ~10 ms fade-out @ 16 kHz
    private const float RescueBlendStep = 1f / 256f; // ~16 ms clickless high-pitch rescue crossfade @ 16 kHz

    private readonly CampPlusEmbedder _embedder;
    // Interleaved [pre0, post0, pre1, post1, ...] SPSC ring so pre/post stay atomically aligned across clears & skips.
    private readonly AudioRingBuffer _probePairRing = new(RingCapacity * 2);
    private readonly AutoResetEvent _workSignal = new(false);
    private readonly Thread _workerThread;

    // DSP-thread-only scratch & 24 ms pre-VoxLock alignment delay line (zero hot-path allocations)
    private readonly float[] _interleaveScratch = new float[2048];
    private readonly float[] _preDelay384 = new float[PreAlignDelaySamples];
    private int _preDelayPos;
    private int _preDelayResetPending;

    // Worker-only state (not touched on DSP thread)
    private readonly float[] _readScratch = new float[1024];
    private readonly float[] _preBlock512 = new float[512];
    private readonly float[] _postBlock512 = new float[512];
    private readonly float[] _pendingPreProbe512 = new float[512];
    private readonly float[] _pendingPostProbe512 = new float[512];
    private readonly float[] _postActiveBuffer = new float[ActiveHistoryCapacity];
    private readonly float[] _preActiveBuffer = new float[ActiveHistoryCapacity];
    private readonly float[] _embScratch = new float[CampPlusEmbedder.EmbeddingDim];
    private readonly float[] _cepScratch = new float[CampPlusEmbedder.CepstrumDim];
    private int _activeLength;
    private int _samplesSinceLastEval;
    private bool _stage1Done;
    private float _stage1Score = 1.0f;
    private bool _stage2aDone;
    private float _stage2aScore = 1.0f;
    private bool _stage2bDone;
    private bool _stage2Done;
    private bool _isRejected;
    private bool _initialRejectedLstmResetDone;
    private int _consecutivePitchMismatch;
    private int _consecutiveMarginalLow;
    private int _samplesSinceRejectedLstmReset;
    private int _rejectedPollIndex;
    private int _consecutiveRecoveryHits;
    private int _workerSilentSamples;
    private int _handledResetEpoch;
    private int _handledProfileEpoch;
    private int _consecutivePreProbeFrames;
    private int _consecutiveUnvoicedLowPostFrames;
    private bool _usePreVoxProbe;
    private bool _hasPendingPreProbe;
    private bool _hasDistinctPreSamples;
    private float _preNoiseFloor = InitialNoiseFloorRms;
    private float _postNoiseFloor = InitialNoiseFloorRms;
    private float _sessionPeakPreRms;
    private float _sessionPeakPostRms;
    private float _utterancePeakRms;
    private float _utterancePeakPostRms;
    private float _utteranceMaxScore;
    private int _consecutiveSoftTailSkips;
    private int _overSuppressSamples;
    private int _samplesSinceRescueEval;

    // Cross-thread lock-free communication (DSP <-> SV worker)
    private SpeakerVerificationProfile? _profile;
    private volatile bool _isEnabled = true;
    private float _targetGain = 1.0f;
    private float _targetRescueBlend;
    private float _lastScore;
    private int _resetEpoch;
    private int _profileEpoch;
    private int _pendingVoxLstmReset;
    private int _silentSamples;

    // DSP-thread state (atomic via Volatile.Read/Write so ResetStreamState never races DSP thread)
    private float _appliedGain = 1.0f;
    private float _appliedRescueBlend;

    private volatile bool _stopRequested;
    private volatile bool _disposed;

    public SpeakerVerificationGate(
        CampPlusEmbedder embedder,
        string threadName = "VoicierVoice-SV-Gate",
        ThreadPriority workerPriority = ThreadPriority.AboveNormal)
    {
        _embedder = embedder ?? throw new ArgumentNullException(nameof(embedder));
        _workerThread = new Thread(WorkerLoop)
        {
            Name = threadName,
            IsBackground = true,
            Priority = workerPriority
        };
        _workerThread.Start();
    }

    public bool IsEnabled
    {
        get => _isEnabled;
        set
        {
            if (_isEnabled != value)
            {
                _isEnabled = value;
                if (!value)
                {
                    // Preserve _appliedGain so DSP hot path smoothly ramps back to 1.0 over 8 ms instead of hard-jumping.
                    ResetStreamStateCore(resetAppliedGain: false);
                }
            }
        }
    }

    public bool HasProfile => Volatile.Read(ref _profile) is not null;
    public float CurrentTargetGain => Volatile.Read(ref _targetGain);
    public float LastSimilarityScore => Volatile.Read(ref _lastScore);
    public bool IsGateSuppressing => _isEnabled && HasProfile && Volatile.Read(ref _targetGain) < 0.5f;
    public bool IsRescueBlendActive => _isEnabled && HasProfile && Volatile.Read(ref _targetRescueBlend) > 0.5f;
    public bool NeedsGainRampToUnity =>
        Volatile.Read(ref _appliedGain) < 0.9999f || Volatile.Read(ref _appliedRescueBlend) > 1e-4f;

    public void SetProfile(SpeakerVerificationProfile? profile)
    {
        Volatile.Write(ref _profile, profile);
        Interlocked.Increment(ref _profileEpoch);
        ResetStreamStateCore(resetAppliedGain: profile is not null);
    }

    public void ResetStreamState() => ResetStreamStateCore(resetAppliedGain: true);

    private void ResetStreamStateCore(bool resetAppliedGain)
    {
        Interlocked.Exchange(ref _silentSamples, 0);
        Interlocked.Increment(ref _resetEpoch);
        Interlocked.Exchange(ref _pendingVoxLstmReset, 0);
        Volatile.Write(ref _targetGain, 1.0f);
        Volatile.Write(ref _targetRescueBlend, 0.0f);
        if (resetAppliedGain)
        {
            Interlocked.Exchange(ref _preDelayResetPending, 1);
            Volatile.Write(ref _appliedGain, 1.0f);
            Volatile.Write(ref _appliedRescueBlend, 0.0f);
        }
        Volatile.Write(ref _lastScore, 0.0f);
        TrySignalWork();
    }

    /// <summary>
    /// Called on the DSP thread during VAD-gated silence so utterances reset cleanly after 200 ms (3200 samples @ 16 kHz).
    /// Brief VAD gaps shorter than 200 ms preserve <see cref="_appliedGain"/> to avoid pop leakage when suppressing non-target speech.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void NotifySilenceHop(int hopSamples = 256)
    {
        if (Volatile.Read(ref _silentSamples) >= SilenceResetSamples)
        {
            return;
        }

        int clamped = Math.Max(1, hopSamples);
        int next = Interlocked.Add(ref _silentSamples, clamped);
        int prev = next - clamped;
        if (prev < SilenceResetSamples && next >= SilenceResetSamples)
        {
            Interlocked.Increment(ref _resetEpoch);
            Interlocked.Exchange(ref _pendingVoxLstmReset, 0);
            Interlocked.Exchange(ref _preDelayResetPending, 1);
            Volatile.Write(ref _targetGain, 1.0f);
            Volatile.Write(ref _targetRescueBlend, 0.0f);
            Volatile.Write(ref _appliedGain, 1.0f);
            Volatile.Write(ref _appliedRescueBlend, 0.0f);
            Volatile.Write(ref _lastScore, 0.0f);
            TrySignalWork();
        }
    }

    /// <summary>
    /// DSP hot-path entry point (zero allocations, zero locks).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void PushAndApplyGate(
        Span<float> postVoxSamples,
        bool vadSpeechActive,
        out bool requestVoxLstmReset) =>
        PushAndApplyGate(postVoxSamples, postVoxSamples, vadSpeechActive, out requestVoxLstmReset);

    /// <summary>
    /// DSP hot-path entry point (zero allocations, zero locks).
    /// Enqueues aligned (preVox, postVox) pairs to the SV worker so VoxLock attenuation triggers
    /// pre-VoxLock close-mic detection while un-attenuated target onset glitches and high-pitch
    /// VoxLock over-suppression can be rescued by phase-aligned raw audio.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void PushAndApplyGate(
        ReadOnlySpan<float> preVoxSamples,
        Span<float> postVoxSamples,
        bool vadSpeechActive,
        out bool requestVoxLstmReset)
    {
        requestVoxLstmReset = false;
        if (postVoxSamples.IsEmpty)
        {
            return;
        }

        bool hasDistinctPre = preVoxSamples.Length == postVoxSamples.Length &&
            !Unsafe.AreSame(
                ref MemoryMarshal.GetReference(preVoxSamples),
                ref MemoryMarshal.GetReference(postVoxSamples));

        if (Interlocked.Exchange(ref _preDelayResetPending, 0) != 0)
        {
            Array.Clear(_preDelay384);
            _preDelayPos = 0;
        }

        if (!_isEnabled || Volatile.Read(ref _profile) is null || !_embedder.IsInitialized)
        {
            Volatile.Write(ref _targetGain, 1.0f);
            Volatile.Write(ref _targetRescueBlend, 0.0f);
            ProcessPreDelayEnqueueAndApply(
                preVoxSamples,
                postVoxSamples,
                hasDistinctPre,
                enqueueToWorker: false,
                targetGain: 1.0f,
                targetRescue: 0.0f);
            return;
        }

        if (!vadSpeechActive)
        {
            NotifySilenceHop(postVoxSamples.Length);
            return;
        }

        Interlocked.Exchange(ref _silentSamples, 0);

        // 1 & 2. Single-pass 24 ms phase-aligned pre-VoxLock delay, lock-free interleaved SPSC enqueue
        //        (sample-aligned delayedPre paired with raw postVox), and clickless rescue + gain ramp.
        float targetGain = Volatile.Read(ref _targetGain);
        float targetRescue = Volatile.Read(ref _targetRescueBlend);
        ProcessPreDelayEnqueueAndApply(
            preVoxSamples,
            postVoxSamples,
            hasDistinctPre,
            enqueueToWorker: true,
            targetGain,
            targetRescue);

        if (_probePairRing.AvailableRead >= 1024)
        {
            TrySignalWork();
        }

        // 3. Deliver asynchronous VoxLock LSTM reset signal when non-target speech has been rejected.
        requestVoxLstmReset = Interlocked.Exchange(ref _pendingVoxLstmReset, 0) != 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ProcessPreDelayEnqueueAndApply(
        ReadOnlySpan<float> preVoxSamples,
        Span<float> postVoxSamples,
        bool hasDistinctPre,
        bool enqueueToWorker,
        float targetGain,
        float targetRescue)
    {
        int totalPairs = postVoxSamples.Length;
        bool canEnqueue = enqueueToWorker && _probePairRing.AvailableWrite >= totalPairs * 2;
        int maxChunkPairs = _interleaveScratch.Length >> 1;

        if (!hasDistinctPre)
        {
            if (canEnqueue)
            {
                int offset = 0;
                while (offset < totalPairs)
                {
                    int chunkPairs = Math.Min(maxChunkPairs, totalPairs - offset);
                    Span<float> dst = _interleaveScratch.AsSpan(0, chunkPairs * 2);
                    for (int i = 0; i < chunkPairs; i++)
                    {
                        float p = postVoxSamples[offset + i];
                        dst[i * 2] = p;
                        dst[i * 2 + 1] = p;
                    }
                    _probePairRing.Write(dst);
                    offset += chunkPairs;
                }
            }

            Volatile.Write(ref _appliedRescueBlend, 0f);
            ApplyRampInPlace(postVoxSamples, targetGain);
            return;
        }

        float[] delay = _preDelay384;
        int pos = _preDelayPos;
        float g = Volatile.Read(ref _appliedGain);
        float r = Volatile.Read(ref _appliedRescueBlend);
        bool rescueActive = r > 1e-4f || targetRescue > 1e-4f;

        if (!rescueActive)
        {
            int offset = 0;
            while (offset < totalPairs)
            {
                int chunkPairs = Math.Min(maxChunkPairs, totalPairs - offset);
                if (canEnqueue)
                {
                    Span<float> dst = _interleaveScratch.AsSpan(0, chunkPairs * 2);
                    for (int i = 0; i < chunkPairs; i++)
                    {
                        float delayedPre = delay[pos];
                        float preSample = preVoxSamples[offset + i];
                        delay[pos] = float.IsFinite(preSample) ? preSample : 0f;
                        if (++pos >= PreAlignDelaySamples) pos = 0;

                        dst[i * 2] = delayedPre;
                        dst[i * 2 + 1] = postVoxSamples[offset + i];
                    }
                    _probePairRing.Write(dst);
                }
                else
                {
                    for (int i = 0; i < chunkPairs; i++)
                    {
                        float preSample = preVoxSamples[offset + i];
                        delay[pos] = float.IsFinite(preSample) ? preSample : 0f;
                        if (++pos >= PreAlignDelaySamples) pos = 0;
                    }
                }
                offset += chunkPairs;
            }

            _preDelayPos = pos;
            Volatile.Write(ref _appliedRescueBlend, 0f);
            ApplyRampInPlace(postVoxSamples, targetGain);
            return;
        }

        int off = 0;
        while (off < totalPairs)
        {
            int chunkPairs = Math.Min(maxChunkPairs, totalPairs - off);
            Span<float> dst = canEnqueue ? _interleaveScratch.AsSpan(0, chunkPairs * 2) : default;
            for (int i = 0; i < chunkPairs; i++)
            {
                int idx = off + i;
                float delayedPre = delay[pos];
                float preSample = preVoxSamples[idx];
                delay[pos] = float.IsFinite(preSample) ? preSample : 0f;
                if (++pos >= PreAlignDelaySamples) pos = 0;

                float rawPost = postVoxSamples[idx];
                if (canEnqueue)
                {
                    dst[i * 2] = delayedPre;
                    dst[i * 2 + 1] = rawPost;
                }

                if (r < targetRescue)
                {
                    r = MathF.Min(targetRescue, r + RescueBlendStep);
                }
                else if (r > targetRescue)
                {
                    r = MathF.Max(targetRescue, r - RescueBlendStep);
                }

                if (g < targetGain)
                {
                    g = MathF.Min(targetGain, g + AttackStep);
                }
                else if (g > targetGain)
                {
                    g = MathF.Max(targetGain, g - ReleaseStep);
                }

                float blended = rawPost * (1f - r) + delayedPre * r;
                postVoxSamples[idx] = blended * g;
            }

            if (canEnqueue)
            {
                _probePairRing.Write(dst);
            }
            off += chunkPairs;
        }

        _preDelayPos = pos;
        Volatile.Write(ref _appliedRescueBlend, r);
        Volatile.Write(ref _appliedGain, g);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ApplyRampInPlace(Span<float> samples, float targetGain)
    {
        float g = Volatile.Read(ref _appliedGain);
        if (MathF.Abs(g - targetGain) < 1e-4f)
        {
            Volatile.Write(ref _appliedGain, targetGain);
            if (targetGain == 1.0f)
            {
                return;
            }
            if (targetGain == 0.0f)
            {
                samples.Clear();
                return;
            }
            for (int i = 0; i < samples.Length; i++)
            {
                samples[i] *= targetGain;
            }
            return;
        }

        for (int i = 0; i < samples.Length; i++)
        {
            if (g < targetGain)
            {
                g = MathF.Min(targetGain, g + AttackStep);
            }
            else if (g > targetGain)
            {
                g = MathF.Max(targetGain, g - ReleaseStep);
            }
            samples[i] *= g;
        }
        Volatile.Write(ref _appliedGain, g);
    }

    private void WorkerLoop()
    {
        while (!_stopRequested)
        {
            try
            {
                _workSignal.WaitOne(Timeout.Infinite);
            }
            catch (ObjectDisposedException)
            {
                break;
            }

            if (_stopRequested)
            {
                break;
            }

            try
            {
                int currentProfileEpoch = Volatile.Read(ref _profileEpoch);
                if (_handledProfileEpoch != currentProfileEpoch)
                {
                    _handledProfileEpoch = currentProfileEpoch;
                    ResetWorkerNoiseFloorState();
                }

                int currentEpoch = Volatile.Read(ref _resetEpoch);
                if (_handledResetEpoch != currentEpoch)
                {
                    _handledResetEpoch = currentEpoch;
                    _probePairRing.Clear();
                    ResetWorkerUtteranceState();
                    if (Volatile.Read(ref _resetEpoch) == currentEpoch)
                    {
                        Volatile.Write(ref _targetGain, 1.0f);
                        Volatile.Write(ref _targetRescueBlend, 0.0f);
                        Volatile.Write(ref _lastScore, 0.0f);
                        Interlocked.Exchange(ref _pendingVoxLstmReset, 0);
                    }
                }

                SpeakerVerificationProfile? profile = Volatile.Read(ref _profile);
                if (!_isEnabled || profile is null || !_embedder.IsInitialized)
                {
                    if (_probePairRing.AvailableRead > 0)
                    {
                        _probePairRing.Clear();
                    }
                    continue;
                }

                // Consumer-only backlog trim if worker was starved: always skip an even float count to keep (pre, post) aligned.
                int backlog = _probePairRing.AvailableRead;
                if (backlog > 32768)
                {
                    int toSkip = (backlog - 16384) & ~1;
                    if (toSkip > 0)
                    {
                        _probePairRing.Skip(toSkip);
                    }
                }

                // Drain in 512-pair (32 ms) units so progressive stages run promptly.
                while (!_stopRequested && _probePairRing.AvailableRead >= 1024)
                {
                    currentProfileEpoch = Volatile.Read(ref _profileEpoch);
                    if (_handledProfileEpoch != currentProfileEpoch)
                    {
                        _handledProfileEpoch = currentProfileEpoch;
                        ResetWorkerNoiseFloorState();
                    }

                    currentEpoch = Volatile.Read(ref _resetEpoch);
                    if (_handledResetEpoch != currentEpoch)
                    {
                        _handledResetEpoch = currentEpoch;
                        _probePairRing.Clear();
                        ResetWorkerUtteranceState();
                        if (Volatile.Read(ref _resetEpoch) == currentEpoch)
                        {
                            Volatile.Write(ref _targetGain, 1.0f);
                            Volatile.Write(ref _targetRescueBlend, 0.0f);
                            Volatile.Write(ref _lastScore, 0.0f);
                            Interlocked.Exchange(ref _pendingVoxLstmReset, 0);
                        }
                        break;
                    }

                    int read = _probePairRing.Read(_readScratch.AsSpan(0, 1024));
                    if (read < 1024)
                    {
                        break;
                    }

                    for (int i = 0; i < 512; i++)
                    {
                        _preBlock512[i] = _readScratch[i * 2];
                        _postBlock512[i] = _readScratch[i * 2 + 1];
                    }

                    ProcessWorkerBlock512(_preBlock512, _postBlock512, profile, currentEpoch);
                }
            }
            catch
            {
                if (_stopRequested)
                {
                    break;
                }
            }
        }
    }

    private void ResetWorkerNoiseFloorState()
    {
        _preNoiseFloor = InitialNoiseFloorRms;
        _postNoiseFloor = InitialNoiseFloorRms;
        _sessionPeakPreRms = 0f;
        _sessionPeakPostRms = 0f;
        _consecutiveUnvoicedLowPostFrames = 0;
    }

    private void ResetWorkerUtteranceState()
    {
        Array.Clear(_postActiveBuffer);
        Array.Clear(_preActiveBuffer);
        _activeLength = 0;
        _samplesSinceLastEval = 0;
        _stage1Done = false;
        _stage1Score = 1.0f;
        _stage2aDone = false;
        _stage2aScore = 1.0f;
        _stage2bDone = false;
        _stage2Done = false;
        _isRejected = false;
        _initialRejectedLstmResetDone = false;
        _consecutivePitchMismatch = 0;
        _consecutiveMarginalLow = 0;
        _samplesSinceRejectedLstmReset = 0;
        _rejectedPollIndex = 0;
        _consecutiveRecoveryHits = 0;
        _workerSilentSamples = 0;
        _consecutivePreProbeFrames = 0;
        _usePreVoxProbe = false;
        _hasPendingPreProbe = false;
        _hasDistinctPreSamples = false;
        _utterancePeakRms = 0f;
        _utterancePeakPostRms = 0f;
        _utteranceMaxScore = 0f;
        _consecutiveSoftTailSkips = 0;
        _overSuppressSamples = 0;
        _samplesSinceRescueEval = 0;
    }

    private void AppendActivePair(ReadOnlySpan<float> pre512, ReadOnlySpan<float> post512)
    {
        if (_activeLength + 512 <= ActiveHistoryCapacity)
        {
            post512.CopyTo(_postActiveBuffer.AsSpan(_activeLength, 512));
            pre512.CopyTo(_preActiveBuffer.AsSpan(_activeLength, 512));
            _activeLength += 512;
        }
        else
        {
            int shift = (_activeLength + 512) - ActiveHistoryCapacity;
            int keep = _activeLength - shift;
            _postActiveBuffer.AsSpan(shift, keep).CopyTo(_postActiveBuffer.AsSpan(0, keep));
            post512.CopyTo(_postActiveBuffer.AsSpan(keep, 512));
            _preActiveBuffer.AsSpan(shift, keep).CopyTo(_preActiveBuffer.AsSpan(0, keep));
            pre512.CopyTo(_preActiveBuffer.AsSpan(keep, 512));
            _activeLength = ActiveHistoryCapacity;
        }

        _samplesSinceLastEval += 512;
    }

    private void ProcessWorkerBlock512(
        ReadOnlySpan<float> pre512,
        ReadOnlySpan<float> post512,
        SpeakerVerificationProfile profile,
        int currentEpoch)
    {
        float preRms = CampPlusEmbedder.ComputeRms(pre512);
        float postRms = CampPlusEmbedder.ComputeRms(post512);
        if (!float.IsFinite(preRms)) preRms = 0f;
        if (!float.IsFinite(postRms)) postRms = 0f;

        if (!_hasDistinctPreSamples &&
            (MathF.Abs(preRms - postRms) > 1e-6f || pre512[0] != post512[0] || pre512[255] != post512[255]))
        {
            _hasDistinctPreSamples = true;
        }

        // Track slow session peak envelopes and adaptive ambient noise floors so
        // steady room hum / fans (including 0 dB..-6 dB SNR) neither false-trigger usePre nor cause rescue backfire,
        // while quiet microphones (e.g. 0.0039 speech RMS) keep a low speech-acceptance threshold.
        _sessionPeakPreRms = preRms > _sessionPeakPreRms ? preRms : _sessionPeakPreRms * 0.9995f;
        _sessionPeakPostRms = postRms > _sessionPeakPostRms ? postRms : _sessionPeakPostRms * 0.9995f;

        bool preVoiced = false;
        float preLogF0 = 0f;
        if (_hasDistinctPreSamples && preRms > 0.008f && postRms < 0.012f)
        {
            preVoiced = _embedder.TryAnalyzeVoicedFrame(pre512, out preLogF0, _cepScratch);
        }

        // Count both clean silence pauses (postRms < 0.003) and noisy-room VoxLock residual pauses
        // (unvoiced pre with postRms < 0.010 && < 0.25x pre) so _preNoiseFloor converges in 0 dB fan rooms.
        bool lowPostUnvoiced = !preVoiced &&
            (postRms < 0.003f || (_hasDistinctPreSamples && postRms < 0.010f && postRms < preRms * 0.25f));
        if (lowPostUnvoiced)
        {
            _consecutiveUnvoicedLowPostFrames++;
        }
        else
        {
            _consecutiveUnvoicedLowPostFrames = 0;
        }

        if (preRms < _preNoiseFloor)
        {
            _preNoiseFloor = MathF.Max(0.0002f, _preNoiseFloor * 0.80f + preRms * 0.20f);
        }
        else if (lowPostUnvoiced)
        {
            // Only track above 0.012 after >= 4 consecutive unvoiced low-post frames (128 ms = real stationary fan/AC,
            // never a single 32 ms unvoiced consonant).
            float preFloorCap = _consecutiveUnvoicedLowPostFrames >= 4
                ? MathF.Min(0.30f, MathF.Max(0.020f, _sessionPeakPreRms * 0.95f))
                : (_sessionPeakPreRms > 0.004f ? MathF.Min(0.012f, _sessionPeakPreRms * 0.15f) : 0.004f);
            if (preRms < preFloorCap)
            {
                float alpha = _consecutiveUnvoicedLowPostFrames >= 4 ? 0.08f : 0.015f;
                _preNoiseFloor = MathF.Min(preFloorCap, _preNoiseFloor * (1f - alpha) + preRms * alpha);
            }
        }

        // Keep _postNoiseFloor strictly below quiet speech (0.0035 RMS) and only raise it on unvoiced frames
        // so a quiet speaker (0.0035 RMS) following a loud speaker (0.16 RMS) is never absorbed into the noise floor.
        float postFloorCap = _sessionPeakPostRms > 0.004f
            ? MathF.Min(0.0018f, _sessionPeakPostRms * 0.08f)
            : 0.0008f;
        if (postRms < _postNoiseFloor)
        {
            _postNoiseFloor = MathF.Max(0.0002f, _postNoiseFloor * 0.80f + postRms * 0.20f);
        }
        else if (postRms < postFloorCap && !preVoiced)
        {
            _postNoiseFloor = MathF.Min(postFloorCap, _postNoiseFloor * 0.985f + postRms * 0.015f);
        }

        // Pre-VoxLock probe detection (on 24 ms phase-aligned pre/post pairs):
        // Activate when pre is VOICED speech above room/fan floor AND VoxLock attenuates > 18 dB for 2 blocks,
        // while sparing quieter unvoiced/breath dips (< 65% of prior aligned post peak) inside an already-active target utterance.
        float preSpeechMin = MathF.Max(0.012f, _preNoiseFloor * 2.5f);
        bool blockedByPriorPostPeak = _utterancePeakPostRms >= 0.015f && preRms < _utterancePeakPostRms * 0.65f;
        bool justEnabledPreProbe = false;
        if (!_usePreVoxProbe)
        {
            if (_hasDistinctPreSamples &&
                !blockedByPriorPostPeak &&
                preVoiced &&
                preRms > preSpeechMin &&
                postRms < 0.008f &&
                postRms < preRms * 0.12f)
            {
                _consecutivePreProbeFrames++;
                if (_consecutivePreProbeFrames == 1)
                {
                    pre512.CopyTo(_pendingPreProbe512);
                    post512.CopyTo(_pendingPostProbe512);
                    _hasPendingPreProbe = true;
                }
                else if (_consecutivePreProbeFrames >= 2)
                {
                    _usePreVoxProbe = true;
                    justEnabledPreProbe = true;
                }
            }
            else
            {
                _consecutivePreProbeFrames = 0;
                _hasPendingPreProbe = false;
            }
        }
        else if (postRms >= 0.012f || postRms >= preRms * 0.20f)
        {
            _usePreVoxProbe = false;
            _consecutivePreProbeFrames = 0;
            _hasPendingPreProbe = false;
        }

        float probeRms = _usePreVoxProbe ? preRms : postRms;
        float minActiveRms = _usePreVoxProbe
            ? MathF.Max(BaseActivePreMinRms, _preNoiseFloor * 1.5f)
            : MathF.Max(BaseActivePostMinRms, _postNoiseFloor * 1.8f);
        // During early onset (< 320 ms), ignore near-silent inter-word gaps (< 5% of peak post RMS) so unvoiced pauses
        // do not dilute the 224-256 ms CAM++ window.
        float earlyRelFloor = (!_usePreVoxProbe && !_stage2Done && _utterancePeakPostRms > 0.02f)
            ? _utterancePeakPostRms * 0.05f
            : 0f;

        if (probeRms < MathF.Max(minActiveRms, earlyRelFloor))
        {
            if (_activeLength > 0 || _isRejected || _stage1Done || _consecutivePitchMismatch > 0)
            {
                _workerSilentSamples += 512;
                if (_workerSilentSamples >= SilenceResetSamples)
                {
                    // Natural silence pause (>= 200 ms) resets utterance even when Silero-VAD is disabled (e.g. VoiceComm default).
                    ResetWorkerUtteranceState();
                    if (Volatile.Read(ref _resetEpoch) == currentEpoch)
                    {
                        Interlocked.Exchange(ref _pendingVoxLstmReset, 0);
                        Volatile.Write(ref _targetGain, 1.0f);
                        Volatile.Write(ref _targetRescueBlend, 0.0f);
                        Volatile.Write(ref _lastScore, 0.0f);
                    }
                }
            }
            return;
        }

        _workerSilentSamples = 0;
        if (probeRms > _utterancePeakRms)
        {
            _utterancePeakRms = probeRms;
        }
        else
        {
            // ~440 ms half-life so a brief loud syllable does not mask a subsequent quiet speaker takeover in Stage 3.
            _utterancePeakRms = _utterancePeakRms * 0.95f + probeRms * 0.05f;
        }
        if (postRms > _utterancePeakPostRms && (!_hasDistinctPreSamples || preRms >= 0.005f))
        {
            _utterancePeakPostRms = postRms;
        }

        // If block 0 had loud non-target speech crushed below minActiveRms by VoxLock before usePre confirmed on block 1,
        // recover that stashed first block so Stage 2a cutoff stays <= 224 ms.
        if (justEnabledPreProbe && _hasPendingPreProbe && _activeLength == 0)
        {
            _hasPendingPreProbe = false;
            AppendActivePair(_pendingPreProbe512, _pendingPostProbe512);
        }
        else
        {
            _hasPendingPreProbe = false;
        }

        AppendActivePair(pre512, post512);

        // High-pitch / VoxLock over-suppression rescue (on 24 ms phase-aligned pairs):
        // (a) Absolute post ceiling (< 0.018) + > 12 dB attenuation (< 0.25x) prevents fan-noise backfire when VoxLock outputs clean speech;
        // (b) CAM++ differential proof (raw >= post + 0.08, or post inaudible < 0.004 & < 0.14x pre);
        // (c) Zero deadband: while rescue is ON and not exited, keep polling preActiveBuffer every 96 ms even in [0.25, 0.45).
        bool rescueCurrentlyOn = Volatile.Read(ref _targetRescueBlend) > 0.5f;
        float rescuePreMin = MathF.Max(0.010f, _preNoiseFloor * 2.8f);
        bool voxOverSuppressing = _hasDistinctPreSamples &&
            preRms > rescuePreMin &&
            postRms < 0.018f &&
            postRms < preRms * 0.25f;
        bool rescueExit = _isRejected || postRms >= 0.024f || postRms >= preRms * 0.45f;

        if (rescueExit)
        {
            _overSuppressSamples = 0;
            _samplesSinceRescueEval = 0;
            if (Volatile.Read(ref _resetEpoch) == currentEpoch)
            {
                Volatile.Write(ref _targetRescueBlend, 0.0f);
            }
        }
        else if (voxOverSuppressing || rescueCurrentlyOn)
        {
            if (voxOverSuppressing)
            {
                _overSuppressSamples = Math.Min(ActiveHistoryCapacity, _overSuppressSamples + 512);
            }
            _samplesSinceRescueEval += 512;

            bool dueForRescueEval = (_stage2Done || rescueCurrentlyOn) &&
                ((voxOverSuppressing && _overSuppressSamples == 2560) ||
                 (_overSuppressSamples >= 2560 && _samplesSinceRescueEval >= 1536) ||
                 (rescueCurrentlyOn && _samplesSinceRescueEval >= 1536));
            if (dueForRescueEval)
            {
                _samplesSinceRescueEval = 0;
                int rescueWinLen = voxOverSuppressing
                    ? Math.Min(_overSuppressSamples, Math.Min(_activeLength, 4096))
                    : Math.Min(_activeLength, 3584);
                if (rescueWinLen >= 2560 &&
                    TryEvaluateRescueWindow(rescueWinLen, profile, out float rawRescueScore, out bool passesDiff))
                {
                    if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                    {
                        return;
                    }

                    Volatile.Write(ref _lastScore, rawRescueScore);
                    float rescueThresh = rescueWinLen >= 4096 ? 0.19f : 0.22f;
                    if (voxOverSuppressing && passesDiff && rawRescueScore >= rescueThresh)
                    {
                        _consecutiveMarginalLow = 0;
                        Volatile.Write(ref _targetRescueBlend, 1.0f);
                        Volatile.Write(ref _targetGain, 1.0f);
                    }
                    else if (rescueCurrentlyOn &&
                             (rawRescueScore < 0.14f || (!voxOverSuppressing && rawRescueScore < 0.18f) || !passesDiff))
                    {
                        Volatile.Write(ref _targetRescueBlend, 0.0f);
                        if (rawRescueScore < 0.06f && voxOverSuppressing)
                        {
                            RejectUtterance(currentEpoch);
                        }
                    }
                }
            }
        }

        // Stage 0 (64–96 ms pre-screening): only active when VoxLock already attenuated > 18 dB (_usePreVoxProbe)
        // so normal target speech onset is never falsely ducked by prosody or Tone-3 pitch inflection.
        if (!_stage1Done && !_isRejected && _usePreVoxProbe && profile.HasPitchProfile)
        {
            if (!preVoiced)
            {
                preVoiced = _embedder.TryAnalyzeVoicedFrame(pre512, out preLogF0, _cepScratch);
            }
            if (preVoiced)
            {
                if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                {
                    return;
                }

                float pitchTol = MathF.Max(0.45f, profile.LogF0Std * 3.2f);
                float cepSim = CampPlusEmbedder.Dot(_cepScratch, profile.Cepstrum16);
                if (MathF.Abs(preLogF0 - profile.LogF0Mean) > pitchTol && cepSim < 0.28f)
                {
                    _consecutivePitchMismatch++;
                    if (_consecutivePitchMismatch >= 2 && Volatile.Read(ref _resetEpoch) == currentEpoch)
                    {
                        Volatile.Write(ref _targetGain, 0.35f);
                    }
                }
                else
                {
                    _consecutivePitchMismatch = 0;
                }
            }
        }

        // Stage 1 (160 ms): early diagnostic only — NEVER duck un-attenuated target speech on 160 ms short windows
        // (160 ms CAM++ scores dip < 0.16 on 30–65% of real target utterances, which previously swallowed the 2nd character).
        if (!_stage1Done && _activeLength >= 2560)
        {
            _stage1Done = true;
            _samplesSinceLastEval = 0;

            int winLen = Math.Min(_activeLength, 3072);
            if (TryScoreActiveWindow(winLen, profile, allowPreVeto: true, preVetoBelow: 0.14f, out float score))
            {
                if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                {
                    return;
                }

                _stage1Score = score;
                _utteranceMaxScore = MathF.Max(_utteranceMaxScore, score);
                Volatile.Write(ref _lastScore, score);
                if (_usePreVoxProbe && score < 0.02f)
                {
                    Volatile.Write(ref _targetGain, 0.35f);
                }
                else
                {
                    _consecutivePitchMismatch = 0;
                    Volatile.Write(ref _targetGain, 1.0f);
                }
            }
            return;
        }

        // Stage 2a (224 ms, or 192 ms when VoxLock already suppressed > 18 dB and Stage 1 was < 0.14):
        // fast cutoff ONLY for unmistakable impostors; borderline target speech stays at gain=1.0 until Stage 2b/2c.
        int stage2aTriggerSamples = (_usePreVoxProbe && _stage1Score < 0.14f) ? 3072 : 3584;
        if (!_stage2aDone && _activeLength >= stage2aTriggerSamples)
        {
            _stage2aDone = true;
            _samplesSinceLastEval = 0;

            int winLen = Math.Min(_activeLength, 4608);
            if (TryScoreActiveWindow(winLen, profile, allowPreVeto: true, preVetoBelow: 0.18f, out float score))
            {
                if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                {
                    return;
                }

                _stage2aScore = score;
                _utteranceMaxScore = MathF.Max(_utteranceMaxScore, score);
                Volatile.Write(ref _lastScore, score);
                if (score >= 0.18f)
                {
                    _stage2Done = true;
                    _isRejected = false;
                    _consecutiveMarginalLow = 0;
                    Volatile.Write(ref _targetGain, 1.0f);
                    if (voxOverSuppressing && _overSuppressSamples >= 2560)
                    {
                        int rLen = Math.Min(_overSuppressSamples, Math.Min(_activeLength, 4096));
                        if (TryEvaluateRescueWindow(rLen, profile, out float rawCheck, out bool passesDiff) &&
                            Volatile.Read(ref _resetEpoch) == currentEpoch &&
                            passesDiff && rawCheck >= 0.22f)
                        {
                            _samplesSinceRescueEval = 0;
                            Volatile.Write(ref _targetRescueBlend, 1.0f);
                        }
                    }
                }
                else if ((_usePreVoxProbe && score < 0.15f) ||
                         (!_usePreVoxProbe && score < 0.055f && _stage1Score < 0.14f && score <= _stage1Score + 0.02f))
                {
                    _stage2Done = true;
                    RejectUtterance(currentEpoch);
                }
                else
                {
                    Volatile.Write(ref _targetGain, 1.0f);
                }
            }
            return;
        }

        // Stage 2b (256 ms / 4096 samples): catches un-attenuated impostors within <= 260 ms SLA when score stalls low,
        // while sparing rising target consonant onsets (s2b >= s1 + 0.040 && s2b >= s2a + 0.015) for Stage 2c confirmation.
        if (!_stage2Done && !_stage2bDone && _activeLength >= 4096)
        {
            _stage2bDone = true;
            _samplesSinceLastEval = 0;

            if (TryScoreActiveWindow(4096, profile, allowPreVeto: true, preVetoBelow: 0.18f, out float score))
            {
                if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                {
                    return;
                }

                _utteranceMaxScore = MathF.Max(_utteranceMaxScore, score);
                Volatile.Write(ref _lastScore, score);
                bool risingTarget = score >= _stage1Score + 0.040f && score >= _stage2aScore + 0.015f;
                if (score >= 0.18f)
                {
                    _stage2Done = true;
                    _isRejected = false;
                    _consecutiveMarginalLow = 0;
                    Volatile.Write(ref _targetGain, 1.0f);
                    if (voxOverSuppressing && _overSuppressSamples >= 2560)
                    {
                        int rLen = Math.Min(_overSuppressSamples, Math.Min(_activeLength, 4096));
                        if (TryEvaluateRescueWindow(rLen, profile, out float rawCheck, out bool passesDiff) &&
                            Volatile.Read(ref _resetEpoch) == currentEpoch &&
                            passesDiff && rawCheck >= 0.19f)
                        {
                            _samplesSinceRescueEval = 0;
                            Volatile.Write(ref _targetRescueBlend, 1.0f);
                        }
                    }
                }
                else if ((_usePreVoxProbe && score < 0.15f) ||
                         (!_usePreVoxProbe && !risingTarget && score < 0.125f && _stage1Score < 0.14f))
                {
                    _stage2Done = true;
                    RejectUtterance(currentEpoch);
                }
                else
                {
                    Volatile.Write(ref _targetGain, 1.0f);
                }
            }
            return;
        }

        // Stage 2c (320 ms): final high-confidence decision for rising/borderline utterances.
        if (!_stage2Done && _activeLength >= 5120)
        {
            _stage2Done = true;
            _samplesSinceLastEval = 0;

            int winLen = Math.Min(_activeLength, 5632);
            if (TryScoreActiveWindow(winLen, profile, allowPreVeto: true, preVetoBelow: 0.18f, out float score))
            {
                if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                {
                    return;
                }

                _utteranceMaxScore = MathF.Max(_utteranceMaxScore, score);
                Volatile.Write(ref _lastScore, score);
                float rejectThresh = _usePreVoxProbe ? 0.15f : 0.13f;
                if (score < rejectThresh)
                {
                    RejectUtterance(currentEpoch);
                }
                else
                {
                    _isRejected = false;
                    _consecutiveMarginalLow = 0;
                    Volatile.Write(ref _targetGain, 1.0f);
                    if (voxOverSuppressing && _overSuppressSamples >= 3584)
                    {
                        int rLen = Math.Min(_overSuppressSamples, Math.Min(_activeLength, 5632));
                        if (TryEvaluateRescueWindow(rLen, profile, out float rawCheck, out bool passesDiff) &&
                            Volatile.Read(ref _resetEpoch) == currentEpoch &&
                            passesDiff && rawCheck >= 0.19f)
                        {
                            _samplesSinceRescueEval = 0;
                            Volatile.Write(ref _targetRescueBlend, 1.0f);
                        }
                    }
                }
            }
            return;
        }

        // Stage 3 (>= 352 ms): periodic evaluation (steady-state protection 160 ms, rejected takeover polling 96 ms).
        int evalStride = _isRejected ? 1536 : 2560;
        if (_stage2Done && _samplesSinceLastEval >= evalStride)
        {
            _samplesSinceLastEval = 0;

            if (!_isRejected)
            {
                if (Volatile.Read(ref _targetRescueBlend) > 0.5f && voxOverSuppressing)
                {
                    // High-pitch rescue polling (96 ms on pure pre-VoxLock window) is actively verifying the speaker.
                    return;
                }

                // Bounded soft-tail guard: protect up to 2 consecutive Stage-3 cycles (~320 ms) of a fading sentence-final
                // syllable ONLY after high-confidence target confirmation (>= 0.28), then resume normal judgment so quiet
                // non-target takeovers can never permanently bypass Stage 3.
                bool rawSoftTail = !_usePreVoxProbe && (probeRms < 0.004f || probeRms < _utterancePeakRms * 0.12f);
                bool isSoftTail = rawSoftTail && _utteranceMaxScore >= 0.28f && _consecutiveSoftTailSkips < 2;
                int winLen = Math.Min(_activeLength, 10240);
                if (TryScoreActiveWindow(winLen, profile, allowPreVeto: true, preVetoBelow: 0.16f, out float score))
                {
                    if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                    {
                        return;
                    }

                    _utteranceMaxScore = MathF.Max(_utteranceMaxScore, score);
                    Volatile.Write(ref _lastScore, score);
                    float singleShotThresh = _usePreVoxProbe ? 0.06f : 0.02f;
                    if (!isSoftTail && score < singleShotThresh)
                    {
                        RejectUtterance(currentEpoch);
                    }
                    else if (!isSoftTail && score < 0.14f)
                    {
                        _consecutiveMarginalLow++;
                        if (_consecutiveMarginalLow >= 2)
                        {
                            RejectUtterance(currentEpoch);
                        }
                    }
                    else
                    {
                        if (isSoftTail && score < 0.14f)
                        {
                            _consecutiveSoftTailSkips++;
                        }
                        else
                        {
                            _consecutiveSoftTailSkips = 0;
                        }
                        if (score >= 0.14f)
                        {
                            _consecutiveMarginalLow = 0;
                        }
                        Volatile.Write(ref _targetGain, 1.0f);
                    }
                }
            }
            else
            {
                // Fast, low-CPU takeover recovery when Male A speaks over an already-rejected Male B:
                // Run a single 256 ms (4096-sample) probe every 96 ms (~4.5 ms CPU); only run the 640 ms window when
                // s256 >= 0.16 or every 3rd poll (288 ms). Noisy-room preS640 fallback only runs when VoxLock is actively
                // stripping ambient noise (preWinRms > 1.25 * postWinRms) and requires >= 0.29 or (>= 0.26 && +0.08 diff)
                // so leaked same-pitch impostors (pre ≈ post) can never downgrade the 640 ms recovery threshold.
                _rejectedPollIndex++;
                float bestRecoveryScore = -1f;
                bool recover = false;
                float s256 = -1f;

                if (_activeLength >= 4096 &&
                    TryScoreActiveWindow(4096, profile, allowPreVeto: false, preVetoBelow: 0f, out s256))
                {
                    if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                    {
                        return;
                    }

                    bestRecoveryScore = MathF.Max(bestRecoveryScore, s256);
                    if (s256 >= 0.29f)
                    {
                        recover = true;
                    }
                    else if (s256 >= 0.25f)
                    {
                        _consecutiveRecoveryHits++;
                        if (_consecutiveRecoveryHits >= 2)
                        {
                            recover = true;
                        }
                    }
                    else
                    {
                        _consecutiveRecoveryHits = 0;
                    }
                }

                if (!recover && _activeLength >= 10240 &&
                    (s256 >= 0.16f || (_rejectedPollIndex % 3) == 0) &&
                    TryScoreActiveWindow(10240, profile, allowPreVeto: false, preVetoBelow: 0f, out float s640))
                {
                    if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                    {
                        return;
                    }

                    bestRecoveryScore = MathF.Max(bestRecoveryScore, s640);
                    if (s640 >= 0.29f)
                    {
                        recover = true;
                    }
                    else if (!_usePreVoxProbe && _hasDistinctPreSamples && s640 >= 0.11f)
                    {
                        ReadOnlySpan<float> preSlice640 = _preActiveBuffer.AsSpan(_activeLength - 10240, 10240);
                        ReadOnlySpan<float> postSlice640 = _postActiveBuffer.AsSpan(_activeLength - 10240, 10240);
                        float preWinRms = CampPlusEmbedder.ComputeRms(preSlice640);
                        float postWinRms = CampPlusEmbedder.ComputeRms(postSlice640);
                        if (preWinRms > postWinRms * 1.25f &&
                            TryScoreWindow(preSlice640, profile, out float preS640))
                        {
                            if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                            {
                                return;
                            }

                            if (preS640 >= 0.29f || (preS640 >= 0.26f && preS640 >= s640 + 0.08f))
                            {
                                bestRecoveryScore = MathF.Max(bestRecoveryScore, preS640);
                                recover = true;
                            }
                        }
                    }
                }

                if (Volatile.Read(ref _resetEpoch) != currentEpoch)
                {
                    return;
                }

                if (bestRecoveryScore > -1f)
                {
                    Volatile.Write(ref _lastScore, bestRecoveryScore);
                }

                if (recover)
                {
                    _isRejected = false;
                    _consecutiveMarginalLow = 0;
                    _consecutivePitchMismatch = 0;
                    _consecutiveSoftTailSkips = 0;
                    _samplesSinceRejectedLstmReset = 0;
                    _initialRejectedLstmResetDone = false;
                    _rejectedPollIndex = 0;
                    _consecutiveRecoveryHits = 0;
                    _utteranceMaxScore = MathF.Max(_utteranceMaxScore, bestRecoveryScore);
                    Volatile.Write(ref _targetGain, 1.0f);
                    if (voxOverSuppressing && _activeLength >= 2560)
                    {
                        int rLen = Math.Min(_overSuppressSamples >= 2560 ? _overSuppressSamples : _activeLength, Math.Min(_activeLength, 4096));
                        if (rLen >= 2560 &&
                            TryEvaluateRescueWindow(rLen, profile, out float rawCheck, out bool passesDiff) &&
                            Volatile.Read(ref _resetEpoch) == currentEpoch &&
                            passesDiff && rawCheck >= 0.20f)
                        {
                            _overSuppressSamples = Math.Max(_overSuppressSamples, rLen);
                            _samplesSinceRescueEval = 0;
                            Volatile.Write(ref _targetRescueBlend, 1.0f);
                        }
                    }
                }
                else
                {
                    _samplesSinceRejectedLstmReset += evalStride;
                    int resetThreshold = _initialRejectedLstmResetDone ? 16000 : 7680;
                    if (_samplesSinceRejectedLstmReset >= resetThreshold)
                    {
                        _samplesSinceRejectedLstmReset = 0;
                        _initialRejectedLstmResetDone = true;
                        Interlocked.Exchange(ref _pendingVoxLstmReset, 1);
                    }
                }
            }
        }
    }

    private bool TryEvaluateRescueWindow(
        int rescueWinLen,
        SpeakerVerificationProfile profile,
        out float rawScore,
        out bool passesDiff)
    {
        rawScore = 0f;
        passesDiff = false;
        int len = Math.Min(_activeLength, rescueWinLen);
        if (len < 2560)
        {
            return false;
        }

        ReadOnlySpan<float> preSlice = _preActiveBuffer.AsSpan(_activeLength - len, len);
        ReadOnlySpan<float> postSlice = _postActiveBuffer.AsSpan(_activeLength - len, len);
        if (!TryScoreWindow(preSlice, profile, out rawScore))
        {
            return false;
        }

        float postWinRms = CampPlusEmbedder.ComputeRms(postSlice);
        float preWinRms = CampPlusEmbedder.ComputeRms(preSlice);
        if (postWinRms < 0.004f && postWinRms < preWinRms * 0.14f)
        {
            // Post-VoxLock is essentially inaudible (< -48 dBFS and > 17 dB attenuated).
            passesDiff = true;
            return true;
        }

        if (TryScoreWindow(postSlice, profile, out float postScore))
        {
            passesDiff = rawScore >= postScore + 0.08f;
            return true;
        }

        return false;
    }

    private void RejectUtterance(int currentEpoch)
    {
        if (Volatile.Read(ref _resetEpoch) != currentEpoch)
        {
            return;
        }

        _isRejected = true;
        _consecutiveMarginalLow = 0;
        _consecutiveSoftTailSkips = 0;
        _samplesSinceRejectedLstmReset = 0;
        _initialRejectedLstmResetDone = false;
        _rejectedPollIndex = 0;
        _consecutiveRecoveryHits = 0;
        _overSuppressSamples = 0;
        _samplesSinceRescueEval = 0;
        Volatile.Write(ref _targetRescueBlend, 0.0f);
        Volatile.Write(ref _targetGain, 0.0f);
    }

    private bool TryScoreActiveWindow(
        int windowSamples,
        SpeakerVerificationProfile profile,
        bool allowPreVeto,
        float preVetoBelow,
        out float score)
    {
        score = 0f;
        int winLen = Math.Min(_activeLength, windowSamples);
        if (winLen <= 0)
        {
            return false;
        }

        int start = _activeLength - winLen;
        if (_usePreVoxProbe)
        {
            return TryScoreWindow(_preActiveBuffer.AsSpan(start, winLen), profile, out score);
        }

        if (!TryScoreWindow(_postActiveBuffer.AsSpan(start, winLen), profile, out float postScore))
        {
            return false;
        }

        score = postScore;
        if (allowPreVeto && _hasDistinctPreSamples && postScore < preVetoBelow &&
            TryScoreWindow(_preActiveBuffer.AsSpan(start, winLen), profile, out float preScore))
        {
            score = MathF.Max(postScore, preScore);
        }

        return true;
    }

    private bool TryScoreWindow(
        ReadOnlySpan<float> window,
        SpeakerVerificationProfile profile,
        out float score)
    {
        score = 0f;
        if (!_embedder.ComputeEmbedding(window, _embScratch, profile.EnrollMelMean80))
        {
            return false;
        }

        score = CampPlusEmbedder.Dot(_embScratch, profile.FullEmbedding192);
        return float.IsFinite(score);
    }

    private void TrySignalWork()
    {
        if (_disposed || _stopRequested)
        {
            return;
        }

        try
        {
            _workSignal.Set();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _stopRequested = true;
        try { _workSignal.Set(); } catch (ObjectDisposedException) { }
        if (_workerThread.IsAlive && !ReferenceEquals(Thread.CurrentThread, _workerThread))
        {
            _workerThread.Join(1500);
        }
        if (!_workerThread.IsAlive)
        {
            _workSignal.Dispose();
        }
    }
}
