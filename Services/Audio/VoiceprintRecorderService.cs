using System.IO;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace VoiceLockStudio.Services.Audio;

public sealed record VoiceprintRecordingProgress(
    double Progress,
    float RmsLevel,
    double ElapsedSeconds,
    double TotalSeconds,
    bool IsRecording);

/// <summary>
/// Records a 3–5 second reference voiceprint from a WASAPI capture device, resamples to 16 kHz mono,
/// writes uncompressed PCM WAV to <see cref="VoiceprintStorage.DefaultUserRawVoiceWavPath"/>,
/// and supports audition playback via <see cref="WasapiOut"/>.
/// </summary>
public sealed class VoiceprintRecorderService : IDisposable
{
    private const int TargetSampleRate = 16000;

    private readonly AudioDeviceService _deviceService;
    private readonly object _sync = new();
    private readonly object _playbackTransitionLock = new();

    private WasapiCapture? _capture;
    private CancellationTokenSource? _recordCts;

    private WasapiOut? _playbackOut;
    private WaveFileReader? _playbackReader;

    private volatile bool _isRecording;
    private volatile bool _isPlaying;
    private volatile bool _disposed;

    public VoiceprintRecorderService(AudioDeviceService? deviceService = null)
    {
        _deviceService = deviceService ?? new AudioDeviceService();
    }

    public bool IsRecording => _isRecording;
    public bool IsPlaying => _isPlaying;

    public event EventHandler<VoiceprintRecordingProgress>? RecordingProgress;
    public event EventHandler? PlaybackStopped;

    public async Task<string> RecordAsync(
        string? captureDeviceId,
        double durationSeconds = 5.0,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        durationSeconds = Math.Clamp(durationSeconds, 3.0, 10.0);

        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_isRecording)
            {
                throw new InvalidOperationException("Voiceprint recording is already in progress.");
            }
            _isRecording = true;
            _recordCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        }

        // Stop any active or in-flight playback after claiming _isRecording so StartPlayback cannot reopen the WAV file.
        StopPlayback();

        string outputPath = VoiceprintStorage.DefaultUserRawVoiceWavPath;
        int targetSamples = (int)Math.Round(TargetSampleRate * durationSeconds);
        float[] recorded16k = new float[targetSamples];
        int recordedCount = 0;

        MMDevice? captureDevice = null;
        var completionTcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        WasapiCapture? capture = null;
        Action? detachCaptureHandlers = null;

        try
        {
            string? dir = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }

            captureDevice = _deviceService.ResolveDevice(captureDeviceId, DataFlow.Capture)
                ?? throw new InvalidOperationException("No active WASAPI capture device was found.");

            try
            {
                capture = new WasapiCapture(captureDevice, useEventSync: true, audioBufferMillisecondsLength: 20);
            }
            catch
            {
                capture = new WasapiCapture(captureDevice, useEventSync: false, audioBufferMillisecondsLength: 30);
            }

            WaveFormat captureFormat = capture.WaveFormat;
            int captureBlockAlign = Math.Max(1, captureFormat.BlockAlign);
            var resampler = new StreamingResampler(captureFormat.SampleRate, TargetSampleRate);
            float[] monoScratch = new float[Math.Max(4096, captureFormat.SampleRate / 2)];
            float[] resampledScratch = new float[resampler.GetMaxOutputSamples(monoScratch.Length)];

            bool startedRecording = false;
            WasapiCapture? activeCapture = capture;
            lock (_sync)
            {
                _capture = capture;
            }

            void OnDataAvailable(object? sender, WaveInEventArgs e)
            {
                if (!ReferenceEquals(sender, Volatile.Read(ref activeCapture)) ||
                    e.BytesRecorded <= 0 || recordedCount >= targetSamples)
                {
                    return;
                }

                int totalFrames = e.BytesRecorded / captureBlockAlign;
                int frameOffset = 0;
                float peakRms = 0f;

                while (frameOffset < totalFrames && recordedCount < targetSamples)
                {
                    int chunkFrames = Math.Min(totalFrames - frameOffset, monoScratch.Length);
                    int monoFrames = WasapiPcmConverter.ReadMonoFloats(
                        e.Buffer.AsSpan(frameOffset * captureBlockAlign, chunkFrames * captureBlockAlign),
                        captureFormat,
                        monoScratch);

                    if (monoFrames <= 0)
                    {
                        break;
                    }

                    float rms = WasapiPcmConverter.ComputeRmsAndPeak(monoScratch.AsSpan(0, monoFrames), out float _);
                    if (rms > peakRms)
                    {
                        peakRms = rms;
                    }

                    int outSamples = resampler.Process(monoScratch.AsSpan(0, monoFrames), resampledScratch);
                    if (outSamples > 0)
                    {
                        int copyCount = Math.Min(outSamples, targetSamples - recordedCount);
                        resampledScratch.AsSpan(0, copyCount).CopyTo(recorded16k.AsSpan(recordedCount, copyCount));
                        recordedCount += copyCount;
                    }

                    frameOffset += chunkFrames;
                }

                double progress = Math.Clamp((double)recordedCount / targetSamples, 0.0, 1.0);
                double elapsed = (double)recordedCount / TargetSampleRate;
                RecordingProgress?.Invoke(this, new VoiceprintRecordingProgress(
                    Progress: progress,
                    RmsLevel: peakRms,
                    ElapsedSeconds: elapsed,
                    TotalSeconds: durationSeconds,
                    IsRecording: recordedCount < targetSamples));

                if (recordedCount >= targetSamples)
                {
                    try
                    {
                        Volatile.Read(ref activeCapture)?.StopRecording();
                    }
                    catch
                    {
                        // Ignore stop races from callback thread.
                    }
                }
            }

            void OnRecordingStopped(object? sender, StoppedEventArgs args)
            {
                if (!ReferenceEquals(sender, Volatile.Read(ref activeCapture)))
                {
                    return;
                }

                if (args.Exception is not null)
                {
                    completionTcs.TrySetException(args.Exception);
                }
                else
                {
                    completionTcs.TrySetResult();
                }
            }

            capture.DataAvailable += OnDataAvailable;
            capture.RecordingStopped += OnRecordingStopped;
            detachCaptureHandlers = () =>
            {
                Volatile.Write(ref activeCapture, null);
                if (capture is not null)
                {
                    capture.DataAvailable -= OnDataAvailable;
                    capture.RecordingStopped -= OnRecordingStopped;
                }
            };

            CancellationToken linkedToken = _recordCts!.Token;
            using CancellationTokenRegistration reg = linkedToken.Register(() =>
            {
                bool shouldCancelTcs = false;
                WasapiCapture? capToStop = null;
                lock (_sync)
                {
                    if (!startedRecording)
                    {
                        shouldCancelTcs = true;
                    }
                    else
                    {
                        capToStop = _capture;
                    }
                }

                if (shouldCancelTcs)
                {
                    completionTcs.TrySetCanceled(linkedToken);
                    return;
                }

                try
                {
                    capToStop?.StopRecording();
                }
                catch
                {
                    completionTcs.TrySetCanceled(linkedToken);
                }
            });

            linkedToken.ThrowIfCancellationRequested();
            try
            {
                lock (_sync)
                {
                    linkedToken.ThrowIfCancellationRequested();
                    startedRecording = true;
                }
                capture.StartRecording();
                if (linkedToken.IsCancellationRequested)
                {
                    try { capture.StopRecording(); } catch { }
                    completionTcs.TrySetCanceled(linkedToken);
                }
            }
            catch (Exception startEx) when (startEx is not OperationCanceledException)
            {
                // Detach handlers and clear activeCapture before disposing failed event-driven capture
                // so stale RecordingStopped callbacks cannot complete completionTcs early.
                Volatile.Write(ref activeCapture, null);
                capture.DataAvailable -= OnDataAvailable;
                capture.RecordingStopped -= OnRecordingStopped;
                try { capture.Dispose(); } catch { }

                linkedToken.ThrowIfCancellationRequested();
                capture = new WasapiCapture(captureDevice, useEventSync: false, audioBufferMillisecondsLength: 30);
                captureFormat = capture.WaveFormat;
                captureBlockAlign = Math.Max(1, captureFormat.BlockAlign);
                resampler.Configure(captureFormat.SampleRate, TargetSampleRate);
                if (resampledScratch.Length < resampler.GetMaxOutputSamples(monoScratch.Length))
                {
                    resampledScratch = new float[resampler.GetMaxOutputSamples(monoScratch.Length)];
                }

                Volatile.Write(ref activeCapture, capture);
                capture.DataAvailable += OnDataAvailable;
                capture.RecordingStopped += OnRecordingStopped;
                lock (_sync)
                {
                    linkedToken.ThrowIfCancellationRequested();
                    _capture = capture;
                    startedRecording = true;
                }
                capture.StartRecording();
                if (linkedToken.IsCancellationRequested)
                {
                    try { capture.StopRecording(); } catch { }
                    completionTcs.TrySetCanceled(linkedToken);
                }
            }

            await completionTcs.Task.ConfigureAwait(false);
            linkedToken.ThrowIfCancellationRequested();

            int validSamples = Math.Max(0, Math.Min(recordedCount, recorded16k.Length));
            if (validSamples < TargetSampleRate / 2)
            {
                throw new InvalidOperationException("Captured audio was too short (< 0.5 s) for voiceprint enrollment.");
            }

            float overallRms = WasapiPcmConverter.ComputeRmsAndPeak(recorded16k.AsSpan(0, validSamples), out float _);
            if (!float.IsFinite(overallRms) || overallRms < 1e-4f)
            {
                throw new InvalidOperationException("Microphone input appears muted or completely silent.");
            }

            // Clamp and sanitize resampled floats before 16-bit PCM write because NAudio WaveFileWriter.WriteSample(float)
            // performs an unclamped (short)(32767f * sample) cast that wraps around when |s| > 1.0f.
            for (int i = 0; i < validSamples; i++)
            {
                float s = recorded16k[i];
                recorded16k[i] = float.IsFinite(s) ? Math.Clamp(s, -1f, 1f) : 0f;
            }

            string tempPath = $"{outputPath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
            try
            {
                using (var writer = new WaveFileWriter(tempPath, new WaveFormat(TargetSampleRate, 16, 1)))
                {
                    writer.WriteSamples(recorded16k, 0, validSamples);
                    writer.Flush();
                }

                File.Move(tempPath, outputPath, overwrite: true);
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
                    // Ignore temp cleanup failure.
                }
                throw;
            }

            RecordingProgress?.Invoke(this, new VoiceprintRecordingProgress(
                Progress: 1.0,
                RmsLevel: 0f,
                ElapsedSeconds: (double)validSamples / TargetSampleRate,
                TotalSeconds: durationSeconds,
                IsRecording: false));

            return outputPath;
        }
        finally
        {
            detachCaptureHandlers?.Invoke();

            lock (_sync)
            {
                if (ReferenceEquals(_capture, capture))
                {
                    _capture = null;
                }
                _recordCts?.Dispose();
                _recordCts = null;
            }

            try { capture?.StopRecording(); } catch { }
            try { capture?.Dispose(); } catch { }
            try { captureDevice?.Dispose(); } catch { }

            lock (_sync)
            {
                _isRecording = false;
            }
        }
    }

    public void StopRecording()
    {
        lock (_sync)
        {
            _recordCts?.Cancel();
            try
            {
                _capture?.StopRecording();
            }
            catch
            {
                // Ignore if already stopped.
            }
        }
    }

    public void StartPlayback(string? wavFilePath = null, string? renderDeviceId = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        string targetPath = string.IsNullOrWhiteSpace(wavFilePath)
            ? VoiceprintStorage.DefaultUserRawVoiceWavPath
            : wavFilePath;

        if (!File.Exists(targetPath))
        {
            throw new FileNotFoundException("Reference voiceprint WAV file not found.", targetPath);
        }

        lock (_playbackTransitionLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_isRecording)
            {
                throw new InvalidOperationException("Cannot start playback while recording is in progress.");
            }

            StopPlaybackLocked();

            MMDevice? renderDevice = _deviceService.ResolveDevice(renderDeviceId, DataFlow.Render)
                ?? throw new InvalidOperationException("No active WASAPI render device was found.");

            WaveFileReader? reader = null;
            WasapiOut? wasapiOut = null;
            bool transferredToFields = false;

            try
            {
                reader = new WaveFileReader(targetPath);
                try
                {
                    wasapiOut = new WasapiOut(renderDevice, AudioClientShareMode.Shared, useEventSync: true, latency: 20);
                    var provider = new WavFileResamplingProvider(reader, wasapiOut.OutputWaveFormat);
                    wasapiOut.Init(provider);
                }
                catch
                {
                    try { wasapiOut?.Dispose(); } catch { }
                    wasapiOut = new WasapiOut(renderDevice, AudioClientShareMode.Shared, useEventSync: false, latency: 35);
                    reader.Position = 0;
                    var provider = new WavFileResamplingProvider(reader, wasapiOut.OutputWaveFormat);
                    wasapiOut.Init(provider);
                }

                WasapiOut capturedOut = wasapiOut;
                capturedOut.PlaybackStopped += (_, _) =>
                {
                    // Always dispatch off PlayThread to prevent self-Join deadlocks when SynchronizationContext is null,
                    // and atomically match _playbackOut under _sync so a stale callback can never kill a newer playback.
                    ThreadPool.QueueUserWorkItem(_ =>
                    {
                        if (StopPlaybackIfCurrent(capturedOut))
                        {
                            PlaybackStopped?.Invoke(this, EventArgs.Empty);
                        }
                    });
                };

                lock (_sync)
                {
                    ObjectDisposedException.ThrowIf(_disposed, this);
                    if (_isRecording)
                    {
                        throw new InvalidOperationException("Cannot start playback while recording is in progress.");
                    }

                    _playbackReader = reader;
                    _playbackOut = wasapiOut;
                    _isPlaying = true;
                    transferredToFields = true;
                }

                wasapiOut.Play();
            }
            catch
            {
                if (transferredToFields)
                {
                    StopPlaybackLocked();
                }
                else
                {
                    try { wasapiOut?.Dispose(); } catch { }
                    try { reader?.Dispose(); } catch { }
                }
                throw;
            }
            finally
            {
                renderDevice.Dispose();
            }
        }
    }

    private bool StopPlaybackIfCurrent(WasapiOut targetOut)
    {
        WasapiOut? wasapiOut;
        WaveFileReader? reader;
        lock (_sync)
        {
            if (!ReferenceEquals(_playbackOut, targetOut))
            {
                return false;
            }

            wasapiOut = _playbackOut;
            reader = _playbackReader;
            _playbackOut = null;
            _playbackReader = null;
            _isPlaying = false;
        }

        DisposePlaybackResources(wasapiOut, reader);
        return true;
    }

    public void StopPlayback()
    {
        lock (_playbackTransitionLock)
        {
            StopPlaybackLocked();
        }
    }

    private void StopPlaybackLocked()
    {
        WasapiOut? wasapiOut;
        WaveFileReader? reader;
        lock (_sync)
        {
            wasapiOut = _playbackOut;
            reader = _playbackReader;
            _playbackOut = null;
            _playbackReader = null;
            _isPlaying = false;
        }

        DisposePlaybackResources(wasapiOut, reader);
    }

    private static void DisposePlaybackResources(WasapiOut? wasapiOut, WaveFileReader? reader)
    {
        try
        {
            wasapiOut?.Stop();
        }
        catch
        {
            // Ignore stop races.
        }

        wasapiOut?.Dispose();
        reader?.Dispose();
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        StopRecording();
        StopPlayback();
    }

    private sealed class WavFileResamplingProvider : IWaveProvider
    {
        private readonly WaveFileReader _reader;
        private readonly StreamingResampler _resampler;
        private readonly byte[] _readBytes;
        private readonly int _srcBlockAlign;
        private readonly float[] _monoIn;
        private readonly float[] _monoOut;
        private readonly AudioRingBuffer _outRing;
        private int _pendingRemainderBytes;
        private int _pendingMonoStart;
        private int _pendingMonoCount;

        public WavFileResamplingProvider(WaveFileReader reader, WaveFormat targetFormat)
        {
            int srcRate = reader.WaveFormat.SampleRate;
            int dstRate = targetFormat.SampleRate;
            if (srcRate is < 4000 or > 384000 || dstRate is < 4000 or > 384000)
            {
                throw new InvalidDataException($"Unsupported WAV sample rate for playback ({srcRate} Hz -> {dstRate} Hz).");
            }

            _reader = reader;
            WaveFormat = targetFormat;
            _srcBlockAlign = Math.Clamp(reader.WaveFormat.BlockAlign, 1, 256);
            _resampler = new StreamingResampler(srcRate, dstRate);
            _outRing = new AudioRingBuffer(Math.Clamp(dstRate, 16384, 524288));

            int maxMonoFramesForRing = Math.Max(64, (int)Math.Min(4096, ((long)(_outRing.Capacity / 2) * srcRate) / Math.Max(1, dstRate)));
            int rawBytes = Math.Clamp(reader.WaveFormat.AverageBytesPerSecond / 10, 4096, Math.Min(65536, maxMonoFramesForRing * _srcBlockAlign));
            int alignedBytes = Math.Max(_srcBlockAlign, (rawBytes / _srcBlockAlign) * _srcBlockAlign);
            _readBytes = new byte[alignedBytes];
            _monoIn = new float[Math.Max(64, _readBytes.Length / _srcBlockAlign + 16)];
            _monoOut = new float[Math.Min(_outRing.Capacity, _resampler.GetMaxOutputSamples(_monoIn.Length) + 64)];
        }

        public WaveFormat WaveFormat { get; }

        public int Read(byte[] buffer, int offset, int count)
        {
            int framesNeeded = count / Math.Max(1, WaveFormat.BlockAlign);
            if (framesNeeded <= 0)
            {
                return 0;
            }

            int targetFrames = Math.Min(framesNeeded, _outRing.Capacity);
            Span<float> outSpan = _monoOut.Length >= targetFrames
                ? _monoOut.AsSpan(0, targetFrames)
                : new float[targetFrames];

            while (_outRing.AvailableRead < targetFrames)
            {
                if (_pendingMonoCount == 0)
                {
                    int bytesRead = _reader.Read(_readBytes, _pendingRemainderBytes, _readBytes.Length - _pendingRemainderBytes);
                    int totalAvailable = _pendingRemainderBytes + bytesRead;
                    int alignedBytes = (totalAvailable / _srcBlockAlign) * _srcBlockAlign;
                    if (alignedBytes <= 0)
                    {
                        _pendingRemainderBytes = 0;
                        break;
                    }

                    int monoCount = WasapiPcmConverter.ReadMonoFloats(
                        _readBytes.AsSpan(0, alignedBytes),
                        _reader.WaveFormat,
                        _monoIn);

                    int remainder = totalAvailable - alignedBytes;
                    if (remainder > 0)
                    {
                        Buffer.BlockCopy(_readBytes, alignedBytes, _readBytes, 0, remainder);
                    }
                    _pendingRemainderBytes = remainder;

                    if (monoCount <= 0)
                    {
                        break;
                    }

                    _pendingMonoStart = 0;
                    _pendingMonoCount = monoCount;
                }

                int availWrite = Math.Min(_outRing.AvailableWrite, _monoOut.Length);
                if (availWrite <= 0)
                {
                    break;
                }

                _resampler.Process(
                    _monoIn.AsSpan(_pendingMonoStart, _pendingMonoCount),
                    _monoOut.AsSpan(0, availWrite),
                    out int consumed,
                    out int produced);

                _pendingMonoStart += consumed;
                _pendingMonoCount -= consumed;

                if (produced > 0)
                {
                    _outRing.Write(_monoOut.AsSpan(0, produced));
                }

                if (consumed == 0 && produced == 0)
                {
                    break;
                }
            }

            int readCount = _outRing.Read(outSpan);
            if (readCount <= 0)
            {
                return 0;
            }

            int byteCount = readCount * WaveFormat.BlockAlign;
            WasapiPcmConverter.WriteMonoFloats(
                outSpan.Slice(0, readCount),
                WaveFormat,
                buffer.AsSpan(offset, byteCount));

            return byteCount;
        }
    }
}
