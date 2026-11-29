using System.Diagnostics;
using System.Runtime.CompilerServices;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;
using VoiceLockStudio.Services.Backends;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Isolated per-speaker real-time DSP context for a single WebRTC remote audio track:
/// owns a 15-second 16 kHz rolling speech buffer (for 1-click/auto 3s voiceprint capture),
/// lazy independent <see cref="SileroVadStage"/>, <see cref="GtcrnDenoiserStage"/>,
/// and <see cref="VoxLockOnnxBackend"/> instances, volume/mute controls, and playback jitter buffer.
/// </summary>
public sealed class CommAudioTrackContext : IDisposable
{
    public const int DspSampleRate = 16000;
    public const int TargetRecordSamples16k = DspSampleRate * 5; // 5.0s voiceprint recording
    private const int DspBlockSamples = 512;  // 32 ms @ 16 kHz (1 Silero-VAD frame, 2 GTCRN hops, 1 VoxLock K=4 chunk)
    private const int GtcrnHopSamples = 256;
    private const int RollingCapacity16kSamples = DspSampleRate * 15; // 15s rolling buffer
    private const int VadHangoverBlocks = 10; // ~320 ms tail preservation
    private const int DspCrossfadeSamples = 64; // 4 ms @ 16 kHz
    private const int PlaybackCrossfadeSamples = 64;
    private const int HardRebufferEmptyCallbacks = 6;
    private const int RecordStitchFadeSamples = 32; // 2 ms @ 16 kHz
    private const float RecordSpeechRmsThreshold = 0.008f;

    private readonly string _modelsRootDirectory;
    private readonly Func<ComputeBackend> _computeBackendResolver;
    private readonly Func<VoxLockModelVariant> _variantResolver;

    private readonly object _dspLock = new();
    private readonly object _rollingLock = new();
    private readonly object _recordLock = new();
    private readonly object _ingestLock = new();

    private readonly AudioRingBuffer _ingest16kRing = new(DspSampleRate * 2);
    private readonly AudioRingBuffer _outputPlaybackRing;

    private readonly StreamingResampler _inResampler = new(48000, DspSampleRate);
    private readonly StreamingResampler _outResampler = new(DspSampleRate, 48000);

    // 15s rolling buffer at 16 kHz for friend's voiceprint capture
    private readonly float[] _rolling16kBuffer = new float[RollingCapacity16kSamples];
    private int _rollingWritePos;
    private int _rollingCount;
    private long _activeSpeechSamples16k;

    private readonly float[] _resampleScratch = new float[16384];
    private readonly float[] _blockIn = new float[DspBlockSamples];
    private readonly float[] _blockWork = new float[DspBlockSamples];
    private readonly float[] _blockOut = new float[DspBlockSamples];
    private readonly float[] _vadScratch512 = new float[DspBlockSamples];
    private readonly float[] _preRoll512 = new float[DspBlockSamples];
    private float[] _outResampleScratch = new float[16384];

    private readonly AutoResetEvent _workSignal = new(false);
    private readonly Thread _workerThread;
    private volatile bool _stopRequested;
    private bool _disposed;

    private SileroVadStage? _vadStage;
    private GtcrnDenoiserStage? _gtcrnStage;
    private VoxLockOnnxBackend? _voxLockStage;
    private ComputeBackend _voxStageBackend;
    private VoxLockModelVariant _voxStageVariant;

    private int _vadInitInFlight;
    private int _gtcrnInitInFlight;
    private int _voxInitInFlight;

    private bool _vadEnabled;
    private float _vadThreshold = 0.45f;
    private bool _gtcrnEnabled;
    private bool _voxLockEnabled;
    private int _hangoverRemaining;

    // DSP continuity state (accessed only on WorkerLoop)
    private bool _wasVadGated;
    private bool _hasPreRoll;
    private bool _gtcrnStateClean = true;
    private bool _prevGtcrnOn;
    private bool _prevVoxOn;
    private float _lastDspSample16k;
    private int _dspFadeInRemaining;
    private float _noiseEnvRms;
    private bool _useGtcrnPreVad;

    private float _volume = 1.0f;
    private bool _isMuted;
    private float _smoothedRms;
    private bool _isVoiceprintEnrolled;
    private bool _isEnrolling;
    private int _autoEnrollInFlight;
    private readonly float[] _recordBuffer16k = new float[TargetRecordSamples16k];
    private int _recordedSamples16k;
    private bool _isRecordingVoiceprint;
    private bool _hadRecordingGap;
    private bool _hasSavedVoiceprint;
    private string _checkedSavedName = string.Empty;
    private long _lastRecordUiNotifyTick;

    // Playback consumer state (accessed only on WASAPI render thread)
    private bool _needsPrebuffer = true;
    private bool _hasStartedStreaming;
    private int _consecutiveEmptyReads;
    private float _lastPlaybackSample;
    private int _fadeInSamplesRemaining;
    private int _consumerClearOutputRing;

    private int _playbackSampleRate = 48000;
    private int _outResamplerReconfigPending;
    private int _lastInputSampleRate = 48000;

    public CommAudioTrackContext(
        string trackKey,
        Guid sessionId,
        ushort trackSlot,
        string speakerId,
        string displayName,
        string avatarUrl,
        int playbackSampleRate,
        string modelsRootDirectory,
        Func<ComputeBackend> computeBackendResolver,
        Func<VoxLockModelVariant> variantResolver)
    {
        TrackKey = trackKey;
        SessionId = sessionId;
        TrackSlot = trackSlot;
        SpeakerId = speakerId;
        DisplayName = displayName;
        AvatarUrl = avatarUrl;
        _playbackSampleRate = Math.Max(8000, playbackSampleRate);
        _modelsRootDirectory = modelsRootDirectory;
        _computeBackendResolver = computeBackendResolver;
        _variantResolver = variantResolver;

        _outputPlaybackRing = new AudioRingBuffer(Math.Max(16384, _playbackSampleRate));
        _outResampler.Configure(DspSampleRate, _playbackSampleRate);
        RefreshSavedVoiceprintFlag();

        _workerThread = new Thread(WorkerLoop)
        {
            Name = $"VoicierVoice-Comm-{trackSlot}",
            IsBackground = true
        };
        _workerThread.Start();
    }

    public string TrackKey { get; }
    public Guid SessionId { get; }
    public ushort TrackSlot { get; }
    public string SpeakerId { get; set; }
    public string DisplayName { get; set; }
    public string AvatarUrl { get; set; }

    public DateTimeOffset LastAudioUtc { get; private set; } = DateTimeOffset.UtcNow;

    public bool VadEnabled
    {
        get => Volatile.Read(ref _vadEnabled);
        set
        {
            Volatile.Write(ref _vadEnabled, value);
            if (value)
            {
                TriggerEnsureVadStageAsync();
            }
        }
    }

    public float VadThreshold
    {
        get => Volatile.Read(ref _vadThreshold);
        set => Volatile.Write(ref _vadThreshold, Math.Clamp(value, 0.05f, 0.95f));
    }

    public bool GtcrnEnabled
    {
        get => Volatile.Read(ref _gtcrnEnabled);
        set
        {
            Volatile.Write(ref _gtcrnEnabled, value);
            if (value)
            {
                TriggerEnsureGtcrnStageAsync();
            }
        }
    }

    public bool VoxLockEnabled
    {
        get => Volatile.Read(ref _voxLockEnabled);
        set
        {
            Volatile.Write(ref _voxLockEnabled, value);
            if (value)
            {
                TriggerEnsureVoxLockStageAsync();
                if (!IsVoiceprintEnrolled && Interlocked.CompareExchange(ref _autoEnrollInFlight, 1, 0) == 0)
                {
                    string speakerName = DisplayName;
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            if (!_disposed && SpeakerVoiceprintStore.TryLoadVoiceprint16k(speakerName, out float[] savedSamples))
                            {
                                await EnrollFromSamplesAsync(savedSamples).ConfigureAwait(false);
                            }
                        }
                        finally
                        {
                            Interlocked.Exchange(ref _autoEnrollInFlight, 0);
                        }
                    });
                }
            }
        }
    }

    public float Volume
    {
        get => Volatile.Read(ref _volume);
        set => Volatile.Write(ref _volume, Math.Clamp(value, 0f, 2f));
    }

    public bool IsMuted
    {
        get => Volatile.Read(ref _isMuted);
        set => Volatile.Write(ref _isMuted, value);
    }

    public float CurrentRms => Volatile.Read(ref _smoothedRms);
    public bool IsVoiceprintEnrolled => Volatile.Read(ref _isVoiceprintEnrolled);
    public bool IsEnrolling => Volatile.Read(ref _isEnrolling);
    public bool IsRecordingVoiceprint => Volatile.Read(ref _isRecordingVoiceprint);
    public double RecordedSeconds => Volatile.Read(ref _recordedSamples16k) / (double)DspSampleRate;
    public double RecordingProgress => Math.Clamp(RecordedSeconds / 5.0, 0.0, 1.0);
    public bool HasSavedVoiceprint => Volatile.Read(ref _hasSavedVoiceprint);
    public double BufferedSpeechSeconds => Math.Min(15.0, Interlocked.Read(ref _activeSpeechSamples16k) / (double)DspSampleRate);
    public double BufferedRollingTotalSeconds
    {
        get
        {
            lock (_rollingLock)
            {
                return _rollingCount / (double)DspSampleRate;
            }
        }
    }

    public event EventHandler? VoiceprintStateChanged;

    public void UpdateSpeakerName(string? displayName)
    {
        if (!string.IsNullOrWhiteSpace(displayName))
        {
            DisplayName = displayName.Trim();
        }
        RefreshSavedVoiceprintFlag();
    }

    private void RefreshSavedVoiceprintFlag()
    {
        string current = DisplayName ?? string.Empty;
        if (string.Equals(_checkedSavedName, current, StringComparison.Ordinal))
        {
            return;
        }

        _checkedSavedName = current;
        Volatile.Write(ref _hasSavedVoiceprint, SpeakerVoiceprintStore.HasVoiceprint(current));
    }

    public void ToggleVoiceprintRecording()
    {
        if (_disposed)
        {
            return;
        }

        lock (_recordLock)
        {
            if (Volatile.Read(ref _isRecordingVoiceprint))
            {
                Volatile.Write(ref _isRecordingVoiceprint, false);
                Volatile.Write(ref _recordedSamples16k, 0);
            }
            else
            {
                Volatile.Write(ref _recordedSamples16k, 0);
                _hadRecordingGap = false;
                _lastRecordUiNotifyTick = 0;
                Volatile.Write(ref _isRecordingVoiceprint, true);
            }
        }

        VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
    }

    public void ClearVoiceprint()
    {
        if (_disposed)
        {
            return;
        }

        lock (_recordLock)
        {
            Volatile.Write(ref _isRecordingVoiceprint, false);
            Volatile.Write(ref _recordedSamples16k, 0);
        }

        Volatile.Write(ref _voxLockEnabled, false);
        Volatile.Write(ref _isVoiceprintEnrolled, false);
        Volatile.Write(ref _hasSavedVoiceprint, false);
        _checkedSavedName = string.Empty;

        lock (_dspLock)
        {
            _voxLockStage?.Dispose();
            _voxLockStage = null;
        }

        VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
    }

    public void UpdatePlaybackSampleRate(int sampleRate)
    {
        if (sampleRate <= 0)
        {
            return;
        }

        int prev = Volatile.Read(ref _playbackSampleRate);
        if (prev == sampleRate)
        {
            return;
        }

        Volatile.Write(ref _playbackSampleRate, sampleRate);
        Interlocked.Exchange(ref _outResamplerReconfigPending, 1);
        Interlocked.Exchange(ref _consumerClearOutputRing, 1);
        _workSignal.Set();
    }

    public void NotifyComputeConfigChanged()
    {
        if (_disposed)
        {
            return;
        }

        (ComputeBackend targetBackend, VoxLockModelVariant targetVariant) = ResolveDesiredVoxLockConfig();
        VoxLockOnnxBackend? existing;
        lock (_dspLock)
        {
            existing = _voxLockStage;
            if (existing is null || (_voxStageBackend == targetBackend && _voxStageVariant == targetVariant))
            {
                return;
            }
        }

        if (Interlocked.CompareExchange(ref _voxInitInFlight, 1, 0) != 0)
        {
            return;
        }

        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed)
                {
                    return;
                }

                var replacement = CreateInitializedVoxLockBackend(targetBackend, targetVariant);
                bool needReEnroll = Volatile.Read(ref _isVoiceprintEnrolled);
                if (needReEnroll)
                {
                    if (SpeakerVoiceprintStore.TryLoadVoiceprint16k(DisplayName, out float[] savedSamples))
                    {
                        replacement.EnrollVoiceprintFromSamples(savedSamples);
                    }
                    else
                    {
                        float[] rolling = SnapshotRolling16k();
                        if (rolling.Length >= DspSampleRate)
                        {
                            replacement.EnrollVoiceprintFromSamples(rolling);
                        }
                    }
                }

                VoxLockOnnxBackend? oldStage;
                lock (_dspLock)
                {
                    if (_disposed)
                    {
                        replacement.Dispose();
                        return;
                    }

                    oldStage = _voxLockStage;
                    _voxLockStage = replacement;
                    _voxStageBackend = targetBackend;
                    _voxStageVariant = targetVariant;
                }

                oldStage?.Dispose();
            }
            catch
            {
                // Keep existing backend if hot-switch fails.
            }
            finally
            {
                Interlocked.Exchange(ref _voxInitInFlight, 0);
            }
        });
    }

    public void PushIncomingAudio(int sampleRate, ReadOnlySpan<float> monoSamples)
    {
        if (_disposed || monoSamples.IsEmpty)
        {
            return;
        }

        LastAudioUtc = DateTimeOffset.UtcNow;

        lock (_ingestLock)
        {
            if (sampleRate != _lastInputSampleRate && sampleRate >= 8000)
            {
                _lastInputSampleRate = sampleRate;
                _inResampler.Configure(sampleRate, DspSampleRate);
            }

            int offset = 0;
            while (offset < monoSamples.Length)
            {
                int take = Math.Min(2048, monoSamples.Length - offset);
                _inResampler.Process(
                    monoSamples.Slice(offset, take),
                    _resampleScratch,
                    out int consumed,
                    out int written);
                offset += consumed;

                if (written > 0)
                {
                    ReadOnlySpan<float> resampled = _resampleScratch.AsSpan(0, written);
                    AppendRolling16k(resampled);
                    CaptureForVoiceprintRecordingIfActive(resampled);
                    _ingest16kRing.Write(resampled);
                }

                if (consumed == 0 && written == 0)
                {
                    break;
                }
            }
        }

        _workSignal.Set();
    }

    public int ReadPlaybackSamples(Span<float> destination)
    {
        if (_disposed || destination.IsEmpty)
        {
            destination.Clear();
            return 0;
        }

        if (Interlocked.Exchange(ref _consumerClearOutputRing, 0) != 0)
        {
            _outputPlaybackRing.Clear();
            _needsPrebuffer = true;
            _consecutiveEmptyReads = 0;
            _lastPlaybackSample = 0f;
            _fadeInSamplesRemaining = PlaybackCrossfadeSamples;
        }

        int sampleRate = Math.Max(8000, Volatile.Read(ref _playbackSampleRate));
        int prebufferTarget = Math.Max(1536, (sampleRate * 48) / 1000); // 48 ms cushion (> 32 ms DSP block)
        int maxBacklog = Math.Max(4096, (sampleRate * 140) / 1000);
        int targetBacklog = Math.Max(2048, (sampleRate * 64) / 1000);

        if (_needsPrebuffer)
        {
            if (_outputPlaybackRing.AvailableRead < prebufferTarget)
            {
                if (_lastPlaybackSample != 0f)
                {
                    int fadeOut = Math.Min(destination.Length, PlaybackCrossfadeSamples);
                    for (int i = 0; i < fadeOut; i++)
                    {
                        float t = (i + 1f) / fadeOut;
                        float gain = 0.5f + 0.5f * MathF.Cos(MathF.PI * t);
                        destination[i] = _lastPlaybackSample * gain;
                    }
                    if (fadeOut < destination.Length)
                    {
                        destination.Slice(fadeOut).Clear();
                    }
                    _lastPlaybackSample = 0f;
                }
                else
                {
                    destination.Clear();
                }
                return 0;
            }

            _needsPrebuffer = false;
            _consecutiveEmptyReads = 0;
            _fadeInSamplesRemaining = PlaybackCrossfadeSamples;
        }

        // Consumer-side Drop-Oldest backlog trim (preserves SPSC _readCount invariant).
        int available = _outputPlaybackRing.AvailableRead;
        if (available > maxBacklog)
        {
            _outputPlaybackRing.Skip(available - targetBacklog);
            _fadeInSamplesRemaining = PlaybackCrossfadeSamples;
        }

        int read = _outputPlaybackRing.Read(destination);
        if (read > 0)
        {
            _hasStartedStreaming = true;
            _consecutiveEmptyReads = 0;

            if (_fadeInSamplesRemaining > 0)
            {
                int fadeCount = Math.Min(read, _fadeInSamplesRemaining);
                int startStep = PlaybackCrossfadeSamples - _fadeInSamplesRemaining;
                float anchor = _lastPlaybackSample;
                for (int i = 0; i < fadeCount; i++)
                {
                    float t = (startStep + i + 1f) / PlaybackCrossfadeSamples;
                    float alpha = 0.5f - 0.5f * MathF.Cos(MathF.PI * t);
                    destination[i] = anchor * (1f - alpha) + destination[i] * alpha;
                }
                _fadeInSamplesRemaining -= fadeCount;
            }
        }

        if (read < destination.Length)
        {
            if (read > 0)
            {
                int fadeLen = Math.Min(32, read);
                for (int i = 0; i < fadeLen; i++)
                {
                    int idx = read - fadeLen + i;
                    float t = (i + 1f) / fadeLen;
                    destination[idx] *= 0.5f + 0.5f * MathF.Cos(MathF.PI * t);
                }
            }
            else
            {
                _consecutiveEmptyReads++;
                if (_hasStartedStreaming && _consecutiveEmptyReads >= HardRebufferEmptyCallbacks)
                {
                    _needsPrebuffer = true;
                }
            }

            destination.Slice(read).Clear();
            _lastPlaybackSample = 0f;
            _fadeInSamplesRemaining = PlaybackCrossfadeSamples;
        }
        else if (read > 0)
        {
            _lastPlaybackSample = destination[read - 1];
        }

        return read;
    }

    public async Task<bool> EnrollFromRollingBufferAsync()
    {
        if (_disposed)
        {
            return false;
        }

        float[] snapshot = SnapshotRolling16k();
        if (snapshot.Length < DspSampleRate)
        {
            return false;
        }

        Volatile.Write(ref _isEnrolling, true);
        VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);

        try
        {
            bool ok = await EnrollFromSamplesAsync(snapshot).ConfigureAwait(false);
            return ok;
        }
        finally
        {
            Volatile.Write(ref _isEnrolling, false);
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private async Task<bool> EnrollFromSamplesAsync(float[] mono16kSamples)
    {
        if (_disposed || mono16kSamples.Length < DspSampleRate)
        {
            return false;
        }

        Volatile.Write(ref _isEnrolling, true);
        VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);

        try
        {
            VoxLockOnnxBackend? voxStage = await EnsureVoxLockStageInitializedAsync().ConfigureAwait(false);
            if (_disposed || voxStage is null)
            {
                return false;
            }

            bool enrolled = await Task.Run(() =>
            {
                if (_disposed)
                {
                    return false;
                }

                return voxStage.EnrollVoiceprintFromSamples(mono16kSamples);
            }).ConfigureAwait(false);

            if (enrolled && !_disposed)
            {
                Volatile.Write(ref _isVoiceprintEnrolled, true);
            }
            return enrolled;
        }
        catch
        {
            return false;
        }
        finally
        {
            Volatile.Write(ref _isEnrolling, false);
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void CaptureForVoiceprintRecordingIfActive(ReadOnlySpan<float> samples16k)
    {
        if (!Volatile.Read(ref _isRecordingVoiceprint) || samples16k.IsEmpty)
        {
            return;
        }

        // Skip low-level noise / DTX silence and remember discontinuity for smooth cross-fade stitching.
        if (ComputeRms(samples16k) <= RecordSpeechRmsThreshold)
        {
            lock (_recordLock)
            {
                if (Volatile.Read(ref _recordedSamples16k) > 0)
                {
                    _hadRecordingGap = true;
                }
            }
            return;
        }

        float[]? completedSamples = null;
        string completedSpeakerName = string.Empty;
        bool shouldNotifyProgress = false;

        lock (_recordLock)
        {
            if (!Volatile.Read(ref _isRecordingVoiceprint))
            {
                return;
            }

            int current = Volatile.Read(ref _recordedSamples16k);
            int remaining = TargetRecordSamples16k - current;
            int take = Math.Min(remaining, samples16k.Length);
            if (take > 0)
            {
                if (_hadRecordingGap && current >= RecordStitchFadeSamples && take >= RecordStitchFadeSamples)
                {
                    int stitchStart = current - RecordStitchFadeSamples;
                    for (int i = 0; i < RecordStitchFadeSamples; i++)
                    {
                        float alpha = 0.5f - 0.5f * MathF.Cos(MathF.PI * (i + 1) / (RecordStitchFadeSamples + 1));
                        _recordBuffer16k[stitchStart + i] = _recordBuffer16k[stitchStart + i] * (1f - alpha) + samples16k[i] * alpha;
                    }

                    int bodyLen = take - RecordStitchFadeSamples;
                    if (bodyLen > 0)
                    {
                        samples16k.Slice(RecordStitchFadeSamples, bodyLen).CopyTo(_recordBuffer16k.AsSpan(current, bodyLen));
                        current += bodyLen;
                    }
                    _hadRecordingGap = false;
                }
                else
                {
                    samples16k.Slice(0, take).CopyTo(_recordBuffer16k.AsSpan(current, take));
                    current += take;
                    _hadRecordingGap = false;
                }

                Volatile.Write(ref _recordedSamples16k, current);
            }

            if (current >= TargetRecordSamples16k)
            {
                Volatile.Write(ref _isRecordingVoiceprint, false);
                completedSamples = _recordBuffer16k.ToArray();
                completedSpeakerName = DisplayName;
            }
            else
            {
                long nowTick = Stopwatch.GetTimestamp();
                double elapsedMs = (nowTick - _lastRecordUiNotifyTick) * 1000.0 / Stopwatch.Frequency;
                if (_lastRecordUiNotifyTick == 0 || elapsedMs >= 100.0)
                {
                    _lastRecordUiNotifyTick = nowTick;
                    shouldNotifyProgress = true;
                }
            }
        }

        if (completedSamples is not null)
        {
            _ = CompleteRecordedVoiceprintAndActivateAsync(completedSpeakerName, completedSamples);
        }
        else if (shouldNotifyProgress)
        {
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private async Task CompleteRecordedVoiceprintAndActivateAsync(string speakerName, float[] samples16k)
    {
        if (_disposed)
        {
            return;
        }

        Volatile.Write(ref _isEnrolling, true);
        VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);

        try
        {
            try
            {
                string savedPath = await Task.Run(() => SpeakerVoiceprintStore.SaveVoiceprint16k(speakerName, samples16k)).ConfigureAwait(false);
                if (!string.IsNullOrEmpty(savedPath))
                {
                    Volatile.Write(ref _hasSavedVoiceprint, true);
                }
            }
            catch
            {
                // Continue with in-memory enrollment even if disk write fails.
            }

            VoxLockOnnxBackend? voxStage = await EnsureVoxLockStageInitializedAsync().ConfigureAwait(false);
            if (_disposed || voxStage is null)
            {
                return;
            }

            bool enrolled = await Task.Run(() => !_disposed && voxStage.EnrollVoiceprintFromSamples(samples16k)).ConfigureAwait(false);
            if (enrolled && !_disposed)
            {
                Volatile.Write(ref _isVoiceprintEnrolled, true);
                Volatile.Write(ref _voxLockEnabled, true);
            }
        }
        catch
        {
            // Ignore transient disposal races.
        }
        finally
        {
            Volatile.Write(ref _isEnrolling, false);
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void WorkerLoop()
    {
        while (!_stopRequested)
        {
            _workSignal.WaitOne(25);
            if (_stopRequested)
            {
                break;
            }

            try
            {
                if (Interlocked.Exchange(ref _outResamplerReconfigPending, 0) != 0)
                {
                    int targetRate = Math.Max(8000, Volatile.Read(ref _playbackSampleRate));
                    _outResampler.Configure(DspSampleRate, targetRate);
                }

                // Consumer-side Drop-Oldest input trimming (keeps SPSC _readCount invariant).
                int availIn = _ingest16kRing.AvailableRead;
                if (availIn > DspBlockSamples * 4)
                {
                    _ingest16kRing.Skip(availIn - DspBlockSamples * 2);
                    lock (_dspLock)
                    {
                        _voxLockStage?.SoftResetStreamingBuffers();
                    }
                    _dspFadeInRemaining = DspCrossfadeSamples;
                }

                while (!_stopRequested && _ingest16kRing.AvailableRead >= DspBlockSamples)
                {
                    if (Interlocked.Exchange(ref _outResamplerReconfigPending, 0) != 0)
                    {
                        int targetRate = Math.Max(8000, Volatile.Read(ref _playbackSampleRate));
                        _outResampler.Configure(DspSampleRate, targetRate);
                    }

                    int read = _ingest16kRing.Read(_blockIn);
                    if (read < DspBlockSamples)
                    {
                        break;
                    }

                    float rms = ComputeRms(_blockIn);
                    float prev = Volatile.Read(ref _smoothedRms);
                    Volatile.Write(ref _smoothedRms, rms > prev ? prev * 0.4f + rms * 0.6f : prev * 0.85f + rms * 0.15f);

                    ProcessSingle512Block(_blockIn, _blockOut, rms);

                    int neededOut = _outResampler.GetMaxOutputSamples(_blockOut.Length);
                    if (_outResampleScratch.Length < neededOut)
                    {
                        _outResampleScratch = new float[neededOut];
                    }

                    _outResampler.Process(_blockOut, _outResampleScratch, out _, out int written);
                    if (written > 0)
                    {
                        _outputPlaybackRing.Write(_outResampleScratch.AsSpan(0, written));
                    }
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ProcessSingle512Block(ReadOnlySpan<float> input512, Span<float> output512, float inputRms)
    {
        bool vadOn = VadEnabled;
        bool gtcrnOn = GtcrnEnabled;
        bool voxOn = VoxLockEnabled;

        if (!vadOn || _wasVadGated)
        {
            _noiseEnvRms = _noiseEnvRms == 0f
                ? inputRms
                : _noiseEnvRms * 0.90f + inputRms * 0.10f;
        }
        else
        {
            _noiseEnvRms = _noiseEnvRms == 0f
                ? inputRms
                : _noiseEnvRms * 0.96f + MathF.Min(_noiseEnvRms, inputRms) * 0.04f;
        }

        if (!_useGtcrnPreVad && _noiseEnvRms >= 0.015f)
        {
            _useGtcrnPreVad = true;
        }
        else if (_useGtcrnPreVad && _noiseEnvRms < 0.011f)
        {
            _useGtcrnPreVad = false;
        }

        if (vadOn) TriggerEnsureVadStageAsync();
        if (gtcrnOn) TriggerEnsureGtcrnStageAsync();
        if (voxOn) TriggerEnsureVoxLockStageAsync();

        if (!vadOn && !gtcrnOn && !voxOn)
        {
            _wasVadGated = false;
            _hasPreRoll = false;
            _prevGtcrnOn = false;
            _prevVoxOn = false;
            input512.CopyTo(output512);
            ApplyDspFadeIn(output512);
            _lastDspSample16k = output512[^1];
            return;
        }

        lock (_dspLock)
        {
            if (_disposed)
            {
                output512.Clear();
                return;
            }

            if (_prevGtcrnOn != gtcrnOn)
            {
                _prevGtcrnOn = gtcrnOn;
                _gtcrnStage?.ResetState();
                _gtcrnStateClean = true;
                _dspFadeInRemaining = DspCrossfadeSamples;
            }

            if (_prevVoxOn != voxOn)
            {
                _prevVoxOn = voxOn;
                _voxLockStage?.ResetState();
                _dspFadeInRemaining = DspCrossfadeSamples;
            }

            bool gtcrnReady = gtcrnOn && _gtcrnStage is { IsInitialized: true };
            bool ranGtcrnPre = false;
            if (gtcrnReady && (!vadOn || !_wasVadGated || _useGtcrnPreVad))
            {
                _gtcrnStage!.ProcessFrame(input512.Slice(0, GtcrnHopSamples), _blockWork.AsSpan(0, GtcrnHopSamples));
                _gtcrnStage.ProcessFrame(input512.Slice(GtcrnHopSamples, GtcrnHopSamples), _blockWork.AsSpan(GtcrnHopSamples, GtcrnHopSamples));
                ranGtcrnPre = true;
                _gtcrnStateClean = false;
            }
            else
            {
                input512.CopyTo(_blockWork);
            }

            bool isSpeech = true;
            if (vadOn && _vadStage is { IsInitialized: true })
            {
                _vadStage.ProcessFrame(_blockWork, _vadScratch512);
                if (_vadStage.LastSpeechProbability >= VadThreshold)
                {
                    _hangoverRemaining = VadHangoverBlocks;
                    isSpeech = true;
                }
                else if (_hangoverRemaining > 0)
                {
                    _hangoverRemaining--;
                    isSpeech = true;
                }
                else
                {
                    isSpeech = false;
                }
            }

            if (vadOn && !isSpeech)
            {
                if (!_wasVadGated)
                {
                    _wasVadGated = true;
                    output512.Clear();
                    float anchor = _lastDspSample16k;
                    if (anchor != 0f)
                    {
                        for (int i = 0; i < DspCrossfadeSamples; i++)
                        {
                            float t = (i + 1f) / DspCrossfadeSamples;
                            output512[i] = anchor * (0.5f + 0.5f * MathF.Cos(MathF.PI * t));
                        }
                    }
                    _lastDspSample16k = 0f;

                    _voxLockStage?.ResetState();
                    if (!_useGtcrnPreVad && !_gtcrnStateClean)
                    {
                        _gtcrnStage?.ResetState();
                        _gtcrnStateClean = true;
                    }
                }
                else
                {
                    output512.Clear();
                    if (!_useGtcrnPreVad && !_gtcrnStateClean)
                    {
                        _gtcrnStage?.ResetState();
                        _gtcrnStateClean = true;
                    }
                    input512.CopyTo(_preRoll512);
                    _hasPreRoll = true;
                }
                return;
            }

            if (_wasVadGated)
            {
                _wasVadGated = false;
                _lastDspSample16k = 0f;
                _dspFadeInRemaining = DspCrossfadeSamples;

                if (voxOn && _hasPreRoll && _voxLockStage is { IsInitialized: true, HasEnrolledVoiceprint: true })
                {
                    _voxLockStage.PrimeOverlapHistory(_preRoll512.AsSpan(DspBlockSamples - 384, 384));
                }
                _hasPreRoll = false;
            }

            if (gtcrnReady && !ranGtcrnPre)
            {
                _gtcrnStage!.ProcessFrame(_blockWork.AsSpan(0, GtcrnHopSamples), _blockWork.AsSpan(0, GtcrnHopSamples));
                _gtcrnStage.ProcessFrame(_blockWork.AsSpan(GtcrnHopSamples, GtcrnHopSamples), _blockWork.AsSpan(GtcrnHopSamples, GtcrnHopSamples));
                _gtcrnStateClean = false;
            }

            if (voxOn && _voxLockStage is { IsInitialized: true, HasEnrolledVoiceprint: true })
            {
                _voxLockStage.ProcessFrame(_blockWork, output512);
            }
            else
            {
                _blockWork.AsSpan().CopyTo(output512);
            }

            ApplyDspFadeIn(output512);
            _lastDspSample16k = output512[^1];
        }
    }

    private void ApplyDspFadeIn(Span<float> output)
    {
        int remaining = _dspFadeInRemaining;
        if (remaining <= 0 || output.IsEmpty)
        {
            return;
        }

        int count = Math.Min(output.Length, remaining);
        int startStep = DspCrossfadeSamples - remaining;
        float anchor = _lastDspSample16k;
        for (int i = 0; i < count; i++)
        {
            float t = (startStep + i + 1f) / DspCrossfadeSamples;
            float alpha = 0.5f - 0.5f * MathF.Cos(MathF.PI * t);
            output[i] = anchor * (1f - alpha) + output[i] * alpha;
        }
        _dspFadeInRemaining = remaining - count;
    }

    private void TriggerEnsureVadStageAsync()
    {
        if (_disposed || _vadStage is { IsInitialized: true } || Interlocked.CompareExchange(ref _vadInitInFlight, 1, 0) != 0)
        {
            return;
        }

        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed) return;
                var stage = new SileroVadStage();
                stage.Initialize(new AudioStageOptions(
                    ModelsRootDirectory: _modelsRootDirectory,
                    Backend: ComputeBackend.Cpu,
                    AutoLoadDefaultVoiceprint: false));

                lock (_dspLock)
                {
                    if (_disposed || _vadStage is { IsInitialized: true })
                    {
                        stage.Dispose();
                        return;
                    }
                    _vadStage = stage;
                }
            }
            catch
            {
                // Best-effort lazy load.
            }
            finally
            {
                Interlocked.Exchange(ref _vadInitInFlight, 0);
            }
        });
    }

    private void TriggerEnsureGtcrnStageAsync()
    {
        if (_disposed || _gtcrnStage is { IsInitialized: true } || Interlocked.CompareExchange(ref _gtcrnInitInFlight, 1, 0) != 0)
        {
            return;
        }

        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed) return;
                var stage = new GtcrnDenoiserStage();
                stage.Initialize(new AudioStageOptions(
                    ModelsRootDirectory: _modelsRootDirectory,
                    Backend: ComputeBackend.Cpu,
                    AutoLoadDefaultVoiceprint: false));

                lock (_dspLock)
                {
                    if (_disposed || _gtcrnStage is { IsInitialized: true })
                    {
                        stage.Dispose();
                        return;
                    }
                    _gtcrnStage = stage;
                }
            }
            catch
            {
                // Best-effort lazy load.
            }
            finally
            {
                Interlocked.Exchange(ref _gtcrnInitInFlight, 0);
            }
        });
    }

    private void TriggerEnsureVoxLockStageAsync()
    {
        if (_disposed || _voxLockStage is { IsInitialized: true })
        {
            return;
        }

        _ = EnsureVoxLockStageInitializedAsync();
    }

    private async Task<VoxLockOnnxBackend?> EnsureVoxLockStageInitializedAsync()
    {
        lock (_dspLock)
        {
            if (_disposed)
            {
                return null;
            }
            if (_voxLockStage is { IsInitialized: true })
            {
                return _voxLockStage;
            }
        }

        if (Interlocked.CompareExchange(ref _voxInitInFlight, 1, 0) != 0)
        {
            for (int i = 0; i < 100 && Volatile.Read(ref _voxInitInFlight) != 0 && !_disposed; i++)
            {
                await Task.Delay(25).ConfigureAwait(false);
            }
            lock (_dspLock)
            {
                return _voxLockStage;
            }
        }

        try
        {
            return await Task.Run(() =>
            {
                if (_disposed) return null;
                (ComputeBackend backend, VoxLockModelVariant variant) = ResolveDesiredVoxLockConfig();
                VoxLockOnnxBackend created = CreateInitializedVoxLockBackend(backend, variant);

                lock (_dspLock)
                {
                    if (_disposed)
                    {
                        created.Dispose();
                        return null;
                    }
                    if (_voxLockStage is { IsInitialized: true })
                    {
                        created.Dispose();
                        return _voxLockStage;
                    }
                    _voxLockStage = created;
                    _voxStageBackend = backend;
                    _voxStageVariant = variant;
                    return created;
                }
            }).ConfigureAwait(false);
        }
        finally
        {
            Interlocked.Exchange(ref _voxInitInFlight, 0);
        }
    }

    private (ComputeBackend Backend, VoxLockModelVariant Variant) ResolveDesiredVoxLockConfig()
    {
        ComputeBackend backend = _computeBackendResolver();
        VoxLockModelVariant variant = backend == ComputeBackend.Cuda && VoxLockOnnxBackend.HasFp16ModelFiles(_modelsRootDirectory)
            ? VoxLockModelVariant.Fp16
            : _variantResolver();
        return (backend, variant);
    }

    private VoxLockOnnxBackend CreateInitializedVoxLockBackend(ComputeBackend backend, VoxLockModelVariant variant)
    {
        var stage = new VoxLockOnnxBackend();
        stage.Initialize(new AudioStageOptions(
            ModelsRootDirectory: _modelsRootDirectory,
            Backend: backend,
            VoxLockVariant: variant,
            VoxLockHopsPerChunk: 4,
            AutoLoadDefaultVoiceprint: false,
            AllowOrtIntraOpSpinning: false));
        return stage;
    }

    private void AppendRolling16k(ReadOnlySpan<float> samples)
    {
        float rms = ComputeRms(samples);
        if (rms > 0.008f)
        {
            Interlocked.Add(ref _activeSpeechSamples16k, samples.Length);
        }

        lock (_rollingLock)
        {
            for (int i = 0; i < samples.Length; i++)
            {
                _rolling16kBuffer[_rollingWritePos] = samples[i];
                _rollingWritePos = (_rollingWritePos + 1) % RollingCapacity16kSamples;
                if (_rollingCount < RollingCapacity16kSamples)
                {
                    _rollingCount++;
                }
            }
        }
    }

    private float[] SnapshotRolling16k()
    {
        lock (_rollingLock)
        {
            if (_rollingCount == 0)
            {
                return [];
            }

            float[] result = new float[_rollingCount];
            if (_rollingCount < RollingCapacity16kSamples)
            {
                _rolling16kBuffer.AsSpan(0, _rollingCount).CopyTo(result);
            }
            else
            {
                int first = RollingCapacity16kSamples - _rollingWritePos;
                _rolling16kBuffer.AsSpan(_rollingWritePos, first).CopyTo(result.AsSpan(0, first));
                _rolling16kBuffer.AsSpan(0, _rollingWritePos).CopyTo(result.AsSpan(first, _rollingWritePos));
            }
            return result;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ComputeRms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
        {
            return 0f;
        }

        double sumSq = 0.0;
        for (int i = 0; i < samples.Length; i++)
        {
            float s = samples[i];
            sumSq += s * s;
        }

        return MathF.Sqrt((float)(sumSq / samples.Length));
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _stopRequested = true;
        _workSignal.Set();
        if (_workerThread.IsAlive && !ReferenceEquals(Thread.CurrentThread, _workerThread))
        {
            _workerThread.Join(1200);
        }

        lock (_dspLock)
        {
            _voxLockStage?.Dispose();
            _voxLockStage = null;
            _gtcrnStage?.Dispose();
            _gtcrnStage = null;
            _vadStage?.Dispose();
            _vadStage = null;
        }

        _workSignal.Dispose();
    }
}
