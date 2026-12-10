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
    private const int OutputPlaybackRingCapacity = 65536; // >= 170 ms @ 384 kHz, >= 1.36 s @ 48 kHz
    private const int VadHangoverBlocks = 12; // ~384 ms tail preservation (protects soft sentence-final syllables)
    private const int VoxLockLstmResetThresholdBlocks = 125; // 125 * 32 ms = 4.0 s continuous silence
    private const int DspCrossfadeSamples = 64; // 4 ms @ 16 kHz
    private const int PlaybackCrossfadeSamples = 64;
    private const int HardRebufferEmptyCallbacks = 6;
    private const int RecordStitchFadeSamples = 32; // 2 ms @ 16 kHz
    private const float RecordSpeechRmsThreshold = 0.008f;
    private const float ActiveAudioRmsThreshold = 0.002f;
    private const float DigitalSilenceBypassRmsThreshold = 0.00025f; // -72 dBFS digital silence fast-path when VAD is OFF
    private const int DigitalSilenceBypassHoldBlocks = 16;           // 512 ms flush before skipping neural inference on silent tracks
    private const int OverloadGtcrnBypassBlocks = 96;                // ~3.0 s Tier-1 post-VoxLock GTCRN shed under CPU saturation
    private const int OverloadVoxBypassBlocks = 48;                  // ~1.5 s Tier-2 VoxLock fallback under extreme CPU saturation
    private const int MaxAdaptivePlaybackCushionMs = 48;
    private static readonly long DisabledVoxUnloadTicks = Stopwatch.Frequency * 15;
    private static readonly long IdleSessionUnloadTicks = Stopwatch.Frequency * 25;
    private static readonly long DisabledStageDisposeTicks = Stopwatch.Frequency * 25;
    private static int s_activeCpuVoxTracks;

    private readonly string _modelsRootDirectory;
    private readonly Func<ComputeBackend> _computeBackendResolver;
    private readonly Func<VoxLockModelVariant> _variantResolver;
    private readonly CampPlusEmbedder? _sharedSvEmbedder;
    private readonly Func<bool>? _ensureSvEmbedderInitialized;

    private readonly object _dspLock = new();
    private readonly object _rollingLock = new();
    private readonly object _recordLock = new();
    private readonly object _ingestLock = new();
    private readonly SemaphoreSlim _enrollGate = new(1, 1);

    private readonly AudioRingBuffer _ingest16kRing = new(16384);
    private readonly AudioRingBuffer _outputPlaybackRing;

    private readonly StreamingResampler _inResampler = new(48000, DspSampleRate);
    private readonly StreamingResampler _outResampler = new(DspSampleRate, 48000);

    // 15s rolling buffer at 16 kHz for friend's voiceprint capture
    private readonly float[] _rolling16kBuffer = new float[RollingCapacity16kSamples];
    private readonly Queue<(int Length, bool IsSpeech)> _rollingSpeechSegments = new();
    private int _rollingWritePos;
    private int _rollingCount;
    private int _rollingQueuedSamples;
    private long _activeSpeechSamples16k;

    private float[] _ingestSanitizeScratch = new float[2048];
    private float[] _resampleScratch = new float[4096];
    private readonly float[] _blockIn = new float[DspBlockSamples];
    private readonly float[] _blockWork = new float[DspBlockSamples];
    private readonly float[] _blockOut = new float[DspBlockSamples];
    private readonly float[] _vadScratch512 = new float[DspBlockSamples];
    private readonly float[] _preRoll512 = new float[DspBlockSamples];
    private float[] _outResampleScratch = new float[4096];

    private readonly AutoResetEvent _workSignal = new(false);
    private readonly Thread _workerThread;
    private volatile bool _stopRequested;
    private volatile bool _disposed;

    private SileroVadStage? _vadStage;
    private GtcrnDenoiserStage? _gtcrnStage;
    private VoxLockOnnxBackend? _voxLockStage;
    private SpeakerVerificationGate? _svGate;
    private ComputeBackend _voxStageBackend;
    private VoxLockModelVariant _voxStageVariant;

    private static readonly long StageInitBackoffTicks = Stopwatch.Frequency * 15;
    private int _vadInitInFlight;
    private int _gtcrnInitInFlight;
    private int _voxInitInFlight;
    private int _svInitInFlight;
    private int _voxSwapInFlight;
    private int _voxReloadInFlight;
    private int _idleUnloadInFlight;
    private long _vadRetryAfterTick;
    private long _gtcrnRetryAfterTick;
    private long _voxRetryAfterTick;
    private long _svRetryAfterTick;
    private readonly object _voxInitTaskLock = new();
    private Task<VoxLockOnnxBackend?>? _voxInitTask;

    private bool _vadEnabled;
    private float _vadThreshold = 0.45f;
    private bool _gtcrnEnabled;
    private bool _voxLockEnabled;
    private bool _svGateEnabled;
    private float[]? _pendingSvSamples16k;
    private int _hangoverRemaining;

    // DSP continuity & idle-unload state (accessed on WorkerLoop / property setters)
    private bool _countedAsCpuVoxTrack;
    private bool _vadSpeechActive;
    private bool _wasVadGated;
    private bool _wasMutedOnWorker;
    private bool _wasDigitalSilenceBypassed;
    private bool _hasPreRoll;
    private bool _gtcrnStateClean = true;
    private bool _voxBuffersClean = true;
    private bool _voxLstmClean = true;
    private int _consecutiveSilenceBlocks;
    private int _consecutiveDigitalSilenceBlocks;
    private bool _prevGtcrnOn;
    private bool _prevVoxOn;
    private bool _prevVoxRunning;
    private int _consecutiveGtcrnOverbudgetBlocks;
    private int _gtcrnOverloadBypassBlocksRemaining;
    private bool _gtcrnOverloadRecoveryFadePending;
    private int _consecutiveVoxOverbudgetBlocks;
    private int _voxOverloadBypassBlocksRemaining;
    private bool _voxOverloadRecoveryPending;
    private int _healthyDspBlocks;
    private int _adaptivePlaybackCushionMs;
    private long _playbackUnderrunCount;
    private long _lastIngestWriteTick;
    private float _lastDspSample16k;
    private int _dspFadeInRemaining;
    private float _noiseEnvRms;
    private bool _useGtcrnPreVad;
    private long _lastActiveDspTick = Stopwatch.GetTimestamp();
    private long _mutedSinceTick;
    private long _vadDisabledSinceTick;
    private long _gtcrnDisabledSinceTick;
    private long _voxDisabledSinceTick;
    private long _lastIdleCheckTick;

    private float _volume = 1.0f;
    private bool _isMuted;
    private float _smoothedRms;
    private bool _isVoiceprintEnrolled;
    private bool _isEnrolling;
    private int _autoEnrollInFlight;
    private int _voiceprintEpoch;
    private float[]? _recordBuffer16k;
    private int _recordedSamples16k;
    private bool _isRecordingVoiceprint;
    private bool _hadRecordingGap;
    private bool _hasSavedVoiceprint;
    private string _checkedSavedKey = string.Empty;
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
        Func<VoxLockModelVariant> variantResolver,
        VoiceCommPlatform? platform = null,
        CampPlusEmbedder? sharedSvEmbedder = null,
        Func<bool>? ensureSvEmbedderInitialized = null)
    {
        TrackKey = trackKey;
        SessionId = sessionId;
        TrackSlot = trackSlot;
        Platform = platform;
        SpeakerId = speakerId;
        DisplayName = displayName;
        AvatarUrl = avatarUrl;
        _playbackSampleRate = Math.Max(8000, playbackSampleRate);
        _modelsRootDirectory = modelsRootDirectory;
        _computeBackendResolver = computeBackendResolver;
        _variantResolver = variantResolver;
        _sharedSvEmbedder = sharedSvEmbedder;
        _ensureSvEmbedderInitialized = ensureSvEmbedderInitialized;

        _outputPlaybackRing = new AudioRingBuffer(OutputPlaybackRingCapacity);
        _outResampler.Configure(DspSampleRate, _playbackSampleRate);
        RefreshSavedVoiceprintFlag();

        _workerThread = new Thread(WorkerLoop)
        {
            Name = $"VoicierVoice-Comm-{trackSlot}",
            IsBackground = true,
            Priority = ThreadPriority.AboveNormal
        };
        _workerThread.Start();
    }

    public string TrackKey { get; }
    public Guid SessionId { get; }
    public ushort TrackSlot { get; }
    public VoiceCommPlatform? Platform { get; }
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
                Interlocked.Exchange(ref _vadDisabledSinceTick, 0);
                TriggerEnsureVadStageAsync();
            }
            else
            {
                Interlocked.CompareExchange(ref _vadDisabledSinceTick, Stopwatch.GetTimestamp(), 0);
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
                Interlocked.Exchange(ref _gtcrnDisabledSinceTick, 0);
                TriggerEnsureGtcrnStageAsync();
            }
            else
            {
                Interlocked.CompareExchange(ref _gtcrnDisabledSinceTick, Stopwatch.GetTimestamp(), 0);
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
                Interlocked.Exchange(ref _voxDisabledSinceTick, 0);
                Interlocked.Exchange(ref _lastActiveDspTick, Stopwatch.GetTimestamp());
                TriggerEnsureVoxLockStageAsync(allowReloadUnloaded: true);
                if (!IsVoiceprintEnrolled && Interlocked.CompareExchange(ref _autoEnrollInFlight, 1, 0) == 0)
                {
                    VoiceCommPlatform? platform = Platform;
                    string speakerId = SpeakerId;
                    string speakerName = DisplayName;
                    int epoch = Volatile.Read(ref _voiceprintEpoch);
                    OnnxSessionFactory.BeginTrackedOrtActivity();
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            if (!_disposed &&
                                Volatile.Read(ref _voiceprintEpoch) == epoch &&
                                SpeakerVoiceprintStore.TryLoadVoiceprint16k(platform, speakerId, speakerName, out float[] savedSamples))
                            {
                                await EnrollFromSamplesAsync(savedSamples, epoch).ConfigureAwait(false);
                            }
                        }
                        finally
                        {
                            Interlocked.Exchange(ref _autoEnrollInFlight, 0);
                            OnnxSessionFactory.EndTrackedOrtActivity();
                        }
                    });
                }
            }
            else
            {
                Interlocked.CompareExchange(ref _voxDisabledSinceTick, Stopwatch.GetTimestamp(), 0);
            }
        }
    }

    public bool SvGateEnabled
    {
        get => Volatile.Read(ref _svGateEnabled);
        set
        {
            bool prev = Volatile.Read(ref _svGateEnabled);
            Volatile.Write(ref _svGateEnabled, value);
            if (value && !prev)
            {
                Interlocked.Exchange(ref _svRetryAfterTick, 0);
                TriggerEnsureSvGateProfileAsync();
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
        set
        {
            bool prev = Volatile.Read(ref _isMuted);
            Volatile.Write(ref _isMuted, value);
            if (prev != value)
            {
                if (value)
                {
                    Interlocked.CompareExchange(ref _mutedSinceTick, Stopwatch.GetTimestamp(), 0);
                    Interlocked.Exchange(ref _consumerClearOutputRing, 1);
                }
                else
                {
                    Interlocked.Exchange(ref _mutedSinceTick, 0);
                    Interlocked.Exchange(ref _lastActiveDspTick, Stopwatch.GetTimestamp());
                }
                TrySignalWork();
            }
        }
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

    public void UpdateSpeakerName(string? displayName) =>
        UpdateSpeakerIdentity(SpeakerId, displayName);

    public void UpdateSpeakerIdentity(string? speakerId, string? displayName)
    {
        string prevId = SpeakerId ?? string.Empty;
        string prevName = DisplayName ?? string.Empty;
        string nextId = !string.IsNullOrWhiteSpace(speakerId) ? speakerId.Trim() : prevId;
        string nextName = !string.IsNullOrWhiteSpace(displayName) ? displayName.Trim() : prevName;

        bool prevIdUsable = SpeakerVoiceprintStore.IsUsableSpeakerId(prevId);
        bool nextIdUsable = SpeakerVoiceprintStore.IsUsableSpeakerId(nextId);
        bool identityChanged = false;

        if (prevIdUsable && nextIdUsable)
        {
            identityChanged = !string.Equals(prevId, nextId, StringComparison.OrdinalIgnoreCase);
        }
        else if (!prevIdUsable && !nextIdUsable &&
                 IsRealDisplayName(prevName) && IsRealDisplayName(nextName))
        {
            identityChanged = !string.Equals(prevName, nextName, StringComparison.OrdinalIgnoreCase);
        }

        SpeakerId = nextId;
        DisplayName = nextName;

        if (identityChanged)
        {
            Interlocked.Increment(ref _voiceprintEpoch);
            lock (_recordLock)
            {
                Volatile.Write(ref _isRecordingVoiceprint, false);
                Volatile.Write(ref _recordedSamples16k, 0);
                _recordBuffer16k = null;
            }
            lock (_rollingLock)
            {
                Array.Clear(_rolling16kBuffer);
                _rollingWritePos = 0;
                _rollingCount = 0;
                _rollingQueuedSamples = 0;
                _rollingSpeechSegments.Clear();
                Interlocked.Exchange(ref _activeSpeechSamples16k, 0);
            }
            Volatile.Write(ref _voxLockEnabled, false);
            Volatile.Write(ref _isVoiceprintEnrolled, false);
            Volatile.Write(ref _hasSavedVoiceprint, false);
            _checkedSavedKey = string.Empty;

            // Reset per-speaker DSP/mix controls so a new speaker sharing the same slot
            // does not inherit the previous speaker's mute/volume/VAD/GTCRN/SV-Gate settings
            // when the new speaker has no saved preferences.
            VadEnabled = false;
            GtcrnEnabled = false;
            Volatile.Write(ref _svGateEnabled, false);
            Volume = 1.0f;
            IsMuted = false;

            VoxLockOnnxBackend? oldStage;
            SpeakerVerificationGate? oldSvGate;
            lock (_dspLock)
            {
                oldStage = _voxLockStage;
                _voxLockStage = null;
                UpdateCpuVoxTrackRegistrationLocked(false);
                oldSvGate = _svGate;
                _svGate = null;
                _pendingSvSamples16k = null;
                _voxBuffersClean = true;
                _voxLstmClean = true;
                _consecutiveSilenceBlocks = 0;
                _prevVoxRunning = false;
            }
            DisposeVoxStageDeferred(oldStage);
            DisposeSvGateDeferred(oldSvGate);
        }

        RefreshSavedVoiceprintFlag();
        if (identityChanged)
        {
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private static bool IsRealDisplayName(string? name)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            return false;
        }
        string trimmed = name.Trim();
        return !trimmed.StartsWith("发言人 ", StringComparison.Ordinal) &&
               !trimmed.Equals("Speaker", StringComparison.OrdinalIgnoreCase);
    }

    private void RefreshSavedVoiceprintFlag()
    {
        string currentKey = $"{Platform?.ToProtocolKey() ?? string.Empty}|{SpeakerId ?? string.Empty}|{DisplayName ?? string.Empty}";
        if (string.Equals(_checkedSavedKey, currentKey, StringComparison.Ordinal))
        {
            return;
        }

        _checkedSavedKey = currentKey;
        Volatile.Write(ref _hasSavedVoiceprint, SpeakerVoiceprintStore.HasVoiceprint(Platform, SpeakerId, DisplayName));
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
                _recordBuffer16k = null;
            }
            else
            {
                _recordBuffer16k ??= new float[TargetRecordSamples16k];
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

        Interlocked.Increment(ref _voiceprintEpoch);

        lock (_recordLock)
        {
            Volatile.Write(ref _isRecordingVoiceprint, false);
            Volatile.Write(ref _recordedSamples16k, 0);
            _recordBuffer16k = null;
        }

        Volatile.Write(ref _voxLockEnabled, false);
        Volatile.Write(ref _svGateEnabled, false);
        Volatile.Write(ref _isVoiceprintEnrolled, false);
        Volatile.Write(ref _hasSavedVoiceprint, false);
        _checkedSavedKey = string.Empty;

        VoxLockOnnxBackend? toDispose;
        SpeakerVerificationGate? svToDispose;
        lock (_dspLock)
        {
            toDispose = _voxLockStage;
            _voxLockStage = null;
            UpdateCpuVoxTrackRegistrationLocked(false);
            svToDispose = _svGate;
            _svGate = null;
            _pendingSvSamples16k = null;
            _voxBuffersClean = true;
            _voxLstmClean = true;
            _consecutiveSilenceBlocks = 0;
            _prevVoxRunning = false;
        }

        DisposeVoxStageDeferred(toDispose);
        DisposeSvGateDeferred(svToDispose);
        VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
    }

    private void DisposeVoxStageDeferred(VoxLockOnnxBackend? toDispose)
    {
        if (toDispose is null)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(async () =>
        {
            bool acquired = false;
            try
            {
                acquired = await _enrollGate.WaitAsync(1500).ConfigureAwait(false);
            }
            catch
            {
            }
            try
            {
                toDispose.Dispose();
            }
            catch
            {
            }
            finally
            {
                if (acquired)
                {
                    try { _enrollGate.Release(); } catch { }
                }
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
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
        TrySignalWork();
    }

    public void NotifyComputeConfigChanged()
    {
        if (_disposed)
        {
            return;
        }

        Interlocked.Exchange(ref _voxRetryAfterTick, 0);

        (ComputeBackend initialBackend, VoxLockModelVariant initialVariant) = ResolveDesiredVoxLockConfig();
        lock (_dspLock)
        {
            if (_voxLockStage is null || (_voxStageBackend == initialBackend && _voxStageVariant == initialVariant))
            {
                return;
            }
        }

        if (Interlocked.CompareExchange(ref _voxSwapInFlight, 1, 0) != 0)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(async () =>
        {
            bool gateAcquired = false;
            try
            {
                if (_disposed)
                {
                    return;
                }

                // Strict lock ordering: always acquire _enrollGate before inspecting/swapping _voxLockStage,
                // never putting this task into _voxInitTask (which is awaited under _enrollGate).
                gateAcquired = await _enrollGate.WaitAsync(5000).ConfigureAwait(false);
                if (!gateAcquired || _disposed)
                {
                    return;
                }

                (ComputeBackend targetBackend, VoxLockModelVariant targetVariant) = ResolveDesiredVoxLockConfig();
                lock (_dspLock)
                {
                    if (_disposed || _voxLockStage is null ||
                        (_voxStageBackend == targetBackend && _voxStageVariant == targetVariant))
                    {
                        return;
                    }
                }

                int epoch = Volatile.Read(ref _voiceprintEpoch);
                VoiceCommPlatform? platform = Platform;
                string speakerId = SpeakerId;
                string speakerName = DisplayName;

                var replacement = CreateInitializedVoxLockBackend(targetBackend, targetVariant);
                bool needReEnroll = Volatile.Read(ref _isVoiceprintEnrolled) &&
                                    Volatile.Read(ref _voiceprintEpoch) == epoch;
                if (needReEnroll)
                {
                    if (SpeakerVoiceprintStore.TryLoadVoiceprint16k(platform, speakerId, speakerName, out float[] savedSamples))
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
                    if (_disposed || Volatile.Read(ref _voiceprintEpoch) != epoch)
                    {
                        replacement.Dispose();
                        return;
                    }

                    oldStage = _voxLockStage;
                    _voxLockStage = replacement;
                    _voxStageBackend = targetBackend;
                    _voxStageVariant = targetVariant;
                    UpdateCpuVoxTrackRegistrationLocked(targetBackend == ComputeBackend.Cpu);
                    _svGate?.ResetStreamState();
                }

                oldStage?.Dispose();
            }
            catch
            {
                // Keep existing backend if hot-switch fails.
            }
            finally
            {
                if (gateAcquired)
                {
                    try { _enrollGate.Release(); } catch { }
                }
                Interlocked.Exchange(ref _voxSwapInFlight, 0);
                OnnxSessionFactory.EndTrackedOrtActivity();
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
                ReadOnlySpan<float> chunk = monoSamples.Slice(offset, take);
                bool hasNonFinite = false;
                for (int i = 0; i < chunk.Length; i++)
                {
                    if (!float.IsFinite(chunk[i]))
                    {
                        hasNonFinite = true;
                        break;
                    }
                }

                if (hasNonFinite)
                {
                    if (_ingestSanitizeScratch.Length < take)
                    {
                        _ingestSanitizeScratch = new float[take];
                    }
                    for (int i = 0; i < take; i++)
                    {
                        float s = chunk[i];
                        _ingestSanitizeScratch[i] = float.IsFinite(s) ? s : 0f;
                    }
                    chunk = _ingestSanitizeScratch.AsSpan(0, take);
                }

                int maxOut = _inResampler.GetMaxOutputSamples(take);
                if (_resampleScratch.Length < maxOut)
                {
                    _resampleScratch = new float[maxOut];
                }

                _inResampler.Process(
                    chunk,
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
                    Interlocked.Exchange(ref _lastIngestWriteTick, Stopwatch.GetTimestamp());
                }

                if (consumed == 0 && written == 0)
                {
                    break;
                }
            }
        }

        if (_ingest16kRing.AvailableRead >= DspBlockSamples)
        {
            TrySignalWork();
        }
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
        int ringCap = _outputPlaybackRing.Capacity;
        bool neuralHeavy = VoxLockEnabled && IsVoiceprintEnrolled;
        int extraCushionMs = neuralHeavy ? Math.Clamp(Volatile.Read(ref _adaptivePlaybackCushionMs), 0, MaxAdaptivePlaybackCushionMs) : 0;
        // Browser AudioWorklet sends 10 ms WebSocket packets into 32 ms VoxLock blocks (creating a periodic 40 ms packet
        // cadence + 16–25 ms neural compute = 56–65 ms inter-write gap); use 76 ms base prebuffer when VoxLock is engaged.
        int basePreMs = neuralHeavy ? 76 : 48;
        int baseTargetMs = neuralHeavy ? 100 : 64;
        int baseMaxMs = neuralHeavy ? 220 : 140;
        int preMs = basePreMs + extraCushionMs;
        int targetMs = Math.Max(preMs + 20, baseTargetMs + extraCushionMs);
        int maxMs = Math.Max(targetMs + 60, baseMaxMs + extraCushionMs);

        int maxBacklog = Math.Min(ringCap - 1024, Math.Max(4096, (sampleRate * maxMs) / 1000));
        int targetBacklog = Math.Min(maxBacklog / 2, Math.Max(2048, (sampleRate * targetMs) / 1000));
        int prebufferTarget = Math.Min(targetBacklog, Math.Max(1536, (sampleRate * preMs) / 1000));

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
                    return fadeOut;
                }

                destination.Clear();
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

            // Only count a genuine DSP underrun when a full 32 ms input block is backed up waiting for the worker,
            // OR the browser is actively streaming incoming packets (<= 60 ms ago) while the playback ring ran dry.
            // Never use _lastActiveDspTick (< 500 ms), which falsely flags normal end-of-sentence packet stops (DTX).
            long nowTick = Stopwatch.GetTimestamp();
            long lastIngestTick = Interlocked.Read(ref _lastIngestWriteTick);
            bool ingestActivelyStreaming = lastIngestTick > 0 && (nowTick - lastIngestTick) <= (Stopwatch.Frequency * 60) / 1000;
            if (_hasStartedStreaming && !IsMuted && neuralHeavy &&
                (_ingest16kRing.AvailableRead >= DspBlockSamples || ingestActivelyStreaming))
            {
                Interlocked.Increment(ref _playbackUnderrunCount);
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

        int epoch = Volatile.Read(ref _voiceprintEpoch);
        return await EnrollFromSamplesAsync(snapshot, epoch).ConfigureAwait(false);
    }

    private async Task<bool> EnrollFromSamplesAsync(float[] mono16kSamples, int expectedEpoch)
    {
        if (_disposed || mono16kSamples.Length < DspSampleRate || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
        {
            return false;
        }

        bool gateAcquired = false;
        try
        {
            await _enrollGate.WaitAsync().ConfigureAwait(false);
            gateAcquired = true;

            if (_disposed || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
            {
                return false;
            }

            Volatile.Write(ref _isEnrolling, true);
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);

            VoxLockOnnxBackend? voxStage = await EnsureVoxLockStageInitializedAsync().ConfigureAwait(false);
            if (_disposed || voxStage is null || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
            {
                return false;
            }

            bool enrolled = await Task.Run(() =>
            {
                if (_disposed || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
                {
                    return false;
                }

                return voxStage.EnrollVoiceprintFromSamples(mono16kSamples);
            }).ConfigureAwait(false);

            if (enrolled)
            {
                bool needSvNow = Volatile.Read(ref _svGateEnabled);
                SpeakerVerificationProfile? svProfile = TryBuildSvProfile(mono16kSamples, expectedEpoch, ensureEmbedder: needSvNow);
                float[]? deferredSamples = svProfile is null ? (float[])mono16kSamples.Clone() : null;
                lock (_dspLock)
                {
                    if (!_disposed &&
                        ReferenceEquals(_voxLockStage, voxStage) &&
                        Volatile.Read(ref _voiceprintEpoch) == expectedEpoch)
                    {
                        UpdateCpuVoxTrackRegistrationLocked(_voxStageBackend == ComputeBackend.Cpu && voxStage.IsSessionLoaded);
                        ApplySvProfileLocked(svProfile);
                        _pendingSvSamples16k = deferredSamples;
                        Volatile.Write(ref _isVoiceprintEnrolled, true);
                        return true;
                    }
                }
            }
            return false;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (gateAcquired)
            {
                Volatile.Write(ref _isEnrolling, false);
                try { _enrollGate.Release(); } catch { }
                VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
            }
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
        VoiceCommPlatform? completedPlatform = null;
        string completedSpeakerId = string.Empty;
        string completedSpeakerName = string.Empty;
        int completedEpoch = 0;
        bool shouldNotifyProgress = false;

        lock (_recordLock)
        {
            float[]? recBuf = _recordBuffer16k;
            if (!Volatile.Read(ref _isRecordingVoiceprint) || recBuf is null)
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
                        recBuf[stitchStart + i] = recBuf[stitchStart + i] * (1f - alpha) + samples16k[i] * alpha;
                    }

                    int bodyLen = take - RecordStitchFadeSamples;
                    if (bodyLen > 0)
                    {
                        samples16k.Slice(RecordStitchFadeSamples, bodyLen).CopyTo(recBuf.AsSpan(current, bodyLen));
                        current += bodyLen;
                    }
                    _hadRecordingGap = false;
                }
                else
                {
                    samples16k.Slice(0, take).CopyTo(recBuf.AsSpan(current, take));
                    current += take;
                    _hadRecordingGap = false;
                }

                Volatile.Write(ref _recordedSamples16k, current);
            }

            if (current >= TargetRecordSamples16k)
            {
                Volatile.Write(ref _isRecordingVoiceprint, false);
                completedSamples = recBuf;
                _recordBuffer16k = null;
                completedPlatform = Platform;
                completedSpeakerId = SpeakerId;
                completedSpeakerName = DisplayName;
                completedEpoch = Volatile.Read(ref _voiceprintEpoch);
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
            _ = CompleteRecordedVoiceprintAndActivateAsync(
                completedPlatform,
                completedSpeakerId,
                completedSpeakerName,
                completedEpoch,
                completedSamples);
        }
        else if (shouldNotifyProgress)
        {
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private async Task CompleteRecordedVoiceprintAndActivateAsync(
        VoiceCommPlatform? platform,
        string speakerId,
        string speakerName,
        int expectedEpoch,
        float[] samples16k)
    {
        if (_disposed || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
        {
            return;
        }

        bool gateAcquired = false;
        try
        {
            await _enrollGate.WaitAsync().ConfigureAwait(false);
            gateAcquired = true;

            if (_disposed || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
            {
                return;
            }

            Volatile.Write(ref _isEnrolling, true);
            VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);

            try
            {
                string savedPath = await Task.Run(() =>
                    SpeakerVoiceprintStore.SaveVoiceprint16k(platform, speakerId, speakerName, samples16k)).ConfigureAwait(false);
                if (!string.IsNullOrEmpty(savedPath) && Volatile.Read(ref _voiceprintEpoch) == expectedEpoch)
                {
                    Volatile.Write(ref _hasSavedVoiceprint, true);
                }
            }
            catch
            {
                // Continue with in-memory enrollment even if disk write fails.
            }

            VoxLockOnnxBackend? voxStage = await EnsureVoxLockStageInitializedAsync().ConfigureAwait(false);
            if (_disposed || voxStage is null || Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
            {
                return;
            }

            bool enrolled = await Task.Run(() =>
                !_disposed &&
                Volatile.Read(ref _voiceprintEpoch) == expectedEpoch &&
                voxStage.EnrollVoiceprintFromSamples(samples16k)).ConfigureAwait(false);
            if (enrolled)
            {
                SpeakerVerificationProfile? svProfile = TryBuildSvProfile(samples16k, expectedEpoch, ensureEmbedder: true);
                float[]? deferredSamples = svProfile is null ? (float[])samples16k.Clone() : null;
                lock (_dspLock)
                {
                    if (!_disposed &&
                        ReferenceEquals(_voxLockStage, voxStage) &&
                        Volatile.Read(ref _voiceprintEpoch) == expectedEpoch)
                    {
                        UpdateCpuVoxTrackRegistrationLocked(_voxStageBackend == ComputeBackend.Cpu && voxStage.IsSessionLoaded);
                        Volatile.Write(ref _svGateEnabled, true);
                        ApplySvProfileLocked(svProfile);
                        _pendingSvSamples16k = deferredSamples;
                        Volatile.Write(ref _isVoiceprintEnrolled, true);
                        Volatile.Write(ref _voxLockEnabled, true);
                        Interlocked.Exchange(ref _voxDisabledSinceTick, 0);
                    }
                }
            }
        }
        catch
        {
            // Ignore transient disposal races.
        }
        finally
        {
            if (gateAcquired)
            {
                Volatile.Write(ref _isEnrolling, false);
                try { _enrollGate.Release(); } catch { }
                VoiceprintStateChanged?.Invoke(this, EventArgs.Empty);
            }
        }
    }

    private void WorkerLoop()
    {
        // VoiceComm workers stay at ThreadPriority.AboveNormal without registering MMCSS "Pro Audio"
        // (AVRT_PRIORITY_CRITICAL is reserved exclusively for Main Mic AudioPipelineEngine & audio render threads
        // so multi-track VoiceComm rooms cannot trip Windows' 80% MMCSS CPU quota or cause priority inversion).
        double ticksToMs = 1000.0 / Stopwatch.Frequency;
        long lastObservedUnderruns = 0;

        while (!_stopRequested)
        {
            _workSignal.WaitOne(1000);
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
                int maxIngestBlocks = (VoxLockEnabled && IsVoiceprintEnrolled) ? 6 : 4;
                int availIn = _ingest16kRing.AvailableRead;
                if (availIn > DspBlockSamples * maxIngestBlocks)
                {
                    _ingest16kRing.Skip(availIn - DspBlockSamples * 2);
                    lock (_dspLock)
                    {
                        _voxLockStage?.SoftResetStreamingBuffers();
                        _voxBuffersClean = true;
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

                    if (IsMuted)
                    {
                        if (!_wasMutedOnWorker)
                        {
                            _wasMutedOnWorker = true;
                            _vadSpeechActive = false;
                            _wasVadGated = false;
                            _wasDigitalSilenceBypassed = false;
                            _hasPreRoll = false;
                            _lastDspSample16k = 0f;
                            _consecutiveDigitalSilenceBlocks = 0;
                            ResetOverloadSheddingState();
                            lock (_dspLock)
                            {
                                _gtcrnStage?.ResetState();
                                _gtcrnStateClean = true;
                                _voxLockStage?.ResetState();
                                _svGate?.ResetStreamState();
                                _voxBuffersClean = true;
                                _voxLstmClean = true;
                                _consecutiveSilenceBlocks = 0;
                            }
                            Interlocked.Exchange(ref _consumerClearOutputRing, 1);
                        }
                        continue;
                    }

                    if (_wasMutedOnWorker)
                    {
                        _wasMutedOnWorker = false;
                        _lastDspSample16k = 0f;
                        _dspFadeInRemaining = DspCrossfadeSamples;
                        int targetRate = Math.Max(8000, Volatile.Read(ref _playbackSampleRate));
                        _outResampler.Configure(DspSampleRate, targetRate);
                    }

                    if (rms > ActiveAudioRmsThreshold)
                    {
                        Interlocked.Exchange(ref _lastActiveDspTick, Stopwatch.GetTimestamp());
                    }

                    long blockStartTick = Stopwatch.GetTimestamp();
                    ProcessSingle512Block(_blockIn, _blockOut, rms, out bool ranNeuralVox, out bool ranPostGtcrn);
                    double blockMs = (Stopwatch.GetTimestamp() - blockStartTick) * ticksToMs;

                    if (ranNeuralVox)
                    {
                        long currentUnderruns = Interlocked.Read(ref _playbackUnderrunCount);
                        bool underrunOccurred = currentUnderruns > lastObservedUnderruns;
                        if (underrunOccurred)
                        {
                            lastObservedUnderruns = currentUnderruns;
                        }

                        int queuedIn = _ingest16kRing.AvailableRead;
                        if (underrunOccurred || blockMs > 27.0)
                        {
                            int nextCushion = Math.Min(MaxAdaptivePlaybackCushionMs, Volatile.Read(ref _adaptivePlaybackCushionMs) + 16);
                            Volatile.Write(ref _adaptivePlaybackCushionMs, nextCushion);
                            _healthyDspBlocks = 0;
                        }
                        else if (blockMs < 24.0 && queuedIn < DspBlockSamples * 2)
                        {
                            _healthyDspBlocks++;
                            if (_healthyDspBlocks >= 180)
                            {
                                _healthyDspBlocks = 0;
                                int curCushion = Volatile.Read(ref _adaptivePlaybackCushionMs);
                                if (curCushion > 0)
                                {
                                    Volatile.Write(ref _adaptivePlaybackCushionMs, Math.Max(0, curCushion - 4));
                                }
                            }
                        }

                        // Tier-1 overload shedding: when BOTH VoxLock & GTCRN are active and exceed budget,
                        // temporarily bypass post-VoxLock GTCRN first (saves ~4-6 ms/32ms while preserving voice isolation).
                        if (ranPostGtcrn)
                        {
                            bool gtcrnQueueBackup = rms >= ActiveAudioRmsThreshold && queuedIn >= DspBlockSamples * 3;
                            if (blockMs > 28.5 || gtcrnQueueBackup)
                            {
                                _consecutiveGtcrnOverbudgetBlocks++;
                                if (_consecutiveGtcrnOverbudgetBlocks >= 3 || gtcrnQueueBackup)
                                {
                                    _consecutiveGtcrnOverbudgetBlocks = 0;
                                    _gtcrnOverloadBypassBlocksRemaining = OverloadGtcrnBypassBlocks;
                                    lock (_dspLock)
                                    {
                                        if (!_gtcrnStateClean)
                                        {
                                            _gtcrnStage?.ResetState();
                                            _gtcrnStateClean = true;
                                        }
                                    }
                                    _dspFadeInRemaining = DspCrossfadeSamples;
                                }
                            }
                            else
                            {
                                _consecutiveGtcrnOverbudgetBlocks = 0;
                            }
                        }
                        else
                        {
                            // Tier-2 overload shedding: even without post-GTCRN, VoxLock exceeded 32 ms budget.
                            bool voxQueueBackup = rms >= ActiveAudioRmsThreshold && queuedIn >= DspBlockSamples * 4;
                            if (blockMs > 32.5 || voxQueueBackup)
                            {
                                _consecutiveVoxOverbudgetBlocks++;
                                if (_consecutiveVoxOverbudgetBlocks >= 3 || voxQueueBackup)
                                {
                                    _consecutiveVoxOverbudgetBlocks = 0;
                                    _voxOverloadBypassBlocksRemaining = OverloadVoxBypassBlocks;
                                    _voxOverloadRecoveryPending = true;
                                    lock (_dspLock)
                                    {
                                        if (!_voxBuffersClean)
                                        {
                                            _voxLockStage?.SoftResetStreamingBuffers();
                                            _voxBuffersClean = true;
                                        }
                                    }
                                    _dspFadeInRemaining = DspCrossfadeSamples;
                                }
                            }
                            else
                            {
                                _consecutiveVoxOverbudgetBlocks = 0;
                            }
                        }
                    }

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

                MaybeUnloadIdleOrDisabledStages();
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

    private void MaybeUnloadIdleOrDisabledStages()
    {
        if (_disposed || _stopRequested)
        {
            return;
        }

        long now = Stopwatch.GetTimestamp();
        if (now - _lastIdleCheckTick < Stopwatch.Frequency)
        {
            return;
        }
        _lastIdleCheckTick = now;

        bool muted = IsMuted;
        long mutedSince = Interlocked.Read(ref _mutedSinceTick);
        long lastActive = Interlocked.Read(ref _lastActiveDspTick);
        bool longIdleOrMuted = (muted && mutedSince > 0 && now - mutedSince >= IdleSessionUnloadTicks) ||
                               (now - lastActive >= IdleSessionUnloadTicks);

        // 1. Dispose VAD / GTCRN sessions if explicitly disabled for >= 25s
        SileroVadStage? vadToDispose = null;
        GtcrnDenoiserStage? gtcrnToDispose = null;
        VoxLockOnnxBackend? voxToUnload = null;

        long vadOffSince = Interlocked.Read(ref _vadDisabledSinceTick);
        long gtcrnOffSince = Interlocked.Read(ref _gtcrnDisabledSinceTick);
        long voxOffSince = Interlocked.Read(ref _voxDisabledSinceTick);

        lock (_dspLock)
        {
            if (_disposed)
            {
                return;
            }

            if (!VadEnabled && _vadStage is not null &&
                vadOffSince > 0 && now - vadOffSince >= DisabledStageDisposeTicks)
            {
                vadToDispose = _vadStage;
                _vadStage = null;
            }

            if (!GtcrnEnabled && _gtcrnStage is not null &&
                gtcrnOffSince > 0 && now - gtcrnOffSince >= DisabledStageDisposeTicks)
            {
                gtcrnToDispose = _gtcrnStage;
                _gtcrnStage = null;
                _gtcrnStateClean = true;
            }

            bool shouldUnloadVox = _voxLockStage is { IsInitialized: true, IsSessionLoaded: true } &&
                                   !IsEnrolling &&
                                   Volatile.Read(ref _voxReloadInFlight) == 0 &&
                                   ((!VoxLockEnabled && voxOffSince > 0 && now - voxOffSince >= DisabledVoxUnloadTicks) ||
                                    longIdleOrMuted);
            if (shouldUnloadVox)
            {
                voxToUnload = _voxLockStage;
            }
        }

        if (vadToDispose is not null || gtcrnToDispose is not null)
        {
            OnnxSessionFactory.BeginTrackedOrtActivity();
            _ = Task.Run(() =>
            {
                try
                {
                    try { vadToDispose?.Dispose(); } catch { }
                    try { gtcrnToDispose?.Dispose(); } catch { }
                }
                finally
                {
                    OnnxSessionFactory.EndTrackedOrtActivity();
                }
            });
        }

        if (voxToUnload is not null && Interlocked.CompareExchange(ref _idleUnloadInFlight, 1, 0) == 0)
        {
            OnnxSessionFactory.BeginTrackedOrtActivity();
            _ = Task.Run(async () =>
            {
                bool gateAcquired = false;
                try
                {
                    gateAcquired = await _enrollGate.WaitAsync(500).ConfigureAwait(false);
                    if (!gateAcquired || _disposed || IsEnrolling)
                    {
                        return;
                    }

                    long checkNow = Stopwatch.GetTimestamp();
                    long checkMutedSince = Interlocked.Read(ref _mutedSinceTick);
                    long checkLastActive = Interlocked.Read(ref _lastActiveDspTick);
                    long checkVoxOff = Interlocked.Read(ref _voxDisabledSinceTick);
                    bool stillIdleOrDisabled =
                        (!VoxLockEnabled && checkVoxOff > 0 && checkNow - checkVoxOff >= DisabledVoxUnloadTicks) ||
                        (IsMuted && checkMutedSince > 0 && checkNow - checkMutedSince >= IdleSessionUnloadTicks) ||
                        (checkNow - checkLastActive >= IdleSessionUnloadTicks);

                    if (!stillIdleOrDisabled)
                    {
                        return;
                    }

                    bool stillCurrent;
                    lock (_dspLock)
                    {
                        stillCurrent = !_disposed && ReferenceEquals(_voxLockStage, voxToUnload);
                    }

                    if (stillCurrent)
                    {
                        voxToUnload.UnloadSessionKeepProfile();
                        lock (_dspLock)
                        {
                            if (!_disposed && ReferenceEquals(_voxLockStage, voxToUnload) && !voxToUnload.IsSessionLoaded)
                            {
                                UpdateCpuVoxTrackRegistrationLocked(false);
                            }
                        }
                    }
                }
                catch
                {
                    // Best-effort idle unload.
                }
                finally
                {
                    if (gateAcquired)
                    {
                        try { _enrollGate.Release(); } catch { }
                    }
                    Interlocked.Exchange(ref _idleUnloadInFlight, 0);
                    OnnxSessionFactory.EndTrackedOrtActivity();
                }
            });
        }
    }

    internal bool IsVoxLockSessionLoadedForTest =>
        _voxLockStage is { IsInitialized: true, IsSessionLoaded: true };

    internal static int ActiveCpuVoxTrackCountForTest =>
        Volatile.Read(ref s_activeCpuVoxTracks);

    internal int AdaptivePlaybackCushionMsForTest =>
        Volatile.Read(ref _adaptivePlaybackCushionMs);

    internal long PlaybackUnderrunCountForTest =>
        Interlocked.Read(ref _playbackUnderrunCount);

    internal void ForceIdleUnloadNowForSelfTest()
    {
        Interlocked.Exchange(ref _lastActiveDspTick, Stopwatch.GetTimestamp() - IdleSessionUnloadTicks - Stopwatch.Frequency);
        _lastIdleCheckTick = 0;
        MaybeUnloadIdleOrDisabledStages();
    }

    private void TriggerReloadVoxLockSessionAsync(VoxLockOnnxBackend stage)
    {
        if (_disposed ||
            stage.IsSessionLoaded ||
            Stopwatch.GetTimestamp() < Interlocked.Read(ref _voxRetryAfterTick) ||
            Interlocked.CompareExchange(ref _voxReloadInFlight, 1, 0) != 0)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(async () =>
        {
            bool gateAcquired = false;
            try
            {
                gateAcquired = await _enrollGate.WaitAsync(2000).ConfigureAwait(false);
                if (!gateAcquired || _disposed)
                {
                    return;
                }

                bool stillCurrent;
                lock (_dspLock)
                {
                    stillCurrent = !_disposed && ReferenceEquals(_voxLockStage, stage);
                }

                if (stillCurrent && !stage.IsSessionLoaded)
                {
                    stage.EnsureSessionLoaded();
                    lock (_dspLock)
                    {
                        if (!_disposed && ReferenceEquals(_voxLockStage, stage) && stage.IsSessionLoaded)
                        {
                            UpdateCpuVoxTrackRegistrationLocked(_voxStageBackend == ComputeBackend.Cpu);
                        }
                    }
                    Interlocked.Exchange(ref _lastActiveDspTick, Stopwatch.GetTimestamp());
                }
            }
            catch
            {
                Interlocked.Exchange(ref _voxRetryAfterTick, Stopwatch.GetTimestamp() + StageInitBackoffTicks);
            }
            finally
            {
                if (gateAcquired)
                {
                    try { _enrollGate.Release(); } catch { }
                }
                Interlocked.Exchange(ref _voxReloadInFlight, 0);
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
    }

    private void ResetOverloadSheddingState()
    {
        _consecutiveGtcrnOverbudgetBlocks = 0;
        _gtcrnOverloadBypassBlocksRemaining = 0;
        _gtcrnOverloadRecoveryFadePending = false;
        _consecutiveVoxOverbudgetBlocks = 0;
        _voxOverloadBypassBlocksRemaining = 0;
        _voxOverloadRecoveryPending = false;
    }

    private void UpdateCpuVoxTrackRegistrationLocked(bool isActiveCpuTrack)
    {
        if (_countedAsCpuVoxTrack == isActiveCpuTrack)
        {
            return;
        }
        _countedAsCpuVoxTrack = isActiveCpuTrack;
        if (isActiveCpuTrack)
        {
            Interlocked.Increment(ref s_activeCpuVoxTracks);
        }
        else
        {
            Interlocked.Decrement(ref s_activeCpuVoxTracks);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ProcessSingle512Block(
        ReadOnlySpan<float> input512,
        Span<float> output512,
        float inputRms,
        out bool ranNeuralVox,
        out bool ranPostGtcrn)
    {
        ranNeuralVox = false;
        ranPostGtcrn = false;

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
        // Only create VoxLock initially here; do NOT reload an intentionally idle-unloaded session on silent/VAD-gated frames.
        if (voxOn) TriggerEnsureVoxLockStageAsync(allowReloadUnloaded: false);

        if (!vadOn && !gtcrnOn && !voxOn)
        {
            if (_prevGtcrnOn || _prevVoxOn || _wasVadGated || _wasDigitalSilenceBypassed)
            {
                _dspFadeInRemaining = DspCrossfadeSamples;
            }
            _vadSpeechActive = false;
            _wasVadGated = false;
            _wasDigitalSilenceBypassed = false;
            _hasPreRoll = false;
            _prevGtcrnOn = false;
            _prevVoxOn = false;
            _prevVoxRunning = false;
            _consecutiveSilenceBlocks = 0;
            _consecutiveDigitalSilenceBlocks = 0;
            ResetOverloadSheddingState();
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

            bool voxEngaged = voxOn && IsVoiceprintEnrolled && _voxLockStage is { IsInitialized: true, HasEnrolledVoiceprint: true };
            bool voxOverloadBypass = voxEngaged && _voxLockStage!.IsSessionLoaded && _voxOverloadBypassBlocksRemaining > 0;
            bool voxRunning = voxEngaged && !voxOverloadBypass && _voxLockStage!.IsSessionLoaded;

            if (_prevGtcrnOn != gtcrnOn)
            {
                _prevGtcrnOn = gtcrnOn;
                _gtcrnOverloadBypassBlocksRemaining = 0;
                _gtcrnOverloadRecoveryFadePending = false;
                _consecutiveGtcrnOverbudgetBlocks = 0;
                _gtcrnStage?.ResetState();
                _gtcrnStateClean = true;
                _dspFadeInRemaining = DspCrossfadeSamples;
            }

            if (_prevVoxOn != voxOn)
            {
                _prevVoxOn = voxOn;
                ResetOverloadSheddingState();
                _voxLockStage?.ResetState();
                _svGate?.ResetStreamState();
                _voxBuffersClean = true;
                _voxLstmClean = true;
                _consecutiveSilenceBlocks = 0;
                _dspFadeInRemaining = DspCrossfadeSamples;
            }

            if (_prevVoxRunning != voxRunning)
            {
                _prevVoxRunning = voxRunning;
                if (!_gtcrnStateClean)
                {
                    _gtcrnStage?.ResetState();
                    _gtcrnStateClean = true;
                }
                if (voxRunning && _voxOverloadRecoveryPending && _hasPreRoll && _voxLockStage is { IsSessionLoaded: true })
                {
                    _voxLockStage.PrimeOverlapHistory(_preRoll512.AsSpan(DspBlockSamples - 384, 384));
                    _voxOverloadRecoveryPending = false;
                    _hasPreRoll = false;
                }
                _dspFadeInRemaining = DspCrossfadeSamples;
            }

            // Fast-path digital silence bypass when Silero-VAD is disabled (VoiceComm default):
            // after 512 ms of pure digital silence (< -72 dBFS), skip heavy VoxLock + GTCRN inference on idle tracks
            // so silent participants burn 0% CPU instead of contending with active speakers for 25 seconds.
            if (!vadOn)
            {
                if (inputRms < DigitalSilenceBypassRmsThreshold)
                {
                    _consecutiveDigitalSilenceBlocks++;
                    if (_consecutiveDigitalSilenceBlocks >= DigitalSilenceBypassHoldBlocks)
                    {
                        _svGate?.NotifySilenceHop(DspBlockSamples);
                        _consecutiveSilenceBlocks++;
                        ResetOverloadSheddingState();
                        if (!_wasDigitalSilenceBypassed)
                        {
                            _wasDigitalSilenceBypassed = true;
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
                        }
                        else
                        {
                            output512.Clear();
                        }

                        if (!_voxBuffersClean)
                        {
                            _voxLockStage?.SoftResetStreamingBuffers();
                            _voxBuffersClean = true;
                        }
                        if (!_voxLstmClean && _consecutiveSilenceBlocks >= VoxLockLstmResetThresholdBlocks)
                        {
                            _voxLockStage?.ResetState();
                            _voxBuffersClean = true;
                            _voxLstmClean = true;
                        }
                        if (!_gtcrnStateClean)
                        {
                            _gtcrnStage?.ResetState();
                            _gtcrnStateClean = true;
                        }

                        input512.CopyTo(_preRoll512);
                        _hasPreRoll = true;
                        return;
                    }
                }
                else
                {
                    _consecutiveDigitalSilenceBlocks = 0;
                    if (_wasDigitalSilenceBypassed)
                    {
                        _wasDigitalSilenceBypassed = false;
                        _lastDspSample16k = 0f;
                        _dspFadeInRemaining = DspCrossfadeSamples;
                        if (voxRunning && _hasPreRoll && _voxLockStage is { IsSessionLoaded: true })
                        {
                            _voxLockStage.PrimeOverlapHistory(_preRoll512.AsSpan(DspBlockSamples - 384, 384));
                        }
                        _hasPreRoll = false;
                    }
                }
            }
            else
            {
                _consecutiveDigitalSilenceBlocks = 0;
                _wasDigitalSilenceBypassed = false;
            }

            // When VoxLock is engaged, keep raw 16 kHz audio into Silero-VAD & VoxLock and run GTCRN post-VoxLock
            // (never share a single GTCRN instance between pre-VAD and post-VoxLock).
            // Only use pre-VAD GTCRN when VoxLock is not engaged.
            bool gtcrnReady = gtcrnOn && _gtcrnStage is { IsInitialized: true };
            bool ranGtcrnPre = false;
            if (!voxEngaged && gtcrnReady && (!vadOn || !_wasVadGated || _useGtcrnPreVad))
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
                float openThreshold = VadThreshold;
                float keepThreshold = MathF.Min(openThreshold, MathF.Max(0.15f, openThreshold * 0.5f));
                bool vadTriggered = _vadSpeechActive
                    ? _vadStage.LastSpeechProbability >= keepThreshold
                    : _vadStage.LastSpeechProbability >= openThreshold;
                if (vadTriggered)
                {
                    _hangoverRemaining = VadHangoverBlocks;
                    _consecutiveSilenceBlocks = 0;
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
                _vadSpeechActive = isSpeech;
            }
            else
            {
                _vadSpeechActive = false;
                _consecutiveSilenceBlocks = 0;
            }

            if (vadOn && !isSpeech)
            {
                _svGate?.NotifySilenceHop(DspBlockSamples);
                _consecutiveSilenceBlocks++;
                ResetOverloadSheddingState();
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
                }
                else
                {
                    output512.Clear();
                }

                // Short silence: soft-reset STFT/OLA buffers only (keeps VoxLock LSTM memory warm).
                // Long silence (>= 4.0 s): full ResetState().
                if (!_voxBuffersClean)
                {
                    _voxLockStage?.SoftResetStreamingBuffers();
                    _voxBuffersClean = true;
                }
                if (!_voxLstmClean && _consecutiveSilenceBlocks >= VoxLockLstmResetThresholdBlocks)
                {
                    _voxLockStage?.ResetState();
                    _voxBuffersClean = true;
                    _voxLstmClean = true;
                }

                if ((voxEngaged || !_useGtcrnPreVad) && !_gtcrnStateClean)
                {
                    _gtcrnStage?.ResetState();
                    _gtcrnStateClean = true;
                }

                input512.CopyTo(_preRoll512);
                _hasPreRoll = true;
                return;
            }

            if (_wasVadGated)
            {
                _wasVadGated = false;
                _lastDspSample16k = 0f;
                _dspFadeInRemaining = DspCrossfadeSamples;

                if (voxRunning && _hasPreRoll &&
                    _voxLockStage is { IsSessionLoaded: true })
                {
                    _voxLockStage.PrimeOverlapHistory(_preRoll512.AsSpan(DspBlockSamples - 384, 384));
                }
                _hasPreRoll = false;
            }

            if (voxEngaged)
            {
                bool svGateOn = Volatile.Read(ref _svGateEnabled);
                if (_svGate is not null)
                {
                    _svGate.IsEnabled = svGateOn;
                }
                else if (svGateOn)
                {
                    TriggerEnsureSvGateProfileAsync();
                }

                if (voxOverloadBypass)
                {
                    // Tier-2 overload fallback: keep audio fluid via GTCRN + SV Gate while rolling pre-roll for clickless resume.
                    _voxOverloadBypassBlocksRemaining--;
                    input512.CopyTo(_preRoll512);
                    _hasPreRoll = true;

                    _blockWork.AsSpan().CopyTo(output512);
                    if (gtcrnReady)
                    {
                        _gtcrnStage!.ProcessFrame(output512.Slice(0, GtcrnHopSamples), output512.Slice(0, GtcrnHopSamples));
                        _gtcrnStage.ProcessFrame(output512.Slice(GtcrnHopSamples, GtcrnHopSamples), output512.Slice(GtcrnHopSamples, GtcrnHopSamples));
                        _gtcrnStateClean = false;
                    }
                    if (_svGate is not null &&
                        ((_svGate.IsEnabled && _svGate.HasProfile) || _svGate.NeedsGainRampToUnity))
                    {
                        _svGate.PushAndApplyGate(output512, vadSpeechActive: true, out _);
                    }
                }
                else
                {
                    // Stage 1: VoxLock FIRST on raw 16 kHz input.
                    if (_voxLockStage!.IsSessionLoaded)
                    {
                        _voxLockStage.ProcessFrame(_blockWork, output512);
                        _voxBuffersClean = false;
                        _voxLstmClean = false;
                        ranNeuralVox = true;

                        if (_svGate is not null &&
                            ((_svGate.IsEnabled && _svGate.HasProfile) || _svGate.NeedsGainRampToUnity))
                        {
                            _svGate.PushAndApplyGate(_blockWork, output512, vadSpeechActive: true, out bool resetLstm);
                            if (resetLstm)
                            {
                                _voxLockStage.ResetRecurrentStateOnly();
                            }
                        }
                    }
                    else
                    {
                        ResetOverloadSheddingState();
                        if (inputRms > ActiveAudioRmsThreshold)
                        {
                            TriggerReloadVoxLockSessionAsync(_voxLockStage);
                        }
                        if (_svGate is { IsGateSuppressing: true })
                        {
                            output512.Clear();
                        }
                        else
                        {
                            _blockWork.AsSpan().CopyTo(output512);
                        }
                    }

                    // Stage 2: Post-VoxLock GTCRN cleanup (automatically shed first under Tier-1 CPU overload).
                    if (gtcrnReady)
                    {
                        if (_gtcrnOverloadBypassBlocksRemaining > 0)
                        {
                            _gtcrnOverloadBypassBlocksRemaining--;
                            if (_gtcrnOverloadBypassBlocksRemaining == 0)
                            {
                                // Defer crossfade to the NEXT block when GTCRN actually re-engages (avoids consuming it early here).
                                _gtcrnOverloadRecoveryFadePending = true;
                            }
                        }
                        else
                        {
                            if (_gtcrnOverloadRecoveryFadePending)
                            {
                                _gtcrnOverloadRecoveryFadePending = false;
                                _dspFadeInRemaining = DspCrossfadeSamples;
                            }
                            _gtcrnStage!.ProcessFrame(output512.Slice(0, GtcrnHopSamples), output512.Slice(0, GtcrnHopSamples));
                            _gtcrnStage.ProcessFrame(output512.Slice(GtcrnHopSamples, GtcrnHopSamples), output512.Slice(GtcrnHopSamples, GtcrnHopSamples));
                            _gtcrnStateClean = false;
                            ranPostGtcrn = true;
                        }
                    }
                }
            }
            else
            {
                if (gtcrnReady && !ranGtcrnPre)
                {
                    _gtcrnStage!.ProcessFrame(_blockWork.AsSpan(0, GtcrnHopSamples), _blockWork.AsSpan(0, GtcrnHopSamples));
                    _gtcrnStage.ProcessFrame(_blockWork.AsSpan(GtcrnHopSamples, GtcrnHopSamples), _blockWork.AsSpan(GtcrnHopSamples, GtcrnHopSamples));
                    _gtcrnStateClean = false;
                }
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
        if (_disposed ||
            _vadStage is { IsInitialized: true } ||
            Stopwatch.GetTimestamp() < Interlocked.Read(ref _vadRetryAfterTick) ||
            Interlocked.CompareExchange(ref _vadInitInFlight, 1, 0) != 0)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed) return;
                var stage = new SileroVadStage();
                stage.Initialize(new AudioStageOptions(
                    ModelsRootDirectory: _modelsRootDirectory,
                    Backend: ComputeBackend.Cpu,
                    AutoLoadDefaultVoiceprint: false,
                    ElevateOrtThreadPriority: false));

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
                Interlocked.Exchange(ref _vadRetryAfterTick, Stopwatch.GetTimestamp() + StageInitBackoffTicks);
            }
            finally
            {
                Interlocked.Exchange(ref _vadInitInFlight, 0);
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
    }

    private void TriggerEnsureGtcrnStageAsync()
    {
        if (_disposed ||
            _gtcrnStage is { IsInitialized: true } ||
            Stopwatch.GetTimestamp() < Interlocked.Read(ref _gtcrnRetryAfterTick) ||
            Interlocked.CompareExchange(ref _gtcrnInitInFlight, 1, 0) != 0)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed) return;
                var stage = new GtcrnDenoiserStage();
                stage.Initialize(new AudioStageOptions(
                    ModelsRootDirectory: _modelsRootDirectory,
                    Backend: ComputeBackend.Cpu,
                    AutoLoadDefaultVoiceprint: false,
                    ElevateOrtThreadPriority: false));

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
                Interlocked.Exchange(ref _gtcrnRetryAfterTick, Stopwatch.GetTimestamp() + StageInitBackoffTicks);
            }
            finally
            {
                Interlocked.Exchange(ref _gtcrnInitInFlight, 0);
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
    }

    private void TriggerEnsureVoxLockStageAsync(bool allowReloadUnloaded = false)
    {
        if (_disposed)
        {
            return;
        }

        VoxLockOnnxBackend? existing;
        lock (_dspLock)
        {
            existing = _voxLockStage;
        }

        if (existing is { IsInitialized: true })
        {
            if (allowReloadUnloaded && !existing.IsSessionLoaded)
            {
                TriggerReloadVoxLockSessionAsync(existing);
            }
            return;
        }

        if (Volatile.Read(ref _voxInitInFlight) != 0 ||
            Stopwatch.GetTimestamp() < Interlocked.Read(ref _voxRetryAfterTick))
        {
            return;
        }

        _ = EnsureVoxLockStageInitializedAsync();
    }

    private Task<VoxLockOnnxBackend?> EnsureVoxLockStageInitializedAsync()
    {
        lock (_voxInitTaskLock)
        {
            if (_voxInitTask is not null)
            {
                return _voxInitTask;
            }

            lock (_dspLock)
            {
                if (_disposed)
                {
                    return Task.FromResult<VoxLockOnnxBackend?>(null);
                }
                if (_voxLockStage is { IsInitialized: true })
                {
                    return Task.FromResult<VoxLockOnnxBackend?>(_voxLockStage);
                }
            }

            if (Stopwatch.GetTimestamp() < Interlocked.Read(ref _voxRetryAfterTick) ||
                Interlocked.CompareExchange(ref _voxInitInFlight, 1, 0) != 0)
            {
                return Task.FromResult<VoxLockOnnxBackend?>(_voxLockStage);
            }

            OnnxSessionFactory.BeginTrackedOrtActivity();
            Task<VoxLockOnnxBackend?> task = Task.Run<VoxLockOnnxBackend?>(() =>
            {
                try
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
                        UpdateCpuVoxTrackRegistrationLocked(backend == ComputeBackend.Cpu);
                        _svGate?.ResetStreamState();
                        return created;
                    }
                }
                catch
                {
                    Interlocked.Exchange(ref _voxRetryAfterTick, Stopwatch.GetTimestamp() + StageInitBackoffTicks);
                    return null;
                }
                finally
                {
                    Interlocked.Exchange(ref _voxInitInFlight, 0);
                    lock (_voxInitTaskLock)
                    {
                        _voxInitTask = null;
                    }
                    OnnxSessionFactory.EndTrackedOrtActivity();
                }
            });

            _voxInitTask = task;
            return task;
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
        // VoxLock BSRNN operates on 32 frequency bands: power-of-2 CPU intra-op threads avoid 3-thread 11/11/10 straggler
        // imbalance (cuts single-track VoxLock+GTCRN p95 latency from ~34 ms to ~19 ms), while scaling down to 2 threads
        // when >= 2 other CPU VoiceComm tracks are already active so multi-speaker rooms do not oversubscribe cores.
        int activeOtherCpuTracks = Math.Max(0, Volatile.Read(ref s_activeCpuVoxTracks) - (_countedAsCpuVoxTrack ? 1 : 0));
        int commCpuThreads = backend == ComputeBackend.Cpu
            ? (Environment.ProcessorCount >= 8 && activeOtherCpuTracks < 2 ? 4 : 2)
            : 0;
        var stage = new VoxLockOnnxBackend();
        stage.Initialize(new AudioStageOptions(
            ModelsRootDirectory: _modelsRootDirectory,
            Backend: backend,
            VoxLockVariant: variant,
            VoxLockHopsPerChunk: 4,
            OrtIntraOpThreads: commCpuThreads,
            AutoLoadDefaultVoiceprint: false,
            AllowOrtIntraOpSpinning: false,
            ElevateOrtThreadPriority: false));
        return stage;
    }

    private void AppendRolling16k(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
        {
            return;
        }

        if (samples.Length >= RollingCapacity16kSamples)
        {
            samples = samples.Slice(samples.Length - RollingCapacity16kSamples);
        }

        bool isSpeech = ComputeRms(samples) > RecordSpeechRmsThreshold;

        lock (_rollingLock)
        {
            int first = Math.Min(samples.Length, RollingCapacity16kSamples - _rollingWritePos);
            samples.Slice(0, first).CopyTo(_rolling16kBuffer.AsSpan(_rollingWritePos, first));
            int remaining = samples.Length - first;
            if (remaining > 0)
            {
                samples.Slice(first, remaining).CopyTo(_rolling16kBuffer.AsSpan(0, remaining));
            }
            _rollingWritePos = (_rollingWritePos + samples.Length) % RollingCapacity16kSamples;
            _rollingCount = Math.Min(RollingCapacity16kSamples, _rollingCount + samples.Length);

            _rollingSpeechSegments.Enqueue((samples.Length, isSpeech));
            _rollingQueuedSamples += samples.Length;
            long speechCount = Interlocked.Read(ref _activeSpeechSamples16k);
            if (isSpeech)
            {
                speechCount += samples.Length;
            }

            while (_rollingQueuedSamples > RollingCapacity16kSamples && _rollingSpeechSegments.Count > 0)
            {
                (int oldLen, bool oldSpeech) = _rollingSpeechSegments.Peek();
                int excess = _rollingQueuedSamples - RollingCapacity16kSamples;
                if (oldLen <= excess)
                {
                    _rollingSpeechSegments.Dequeue();
                    _rollingQueuedSamples -= oldLen;
                    if (oldSpeech)
                    {
                        speechCount = Math.Max(0, speechCount - oldLen);
                    }
                }
                else
                {
                    // Trim whole oldest segment when close to boundary; keeps Queue allocation-free.
                    _rollingSpeechSegments.Dequeue();
                    _rollingQueuedSamples -= oldLen;
                    if (oldSpeech)
                    {
                        speechCount = Math.Max(0, speechCount - oldLen);
                    }
                    break;
                }
            }

            Interlocked.Exchange(ref _activeSpeechSamples16k, speechCount);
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
            if (float.IsFinite(s))
            {
                sumSq += s * s;
            }
        }

        return MathF.Sqrt((float)(sumSq / samples.Length));
    }

    private SpeakerVerificationProfile? TryBuildSvProfile(ReadOnlySpan<float> mono16kSamples, int expectedEpoch, bool ensureEmbedder = false)
    {
        if (_disposed ||
            _sharedSvEmbedder is null ||
            Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
        {
            return null;
        }

        if (!_sharedSvEmbedder.IsInitialized)
        {
            if (!ensureEmbedder || _ensureSvEmbedderInitialized is null || !_ensureSvEmbedderInitialized())
            {
                return null;
            }
        }

        if (_disposed ||
            !_sharedSvEmbedder.IsInitialized ||
            Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
        {
            return null;
        }

        try
        {
            return _sharedSvEmbedder.BuildProfile(mono16kSamples);
        }
        catch
        {
            return null;
        }
    }

    private void TriggerEnsureSvGateProfileAsync()
    {
        if (_disposed ||
            _sharedSvEmbedder is null ||
            !Volatile.Read(ref _svGateEnabled) ||
            Stopwatch.GetTimestamp() < Interlocked.Read(ref _svRetryAfterTick) ||
            Interlocked.CompareExchange(ref _svInitInFlight, 1, 0) != 0)
        {
            return;
        }

        lock (_dspLock)
        {
            if (_svGate is { HasProfile: true })
            {
                Interlocked.Exchange(ref _svInitInFlight, 0);
                return;
            }
        }

        int expectedEpoch = Volatile.Read(ref _voiceprintEpoch);
        VoiceCommPlatform? platform = Platform;
        string speakerId = SpeakerId;
        string speakerName = DisplayName;

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed ||
                    !Volatile.Read(ref _svGateEnabled) ||
                    Volatile.Read(ref _voiceprintEpoch) != expectedEpoch)
                {
                    return;
                }

                float[]? samples;
                lock (_dspLock)
                {
                    if (_svGate is { HasProfile: true })
                    {
                        return;
                    }
                    samples = _pendingSvSamples16k;
                }

                if ((samples is null || samples.Length < DspSampleRate) &&
                    SpeakerVoiceprintStore.TryLoadVoiceprint16k(platform, speakerId, speakerName, out float[] diskSamples))
                {
                    samples = diskSamples;
                }

                if (samples is null || samples.Length < DspSampleRate)
                {
                    return;
                }

                SpeakerVerificationProfile? svProfile = TryBuildSvProfile(samples, expectedEpoch, ensureEmbedder: true);
                if (svProfile is null)
                {
                    Interlocked.Exchange(ref _svRetryAfterTick, Stopwatch.GetTimestamp() + StageInitBackoffTicks);
                    return;
                }

                lock (_dspLock)
                {
                    if (!_disposed && Volatile.Read(ref _voiceprintEpoch) == expectedEpoch)
                    {
                        ApplySvProfileLocked(svProfile);
                        _pendingSvSamples16k = null;
                    }
                }
            }
            catch
            {
                Interlocked.Exchange(ref _svRetryAfterTick, Stopwatch.GetTimestamp() + StageInitBackoffTicks);
            }
            finally
            {
                Interlocked.Exchange(ref _svInitInFlight, 0);
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
    }

    private void ApplySvProfileLocked(SpeakerVerificationProfile? svProfile)
    {
        if (svProfile is null || _sharedSvEmbedder is null || !_sharedSvEmbedder.IsInitialized)
        {
            SpeakerVerificationGate? oldSvGate = _svGate;
            _svGate = null;
            DisposeSvGateDeferred(oldSvGate);
            return;
        }

        _svGate ??= new SpeakerVerificationGate(_sharedSvEmbedder, $"VoicierVoice-CommSV-{TrackSlot}", ThreadPriority.Normal);
        _svGate.IsEnabled = Volatile.Read(ref _svGateEnabled);
        _svGate.SetProfile(svProfile);
    }

    private static void DisposeSvGateDeferred(SpeakerVerificationGate? toDispose)
    {
        if (toDispose is null)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        _ = Task.Run(() =>
        {
            try
            {
                toDispose.Dispose();
            }
            catch
            {
            }
            finally
            {
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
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
        Interlocked.Increment(ref _voiceprintEpoch);
        try { _workSignal.Set(); } catch (ObjectDisposedException) { }
        if (_workerThread.IsAlive && !ReferenceEquals(Thread.CurrentThread, _workerThread))
        {
            _workerThread.Join(1200);
        }

        bool gateAcquired = false;
        try
        {
            gateAcquired = _enrollGate.Wait(1500);
        }
        catch
        {
        }

        try
        {
            lock (_dspLock)
            {
                _svGate?.Dispose();
                _svGate = null;
                _pendingSvSamples16k = null;
                _voxLockStage?.Dispose();
                _voxLockStage = null;
                UpdateCpuVoxTrackRegistrationLocked(false);
                _gtcrnStage?.Dispose();
                _gtcrnStage = null;
                _vadStage?.Dispose();
                _vadStage = null;
            }
        }
        finally
        {
            if (gateAcquired)
            {
                try { _enrollGate.Release(); } catch { }
                try { _enrollGate.Dispose(); } catch { }
            }
        }

        _workSignal.Dispose();
    }
}
