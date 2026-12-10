using System.IO;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;
using VoiceLockStudio.Services.Backends;
using VoiceLockStudio.Services.Localization;
using VoiceLockStudio.Services.System;

namespace VoiceLockStudio.Services;

/// <summary>
/// Central application orchestrator owning the ONNX stages, WASAPI audio pipeline,
/// voiceprint recorder/migrator, CPU affinity manager, and persisted settings.
/// </summary>
public sealed class VoiceLockController : IDisposable
{
    private readonly string _modelsRootDirectory;
    private readonly SemaphoreSlim _operationGate = new(1, 1);
    private readonly CancellationTokenSource _disposeCts = new();
    private readonly object _disposeTokenLock = new();
    private readonly object _idleUnloadLock = new();
    private readonly object _saveDebounceLock = new();
    private readonly object _monitorDispatchLock = new();
    private readonly object _svEmbedderInitLock = new();
    private bool _monitorDesiredEnabled;
    private bool _monitorDispatchRunning;

    private readonly SileroVadStage _vadStage = new();
    private readonly GtcrnDenoiserStage _gtcrnStage = new();
    private readonly VoxLockOnnxBackend _voxLockBackend = new();
    private readonly CampPlusEmbedder _svEmbedder = new();
    private volatile SpeakerVerificationGate? _svGate;
    private readonly AudioDeviceService _deviceService = new();
    private readonly CpuAffinityManager _affinityManager = new();
    private readonly VoiceprintRecorderService _recorderService;
    private readonly AudioPipelineEngine _pipelineEngine;

    private ModelManifest? _manifest;
    private AppSettings _settings;
    private CancellationTokenSource? _idleUnloadCts;
    private CancellationTokenSource? _pendingSaveCts;
    private volatile bool _hasPendingDebouncedSave;
    private volatile bool _isInitialized;
    private volatile bool _disposed;
    private volatile bool _allOrtTasksDrainedOnDispose = true;
    private int _activeBackgroundOrtTasks;
    private volatile string _activeProviderSummary = AppStrings.Current.FormatBackendBanner(ComputeBackend.Cpu);
    private volatile string? _providerFallbackWarning;
    private volatile bool _isCudaFallbackActive;

    public VoiceLockController(string? modelsRootDirectory = null)
    {
        _modelsRootDirectory = string.IsNullOrWhiteSpace(modelsRootDirectory)
            ? AppContext.BaseDirectory
            : modelsRootDirectory;

        _settings = AppSettings.Load();
        if (_settings.ComputeBackend == ComputeBackend.Cuda && HasFp16Model())
        {
            _settings.VoxLockVariant = VoxLockModelVariant.Fp16;
        }
        _recorderService = new VoiceprintRecorderService(_deviceService);
        _pipelineEngine = new AudioPipelineEngine(
            _deviceService,
            _affinityManager,
            _vadStage,
            _gtcrnStage,
            _voxLockBackend,
            preVadGtcrnFactory: CreateIsolatedPreVadGtcrnStage);

        _pipelineEngine.TelemetryUpdated += (_, snapshot) => TelemetryUpdated?.Invoke(this, snapshot);
        _pipelineEngine.PipelineFaulted += (_, ex) => PipelineFaulted?.Invoke(this, ex);
        _recorderService.RecordingProgress += (_, progress) => RecordingProgress?.Invoke(this, progress);
        _recorderService.PlaybackStopped += (_, _) => PlaybackStopped?.Invoke(this, EventArgs.Empty);
    }

    public AppSettings Settings => _settings;
    public ModelManifest? Manifest => _manifest;
    public CpuTopologyInfo CpuTopology => _affinityManager.GetTopology();
    public bool IsInitialized => _isInitialized;
    public bool IsPipelineRunning => _pipelineEngine.IsRunning;
    public bool AllOrtTasksDrainedOnDispose => _allOrtTasksDrainedOnDispose;
    public bool IsRecording => _recorderService.IsRecording;
    public bool IsPlayingSample => _recorderService.IsPlaying;
    public TelemetrySnapshot LatestTelemetry => _pipelineEngine.LatestTelemetry;
    public VoiceprintProfileInfo? CurrentVoiceprint => _voxLockBackend.CurrentVoiceprint;
    public bool HasEnrolledVoiceprint => _voxLockBackend.HasEnrolledVoiceprint;
    public CampPlusEmbedder SharedSvEmbedder => _svEmbedder;

    /// <summary>
    /// Thread-safely initializes the shared CPU CAM++ speaker embedder on demand so VoiceComm tracks
    /// can enable SV Gate independently even when the main microphone's SV Gate is disabled.
    /// </summary>
    public bool EnsureSharedSvEmbedderInitialized()
    {
        if (_disposed)
        {
            return false;
        }

        if (_svEmbedder.IsInitialized)
        {
            return true;
        }

        lock (_svEmbedderInitLock)
        {
            if (_disposed)
            {
                return false;
            }

            if (_svEmbedder.IsInitialized)
            {
                return true;
            }

            try
            {
                _svEmbedder.Initialize(_modelsRootDirectory, _manifest);
                return _svEmbedder.IsInitialized;
            }
            catch
            {
                return false;
            }
        }
    }

    public string ActiveProviderSummary
    {
        get => _activeProviderSummary;
        private set => _activeProviderSummary = value;
    }

    public string? ProviderFallbackWarning
    {
        get => _providerFallbackWarning;
        private set => _providerFallbackWarning = value;
    }

    public bool IsCudaFallbackActive
    {
        get => _isCudaFallbackActive;
        private set => _isCudaFallbackActive = value;
    }

    public string VadActiveProvider => _vadStage.ActiveProviderName;
    public string GtcrnActiveProvider => _gtcrnStage.ActiveProviderName;
    public string VoxLockActiveProvider => _voxLockBackend.ActiveProviderName;

    public event EventHandler<TelemetrySnapshot>? TelemetryUpdated;
    public event EventHandler<Exception>? PipelineFaulted;
    public event EventHandler<VoiceprintRecordingProgress>? RecordingProgress;
    public event EventHandler? PlaybackStopped;
    public event EventHandler? VoiceprintChanged;
    public event EventHandler? BackendStateChanged;

    private CancellationTokenSource CreateLinkedDisposeCts(CancellationToken externalToken)
    {
        lock (_disposeTokenLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return CancellationTokenSource.CreateLinkedTokenSource(externalToken, _disposeCts.Token);
        }
    }

    private bool TryCaptureDisposeToken(out CancellationToken token)
    {
        lock (_disposeTokenLock)
        {
            if (_disposed)
            {
                token = CancellationToken.None;
                return false;
            }

            token = _disposeCts.Token;
            return true;
        }
    }

    /// <summary>
    /// Loads the model manifest, initializes all DSP/ONNX stages, and silently auto-migrates
    /// any existing <c>user_raw_voice.wav</c> into the current model variant's binary cache.
    /// </summary>
    public async Task InitializeAsync(CancellationToken cancellationToken = default)
    {
        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;
        CancelScheduledIdleUnload();

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            if (_disposed || _isInitialized)
            {
                return;
            }

            await Task.Run(() =>
            {
                effectiveToken.ThrowIfCancellationRequested();
                _manifest ??= ModelManifest.LoadDefault(_modelsRootDirectory);
                InitializeStagesLocked();
                _pipelineEngine.ApplySettings(_settings);
                _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                _isInitialized = true;
            }, effectiveToken).ConfigureAwait(false);

            // Auto-migrate Golden Voiceprint silently on background thread if wav lives at custom or default path.
            await EnsureVoiceprintMigratedCoreAsync(forceRebuild: false, effectiveToken).ConfigureAwait(false);

            BackendStateChanged?.Invoke(this, EventArgs.Empty);
            VoiceprintChanged?.Invoke(this, EventArgs.Empty);

            if (!_settings.PipelineActive && !_pipelineEngine.IsRunning)
            {
                ScheduleIdleSessionUnload();
            }
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public IReadOnlyList<AudioDeviceInfo> GetCaptureDevices() => _deviceService.GetCaptureDevices();

    public IReadOnlyList<AudioDeviceInfo> GetRenderDevices() => _deviceService.GetRenderDevices();

    public async Task StartPipelineAsync(CancellationToken cancellationToken = default)
    {
        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;
        CancelScheduledIdleUnload();

        if (!_isInitialized)
        {
            await InitializeAsync(effectiveToken).ConfigureAwait(false);
        }

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            if (_disposed)
            {
                return;
            }

            CancelScheduledIdleUnload();
            if (_pipelineEngine.IsRunning)
            {
                if (!_settings.PipelineActive)
                {
                    _settings.PipelineActive = true;
                    _settings.Save();
                }
                return;
            }

            await Task.Run(() =>
            {
                effectiveToken.ThrowIfCancellationRequested();
                if (_settings.VoxLockEnabled)
                {
                    _voxLockBackend.EnsureSessionLoaded();
                }
                _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                _pipelineEngine.Start(_settings);
            }, effectiveToken).ConfigureAwait(false);

            _settings.PipelineActive = true;
            _settings.Save();
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public async Task StopPipelineAsync(CancellationToken cancellationToken = default)
    {
        if (_disposed)
        {
            return;
        }

        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            if (_disposed)
            {
                return;
            }

            if (_pipelineEngine.IsRunning)
            {
                await Task.Run(() => _pipelineEngine.Stop(), effectiveToken).ConfigureAwait(false);
            }

            if (_settings.PipelineActive)
            {
                _settings.PipelineActive = false;
                _settings.Save();
            }

            ScheduleIdleSessionUnload();
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public async Task TogglePipelineAsync(CancellationToken cancellationToken = default)
    {
        if (_pipelineEngine.IsRunning)
        {
            await StopPipelineAsync(cancellationToken).ConfigureAwait(false);
        }
        else
        {
            await StartPipelineAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    public async Task SetDevicesAsync(
        string? inputDeviceId,
        string? outputDeviceId,
        CancellationToken cancellationToken = default)
    {
        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;
        CancelScheduledIdleUnload();

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            if (_disposed)
            {
                return;
            }

            bool changed = !string.Equals(_settings.SelectedInputDeviceId, inputDeviceId, StringComparison.OrdinalIgnoreCase)
                || !string.Equals(_settings.SelectedOutputDeviceId, outputDeviceId, StringComparison.OrdinalIgnoreCase);

            _settings.SelectedInputDeviceId = inputDeviceId;
            _settings.SelectedOutputDeviceId = outputDeviceId;
            _settings.Save();

            if (changed && _pipelineEngine.IsRunning)
            {
                await Task.Run(() =>
                {
                    effectiveToken.ThrowIfCancellationRequested();
                    _pipelineEngine.Stop();
                    _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                    _pipelineEngine.Start(_settings);
                }, effectiveToken).ConfigureAwait(false);
            }
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public void UpdateMonitorLoopback(bool enabled)
    {
        if (_disposed)
        {
            return;
        }

        _settings.MonitorLoopbackEnabled = enabled;
        ScheduleDebouncedSave();

        bool shouldStartWorker = false;
        bool applyDirectly = false;
        lock (_monitorDispatchLock)
        {
            _monitorDesiredEnabled = enabled;
            if (_monitorDispatchRunning)
            {
                // Let the in-flight worker converge to the latest _monitorDesiredEnabled even if pipeline just stopped.
                return;
            }

            if (_pipelineEngine.IsRunning)
            {
                _monitorDispatchRunning = true;
                shouldStartWorker = true;
            }
            else
            {
                applyDirectly = true;
            }
        }

        if (applyDirectly)
        {
            _pipelineEngine.SetMonitorLoopback(enabled);
            return;
        }

        if (shouldStartWorker)
        {
            _ = Task.Run(() =>
            {
                while (true)
                {
                    bool target;
                    lock (_monitorDispatchLock)
                    {
                        if (_disposed)
                        {
                            _monitorDispatchRunning = false;
                            return;
                        }
                        target = _monitorDesiredEnabled;
                    }

                    try
                    {
                        _pipelineEngine.SetMonitorLoopback(target);
                    }
                    catch
                    {
                        // Best-effort monitor loopback toggle.
                    }

                    lock (_monitorDispatchLock)
                    {
                        if (_disposed || _monitorDesiredEnabled == target)
                        {
                            _monitorDispatchRunning = false;
                            return;
                        }
                    }
                }
            });
        }
    }

    public void UpdateStageFlags(bool vadEnabled, float vadThreshold, bool gtcrnEnabled, bool voxLockEnabled, bool? voxLockSvGateEnabled = null)
    {
        if (_disposed)
        {
            return;
        }

        float clampedThreshold = Math.Clamp(vadThreshold, 0.01f, 0.99f);
        _settings.VadEnabled = vadEnabled;
        _settings.VadThreshold = clampedThreshold;
        _settings.GtcrnEnabled = gtcrnEnabled;
        _settings.VoxLockEnabled = voxLockEnabled;
        if (voxLockSvGateEnabled.HasValue)
        {
            _settings.VoxLockSvGateEnabled = voxLockSvGateEnabled.Value;
        }

        ScheduleDebouncedSave();

        bool needVoxReload = voxLockEnabled && _isInitialized && !_voxLockBackend.IsSessionLoaded;
        bool needSvLazyInit = _settings.VoxLockSvGateEnabled && _isInitialized &&
                              (!_svEmbedder.IsInitialized || _svGate is null ||
                               (_svGate is { HasProfile: false } && ResolveExistingVoiceprintWavPath() is not null));

        if ((needVoxReload || needSvLazyInit) &&
            TryCaptureDisposeToken(out CancellationToken disposeToken))
        {
            if (needVoxReload)
            {
                CancelScheduledIdleUnload();
            }

            Interlocked.Increment(ref _activeBackgroundOrtTasks);
            _ = Task.Run(async () =>
            {
                bool acquired = false;
                try
                {
                    if (_disposed || disposeToken.IsCancellationRequested)
                    {
                        return;
                    }

                    await _operationGate.WaitAsync(disposeToken).ConfigureAwait(false);
                    acquired = true;

                    if (!_disposed && _isInitialized && _settings.VoxLockEnabled && !_voxLockBackend.IsSessionLoaded)
                    {
                        _voxLockBackend.EnsureSessionLoaded();
                    }

                    if (!_disposed && _isInitialized && _settings.VoxLockSvGateEnabled)
                    {
                        TryEnsureSvGateInitializedLocked();
                        if (_svGate is { HasProfile: false })
                        {
                            SyncSvProfileFromWav(ResolveExistingVoiceprintWavPath());
                        }
                    }
                }
                catch
                {
                    // Best-effort async reload; StartPipelineAsync or ProcessFrame will handle any error.
                }
                finally
                {
                    if (acquired)
                    {
                        ReleaseOperationGateSafe();
                    }
                    Interlocked.Decrement(ref _activeBackgroundOrtTasks);
                }
            }, CancellationToken.None);
        }

        _pipelineEngine.ApplySettings(_settings);
        _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
    }

    public void UpdateCpuAffinity(bool autoAffinityEnabled, ulong selectedCoreMask, ushort processorGroup = 0)
    {
        if (_disposed)
        {
            return;
        }

        _settings.AutoAffinityEnabled = autoAffinityEnabled;
        _settings.SelectedCoreMask = selectedCoreMask;
        _settings.SelectedProcessorGroup = processorGroup;
        ScheduleDebouncedSave();

        _pipelineEngine.UpdateCpuAffinity(autoAffinityEnabled, selectedCoreMask, processorGroup);
    }

    public void UpdateAppPreferences(
        AppLanguage language,
        AppThemePreference themePreference,
        bool minimizeToTrayEnabled,
        bool? launchOnStartupEnabled = null)
    {
        if (_disposed)
        {
            return;
        }

        _settings.Language = language;
        _settings.ThemePreference = themePreference;
        _settings.MinimizeToTrayEnabled = minimizeToTrayEnabled;
        if (launchOnStartupEnabled.HasValue)
        {
            _settings.LaunchOnStartupEnabled = launchOnStartupEnabled.Value;
        }
        ScheduleDebouncedSave();
    }

    /// <summary>
    /// Switches the ONNX compute backend (CPU/CUDA) and/or VoxLock model variant (INT8/INT8Full/FP16),
    /// cleanly pausing and resuming the audio pipeline if active and auto-migrating the voiceprint cache.
    /// </summary>
    public async Task SwitchComputeOrVariantAsync(
        ComputeBackend? backend = null,
        VoxLockModelVariant? variant = null,
        bool? lowLatencyMode = null,
        CancellationToken cancellationToken = default)
    {
        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;
        CancelScheduledIdleUnload();

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            if (_disposed)
            {
                return;
            }

            ComputeBackend targetBackend = backend ?? _settings.ComputeBackend;
            VoxLockModelVariant targetVariant = variant ?? _settings.VoxLockVariant;
            if (targetBackend == ComputeBackend.Cuda && HasFp16Model())
            {
                targetVariant = VoxLockModelVariant.Fp16;
            }
            bool targetLowLatency = lowLatencyMode ?? _settings.VoxLockLowLatencyMode;

            if (_isInitialized &&
                _settings.ComputeBackend == targetBackend &&
                _settings.VoxLockVariant == targetVariant &&
                _settings.VoxLockLowLatencyMode == targetLowLatency)
            {
                return;
            }

            ComputeBackend previousBackend = _settings.ComputeBackend;
            VoxLockModelVariant previousVariant = _settings.VoxLockVariant;
            bool previousLowLatency = _settings.VoxLockLowLatencyMode;

            bool wasRunning = _pipelineEngine.IsRunning;

            try
            {
                await Task.Run(() =>
                {
                    effectiveToken.ThrowIfCancellationRequested();
                    if (wasRunning)
                    {
                        _pipelineEngine.Stop();
                    }

                    _manifest ??= ModelManifest.LoadDefault(_modelsRootDirectory);
                    InitializeStagesLocked(targetBackend, targetVariant, targetLowLatency);

                    _settings.ComputeBackend = targetBackend;
                    _settings.VoxLockVariant = targetVariant;
                    _settings.VoxLockLowLatencyMode = targetLowLatency;

                    _pipelineEngine.SetStages(_vadStage, _gtcrnStage, _voxLockBackend);
                    _pipelineEngine.ApplySettings(_settings);
                    _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                    _isInitialized = true;
                }, effectiveToken).ConfigureAwait(false);
            }
            catch
            {
                // Attempt rollback to previous working stages so a failed variant/backend switch never bricks the controller.
                bool rolledBack = false;
                if (!_disposed && _manifest is not null)
                {
                    try
                    {
                        InitializeStagesLocked(previousBackend, previousVariant, previousLowLatency);
                        _pipelineEngine.SetStages(_vadStage, _gtcrnStage, _voxLockBackend);
                        _pipelineEngine.ApplySettings(_settings);
                        _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                        rolledBack = true;
                    }
                    catch
                    {
                        rolledBack = false;
                    }
                }

                _isInitialized = rolledBack;
                BackendStateChanged?.Invoke(this, EventArgs.Empty);
                throw;
            }

            _settings.TrySave();

            // Auto-migrate Golden Voiceprint for the newly selected variant on background thread.
            await EnsureVoiceprintMigratedCoreAsync(forceRebuild: false, effectiveToken).ConfigureAwait(false);

            if (wasRunning)
            {
                await Task.Run(() =>
                {
                    effectiveToken.ThrowIfCancellationRequested();
                    _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                    _pipelineEngine.Start(_settings);
                }, effectiveToken).ConfigureAwait(false);
            }

            BackendStateChanged?.Invoke(this, EventArgs.Empty);
            VoiceprintChanged?.Invoke(this, EventArgs.Empty);

            if (!wasRunning && !_settings.PipelineActive)
            {
                ScheduleIdleSessionUnload();
            }
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public async Task<VoiceprintProfileInfo?> RebuildVoiceprintCacheAsync(
        bool forceRebuild = true,
        CancellationToken cancellationToken = default)
    {
        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;
        CancelScheduledIdleUnload();

        if (!_isInitialized)
        {
            await InitializeAsync(effectiveToken).ConfigureAwait(false);
        }

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            if (_disposed)
            {
                return null;
            }

            CancelScheduledIdleUnload();
            VoiceprintProfileInfo? profile = await EnsureVoiceprintMigratedCoreAsync(forceRebuild, effectiveToken)
                .ConfigureAwait(false);
            VoiceprintChanged?.Invoke(this, EventArgs.Empty);
            if (!_pipelineEngine.IsRunning && !_settings.PipelineActive)
            {
                ScheduleIdleSessionUnload();
            }
            return profile;
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public async Task<VoiceprintProfileInfo> RecordAndEnrollVoiceprintAsync(
        double durationSeconds = 5.0,
        CancellationToken cancellationToken = default)
    {
        using CancellationTokenSource linkedCts = CreateLinkedDisposeCts(cancellationToken);
        CancellationToken effectiveToken = linkedCts.Token;
        CancelScheduledIdleUnload();

        if (!_isInitialized)
        {
            await InitializeAsync(effectiveToken).ConfigureAwait(false);
        }

        string wavPath = await _recorderService
            .RecordAsync(_settings.SelectedInputDeviceId, durationSeconds, effectiveToken)
            .ConfigureAwait(false);

        await _operationGate.WaitAsync(effectiveToken).ConfigureAwait(false);
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            CancelScheduledIdleUnload();
            VoiceprintProfileInfo profile = await Task.Run(() =>
            {
                effectiveToken.ThrowIfCancellationRequested();
                VoiceprintProfileInfo enrolled = _voxLockBackend.EnrollVoiceprint(wavPath);
                SyncSvProfileFromWav(enrolled.SourceWavPath, forceRebuild: true);
                _settings.VoiceprintWavPath = enrolled.SourceWavPath;
                _settings.Save();
                return enrolled;
            }, effectiveToken).ConfigureAwait(false);

            VoiceprintChanged?.Invoke(this, EventArgs.Empty);
            if (!_pipelineEngine.IsRunning && !_settings.PipelineActive)
            {
                ScheduleIdleSessionUnload();
            }
            return profile;
        }
        finally
        {
            ReleaseOperationGateSafe();
        }
    }

    public void StopVoiceprintRecording() => _recorderService.StopRecording();

    public void StartSamplePlayback()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string? wavPath = ResolveExistingVoiceprintWavPath();
        if (wavPath is null)
        {
            throw new FileNotFoundException("尚未录制任何参考声纹文件。", VoiceprintStorage.DefaultUserRawVoiceWavPath);
        }

        _recorderService.StartPlayback(wavPath, _settings.SelectedOutputDeviceId);
    }

    public void StopSamplePlayback() => _recorderService.StopPlayback();

    public string? ResolveExistingVoiceprintWavPath()
    {
        if (!string.IsNullOrWhiteSpace(_settings.VoiceprintWavPath) && File.Exists(_settings.VoiceprintWavPath))
        {
            return _settings.VoiceprintWavPath;
        }

        if (File.Exists(VoiceprintStorage.DefaultUserRawVoiceWavPath))
        {
            return VoiceprintStorage.DefaultUserRawVoiceWavPath;
        }

        return null;
    }

    private void InitializeStagesLocked(
        ComputeBackend? backendOverride = null,
        VoxLockModelVariant? variantOverride = null,
        bool? lowLatencyOverride = null)
    {
        ModelManifest manifest = _manifest!;
        ComputeBackend effectiveBackend = backendOverride ?? _settings.ComputeBackend;
        VoxLockModelVariant effectiveVariant = variantOverride ?? _settings.VoxLockVariant;
        bool effectiveLowLatency = lowLatencyOverride ?? _settings.VoxLockLowLatencyMode;

        ulong affinityMask;
        ushort affinityGroup;
        if (_settings.AutoAffinityEnabled || _settings.SelectedCoreMask == 0)
        {
            bool preferPCores = effectiveBackend == ComputeBackend.Cpu && effectiveLowLatency;
            affinityMask = _affinityManager.GetRecommendedAudioWorkerMask(out affinityGroup, out _, preferPCores);
        }
        else
        {
            affinityMask = _settings.SelectedCoreMask;
            affinityGroup = _settings.SelectedProcessorGroup;
        }

        // Benchmark #17 showed lightweight Silero-VAD + GTCRN run in <1.8 ms on CPU vs ~12.7 ms on CUDA
        // due to kernel launch overhead, whereas VoxLock accelerates on CUDA or 2-3 pinned E-Cores.
        // Keep VAD + GTCRN on CPU while routing VoxLock to the user-selected backend (CPU or CUDA).
        var vadGtcrnOptions = new AudioStageOptions(
            ModelsRootDirectory: _modelsRootDirectory,
            Manifest: manifest,
            Backend: ComputeBackend.Cpu,
            VoxLockVariant: effectiveVariant,
            VadThreshold: _settings.VadThreshold,
            CpuAffinityMask: affinityMask,
            ProcessorGroup: affinityGroup);

        if (!_vadStage.IsInitialized)
        {
            _vadStage.Initialize(vadGtcrnOptions);
        }

        if (!_gtcrnStage.IsInitialized)
        {
            _gtcrnStage.Initialize(vadGtcrnOptions);
        }

        int effectiveHopsPerChunk = effectiveLowLatency ? 2 : 4;

        var voxLockOptions = new AudioStageOptions(
            ModelsRootDirectory: _modelsRootDirectory,
            Manifest: manifest,
            Backend: effectiveBackend,
            VoxLockVariant: effectiveVariant,
            VadThreshold: _settings.VadThreshold,
            CpuAffinityMask: affinityMask,
            ProcessorGroup: affinityGroup,
            VoxLockHopsPerChunk: effectiveHopsPerChunk);

        _voxLockBackend.Initialize(voxLockOptions);

        if (_settings.VoxLockSvGateEnabled)
        {
            TryEnsureSvGateInitializedLocked();
        }
        else if (_svGate is not null)
        {
            _svGate.IsEnabled = false;
        }

        UpdateActiveProviderSummary(effectiveBackend);
    }

    private void TryEnsureSvGateInitializedLocked()
    {
        if (_disposed)
        {
            return;
        }

        try
        {
            if (!EnsureSharedSvEmbedderInitialized())
            {
                return;
            }

            if (_disposed)
            {
                return;
            }

            if (_svEmbedder.IsInitialized)
            {
                SpeakerVerificationGate? gate = _svGate;
                if (gate is null)
                {
                    gate = new SpeakerVerificationGate(_svEmbedder, "VoicierVoice-Mic-SV-Gate", ThreadPriority.AboveNormal);
                    if (_disposed)
                    {
                        gate.Dispose();
                        return;
                    }
                    _svGate = gate;
                }
                gate.IsEnabled = _settings.VoxLockSvGateEnabled;
                _pipelineEngine.SetSpeakerVerificationGate(gate);
            }
        }
        catch
        {
            // Non-fatal: keep VAD / GTCRN / VoxLock operational if campplus_zh_en.onnx is missing or fails to load.
        }
    }

    private ComputeBackend ResolveActiveComputeBackend()
    {
        return string.Equals(_voxLockBackend.ActiveProviderName, "CUDAExecutionProvider", StringComparison.OrdinalIgnoreCase)
            ? ComputeBackend.Cuda
            : ComputeBackend.Cpu;
    }

    private void UpdateActiveProviderSummary(ComputeBackend? requestedBackendOverride = null)
    {
        ComputeBackend requestedBackend = requestedBackendOverride ?? _settings.ComputeBackend;
        if (requestedBackend == ComputeBackend.Cuda)
        {
            bool cudaActive = string.Equals(_voxLockBackend.ActiveProviderName, "CUDAExecutionProvider", StringComparison.OrdinalIgnoreCase);
            if (cudaActive && string.IsNullOrEmpty(_voxLockBackend.ProviderFallbackMessage))
            {
                IsCudaFallbackActive = false;
                ActiveProviderSummary = AppStrings.Current.FormatBackendBanner(ComputeBackend.Cuda, isFallback: false);
                ProviderFallbackWarning = null;
            }
            else
            {
                IsCudaFallbackActive = true;
                ActiveProviderSummary = AppStrings.Current.FormatBackendBanner(ComputeBackend.Cuda, isFallback: true);
                ProviderFallbackWarning = _voxLockBackend.ProviderFallbackMessage
                    ?? AppStrings.Current.FormatCudaFallbackDefault();
            }
        }
        else
        {
            IsCudaFallbackActive = false;
            ActiveProviderSummary = AppStrings.Current.FormatBackendBanner(ComputeBackend.Cpu, isFallback: false);
            ProviderFallbackWarning = null;
        }
    }

    private async Task<VoiceprintProfileInfo?> EnsureVoiceprintMigratedCoreAsync(
        bool forceRebuild,
        CancellationToken cancellationToken)
    {
        string? wavPath = ResolveExistingVoiceprintWavPath();
        if (wavPath is null)
        {
            return null;
        }

        if (!forceRebuild &&
            _voxLockBackend.HasEnrolledVoiceprint &&
            _voxLockBackend.CurrentVoiceprint is { } currentProfile &&
            !string.IsNullOrWhiteSpace(currentProfile.SourceWavPath) &&
            string.Equals(Path.GetFullPath(currentProfile.SourceWavPath), Path.GetFullPath(wavPath), StringComparison.OrdinalIgnoreCase))
        {
            if (_svGate is { HasProfile: false })
            {
                await Task.Run(() =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    SyncSvProfileFromWav(wavPath);
                }, cancellationToken).ConfigureAwait(false);
            }
            return currentProfile;
        }

        return await Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                VoiceprintProfileInfo? profile = _voxLockBackend.LoadOrRebuildVoiceprintCache(wavPath, forceRebuild);
                if (profile is not null)
                {
                    SyncSvProfileFromWav(profile.SourceWavPath, forceRebuild);
                }
                return profile;
            }
            catch (Exception ex) when (!forceRebuild && ex is not OperationCanceledException)
            {
                // Never brick startup or backend switch if a local voiceprint WAV is corrupted.
                _svGate?.SetProfile(null);
                return null;
            }
        }, cancellationToken).ConfigureAwait(false);
    }

    private void SyncSvProfileFromWav(string? wavPath, bool forceRebuild = false)
    {
        if (_disposed)
        {
            return;
        }

        if (_settings.VoxLockSvGateEnabled && (_svGate is null || !_svEmbedder.IsInitialized))
        {
            TryEnsureSvGateInitializedLocked();
        }

        if (_svGate is null)
        {
            return;
        }

        if (!_svEmbedder.IsInitialized || string.IsNullOrWhiteSpace(wavPath) || !File.Exists(wavPath))
        {
            _svGate.SetProfile(null);
            return;
        }

        try
        {
            SpeakerVerificationProfile svProfile = _svEmbedder.LoadOrBuildProfileForWav(wavPath, forceRebuild);
            _svGate.SetProfile(svProfile);
        }
        catch
        {
            // Clear any previous speaker's SV profile so a failed extraction never mutes the newly enrolled speaker.
            _svGate.SetProfile(null);
        }
    }

    private void CancelScheduledIdleUnload()
    {
        CancellationTokenSource? cts;
        lock (_idleUnloadLock)
        {
            cts = _idleUnloadCts;
            _idleUnloadCts = null;
        }

        if (cts is not null)
        {
            try
            {
                cts.Cancel();
            }
            catch
            {
                // Ignore cancellation races.
            }
            cts.Dispose();
        }
    }

    private void ScheduleIdleSessionUnload()
    {
        if (_disposed)
        {
            return;
        }

        var nextCts = new CancellationTokenSource();
        CancellationToken token;
        CancellationTokenSource? prevCts;
        lock (_idleUnloadLock)
        {
            if (_disposed)
            {
                nextCts.Dispose();
                return;
            }

            // Capture token inside lock so concurrent Cancel/Dispose can never dispose nextCts before .Token is read.
            token = nextCts.Token;
            prevCts = _idleUnloadCts;
            _idleUnloadCts = nextCts;
        }

        if (prevCts is not null)
        {
            try
            {
                prevCts.Cancel();
            }
            catch
            {
                // Ignore cancellation races.
            }
            prevCts.Dispose();
        }

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(25), token).ConfigureAwait(false);
                await _operationGate.WaitAsync(token).ConfigureAwait(false);
                try
                {
                    if (!token.IsCancellationRequested &&
                        !_disposed &&
                        !_pipelineEngine.IsRunning &&
                        !_recorderService.IsRecording)
                    {
                        _voxLockBackend.UnloadSessionKeepProfile();
                    }
                }
                finally
                {
                    ReleaseOperationGateSafe();
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch
            {
                // Best-effort idle unload.
            }
        }, CancellationToken.None);
    }

    private void ScheduleDebouncedSave()
    {
        var nextCts = new CancellationTokenSource();
        CancellationToken token;
        CancellationTokenSource? prevCts;
        lock (_saveDebounceLock)
        {
            if (_disposed)
            {
                nextCts.Dispose();
                return;
            }

            // Capture token inside lock before exposing nextCts to other threads.
            token = nextCts.Token;
            prevCts = _pendingSaveCts;
            _pendingSaveCts = nextCts;
            _hasPendingDebouncedSave = true;
        }

        if (prevCts is not null)
        {
            try { prevCts.Cancel(); } catch { }
            prevCts.Dispose();
        }

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(350, token).ConfigureAwait(false);
                bool shouldSave;
                lock (_saveDebounceLock)
                {
                    shouldSave = !_disposed &&
                                 ReferenceEquals(_pendingSaveCts, nextCts) &&
                                 !token.IsCancellationRequested;
                    if (shouldSave)
                    {
                        _hasPendingDebouncedSave = false;
                    }
                }

                if (shouldSave)
                {
                    _settings.Save();
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch
            {
                // Best-effort debounced persistence.
            }
        }, CancellationToken.None);
    }

    private void CancelPendingDebouncedSave()
    {
        CancellationTokenSource? prevCts;
        lock (_saveDebounceLock)
        {
            prevCts = _pendingSaveCts;
            _pendingSaveCts = null;
            _hasPendingDebouncedSave = false;
        }

        if (prevCts is not null)
        {
            try { prevCts.Cancel(); } catch { }
            prevCts.Dispose();
        }
    }

    private void FlushPendingSave()
    {
        bool needSave;
        CancellationTokenSource? prevCts;
        lock (_saveDebounceLock)
        {
            needSave = _hasPendingDebouncedSave;
            prevCts = _pendingSaveCts;
            _pendingSaveCts = null;
            _hasPendingDebouncedSave = false;
        }

        if (prevCts is not null)
        {
            try { prevCts.Cancel(); } catch { }
            prevCts.Dispose();
        }

        if (needSave)
        {
            try
            {
                _settings.Save();
            }
            catch
            {
                // Best-effort flush on dispose.
            }
        }
    }

    private void ReleaseOperationGateSafe()
    {
        try
        {
            _operationGate.Release();
        }
        catch (ObjectDisposedException)
        {
        }
        catch (SemaphoreFullException)
        {
        }
    }

    public void Dispose()
    {
        lock (_disposeTokenLock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            try { _disposeCts.Cancel(); } catch { }
        }

        FlushPendingSave();
        CancelScheduledIdleUnload();

        bool gateAcquired = false;
        try
        {
            gateAcquired = _operationGate.Wait(2500);
        }
        catch
        {
            // Proceed with best-effort teardown.
        }

        // Wait briefly for any fire-and-forget UpdateStageFlags ORT task to unwind after _disposeCts cancellation.
        long bgWaitStart = global::System.Diagnostics.Stopwatch.GetTimestamp();
        while (Volatile.Read(ref _activeBackgroundOrtTasks) > 0 &&
               (global::System.Diagnostics.Stopwatch.GetTimestamp() - bgWaitStart) * 1000.0 / global::System.Diagnostics.Stopwatch.Frequency < 1000.0)
        {
            Thread.Sleep(10);
        }
        bool bgDrained = Volatile.Read(ref _activeBackgroundOrtTasks) == 0;

        try
        {
            _pipelineEngine.Dispose();
            _recorderService.Dispose();
            _svGate?.Dispose();
            _svGate = null;
            _voxLockBackend.Dispose();
            _svEmbedder.Dispose();
            _gtcrnStage.Dispose();
            _vadStage.Dispose();
        }
        finally
        {
            _allOrtTasksDrainedOnDispose = gateAcquired && bgDrained && _pipelineEngine.AllOrtTasksDrainedOnDispose;
            // Intentionally keep _operationGate permit held (do not Release before Dispose) so queued waiters
            // cannot wake into disposed backends; SemaphoreSlim holds no OS kernel handle when AvailableWaitHandle is unused.
            lock (_disposeTokenLock)
            {
                _disposeCts.Dispose();
            }
        }
    }

    private IAudioFilterStage? CreateIsolatedPreVadGtcrnStage()
    {
        if (_disposed)
        {
            return null;
        }

        var stage = new GtcrnDenoiserStage();
        try
        {
            stage.Initialize(new AudioStageOptions(
                ModelsRootDirectory: _modelsRootDirectory,
                Manifest: _manifest,
                Backend: ComputeBackend.Cpu,
                AutoLoadDefaultVoiceprint: false,
                ElevateOrtThreadPriority: false));
            return stage;
        }
        catch
        {
            try { stage.Dispose(); } catch { }
            return null;
        }
    }

    private bool HasFp16Model() =>
        File.Exists(Path.Combine(_modelsRootDirectory, "Assets", "Models", "voxlock", "v2", "chunk_fp16.onnx"));
}
