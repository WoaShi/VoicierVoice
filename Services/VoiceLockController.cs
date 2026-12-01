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
    private bool _monitorDesiredEnabled;
    private bool _monitorDispatchRunning;

    private readonly SileroVadStage _vadStage = new();
    private readonly GtcrnDenoiserStage _gtcrnStage = new();
    private readonly VoxLockOnnxBackend _voxLockBackend = new();
    private readonly CampPlusEmbedder _svEmbedder = new();
    private SpeakerVerificationGate? _svGate;
    private readonly AudioDeviceService _deviceService = new();
    private readonly CpuAffinityManager _affinityManager = new();
    private readonly VoiceprintRecorderService _recorderService;
    private readonly AudioPipelineEngine _pipelineEngine;

    private ModelManifest? _manifest;
    private AppSettings _settings;
    private CancellationTokenSource? _idleUnloadCts;
    private CancellationTokenSource? _pendingSaveCts;
    private volatile bool _hasPendingDebouncedSave;
    private bool _isInitialized;
    private volatile bool _disposed;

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
    public bool IsRecording => _recorderService.IsRecording;
    public bool IsPlayingSample => _recorderService.IsPlaying;
    public TelemetrySnapshot LatestTelemetry => _pipelineEngine.LatestTelemetry;
    public VoiceprintProfileInfo? CurrentVoiceprint => _voxLockBackend.CurrentVoiceprint;
    public bool HasEnrolledVoiceprint => _voxLockBackend.HasEnrolledVoiceprint;
    public CampPlusEmbedder SharedSvEmbedder => _svEmbedder;

    public string ActiveProviderSummary { get; private set; } = AppStrings.Current.FormatBackendBanner(ComputeBackend.Cpu);
    public string? ProviderFallbackWarning { get; private set; }
    public bool IsCudaFallbackActive { get; private set; }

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
            if (_isInitialized)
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
            _operationGate.Release();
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
            _operationGate.Release();
        }
    }

    public async Task StopPipelineAsync(CancellationToken cancellationToken = default)
    {
        if (_disposed)
        {
            return;
        }

        await _operationGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_pipelineEngine.IsRunning)
            {
                await Task.Run(() => _pipelineEngine.Stop(), cancellationToken).ConfigureAwait(false);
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
            _operationGate.Release();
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
            _operationGate.Release();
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
        if (_pipelineEngine.IsRunning)
        {
            bool shouldStartWorker = false;
            lock (_monitorDispatchLock)
            {
                _monitorDesiredEnabled = enabled;
                if (!_monitorDispatchRunning)
                {
                    _monitorDispatchRunning = true;
                    shouldStartWorker = true;
                }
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
        else
        {
            _pipelineEngine.SetMonitorLoopback(enabled);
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
                        try { _operationGate.Release(); } catch (ObjectDisposedException) { }
                    }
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

            _settings.ComputeBackend = targetBackend;
            _settings.VoxLockVariant = targetVariant;
            _settings.VoxLockLowLatencyMode = targetLowLatency;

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
                    InitializeStagesLocked();
                    _pipelineEngine.SetStages(_vadStage, _gtcrnStage, _voxLockBackend);
                    _pipelineEngine.ApplySettings(_settings);
                    _pipelineEngine.SetActiveBackend(ResolveActiveComputeBackend(), ActiveProviderSummary);
                    _isInitialized = true;
                }, effectiveToken).ConfigureAwait(false);
            }
            catch
            {
                _settings.ComputeBackend = previousBackend;
                _settings.VoxLockVariant = previousVariant;
                _settings.VoxLockLowLatencyMode = previousLowLatency;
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
            _operationGate.Release();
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
            _operationGate.Release();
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
            _operationGate.Release();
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

    private void InitializeStagesLocked()
    {
        ModelManifest manifest = _manifest!;

        ulong affinityMask;
        ushort affinityGroup;
        if (_settings.AutoAffinityEnabled || _settings.SelectedCoreMask == 0)
        {
            bool preferPCores = _settings.ComputeBackend == ComputeBackend.Cpu && _settings.VoxLockLowLatencyMode;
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
            VoxLockVariant: _settings.VoxLockVariant,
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

        int effectiveHopsPerChunk = _settings.VoxLockLowLatencyMode ? 2 : 4;

        var voxLockOptions = new AudioStageOptions(
            ModelsRootDirectory: _modelsRootDirectory,
            Manifest: manifest,
            Backend: _settings.ComputeBackend,
            VoxLockVariant: _settings.VoxLockVariant,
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

        UpdateActiveProviderSummary();
    }

    private void TryEnsureSvGateInitializedLocked()
    {
        if (_disposed)
        {
            return;
        }

        try
        {
            if (!_svEmbedder.IsInitialized)
            {
                _svEmbedder.Initialize(_modelsRootDirectory, _manifest);
            }

            if (_svEmbedder.IsInitialized)
            {
                _svGate ??= new SpeakerVerificationGate(_svEmbedder, "VoicierVoice-Mic-SV-Gate", ThreadPriority.AboveNormal);
                _svGate.IsEnabled = _settings.VoxLockSvGateEnabled;
                _pipelineEngine.SetSpeakerVerificationGate(_svGate);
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

    private void UpdateActiveProviderSummary()
    {
        if (_settings.ComputeBackend == ComputeBackend.Cuda)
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

        if (!forceRebuild && _voxLockBackend.HasEnrolledVoiceprint && _voxLockBackend.CurrentVoiceprint is not null)
        {
            if (_svGate is { HasProfile: false })
            {
                await Task.Run(() =>
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    SyncSvProfileFromWav(wavPath);
                }, cancellationToken).ConfigureAwait(false);
            }
            return _voxLockBackend.CurrentVoiceprint;
        }

        return await Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            VoiceprintProfileInfo? profile = _voxLockBackend.LoadOrRebuildVoiceprintCache(wavPath, forceRebuild);
            if (profile is not null)
            {
                SyncSvProfileFromWav(profile.SourceWavPath, forceRebuild);
            }
            return profile;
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
                    _operationGate.Release();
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
            if (gateAcquired)
            {
                try { _operationGate.Release(); } catch { }
                _operationGate.Dispose();
            }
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
