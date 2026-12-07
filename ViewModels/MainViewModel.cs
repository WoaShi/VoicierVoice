using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services;
using VoiceLockStudio.Services.Audio;
using VoiceLockStudio.Services.Comm;
using VoiceLockStudio.Services.Localization;
using VoiceLockStudio.Services.System;

namespace VoiceLockStudio.ViewModels;

public enum NavigationTab
{
    Pipeline,
    Voiceprint,
    VoiceComm,
    VoiceCommOopz,
    VoiceCommKook,
    VoiceCommDiscord,
    Compute,
    OtherSettings
}

public enum GuidanceTarget
{
    None,
    AudioRouting,
    VoiceprintCapture,
    MasterSwitch
}

public enum PipelineStatusKind
{
    Idle,
    Running,
    Sleeping,
    Faulted
}

internal enum RecordingMessageKind
{
    Idle,
    Stopping,
    Completed,
    Canceled,
    Rebuilding,
    Rebuilt,
    RecordingFailed,
    PlaybackFailed,
    RebuildFailed
}

public sealed partial class CpuCoreItemViewModel : ObservableObject
{
    public CpuCoreItemViewModel(PhysicalCoreInfo core)
    {
        PhysicalIndex = core.CoreIndex;
        LogicalIndex = core.LogicalProcessorIndices.Count > 0 ? core.LogicalProcessorIndices[0] : core.CoreIndex;
        ProcessorGroup = core.ProcessorGroup;
        IsEfficiencyCore = core.IsEfficiencyCore;
        IsRecommended = core.IsRecommended;
        BitMask = core.LogicalProcessorMask;
        Label = $"C{core.CoreIndex} {(core.IsEfficiencyCore ? "E" : "P")}";
        TooltipText = core.DisplayName;
        _coreTypeLabel = ResolveRoleLabel(core.IsEfficiencyCore, core.IsRecommended);
    }

    public int LogicalIndex { get; }
    public int PhysicalIndex { get; }
    public ushort ProcessorGroup { get; }
    public string Label { get; }
    public bool IsEfficiencyCore { get; }
    public bool IsRecommended { get; }
    public ulong BitMask { get; }
    public string TooltipText { get; }

    [ObservableProperty]
    private string _coreTypeLabel;

    [ObservableProperty]
    private bool _isSelected;

    public void RefreshLocalization()
    {
        CoreTypeLabel = ResolveRoleLabel(IsEfficiencyCore, IsRecommended);
    }

    private static string ResolveRoleLabel(bool isEfficiency, bool isRecommended)
    {
        if (isEfficiency)
        {
            return AppStrings.Current.CoreRoleEfficiency;
        }

        return isRecommended ? AppStrings.Current.CoreRoleTail : AppStrings.Current.CoreRolePerformance;
    }
}

public sealed partial class MainViewModel : ObservableObject, IDisposable
{
    private readonly VoiceLockController _controller;
    private readonly Dispatcher _dispatcher;
    private readonly Action _applyLatestTelemetryUiAction;
    private readonly Action _applyLatestRecordingProgressAction;

    private bool _isHydrating;
    private bool _updatingPipelineFlagFromTelemetry;
    private bool _updatingBackendFlags;
    private bool _isStoppingRecording;
    private CancellationTokenSource? _voiceprintRecordCts;
    private int _busyCount;
    private readonly object _samplePlaybackLock = new();
    private int _samplePlaybackSeq;
    private bool _disposed;

    private TelemetrySnapshot? _latestSnapshot;
    private int _uiTelemetryQueued;
    private VoiceprintRecordingProgress? _latestRecordingProgress;
    private int _recordingProgressQueued;
    private long _lastRecordingUiTick;
    private readonly object _telemetryFilterLock = new();
    private PipelineRunState _lastTrayRunState = PipelineRunState.Stopped;
    private bool _lastTraySleeping;
    private string? _latestActiveCoreRawDescription;
    private volatile bool _isWindowActiveForTelemetry = true;
    private long _lastUiTelemetryTick;
    private int _cachedLatencyMs = int.MinValue;
    private int _cachedInfTenths = int.MinValue;
    private string? _cachedCoreRaw;
    private AppLanguage _cachedCoreLang = (AppLanguage)(-1);
    private int _cachedVadProbHundredths = int.MinValue;
    private bool _cachedVadSpeechActive;
    private bool _cachedVadEnabled;
    private AppLanguage _cachedVadLang = (AppLanguage)(-1);
    private string? _lastStatusError;
    private RecordingMessageKind _recordingMessageKind = RecordingMessageKind.Idle;
    private double _lastCompletedDurationSeconds;
    private string? _lastRecordingError;

    // Navigation & Guidance
    private readonly Stack<NavigationTab> _navigationHistory = new();
    private NavigationTab _lastRecordedTab = NavigationTab.Pipeline;
    private bool _isNavigatingBack;

    [ObservableProperty]
    private NavigationTab _activeTab = NavigationTab.Pipeline;

    [ObservableProperty]
    private bool _isVoiceCommNavExpanded;

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(NavigateBackCommand))]
    private bool _canNavigateBack;

    [ObservableProperty]
    private bool _showQuickStartGuide = true;

    // Status & Telemetry
    [ObservableProperty]
    private bool _isPipelineRunning;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanSelectVoxLockVariant))]
    [NotifyPropertyChangedFor(nameof(CanSwitchComputeControls))]
    [NotifyPropertyChangedFor(nameof(CanToggleLowLatency))]
    [NotifyPropertyChangedFor(nameof(CanToggleSvGate))]
    [NotifyCanExecuteChangedFor(nameof(RebuildCacheCommand))]
    [NotifyCanExecuteChangedFor(nameof(PlaySampleCommand))]
    [NotifyCanExecuteChangedFor(nameof(TogglePipelineCommand))]
    private bool _isBusy;

    [ObservableProperty]
    private string _statusBadgeText = string.Empty;

    [ObservableProperty]
    private PipelineStatusKind _statusKind = PipelineStatusKind.Idle;

    [ObservableProperty]
    private string _telemetryLatencyText = "--";

    [ObservableProperty]
    private string _telemetryInferenceText = "--";

    [ObservableProperty]
    private string _telemetryCoreText = string.Empty;

    [ObservableProperty]
    private double _inputLevelPercent;

    [ObservableProperty]
    private double _outputLevelPercent;

    [ObservableProperty]
    private string _backendStatusBanner = string.Empty;

    // Voiceprint Profile
    [ObservableProperty]
    private string _promptReadText = string.Empty;

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(RebuildCacheCommand))]
    [NotifyCanExecuteChangedFor(nameof(PlaySampleCommand))]
    private bool _isRecording;

    [ObservableProperty]
    private double _recordingProgress;

    [ObservableProperty]
    private double _recordingLevel;

    [ObservableProperty]
    private string _recordingStatusText = string.Empty;

    [ObservableProperty]
    private bool _isPlayingSample;

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(RebuildCacheCommand))]
    [NotifyCanExecuteChangedFor(nameof(PlaySampleCommand))]
    private bool _hasRawVoiceprint;

    [ObservableProperty]
    private bool _hasVoiceprintCache;

    [ObservableProperty]
    private string _voiceprintStatusText = string.Empty;

    [ObservableProperty]
    private string _voiceprintDetailText = string.Empty;

    // Audio Routing & Cascade DSP
    [ObservableProperty]
    private AudioDeviceInfo? _selectedCaptureDevice;

    [ObservableProperty]
    private AudioDeviceInfo? _selectedRenderDevice;

    [ObservableProperty]
    private bool _monitorLoopbackEnabled;

    [ObservableProperty]
    private bool _vadEnabled = true;

    [ObservableProperty]
    private double _vadThreshold = 0.5;

    [ObservableProperty]
    private string _vadThresholdText = "0.50";

    [ObservableProperty]
    private string _vadLiveProbText = "--";

    [ObservableProperty]
    private bool _gtcrnEnabled = true;

    [ObservableProperty]
    private bool _voxLockEnabled = true;

    [ObservableProperty]
    private VoxLockModelVariant _selectedVoxLockVariant = VoxLockModelVariant.Int8;

    [ObservableProperty]
    private bool _voxLockLowLatencyMode;

    [ObservableProperty]
    private bool _voxLockSvGateEnabled = true;

    // Compute & Core Affinity
    [ObservableProperty]
    private ComputeBackend _selectedComputeBackend = ComputeBackend.Cpu;

    [ObservableProperty]
    private bool _isCpuBackendSelected = true;

    [ObservableProperty]
    private bool _isCudaBackendSelected;

    [ObservableProperty]
    private string? _cudaFallbackNotice;

    [ObservableProperty]
    private bool _hasCudaFallbackNotice;

    [ObservableProperty]
    private string _cpuTopologySummary = string.Empty;

    [ObservableProperty]
    private bool _autoAffinityEnabled = true;

    [ObservableProperty]
    private bool _isCoreMatrixExpanded;

    // Preferences & About
    [ObservableProperty]
    private AppLanguage _selectedLanguage = AppLanguage.ZhCn;

    [ObservableProperty]
    private AppThemePreference _selectedThemePreference = AppThemePreference.System;

    [ObservableProperty]
    private bool _minimizeToTrayEnabled = true;

    [ObservableProperty]
    private bool _launchOnStartupEnabled;

    [ObservableProperty]
    private bool _isDarkThemeActive;

    public MainViewModel()
        : this(new VoiceLockController())
    {
    }

    public MainViewModel(VoiceLockController controller)
    {
        _controller = controller ?? throw new ArgumentNullException(nameof(controller));
        _dispatcher = Application.Current?.Dispatcher ?? Dispatcher.CurrentDispatcher;
        _applyLatestTelemetryUiAction = ApplyPendingUiTelemetry;
        _applyLatestRecordingProgressAction = ApplyPendingRecordingProgress;

        _controller.TelemetryUpdated += OnControllerTelemetryUpdated;
        _controller.PipelineFaulted += OnControllerPipelineFaulted;
        _controller.RecordingProgress += OnControllerRecordingProgress;
        _controller.PlaybackStopped += OnControllerPlaybackStopped;
        _controller.VoiceprintChanged += OnControllerVoiceprintChanged;
        _controller.BackendStateChanged += OnControllerBackendStateChanged;

        AppStrings.Current.LanguageChanged += OnAppLanguageChanged;
        DwmBackdropHelper.ThemeChanged += OnDwmThemeChanged;

        HydrateFromSettingsAndTopology();
        VoiceComm = new VoiceCommViewModel(
            new VoiceCommService(_controller),
            tab => ActiveTab = tab);
        RefreshDevices();
        RefreshLocalizedTexts();
    }

    public VoiceCommViewModel VoiceComm { get; }

    public ObservableCollection<AudioDeviceInfo> CaptureDevices { get; } = [];
    public ObservableCollection<AudioDeviceInfo> RenderDevices { get; } = [];
    public ObservableCollection<CpuCoreItemViewModel> CoreMatrixItems { get; } = [];

    public IReadOnlyList<VoxLockModelVariant> VoxLockVariants { get; } = BuildSupportedVariants();

    public bool IsVoxLockVariantLockedByGpu => IsCudaBackendSelected;
    public bool CanSelectVoxLockVariant => VoxLockEnabled && !IsCudaBackendSelected && !IsBusy;
    public bool CanSwitchComputeControls => !IsBusy;
    public bool CanToggleLowLatency => VoxLockEnabled && !IsBusy;
    public bool CanToggleSvGate => VoxLockEnabled && !IsBusy;
    public string? VoxLockVariantLockTooltip => IsCudaBackendSelected ? AppStrings.Current.VoxLockGpuLockedTooltip : null;

    private void BeginBusy()
    {
        _busyCount++;
        if (_busyCount == 1)
        {
            IsBusy = true;
        }
    }

    private void EndBusy()
    {
        if (_busyCount > 0)
        {
            _busyCount--;
        }
        if (_busyCount == 0)
        {
            IsBusy = false;
        }
    }

    private static IReadOnlyList<VoxLockModelVariant> BuildSupportedVariants()
    {
        string fp16Path = Path.Combine(AppContext.BaseDirectory, "Assets", "Models", "voxlock", "v2", "chunk_fp16.onnx");
        if (File.Exists(fp16Path))
        {
            return
            [
                VoxLockModelVariant.Int8,
                VoxLockModelVariant.Int8Full,
                VoxLockModelVariant.Fp16
            ];
        }

        return
        [
            VoxLockModelVariant.Int8,
            VoxLockModelVariant.Int8Full
        ];
    }

    public string AppDataDirectoryPath => AppSettings.GetAppDataDirectory();

    public bool IsVoiceCommSectionActive => ActiveTab is
        NavigationTab.VoiceComm or
        NavigationTab.VoiceCommOopz or
        NavigationTab.VoiceCommKook or
        NavigationTab.VoiceCommDiscord;

    public string ActiveTabTitle => ActiveTab switch
    {
        NavigationTab.Voiceprint => AppStrings.Current.NavVoiceprintTitle,
        NavigationTab.VoiceComm => AppStrings.Current.NavVoiceCommTitle,
        NavigationTab.VoiceCommOopz => "Oopz",
        NavigationTab.VoiceCommKook => "KOOK",
        NavigationTab.VoiceCommDiscord => "Discord",
        NavigationTab.Compute => AppStrings.Current.NavComputeTitle,
        NavigationTab.OtherSettings => AppStrings.Current.NavOtherTitle,
        _ => AppStrings.Current.NavPipelineTitle
    };

    public string AboutCardTitle => AppStrings.Current.Language == AppLanguage.EnUs
        ? "About & Data"
        : "关于与本地数据";

    public string OpenFolderButtonText => AppStrings.Current.Language == AppLanguage.EnUs
        ? "Open Folder"
        : "打开目录";

    public string ResetQuickStartButtonText => AppStrings.Current.Language == AppLanguage.EnUs
        ? "Show Quick Start Guide"
        : "重新显示快速上手引导";

    public string TelemetryStripTitle => AppStrings.Current.Language == AppLanguage.EnUs
        ? "Audio Signal Levels"
        : "实时音频电平";

    public string VadLiveProbPrefix => AppStrings.Current.Language == AppLanguage.EnUs
        ? "Speech Prob"
        : "实时概率";

    public event EventHandler? ShowWindowRequested;
    public event EventHandler? ExitRequested;
    public event EventHandler<GuidanceTarget>? GuidanceRequested;

    public async Task InitializeAsync(bool restorePipelineState = false)
    {
        if (_disposed)
        {
            return;
        }

        BeginBusy();
        try
        {
            Task browsersTask = VoiceComm.RefreshBrowsersAsync();
            await _controller.InitializeAsync();
            await browsersTask;
            RefreshBackendBanner();
            RefreshVoiceprintStatus();

            if (restorePipelineState && _controller.Settings.PipelineActive && !_disposed)
            {
                try
                {
                    StatusBadgeText = AppStrings.Current.StatusStarting;
                    await EnsureSelectedDevicesAppliedAsync();
                    await _controller.StartPipelineAsync();
                    SetPipelineRunningFlagFromTelemetry(_controller.IsPipelineRunning);
                }
                catch (Exception ex)
                {
                    RecordFaultStatus(ex.Message, AppStrings.Current.FormatStatusFaulted(ex.Message));
                }
            }
        }
        catch (Exception ex)
        {
            RecordFaultStatus(ex.Message, AppStrings.Current.FormatInitFailed(ex.Message));
        }
        finally
        {
            EndBusy();
        }
    }

    partial void OnActiveTabChanged(NavigationTab value)
    {
        if (!_isNavigatingBack && value != _lastRecordedTab)
        {
            _navigationHistory.Push(_lastRecordedTab);
            CanNavigateBack = _navigationHistory.Count > 0;
        }

        _lastRecordedTab = value;
        OnPropertyChanged(nameof(ActiveTabTitle));
        OnPropertyChanged(nameof(IsVoiceCommSectionActive));

        bool isVoiceCommTarget = IsVoiceCommSectionActive;
        // Update VoiceComm visibility flags before navigation without double-syncing;
        // OnNavigatedToOverview / OnNavigatedToPlatform will perform the single authoritative sync & timer update.
        VoiceComm?.SetSectionAndWindowActive(
            isVoiceCommTarget,
            _isWindowActiveForTelemetry,
            suppressImmediateSync: isVoiceCommTarget);

        if (value == NavigationTab.VoiceComm)
        {
            VoiceComm?.OnNavigatedToOverview();
        }
        else if (value == NavigationTab.VoiceCommOopz)
        {
            VoiceComm?.OnNavigatedToPlatform(VoiceCommPlatform.Oopz);
        }
        else if (value == NavigationTab.VoiceCommKook)
        {
            VoiceComm?.OnNavigatedToPlatform(VoiceCommPlatform.Kook);
        }
        else if (value == NavigationTab.VoiceCommDiscord)
        {
            VoiceComm?.OnNavigatedToPlatform(VoiceCommPlatform.Discord);
        }
        else if (value == NavigationTab.Pipeline && _isWindowActiveForTelemetry)
        {
            TelemetrySnapshot? snapshot = Volatile.Read(ref _latestSnapshot);
            if (snapshot is not null)
            {
                Interlocked.Exchange(ref _lastUiTelemetryTick, Stopwatch.GetTimestamp());
                ApplyTelemetrySnapshot(snapshot);
            }
        }
    }

    partial void OnIsPipelineRunningChanged(bool value)
    {
        if (_isHydrating || _updatingPipelineFlagFromTelemetry)
        {
            return;
        }

        _ = SetPipelineRunningAsync(value);
    }

    partial void OnSelectedCaptureDeviceChanged(AudioDeviceInfo? value)
    {
        if (_isHydrating || value is null)
        {
            return;
        }

        _ = ApplySelectedDevicesAsync();
    }

    partial void OnSelectedRenderDeviceChanged(AudioDeviceInfo? value)
    {
        if (_isHydrating || value is null)
        {
            return;
        }

        _ = ApplySelectedDevicesAsync();
    }

    partial void OnMonitorLoopbackEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        _controller.UpdateMonitorLoopback(value);
    }

    partial void OnVadEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        PushStageFlagsToController();
    }

    partial void OnVadThresholdChanged(double value)
    {
        double clamped = Math.Clamp(value, 0.05, 0.95);
        VadThresholdText = $"{clamped:F2}";

        if (_isHydrating)
        {
            return;
        }

        PushStageFlagsToController();
    }

    partial void OnGtcrnEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        PushStageFlagsToController();
    }

    partial void OnVoxLockEnabledChanged(bool value)
    {
        OnPropertyChanged(nameof(CanSelectVoxLockVariant));
        OnPropertyChanged(nameof(CanToggleLowLatency));
        OnPropertyChanged(nameof(CanToggleSvGate));

        if (_isHydrating)
        {
            return;
        }

        PushStageFlagsToController();
    }

    partial void OnSelectedVoxLockVariantChanged(VoxLockModelVariant value)
    {
        if (_isHydrating)
        {
            return;
        }

        if (IsCudaBackendSelected && VoxLockVariants.Contains(VoxLockModelVariant.Fp16) && value != VoxLockModelVariant.Fp16)
        {
            bool prev = _isHydrating;
            _isHydrating = true;
            try
            {
                SelectedVoxLockVariant = VoxLockModelVariant.Fp16;
            }
            finally
            {
                _isHydrating = prev;
            }
            return;
        }

        _ = SwitchComputeOrVariantAsync(SelectedComputeBackend, value);
    }

    partial void OnVoxLockLowLatencyModeChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        _ = SwitchComputeOrVariantAsync(null, null, value);
    }

    partial void OnVoxLockSvGateEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        PushStageFlagsToController();
    }

    partial void OnIsCpuBackendSelectedChanged(bool value)
    {
        if (_updatingBackendFlags || !value)
        {
            return;
        }

        _updatingBackendFlags = true;
        try
        {
            IsCudaBackendSelected = false;
            SelectedComputeBackend = ComputeBackend.Cpu;
        }
        finally
        {
            _updatingBackendFlags = false;
        }

        NotifyGpuVariantLockChanged();

        if (!_isHydrating)
        {
            _ = SwitchComputeOrVariantAsync(ComputeBackend.Cpu, SelectedVoxLockVariant);
        }
    }

    partial void OnIsCudaBackendSelectedChanged(bool value)
    {
        if (_updatingBackendFlags || !value)
        {
            return;
        }

        VoxLockModelVariant effectiveVariant = SelectedVoxLockVariant;
        _updatingBackendFlags = true;
        bool prevHydrating = _isHydrating;
        _isHydrating = true;
        try
        {
            IsCpuBackendSelected = false;
            SelectedComputeBackend = ComputeBackend.Cuda;
            if (VoxLockVariants.Contains(VoxLockModelVariant.Fp16))
            {
                SelectedVoxLockVariant = VoxLockModelVariant.Fp16;
                effectiveVariant = VoxLockModelVariant.Fp16;
            }
        }
        finally
        {
            _isHydrating = prevHydrating;
            _updatingBackendFlags = false;
        }

        NotifyGpuVariantLockChanged();

        if (!_isHydrating)
        {
            _ = SwitchComputeOrVariantAsync(ComputeBackend.Cuda, effectiveVariant);
        }
    }

    partial void OnSelectedComputeBackendChanged(ComputeBackend value)
    {
        if (_updatingBackendFlags)
        {
            return;
        }

        VoxLockModelVariant effectiveVariant = SelectedVoxLockVariant;
        _updatingBackendFlags = true;
        bool prevHydrating = _isHydrating;
        _isHydrating = true;
        try
        {
            IsCpuBackendSelected = value == ComputeBackend.Cpu;
            IsCudaBackendSelected = value == ComputeBackend.Cuda;
            if (value == ComputeBackend.Cuda && VoxLockVariants.Contains(VoxLockModelVariant.Fp16))
            {
                SelectedVoxLockVariant = VoxLockModelVariant.Fp16;
                effectiveVariant = VoxLockModelVariant.Fp16;
            }
        }
        finally
        {
            _isHydrating = prevHydrating;
            _updatingBackendFlags = false;
        }

        NotifyGpuVariantLockChanged();

        if (!_isHydrating)
        {
            _ = SwitchComputeOrVariantAsync(value, effectiveVariant);
        }
    }

    partial void OnAutoAffinityEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        if (value)
        {
            ApplyAutoAffinityCoreHighlights();
            _controller.UpdateCpuAffinity(true, _controller.Settings.SelectedCoreMask, _controller.Settings.SelectedProcessorGroup);
        }
        else
        {
            (ulong mask, ushort group) = CollectSelectedCoreMask();
            _controller.UpdateCpuAffinity(false, mask, group);
        }
    }

    partial void OnSelectedLanguageChanged(AppLanguage value)
    {
        if (_isHydrating)
        {
            return;
        }

        AppStrings.Current.SetLanguage(value);
        _controller.UpdateAppPreferences(value, SelectedThemePreference, MinimizeToTrayEnabled, LaunchOnStartupEnabled);
    }

    partial void OnSelectedThemePreferenceChanged(AppThemePreference value)
    {
        if (_isHydrating)
        {
            return;
        }

        DwmBackdropHelper.ApplyThemePreference(value);
        _controller.UpdateAppPreferences(SelectedLanguage, value, MinimizeToTrayEnabled, LaunchOnStartupEnabled);
    }

    partial void OnMinimizeToTrayEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        _controller.UpdateAppPreferences(SelectedLanguage, SelectedThemePreference, value, LaunchOnStartupEnabled);
    }

    partial void OnLaunchOnStartupEnabledChanged(bool value)
    {
        if (_isHydrating)
        {
            return;
        }

        if (!WindowsStartupService.SetStartupEnabled(value))
        {
            bool prev = _isHydrating;
            _isHydrating = true;
            try
            {
                LaunchOnStartupEnabled = WindowsStartupService.IsStartupEnabled();
            }
            finally
            {
                _isHydrating = prev;
            }

            return;
        }

        _controller.UpdateAppPreferences(SelectedLanguage, SelectedThemePreference, MinimizeToTrayEnabled, value);
    }

    [RelayCommand]
    private void NavigateToTab(NavigationTab tab)
    {
        ActiveTab = tab;
    }

    [RelayCommand]
    private void ToggleVoiceCommNav()
    {
        IsVoiceCommNavExpanded = !IsVoiceCommNavExpanded;
        if (ActiveTab != NavigationTab.VoiceComm)
        {
            ActiveTab = NavigationTab.VoiceComm;
        }
        else
        {
            VoiceComm?.OnNavigatedToOverview();
        }
    }

    [RelayCommand]
    private void SelectVoiceCommPlatform(VoiceCommPlatform platform)
    {
        NavigationTab target = platform switch
        {
            VoiceCommPlatform.Oopz => NavigationTab.VoiceCommOopz,
            VoiceCommPlatform.Kook => NavigationTab.VoiceCommKook,
            VoiceCommPlatform.Discord => NavigationTab.VoiceCommDiscord,
            _ => NavigationTab.VoiceComm
        };

        if (ActiveTab == target)
        {
            // Re-clicking the currently selected platform switches to its open browser tab cleanly without duplicating.
            VoiceComm?.OnNavigatedToPlatform(platform, autoOpenBrowserIfNeeded: true);
        }
        else
        {
            ActiveTab = target;
        }
    }

    [RelayCommand]
    private void NavigateGuidance(GuidanceTarget target)
    {
        switch (target)
        {
            case GuidanceTarget.AudioRouting:
            case GuidanceTarget.MasterSwitch:
                ActiveTab = NavigationTab.Pipeline;
                break;

            case GuidanceTarget.VoiceprintCapture:
                ActiveTab = NavigationTab.Voiceprint;
                break;
        }

        _dispatcher.BeginInvoke(
            DispatcherPriority.Loaded,
            () => GuidanceRequested?.Invoke(this, target));
    }

    [RelayCommand]
    private void OpenVoiceprintTab()
    {
        NavigateGuidance(GuidanceTarget.VoiceprintCapture);
    }

    [RelayCommand]
    private void DismissQuickStart()
    {
        ShowQuickStartGuide = false;
    }

    [RelayCommand]
    private void ResetQuickStart()
    {
        ShowQuickStartGuide = true;
        ActiveTab = NavigationTab.Pipeline;
    }

    [RelayCommand(CanExecute = nameof(CanNavigateBack))]
    private void NavigateBack()
    {
        if (_navigationHistory.Count == 0)
        {
            return;
        }

        NavigationTab previous = _navigationHistory.Pop();
        CanNavigateBack = _navigationHistory.Count > 0;
        _isNavigatingBack = true;
        try
        {
            ActiveTab = previous;
        }
        finally
        {
            _isNavigatingBack = false;
        }
    }

    [RelayCommand]
    private void OpenVoiceprintFolder()
    {
        try
        {
            string? rawPath = _controller.ResolveExistingVoiceprintWavPath();
            if (!string.IsNullOrWhiteSpace(rawPath) && File.Exists(rawPath))
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = "explorer.exe",
                    Arguments = $"/select,\"{rawPath}\"",
                    UseShellExecute = true
                });
                return;
            }

            Directory.CreateDirectory(AppDataDirectoryPath);
            Process.Start(new ProcessStartInfo
            {
                FileName = AppDataDirectoryPath,
                UseShellExecute = true
            });
        }
        catch
        {
            // Ignore shell launch failures in restricted environments.
        }
    }

    [RelayCommand]
    private void OpenAppDataFolder()
    {
        try
        {
            Directory.CreateDirectory(AppDataDirectoryPath);
            Process.Start(new ProcessStartInfo
            {
                FileName = AppDataDirectoryPath,
                UseShellExecute = true
            });
        }
        catch
        {
            // Ignore shell launch failures in restricted environments.
        }
    }

    [RelayCommand]
    private void OpenExternalUrl(string? url)
    {
        if (string.IsNullOrWhiteSpace(url) ||
            !Uri.TryCreate(url, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
        {
            return;
        }

        try
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = uri.AbsoluteUri,
                UseShellExecute = true
            });
        }
        catch
        {
            // Ignore shell launch failures in restricted environments.
        }
    }

    private bool CanTogglePipeline() => !IsBusy;

    [RelayCommand(CanExecute = nameof(CanTogglePipeline))]
    private async Task TogglePipelineAsync()
    {
        await SetPipelineRunningAsync(!_controller.IsPipelineRunning);
    }

    [RelayCommand]
    private void RefreshDevices()
    {
        bool prevHydrating = _isHydrating;
        _isHydrating = true;
        try
        {
            IReadOnlyList<AudioDeviceInfo> captures = _controller.GetCaptureDevices();
            IReadOnlyList<AudioDeviceInfo> renders = _controller.GetRenderDevices();

            CaptureDevices.Clear();
            foreach (AudioDeviceInfo dev in captures)
            {
                CaptureDevices.Add(dev);
            }

            RenderDevices.Clear();
            foreach (AudioDeviceInfo dev in renders)
            {
                RenderDevices.Add(dev);
            }

            string? savedInputId = _controller.Settings.SelectedInputDeviceId;
            string? savedOutputId = _controller.Settings.SelectedOutputDeviceId;

            SelectedCaptureDevice = captures.FirstOrDefault(d => string.Equals(d.DeviceId, savedInputId, StringComparison.OrdinalIgnoreCase))
                ?? captures.FirstOrDefault(d => d.IsDefault)
                ?? captures.FirstOrDefault();

            SelectedRenderDevice = renders.FirstOrDefault(d => string.Equals(d.DeviceId, savedOutputId, StringComparison.OrdinalIgnoreCase))
                ?? renders.FirstOrDefault(d => d.IsVirtualAudioDevice)
                ?? renders.FirstOrDefault(d => d.IsDefault)
                ?? renders.FirstOrDefault();

            VoiceComm?.RefreshOutputDevices(renders);
        }
        finally
        {
            _isHydrating = prevHydrating;
        }
    }

    [RelayCommand(AllowConcurrentExecutions = true)]
    private async Task RecordVoiceprintAsync()
    {
        if (IsRecording)
        {
            if (!_isStoppingRecording)
            {
                _isStoppingRecording = true;
                try { _voiceprintRecordCts?.Cancel(); } catch { }
                _controller.StopVoiceprintRecording();
                _recordingMessageKind = RecordingMessageKind.Stopping;
                RecordingStatusText = AppStrings.Current.RecordingStoppingStatus;
            }
            return;
        }

        if (IsBusy)
        {
            return;
        }

        var recordCts = new CancellationTokenSource();
        _voiceprintRecordCts = recordCts;
        // Stop any active or in-flight sample audition cleanly off the UI thread before recording begins.
        Interlocked.Increment(ref _samplePlaybackSeq);
        IsPlayingSample = false;
        IsRecording = true;
        _isStoppingRecording = false;
        Volatile.Write(ref _latestRecordingProgress, null);
        RecordingProgress = 0;
        RecordingLevel = 0;
        _recordingMessageKind = RecordingMessageKind.Idle;
        RecordingStatusText = AppStrings.Current.RecordingActiveDefaultStatus;

        try
        {
            await Task.Run(() =>
            {
                lock (_samplePlaybackLock)
                {
                    if (!_disposed)
                    {
                        _controller.StopSamplePlayback();
                    }
                }
            }, recordCts.Token);
            await EnsureSelectedDevicesAppliedAsync(recordCts.Token);
            recordCts.Token.ThrowIfCancellationRequested();
            VoiceprintProfileInfo profile = await _controller.RecordAndEnrollVoiceprintAsync(5.0, recordCts.Token);
            RecordingProgress = 100;
            RecordingLevel = 0;
            _lastCompletedDurationSeconds = profile.SourceDurationSeconds;
            _recordingMessageKind = RecordingMessageKind.Completed;
            RecordingStatusText = AppStrings.Current.FormatRecordingCompleted(profile.SourceDurationSeconds);
            RefreshVoiceprintStatus();
        }
        catch (OperationCanceledException)
        {
            _recordingMessageKind = RecordingMessageKind.Canceled;
            RecordingStatusText = AppStrings.Current.RecordingCanceledStatus;
            RecordingProgress = 0;
            RecordingLevel = 0;
        }
        catch (Exception ex)
        {
            _lastRecordingError = ex.Message;
            _recordingMessageKind = RecordingMessageKind.RecordingFailed;
            RecordingStatusText = AppStrings.Current.FormatRecordingFailed(ex.Message);
            RecordingProgress = 0;
            RecordingLevel = 0;
        }
        finally
        {
            Volatile.Write(ref _latestRecordingProgress, null);
            if (ReferenceEquals(_voiceprintRecordCts, recordCts))
            {
                _voiceprintRecordCts = null;
            }
            recordCts.Dispose();
            _isStoppingRecording = false;
            IsRecording = false;
        }
    }

    private bool CanPlaySample() => HasRawVoiceprint && !IsRecording && !IsBusy;

    [RelayCommand(CanExecute = nameof(CanPlaySample))]
    private void PlaySample()
    {
        int seq = Interlocked.Increment(ref _samplePlaybackSeq);
        if (IsPlayingSample)
        {
            IsPlayingSample = false;
            _ = Task.Run(() =>
            {
                lock (_samplePlaybackLock)
                {
                    if (!_disposed && Volatile.Read(ref _samplePlaybackSeq) == seq)
                    {
                        _controller.StopSamplePlayback();
                    }
                }
            });
            return;
        }

        IsPlayingSample = true;
        _ = Task.Run(() =>
        {
            lock (_samplePlaybackLock)
            {
                if (_disposed || Volatile.Read(ref _samplePlaybackSeq) != seq)
                {
                    return;
                }

                try
                {
                    _controller.StartSamplePlayback();
                }
                catch (Exception ex)
                {
                    BeginInvokeOnUi(() =>
                    {
                        if (_disposed || Volatile.Read(ref _samplePlaybackSeq) != seq)
                        {
                            return;
                        }

                        IsPlayingSample = false;
                        _lastRecordingError = ex.Message;
                        _recordingMessageKind = RecordingMessageKind.PlaybackFailed;
                        RecordingStatusText = AppStrings.Current.FormatPlaybackFailed(ex.Message);
                    });
                }
            }
        });
    }

    private bool CanRebuildCache() => HasRawVoiceprint && !IsRecording && !IsBusy;

    [RelayCommand(CanExecute = nameof(CanRebuildCache))]
    private async Task RebuildCacheAsync()
    {
        BeginBusy();
        _recordingMessageKind = RecordingMessageKind.Rebuilding;
        RecordingStatusText = AppStrings.Current.RebuildingCacheStatus;
        try
        {
            await _controller.RebuildVoiceprintCacheAsync(forceRebuild: true);
            RefreshVoiceprintStatus();
            _recordingMessageKind = RecordingMessageKind.Rebuilt;
            RecordingStatusText = AppStrings.Current.RebuildCacheDoneStatus;
        }
        catch (Exception ex)
        {
            _lastRecordingError = ex.Message;
            _recordingMessageKind = RecordingMessageKind.RebuildFailed;
            RecordingStatusText = AppStrings.Current.FormatRebuildFailed(ex.Message);
        }
        finally
        {
            EndBusy();
        }
    }

    [RelayCommand]
    private void ApplyCoreSelection()
    {
        (ulong mask, ushort group) = CollectSelectedCoreMask();
        if (mask == 0)
        {
            CpuTopologyInfo topology = _controller.CpuTopology;
            mask = topology.RecommendedCoreMask;
            group = topology.RecommendedProcessorGroup;
        }
        ApplyMaskSelectionToCoreItems(mask, group);

        bool prev = _isHydrating;
        _isHydrating = true;
        try
        {
            AutoAffinityEnabled = false;
        }
        finally
        {
            _isHydrating = prev;
        }

        _controller.UpdateCpuAffinity(false, mask, group);
    }

    [RelayCommand]
    private void ShowWindow()
    {
        ShowWindowRequested?.Invoke(this, EventArgs.Empty);
    }

    [RelayCommand]
    private void ExitApplication()
    {
        ExitRequested?.Invoke(this, EventArgs.Empty);
    }

    private async Task SetPipelineRunningAsync(bool shouldRun)
    {
        BeginBusy();
        try
        {
            if (shouldRun)
            {
                StatusBadgeText = AppStrings.Current.StatusStarting;
                await EnsureSelectedDevicesAppliedAsync();
                await _controller.StartPipelineAsync();
            }
            else
            {
                await _controller.StopPipelineAsync();
            }
        }
        catch (Exception ex)
        {
            RecordFaultStatus(ex.Message, AppStrings.Current.FormatStatusFaulted(ex.Message));
        }
        finally
        {
            SetPipelineRunningFlagFromTelemetry(_controller.IsPipelineRunning);
            EndBusy();
        }
    }

    private void RecordFaultStatus(string rawError, string formattedBadge)
    {
        SetPipelineRunningFlagFromTelemetry(_controller.IsPipelineRunning);
        StatusKind = PipelineStatusKind.Faulted;
        _lastStatusError = rawError;
        StatusBadgeText = formattedBadge;
        InputLevelPercent = 0;
        OutputLevelPercent = 0;
        VadLiveProbText = "--";
        _cachedLatencyMs = int.MinValue;
        _cachedInfTenths = int.MinValue;
        _cachedVadProbHundredths = int.MinValue;

        TelemetrySnapshot faultSnapshot = TelemetrySnapshot.Idle with
        {
            TimestampUtc = DateTimeOffset.UtcNow,
            State = PipelineRunState.Faulted,
            StatusText = formattedBadge,
            ActiveBackendDescription = _controller.ActiveProviderSummary
        };
        Volatile.Write(ref _latestSnapshot, faultSnapshot);
        lock (_telemetryFilterLock)
        {
            _lastTrayRunState = PipelineRunState.Faulted;
            _lastTraySleeping = false;
        }
    }

    private async Task EnsureSelectedDevicesAppliedAsync(CancellationToken cancellationToken = default)
    {
        string? uiInputId = SelectedCaptureDevice?.DeviceId;
        string? uiOutputId = SelectedRenderDevice?.DeviceId;
        bool inputMismatch = !string.IsNullOrWhiteSpace(uiInputId) &&
                             !string.Equals(_controller.Settings.SelectedInputDeviceId, uiInputId, StringComparison.OrdinalIgnoreCase);
        bool outputMismatch = !string.IsNullOrWhiteSpace(uiOutputId) &&
                              !string.Equals(_controller.Settings.SelectedOutputDeviceId, uiOutputId, StringComparison.OrdinalIgnoreCase);
        if (inputMismatch || outputMismatch)
        {
            await _controller.SetDevicesAsync(uiInputId, uiOutputId, cancellationToken);
        }
    }

    private async Task ApplySelectedDevicesAsync()
    {
        try
        {
            await _controller.SetDevicesAsync(
                SelectedCaptureDevice?.DeviceId,
                SelectedRenderDevice?.DeviceId);
        }
        catch (Exception ex)
        {
            RecordFaultStatus(ex.Message, AppStrings.Current.FormatDeviceSwitchFailed(ex.Message));
        }
        finally
        {
            SetPipelineRunningFlagFromTelemetry(_controller.IsPipelineRunning);
        }
    }

    private async Task SwitchComputeOrVariantAsync(
        ComputeBackend? backend = null,
        VoxLockModelVariant? variant = null,
        bool? lowLatencyMode = null)
    {
        BeginBusy();
        try
        {
            await _controller.SwitchComputeOrVariantAsync(backend, variant, lowLatencyMode);
            if (AutoAffinityEnabled)
            {
                ApplyAutoAffinityCoreHighlights();
            }
            RefreshBackendBanner();
            RefreshVoiceprintStatus();
        }
        catch (Exception ex)
        {
            SyncComputeAndVariantFromSettings();
            string errMsg = AppStrings.Current.FormatSwitchFailed(ex.Message);
            CudaFallbackNotice = errMsg;
            HasCudaFallbackNotice = true;
            RecordFaultStatus(ex.Message, errMsg);
        }
        finally
        {
            SetPipelineRunningFlagFromTelemetry(_controller.IsPipelineRunning);
            EndBusy();
        }
    }

    private void SyncComputeAndVariantFromSettings()
    {
        bool prevHydrating = _isHydrating;
        bool prevUpdating = _updatingBackendFlags;
        _isHydrating = true;
        _updatingBackendFlags = true;
        try
        {
            AppSettings settings = _controller.Settings;
            SelectedComputeBackend = settings.ComputeBackend;
            IsCpuBackendSelected = settings.ComputeBackend == ComputeBackend.Cpu;
            IsCudaBackendSelected = settings.ComputeBackend == ComputeBackend.Cuda;
            VoxLockLowLatencyMode = settings.VoxLockLowLatencyMode;
            SelectedVoxLockVariant = IsCudaBackendSelected && VoxLockVariants.Contains(VoxLockModelVariant.Fp16)
                ? VoxLockModelVariant.Fp16
                : (VoxLockVariants.Contains(settings.VoxLockVariant) ? settings.VoxLockVariant : VoxLockModelVariant.Int8);
        }
        finally
        {
            _updatingBackendFlags = prevUpdating;
            _isHydrating = prevHydrating;
        }

        NotifyGpuVariantLockChanged();
        if (AutoAffinityEnabled)
        {
            ApplyAutoAffinityCoreHighlights();
        }
    }

    private void ApplyAutoAffinityCoreHighlights()
    {
        CpuTopologyInfo topology = _controller.CpuTopology;
        ulong mask = topology.RecommendedCoreMask;
        ushort group = topology.RecommendedProcessorGroup;
        if (VoxLockLowLatencyMode &&
            SelectedComputeBackend == ComputeBackend.Cpu &&
            CpuAffinityManager.TryGetPerformanceCoresMask(topology, out ulong pMask, out ushort pGroup, out _))
        {
            mask = pMask;
            group = pGroup;
        }
        ApplyMaskSelectionToCoreItems(mask, group);
    }

    private void PushStageFlagsToController()
    {
        _controller.UpdateStageFlags(
            VadEnabled,
            (float)Math.Clamp(VadThreshold, 0.05, 0.95),
            GtcrnEnabled,
            VoxLockEnabled,
            VoxLockSvGateEnabled);
    }

    private void HydrateFromSettingsAndTopology()
    {
        _isHydrating = true;
        _updatingBackendFlags = true;
        try
        {
            AppSettings settings = _controller.Settings;
            MonitorLoopbackEnabled = settings.MonitorLoopbackEnabled;
            VadEnabled = settings.VadEnabled;
            VadThreshold = Math.Clamp(settings.VadThreshold, 0.05, 0.95);
            VadThresholdText = $"{VadThreshold:F2}";
            GtcrnEnabled = settings.GtcrnEnabled;
            VoxLockEnabled = settings.VoxLockEnabled;
            SelectedVoxLockVariant = VoxLockVariants.Contains(settings.VoxLockVariant)
                ? settings.VoxLockVariant
                : VoxLockModelVariant.Int8;
            VoxLockLowLatencyMode = settings.VoxLockLowLatencyMode;
            VoxLockSvGateEnabled = settings.VoxLockSvGateEnabled;

            SelectedComputeBackend = settings.ComputeBackend;
            IsCpuBackendSelected = settings.ComputeBackend == ComputeBackend.Cpu;
            IsCudaBackendSelected = settings.ComputeBackend == ComputeBackend.Cuda;
            if (IsCudaBackendSelected && VoxLockVariants.Contains(VoxLockModelVariant.Fp16))
            {
                SelectedVoxLockVariant = VoxLockModelVariant.Fp16;
            }

            AutoAffinityEnabled = settings.AutoAffinityEnabled;

            SelectedLanguage = settings.Language;
            SelectedThemePreference = settings.ThemePreference;
            MinimizeToTrayEnabled = settings.MinimizeToTrayEnabled;
            LaunchOnStartupEnabled = WindowsStartupService.IsStartupEnabled();
            IsDarkThemeActive = DwmBackdropHelper.IsDarkThemeActive();

            CpuTopologyInfo topology = _controller.CpuTopology;
            BuildCpuTopologyUi(topology, settings);
            _latestActiveCoreRawDescription = topology.RecommendedDescription;
        }
        finally
        {
            _updatingBackendFlags = false;
            _isHydrating = false;
        }
    }

    private void BuildCpuTopologyUi(CpuTopologyInfo topology, AppSettings settings)
    {
        CpuTopologySummary = AppStrings.Current.FormatCpuTopologySummary(topology);

        CoreMatrixItems.Clear();
        ulong activeMask;
        ushort activeGroup;
        if (settings.AutoAffinityEnabled || settings.SelectedCoreMask == 0)
        {
            if (settings.VoxLockLowLatencyMode &&
                settings.ComputeBackend == ComputeBackend.Cpu &&
                CpuAffinityManager.TryGetPerformanceCoresMask(topology, out ulong pMask, out ushort pGroup, out _))
            {
                activeMask = pMask;
                activeGroup = pGroup;
            }
            else
            {
                activeMask = topology.RecommendedCoreMask;
                activeGroup = topology.RecommendedProcessorGroup;
            }
        }
        else
        {
            activeMask = settings.SelectedCoreMask;
            activeGroup = settings.SelectedProcessorGroup;
        }

        foreach (PhysicalCoreInfo core in topology.PhysicalCores)
        {
            var item = new CpuCoreItemViewModel(core)
            {
                IsSelected = core.ProcessorGroup == activeGroup && (core.LogicalProcessorMask & activeMask) != 0
            };
            CoreMatrixItems.Add(item);
        }
    }

    private void ApplyMaskSelectionToCoreItems(ulong mask, ushort group)
    {
        foreach (CpuCoreItemViewModel item in CoreMatrixItems)
        {
            item.IsSelected = item.ProcessorGroup == group && (item.BitMask & mask) != 0;
        }
    }

    private (ulong Mask, ushort Group) CollectSelectedCoreMask()
    {
        var groupMasks = new Dictionary<ushort, (ulong Mask, int Count)>();

        foreach (CpuCoreItemViewModel item in CoreMatrixItems)
        {
            if (!item.IsSelected)
            {
                continue;
            }

            groupMasks.TryGetValue(item.ProcessorGroup, out (ulong Mask, int Count) existing);
            groupMasks[item.ProcessorGroup] = (existing.Mask | item.BitMask, existing.Count + 1);
        }

        if (groupMasks.Count == 0)
        {
            return (0, 0);
        }

        ushort bestGroup = 0;
        ulong bestMask = 0;
        int bestCount = -1;
        foreach (KeyValuePair<ushort, (ulong Mask, int Count)> kv in groupMasks)
        {
            if (kv.Value.Count > bestCount || (kv.Value.Count == bestCount && kv.Key < bestGroup))
            {
                bestGroup = kv.Key;
                bestMask = kv.Value.Mask;
                bestCount = kv.Value.Count;
            }
        }

        return (bestMask, bestGroup);
    }

    private void RefreshBackendBanner()
    {
        BackendStatusBanner = AppStrings.Current.FormatBackendBanner(
            _controller.Settings.ComputeBackend,
            _controller.IsCudaFallbackActive);

        if (_controller.IsCudaFallbackActive)
        {
            CudaFallbackNotice = string.IsNullOrWhiteSpace(_controller.ProviderFallbackWarning)
                ? AppStrings.Current.FormatCudaFallbackDefault()
                : _controller.ProviderFallbackWarning;
            HasCudaFallbackNotice = true;
        }
        else
        {
            CudaFallbackNotice = null;
            HasCudaFallbackNotice = false;
        }
    }

    private void RefreshVoiceprintStatus()
    {
        string? rawPath = _controller.ResolveExistingVoiceprintWavPath();
        HasRawVoiceprint = rawPath is not null;

        VoiceprintProfileInfo? profile = _controller.CurrentVoiceprint;
        HasVoiceprintCache = _controller.HasEnrolledVoiceprint && profile is not null;

        if (HasVoiceprintCache && profile is not null)
        {
            VoiceprintStatusText = profile.LoadedFromCache
                ? AppStrings.Current.VoiceprintReadyCached
                : AppStrings.Current.VoiceprintReadyFresh;
            string fileName = Path.GetFileName(profile.SourceWavPath);
            VoiceprintDetailText = AppStrings.Current.FormatVoiceprintDetail(
                fileName,
                profile.SourceDurationSeconds,
                SelectedVoxLockVariant);
        }
        else if (HasRawVoiceprint)
        {
            VoiceprintStatusText = AppStrings.Current.VoiceprintWaitingRebuild;
            VoiceprintDetailText = Path.GetFileName(rawPath)!;
        }
        else
        {
            VoiceprintStatusText = AppStrings.Current.VoiceprintNotEnrolled;
            VoiceprintDetailText = AppStrings.Current.VoiceprintPromptDetail;
        }
    }

    private void RefreshLocalizedTexts()
    {
        OnPropertyChanged(nameof(ActiveTabTitle));
        OnPropertyChanged(nameof(AboutCardTitle));
        OnPropertyChanged(nameof(OpenFolderButtonText));
        OnPropertyChanged(nameof(ResetQuickStartButtonText));
        OnPropertyChanged(nameof(TelemetryStripTitle));
        OnPropertyChanged(nameof(VadLiveProbPrefix));

        PromptReadText = AppStrings.Current.VoiceprintPromptText;

        CpuTopologyInfo topology = _controller.CpuTopology;
        CpuTopologySummary = AppStrings.Current.FormatCpuTopologySummary(topology);
        TelemetryCoreText = AppStrings.Current.FormatShortCoreDescription(
            _latestActiveCoreRawDescription ?? topology.RecommendedDescription,
            topology);

        foreach (CpuCoreItemViewModel core in CoreMatrixItems)
        {
            core.RefreshLocalization();
        }

        RefreshBackendBanner();
        RefreshVoiceprintStatus();
        RefreshStatusFromSnapshot();
        RefreshRecordingStatusText();
        NotifyVariantLabelsRefreshed();
        NotifyGpuVariantLockChanged();
        VoiceComm?.RefreshLocalization();
    }

    private void NotifyGpuVariantLockChanged()
    {
        OnPropertyChanged(nameof(IsVoxLockVariantLockedByGpu));
        OnPropertyChanged(nameof(CanSelectVoxLockVariant));
        OnPropertyChanged(nameof(VoxLockVariantLockTooltip));
    }

    private void RefreshStatusFromSnapshot()
    {
        if (StatusKind == PipelineStatusKind.Faulted && !string.IsNullOrWhiteSpace(_lastStatusError))
        {
            StatusBadgeText = AppStrings.Current.FormatStatusFaulted(_lastStatusError);
            return;
        }

        if (_latestSnapshot is { } snapshot)
        {
            ApplyTelemetrySnapshot(snapshot);
            return;
        }

        StatusKind = PipelineStatusKind.Idle;
        StatusBadgeText = AppStrings.Current.StatusStopped;
    }

    private void RefreshRecordingStatusText()
    {
        if (IsRecording)
        {
            RecordingStatusText = AppStrings.Current.RecordingActiveDefaultStatus;
            return;
        }

        RecordingStatusText = _recordingMessageKind switch
        {
            RecordingMessageKind.Stopping => AppStrings.Current.RecordingStoppingStatus,
            RecordingMessageKind.Completed => AppStrings.Current.FormatRecordingCompleted(_lastCompletedDurationSeconds),
            RecordingMessageKind.Canceled => AppStrings.Current.RecordingCanceledStatus,
            RecordingMessageKind.Rebuilding => AppStrings.Current.RebuildingCacheStatus,
            RecordingMessageKind.Rebuilt => AppStrings.Current.RebuildCacheDoneStatus,
            RecordingMessageKind.RecordingFailed when !string.IsNullOrEmpty(_lastRecordingError) =>
                AppStrings.Current.FormatRecordingFailed(_lastRecordingError),
            RecordingMessageKind.PlaybackFailed when !string.IsNullOrEmpty(_lastRecordingError) =>
                AppStrings.Current.FormatPlaybackFailed(_lastRecordingError),
            RecordingMessageKind.RebuildFailed when !string.IsNullOrEmpty(_lastRecordingError) =>
                AppStrings.Current.FormatRebuildFailed(_lastRecordingError),
            _ => AppStrings.Current.RecordingIdleStatus
        };
    }

    private void NotifyVariantLabelsRefreshed()
    {
        OnPropertyChanged(nameof(VoxLockVariants));
        OnPropertyChanged(nameof(SelectedVoxLockVariant));
    }

    private void SetPipelineRunningFlagFromTelemetry(bool running)
    {
        if (IsPipelineRunning == running)
        {
            return;
        }

        _updatingPipelineFlagFromTelemetry = true;
        try
        {
            IsPipelineRunning = running;
        }
        finally
        {
            _updatingPipelineFlagFromTelemetry = false;
        }
    }

    public void SetWindowActiveForTelemetry(bool isActive)
    {
        bool wasActive = _isWindowActiveForTelemetry;
        _isWindowActiveForTelemetry = isActive;
        VoiceComm?.SetSectionAndWindowActive(IsVoiceCommSectionActive, isActive);

        if (!isActive && wasActive)
        {
            // If hiding to tray while in transient VAD Sleeping state, normalize tray badge to Running
            // so the tray tooltip doesn't remain stuck on "Sleeping" indefinitely while hidden.
            bool shouldNormalizeSleeping = false;
            lock (_telemetryFilterLock)
            {
                TelemetrySnapshot? current = Volatile.Read(ref _latestSnapshot);
                if (current is { State: PipelineRunState.Running })
                {
                    _lastTrayRunState = PipelineRunState.Running;
                    _lastTraySleeping = false;
                    shouldNormalizeSleeping = true;
                }
            }

            if (shouldNormalizeSleeping)
            {
                BeginInvokeOnUi(() =>
                {
                    if (!_disposed && !_isWindowActiveForTelemetry && StatusKind == PipelineStatusKind.Sleeping)
                    {
                        StatusKind = PipelineStatusKind.Running;
                        StatusBadgeText = AppStrings.Current.StatusRunning;
                    }
                });
            }
            return;
        }

        if (isActive && !wasActive)
        {
            TelemetrySnapshot? snapshot = Volatile.Read(ref _latestSnapshot);
            if (snapshot is not null)
            {
                Interlocked.Exchange(ref _lastUiTelemetryTick, Stopwatch.GetTimestamp());
                BeginInvokeOnUi(() =>
                {
                    if (!_disposed)
                    {
                        ApplyTelemetrySnapshot(snapshot);
                    }
                });
            }
        }
    }

    private void ApplyTelemetrySnapshot(TelemetrySnapshot snapshot)
    {
        switch (snapshot.State)
        {
            case PipelineRunState.Running:
                SetPipelineRunningFlagFromTelemetry(true);
                if (_isWindowActiveForTelemetry && VadEnabled && !snapshot.VadSpeechActive)
                {
                    StatusKind = PipelineStatusKind.Sleeping;
                    if (!string.Equals(StatusBadgeText, AppStrings.Current.StatusSleeping, StringComparison.Ordinal))
                    {
                        StatusBadgeText = AppStrings.Current.StatusSleeping;
                    }
                }
                else
                {
                    StatusKind = PipelineStatusKind.Running;
                    if (!string.Equals(StatusBadgeText, AppStrings.Current.StatusRunning, StringComparison.Ordinal))
                    {
                        StatusBadgeText = AppStrings.Current.StatusRunning;
                    }
                }

                if (!_isWindowActiveForTelemetry || ActiveTab != NavigationTab.Pipeline)
                {
                    break;
                }

                int roundedLatencyMs = (int)Math.Round(snapshot.LatencyMs);
                if (_cachedLatencyMs != roundedLatencyMs)
                {
                    _cachedLatencyMs = roundedLatencyMs;
                    TelemetryLatencyText = $"~{roundedLatencyMs:0} ms";
                }

                int infTenths = (int)Math.Round(snapshot.FrameInferenceMs * 10.0);
                if (_cachedInfTenths != infTenths)
                {
                    _cachedInfTenths = infTenths;
                    TelemetryInferenceText = $"{snapshot.FrameInferenceMs:0.0} ms";
                }

                _latestActiveCoreRawDescription = snapshot.ActiveCoreDescription;
                AppLanguage currentLang = AppStrings.Current.Language;
                if (!string.Equals(_cachedCoreRaw, snapshot.ActiveCoreDescription, StringComparison.Ordinal) ||
                    _cachedCoreLang != currentLang)
                {
                    _cachedCoreRaw = snapshot.ActiveCoreDescription;
                    _cachedCoreLang = currentLang;
                    TelemetryCoreText = AppStrings.Current.FormatShortCoreDescription(
                        snapshot.ActiveCoreDescription,
                        _controller.CpuTopology);
                }

                double inPct = RmsToMeterPercent(snapshot.InputRms);
                if ((inPct == 0.0 && InputLevelPercent != 0.0) || Math.Abs(InputLevelPercent - inPct) >= 0.2)
                {
                    InputLevelPercent = inPct;
                }

                double outPct = RmsToMeterPercent(snapshot.OutputRms);
                if ((outPct == 0.0 && OutputLevelPercent != 0.0) || Math.Abs(OutputLevelPercent - outPct) >= 0.2)
                {
                    OutputLevelPercent = outPct;
                }

                int vadHundredths = (int)Math.Round(snapshot.VadProbability * 100.0);
                if (_cachedVadProbHundredths != vadHundredths ||
                    _cachedVadSpeechActive != snapshot.VadSpeechActive ||
                    _cachedVadEnabled != VadEnabled ||
                    _cachedVadLang != currentLang)
                {
                    _cachedVadProbHundredths = vadHundredths;
                    _cachedVadSpeechActive = snapshot.VadSpeechActive;
                    _cachedVadEnabled = VadEnabled;
                    _cachedVadLang = currentLang;
                    VadLiveProbText = AppStrings.Current.FormatVadLiveProb(
                        snapshot.VadProbability,
                        snapshot.VadSpeechActive,
                        VadEnabled);
                }
                break;

            case PipelineRunState.Starting:
                StatusKind = PipelineStatusKind.Idle;
                StatusBadgeText = AppStrings.Current.StatusStarting;
                break;

            case PipelineRunState.Faulted:
                SetPipelineRunningFlagFromTelemetry(false);
                StatusKind = PipelineStatusKind.Faulted;
                _lastStatusError = snapshot.StatusText;
                StatusBadgeText = string.IsNullOrWhiteSpace(snapshot.StatusText)
                    ? AppStrings.Current.StatusFaultedPrefix
                    : snapshot.StatusText;
                InputLevelPercent = 0;
                OutputLevelPercent = 0;
                VadLiveProbText = "--";
                _cachedLatencyMs = int.MinValue;
                _cachedInfTenths = int.MinValue;
                _cachedVadProbHundredths = int.MinValue;
                break;

            default:
                SetPipelineRunningFlagFromTelemetry(false);
                StatusKind = PipelineStatusKind.Idle;
                StatusBadgeText = AppStrings.Current.StatusStopped;
                TelemetryLatencyText = "--";
                TelemetryInferenceText = "--";
                InputLevelPercent = 0;
                OutputLevelPercent = 0;
                VadLiveProbText = "--";
                _cachedLatencyMs = int.MinValue;
                _cachedInfTenths = int.MinValue;
                _cachedVadProbHundredths = int.MinValue;
                break;
        }
    }

    private void OnAppLanguageChanged(object? sender, EventArgs e)
    {
        BeginInvokeOnUi(() =>
        {
            if (_disposed)
            {
                return;
            }

            if (SelectedLanguage != AppStrings.Current.Language)
            {
                bool prev = _isHydrating;
                _isHydrating = true;
                try
                {
                    SelectedLanguage = AppStrings.Current.Language;
                }
                finally
                {
                    _isHydrating = prev;
                }
            }

            RefreshLocalizedTexts();
        });
    }

    private void OnDwmThemeChanged(object? sender, AppThemePreference preference)
    {
        BeginInvokeOnUi(() =>
        {
            if (_disposed)
            {
                return;
            }

            if (SelectedThemePreference != preference)
            {
                bool prev = _isHydrating;
                _isHydrating = true;
                try
                {
                    SelectedThemePreference = preference;
                }
                finally
                {
                    _isHydrating = prev;
                }
            }

            IsDarkThemeActive = DwmBackdropHelper.IsDarkThemeActive();
        });
    }

    internal void SimulateTelemetryForSelfTest(TelemetrySnapshot snapshot) =>
        OnControllerTelemetryUpdated(this, snapshot);

    private void OnControllerTelemetryUpdated(object? sender, TelemetrySnapshot snapshot)
    {
        Volatile.Write(ref _latestSnapshot, snapshot);

        bool sleeping = VadEnabled && snapshot.State == PipelineRunState.Running && !snapshot.VadSpeechActive;

        lock (_telemetryFilterLock)
        {
            if (!_isWindowActiveForTelemetry)
            {
                // When minimized/hidden in tray, only dispatch UI/tray updates on coarse PipelineRunState changes
                // (skipping rapid VAD speech/sleep toggles) for zero background UI churn.
                if (snapshot.State == _lastTrayRunState)
                {
                    return;
                }

                _lastTrayRunState = snapshot.State;
                _lastTraySleeping = false;
            }
            else if (snapshot.State == PipelineRunState.Running && ActiveTab != NavigationTab.Pipeline)
            {
                if (snapshot.State == _lastTrayRunState && sleeping == _lastTraySleeping)
                {
                    return;
                }

                _lastTrayRunState = snapshot.State;
                _lastTraySleeping = sleeping;
            }
            else
            {
                _lastTrayRunState = snapshot.State;
                _lastTraySleeping = sleeping;

                if (snapshot.State == PipelineRunState.Running)
                {
                    Interlocked.Exchange(ref _lastUiTelemetryTick, Stopwatch.GetTimestamp());
                }
            }
        }

        if (_dispatcher.CheckAccess())
        {
            ApplyPendingUiTelemetry();
        }
        else if (Interlocked.CompareExchange(ref _uiTelemetryQueued, 1, 0) == 0)
        {
            _dispatcher.BeginInvoke(DispatcherPriority.DataBind, _applyLatestTelemetryUiAction);
        }
    }

    private void ApplyPendingUiTelemetry()
    {
        Interlocked.Exchange(ref _uiTelemetryQueued, 0);
        if (_disposed)
        {
            return;
        }

        TelemetrySnapshot? current = Volatile.Read(ref _latestSnapshot);
        if (current is not null)
        {
            ApplyTelemetrySnapshot(current);
        }
    }

    private void OnControllerPipelineFaulted(object? sender, Exception ex)
    {
        BeginInvokeOnUi(() =>
        {
            if (_disposed)
            {
                return;
            }

            SetPipelineRunningFlagFromTelemetry(false);
            StatusKind = PipelineStatusKind.Faulted;
            _lastStatusError = ex.Message;
            StatusBadgeText = AppStrings.Current.FormatStatusFaulted(ex.Message);
            InputLevelPercent = 0;
            OutputLevelPercent = 0;
        });
    }

    private void OnControllerRecordingProgress(object? sender, VoiceprintRecordingProgress progress)
    {
        Volatile.Write(ref _latestRecordingProgress, progress);

        if (progress.IsRecording && progress.Progress < 1.0)
        {
            long nowTick = Stopwatch.GetTimestamp();
            long prevTick = Interlocked.Read(ref _lastRecordingUiTick);
            double elapsedMs = (nowTick - prevTick) * 1000.0 / Stopwatch.Frequency;
            if (prevTick != 0 && elapsedMs < 65.0)
            {
                return;
            }
            Interlocked.Exchange(ref _lastRecordingUiTick, nowTick);
        }

        if (_dispatcher.CheckAccess())
        {
            ApplyPendingRecordingProgress();
        }
        else if (Interlocked.CompareExchange(ref _recordingProgressQueued, 1, 0) == 0)
        {
            _dispatcher.BeginInvoke(DispatcherPriority.DataBind, _applyLatestRecordingProgressAction);
        }
    }

    private void ApplyPendingRecordingProgress()
    {
        Interlocked.Exchange(ref _recordingProgressQueued, 0);
        if (_disposed || !IsRecording)
        {
            return;
        }

        VoiceprintRecordingProgress? progress = Volatile.Read(ref _latestRecordingProgress);
        if (progress is null)
        {
            return;
        }

        RecordingProgress = Math.Clamp(progress.Progress * 100.0, 0.0, 100.0);
        RecordingLevel = RmsToMeterPercent(progress.RmsLevel);
        if (progress.IsRecording && !_isStoppingRecording)
        {
            RecordingStatusText = AppStrings.Current.FormatRecordingProgress(
                progress.ElapsedSeconds,
                progress.TotalSeconds);
        }
    }

    private void OnControllerPlaybackStopped(object? sender, EventArgs e)
    {
        int seq = Volatile.Read(ref _samplePlaybackSeq);
        BeginInvokeOnUi(() =>
        {
            if (!_disposed && Volatile.Read(ref _samplePlaybackSeq) == seq && !_controller.IsPlayingSample)
            {
                IsPlayingSample = false;
            }
        });
    }

    private void OnControllerVoiceprintChanged(object? sender, EventArgs e)
    {
        BeginInvokeOnUi(() =>
        {
            if (!_disposed)
            {
                RefreshVoiceprintStatus();
            }
        });
    }

    private void OnControllerBackendStateChanged(object? sender, EventArgs e)
    {
        BeginInvokeOnUi(() =>
        {
            if (!_disposed)
            {
                RefreshBackendBanner();
            }
        });
    }

    private void BeginInvokeOnUi(Action action)
    {
        if (_dispatcher.CheckAccess())
        {
            action();
        }
        else
        {
            _dispatcher.BeginInvoke(DispatcherPriority.DataBind, action);
        }
    }

    private static double RmsToMeterPercent(float rms)
    {
        if (rms <= 1e-5f)
        {
            return 0.0;
        }

        double db = 20.0 * Math.Log10(rms);
        return Math.Clamp((db + 60.0) / 57.0 * 100.0, 0.0, 100.0);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        try { _voiceprintRecordCts?.Cancel(); } catch { }
        AppStrings.Current.LanguageChanged -= OnAppLanguageChanged;
        DwmBackdropHelper.ThemeChanged -= OnDwmThemeChanged;

        _controller.TelemetryUpdated -= OnControllerTelemetryUpdated;
        _controller.PipelineFaulted -= OnControllerPipelineFaulted;
        _controller.RecordingProgress -= OnControllerRecordingProgress;
        _controller.PlaybackStopped -= OnControllerPlaybackStopped;
        _controller.VoiceprintChanged -= OnControllerVoiceprintChanged;
        _controller.BackendStateChanged -= OnControllerBackendStateChanged;
        VoiceComm.Dispose();
        _controller.Dispose();
    }
}
