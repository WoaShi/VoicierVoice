using System.Collections.Concurrent;
using System.Collections.ObjectModel;
using System.IO;
using System.Net.Http;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;
using VoiceLockStudio.Services.Comm;
using VoiceLockStudio.Services.Localization;

namespace VoiceLockStudio.ViewModels;

public enum VoiceCommPageMode
{
    Overview,
    BrowserSetup,
    RequirePlugin,
    WaitingVoiceChannel,
    ActiveChannel
}

public sealed partial class CommPlatformCardItem : ObservableObject
{
    public CommPlatformCardItem(VoiceCommPlatform platform)
    {
        Platform = platform;
        DisplayName = platform.GetDisplayName();
        LogoSource = LoadFrozenLogo(platform.GetLogoResourceUri());
    }

    public VoiceCommPlatform Platform { get; }
    public string DisplayName { get; }
    public ImageSource? LogoSource { get; }
    public bool IsBeta => Platform is VoiceCommPlatform.Kook or VoiceCommPlatform.Discord;

    private static ImageSource? LoadFrozenLogo(string packUri)
    {
        try
        {
            var bmp = new BitmapImage();
            bmp.BeginInit();
            bmp.UriSource = new Uri(packUri, UriKind.Absolute);
            bmp.CacheOption = BitmapCacheOption.OnLoad;
            bmp.EndInit();
            bmp.Freeze();
            return bmp;
        }
        catch
        {
            return null;
        }
    }
}

public sealed partial class CommBrowserCardViewModel : ObservableObject
{
    public CommBrowserCardViewModel(DetectedBrowserInfo info)
    {
        Info = info;
    }

    public DetectedBrowserInfo Info { get; }
    public string DisplayName => Info.DisplayName;
    public string ExecutablePath => Info.ExecutablePath;
    public ImageSource? Icon => Info.Icon;
    public bool HasIcon => Info.Icon is not null;

    [ObservableProperty]
    private bool _isTampermonkeyInstalled;

    [ObservableProperty]
    private bool _isUserscriptInstalled;

    [ObservableProperty]
    private bool _isChromiumUserScriptsWarningNeeded;

    public bool HasExtensionsPageUrl => !string.IsNullOrWhiteSpace(Info.ExtensionsPageUrl);

    public void SyncFromInfo()
    {
        IsTampermonkeyInstalled = Info.IsTampermonkeyInstalled;
        IsUserscriptInstalled = Info.IsUserscriptInstalled;
        IsChromiumUserScriptsWarningNeeded = Info.IsChromiumUserScriptsWarningNeeded;
    }
}

public sealed partial class CommSpeakerItemViewModel : ObservableObject
{
    private readonly VoiceCommService _commService;
    private bool _isHydrating;

    public CommSpeakerItemViewModel(VoiceCommService commService, CommSpeakerSnapshot snapshot)
    {
        _commService = commService;
        TrackKey = snapshot.TrackKey;
        Platform = snapshot.Platform;
        SpeakerId = snapshot.SpeakerId;
        UpdateFromSnapshot(snapshot);
    }

    public string TrackKey { get; }
    public VoiceCommPlatform Platform { get; }
    public string SpeakerId { get; }

    [ObservableProperty]
    private string _displayName = string.Empty;

    [ObservableProperty]
    private string _initials = "?";

    [ObservableProperty]
    private ImageSource? _avatarImage;

    [ObservableProperty]
    private bool _hasAvatarImage;

    [ObservableProperty]
    private bool _isSpeaking;

    [ObservableProperty]
    private double _levelPercent;

    [ObservableProperty]
    private bool _vadEnabled;

    [ObservableProperty]
    private bool _gtcrnEnabled;

    [ObservableProperty]
    private bool _voxLockEnabled;

    [ObservableProperty]
    private double _volumePercent = 100.0;

    [ObservableProperty]
    private string _volumeText = "100%";

    [ObservableProperty]
    private bool _isMuted;

    [ObservableProperty]
    private bool _isVoiceprintEnrolled;

    [ObservableProperty]
    private bool _isEnrolling;

    [ObservableProperty]
    private string _voxLockEnrollText = string.Empty;

    [ObservableProperty]
    private bool _canManualEnroll;

    [ObservableProperty]
    private bool _isRecordingVoiceprint;

    [ObservableProperty]
    private double _recordingProgressPercent;

    [ObservableProperty]
    private bool _hasSavedVoiceprint;

    [ObservableProperty]
    private bool _canToggleVoxLock;

    [ObservableProperty]
    private string? _voxLockDisabledTooltip;

    [ObservableProperty]
    private string _recordBarText = string.Empty;

    [ObservableProperty]
    private string _recordBarPercentText = "0.0s / 5.0s";

    [ObservableProperty]
    private bool _canRecordVoiceprint = true;

    [ObservableProperty]
    private bool _isVoiceprintReady;

    [ObservableProperty]
    private bool _isPlayingVoiceprint;

    [ObservableProperty]
    private bool _canListenVoiceprint;

    [ObservableProperty]
    private string _listenButtonText = string.Empty;

    [ObservableProperty]
    private bool _isRecordingOrEnrolling;

    [ObservableProperty]
    private bool _showIdleRecordButton = true;

    private static readonly HttpClient AvatarHttpClient = CreateAvatarHttpClient();
    private static readonly ConcurrentDictionary<string, BitmapSource> AvatarCache = new(StringComparer.Ordinal);

    private string _lastAvatarUrl = string.Empty;

    private static HttpClient CreateAvatarHttpClient()
    {
        var client = new HttpClient
        {
            Timeout = TimeSpan.FromSeconds(8)
        };
        client.DefaultRequestHeaders.TryAddWithoutValidation("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VoicierVoice/1.0");
        return client;
    }

    public void UpdateFromSnapshot(CommSpeakerSnapshot s)
    {
        _isHydrating = true;
        try
        {
            DisplayName = string.IsNullOrWhiteSpace(s.DisplayName) ? "Speaker" : s.DisplayName;
            Initials = DisplayName.Length > 0 ? DisplayName[..1].ToUpperInvariant() : "?";
            IsSpeaking = s.IsSpeaking;
            LevelPercent = RmsToPercent(s.Rms);

            VadEnabled = s.VadEnabled;
            GtcrnEnabled = s.GtcrnEnabled;
            VoxLockEnabled = s.VoxLockEnabled;
            VolumePercent = Math.Round(s.Volume * 100.0);
            VolumeText = $"{VolumePercent:0}%";
            IsMuted = s.IsMuted;
            IsVoiceprintEnrolled = s.IsVoiceprintEnrolled;
            IsEnrolling = s.IsEnrolling;
            IsRecordingVoiceprint = s.IsRecordingVoiceprint;
            HasSavedVoiceprint = s.HasSavedVoiceprint;

            bool isDomOnly = TrackKey.StartsWith("dom:", StringComparison.Ordinal);
            bool voiceReady = s.HasSavedVoiceprint || s.IsVoiceprintEnrolled;
            CanToggleVoxLock = voiceReady && !isDomOnly;
            VoxLockDisabledTooltip = CanToggleVoxLock ? null : AppStrings.Current.VoiceCommVoxLockNeedsVoiceprintTooltip;
            CanRecordVoiceprint = !s.IsEnrolling && !isDomOnly;
            CanManualEnroll = !s.IsEnrolling && s.BufferedSpeechSeconds >= 1.5 && !isDomOnly;
            IsRecordingOrEnrolling = s.IsRecordingVoiceprint || s.IsEnrolling;
            IsVoiceprintReady = voiceReady && !IsRecordingOrEnrolling;
            ShowIdleRecordButton = !IsVoiceprintReady && !IsRecordingOrEnrolling;
            IsPlayingVoiceprint = s.IsPlayingVoiceprint;
            CanListenVoiceprint = s.HasSavedVoiceprint;
            ListenButtonText = s.IsPlayingVoiceprint
                ? AppStrings.Current.VoiceCommStopListenVoiceprintButton
                : AppStrings.Current.VoiceCommListenVoiceprintButton;

            RecordingProgressPercent = s.IsRecordingVoiceprint
                ? Math.Clamp(s.RecordingProgress * 100.0, 0.0, 100.0)
                : (voiceReady ? 100.0 : 0.0);

            if (s.IsEnrolling)
            {
                RecordBarText = AppStrings.Current.VoiceCommRecordBarEnrolling;
                RecordBarPercentText = "5.0s / 5.0s";
            }
            else if (s.IsRecordingVoiceprint)
            {
                RecordBarText = AppStrings.Current.FormatVoiceCommRecordingProgress(s.RecordedSeconds, 5.0);
                RecordBarPercentText = $"{s.RecordedSeconds:0.0}s / 5.0s";
            }
            else if (voiceReady)
            {
                RecordBarText = AppStrings.Current.FormatVoiceCommRecordBarReady(DisplayName);
                RecordBarPercentText = "5.0s";
            }
            else
            {
                RecordBarText = AppStrings.Current.VoiceCommRecordBarPrompt;
                RecordBarPercentText = "0.0s / 5.0s";
            }

            VoxLockEnrollText = s.IsEnrolling
                ? "..."
                : s.IsVoiceprintEnrolled
                    ? AppStrings.Current.VoiceCommVoiceprintEnrolledBadge
                    : s.BufferedSpeechSeconds >= 1.5
                        ? AppStrings.Current.VoiceCommEnrollVoiceprintButton
                        : AppStrings.Current.VoiceCommVoiceprintBufferingFormat(s.BufferedSpeechSeconds);

            if (!string.Equals(_lastAvatarUrl, s.AvatarUrl, StringComparison.Ordinal))
            {
                _lastAvatarUrl = s.AvatarUrl;
                LoadAvatarAsync(s.AvatarUrl);
            }
        }
        finally
        {
            _isHydrating = false;
        }
    }

    partial void OnVadEnabledChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, vadEnabled: value);
        }
    }

    partial void OnGtcrnEnabledChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, gtcrnEnabled: value);
        }
    }

    partial void OnVoxLockEnabledChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, voxLockEnabled: value);
        }
    }

    partial void OnVolumePercentChanged(double value)
    {
        double clamped = Math.Clamp(value, 0.0, 200.0);
        VolumeText = $"{clamped:0}%";
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, volume: (float)(clamped / 100.0));
        }
    }

    partial void OnIsMutedChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, isMuted: value);
        }
    }

    [RelayCommand]
    private void ToggleMute()
    {
        IsMuted = !IsMuted;
    }

    [RelayCommand]
    private async Task EnrollVoiceprintAsync()
    {
        await _commService.EnrollSpeakerVoiceprintAsync(TrackKey);
    }

    [RelayCommand]
    private void ToggleVoiceprintRecording()
    {
        _commService.ToggleSpeakerVoiceprintRecording(TrackKey);
    }

    [RelayCommand]
    private void ToggleListenVoiceprint()
    {
        _commService.ToggleSpeakerVoiceprintPlayback(TrackKey, DisplayName);
    }

    [RelayCommand]
    private void DeleteVoiceprint()
    {
        _commService.DeleteSpeakerVoiceprint(TrackKey, DisplayName);
    }

    private void LoadAvatarAsync(string url)
    {
        if (string.IsNullOrWhiteSpace(url))
        {
            AvatarImage = null;
            HasAvatarImage = false;
            return;
        }

        if (AvatarCache.TryGetValue(url, out BitmapSource? cached))
        {
            AvatarImage = cached;
            HasAvatarImage = true;
            return;
        }

        if (url.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase))
        {
            _ = DecodeAndApplyDataUriAsync(url);
            return;
        }

        if (!Uri.TryCreate(url, UriKind.Absolute, out Uri? uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
        {
            AvatarImage = null;
            HasAvatarImage = false;
            return;
        }

        AvatarImage = null;
        HasAvatarImage = false;
        _ = DownloadAndApplyAvatarAsync(url, uri);
    }

    private async Task DecodeAndApplyDataUriAsync(string url)
    {
        try
        {
            int commaIdx = url.IndexOf(',');
            if (commaIdx <= 0 || !url[..commaIdx].Contains(";base64", StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            byte[] bytes = Convert.FromBase64String(url[(commaIdx + 1)..]);
            BitmapSource? decoded = await Task.Run(() => DecodeFrozenBitmap(bytes)).ConfigureAwait(false);
            if (decoded is null)
            {
                return;
            }

            AvatarCache[url] = decoded;
            ApplyDecodedAvatarOnUi(url, decoded);
        }
        catch
        {
            // Keep initials fallback when inline avatar fails to decode.
        }
    }

    private async Task DownloadAndApplyAvatarAsync(string url, Uri uri)
    {
        try
        {
            byte[] bytes = await AvatarHttpClient.GetByteArrayAsync(uri).ConfigureAwait(false);
            BitmapSource? decoded = await Task.Run(() => DecodeFrozenBitmap(bytes)).ConfigureAwait(false);
            if (decoded is null)
            {
                return;
            }

            AvatarCache[url] = decoded;
            ApplyDecodedAvatarOnUi(url, decoded);
        }
        catch
        {
            // Keep initials fallback when avatar download/decode fails.
        }
    }

    private static BitmapSource? DecodeFrozenBitmap(byte[] bytes)
    {
        if (bytes.Length == 0)
        {
            return null;
        }

        using var ms = new MemoryStream(bytes, writable: false);
        var bmp = new BitmapImage();
        bmp.BeginInit();
        bmp.StreamSource = ms;
        bmp.DecodePixelWidth = 64;
        bmp.CacheOption = BitmapCacheOption.OnLoad;
        bmp.EndInit();
        bmp.Freeze();
        return bmp;
    }

    private void ApplyDecodedAvatarOnUi(string expectedUrl, BitmapSource bitmap)
    {
        Dispatcher? dispatcher = Application.Current?.Dispatcher;
        if (dispatcher is not null && !dispatcher.CheckAccess())
        {
            dispatcher.BeginInvoke(DispatcherPriority.DataBind, () =>
            {
                if (string.Equals(_lastAvatarUrl, expectedUrl, StringComparison.Ordinal))
                {
                    AvatarImage = bitmap;
                    HasAvatarImage = true;
                }
            });
        }
        else if (string.Equals(_lastAvatarUrl, expectedUrl, StringComparison.Ordinal))
        {
            AvatarImage = bitmap;
            HasAvatarImage = true;
        }
    }

    private static double RmsToPercent(float rms)
    {
        if (rms <= 1e-5f) return 0.0;
        double db = 20.0 * Math.Log10(rms);
        return Math.Clamp((db + 60.0) / 57.0 * 100.0, 0.0, 100.0);
    }
}

public sealed partial class VoiceCommViewModel : ObservableObject, IDisposable
{
    private readonly VoiceCommService _commService;
    private readonly Dispatcher _dispatcher;
    private readonly Action<NavigationTab> _navigateTabAction;
    private readonly DispatcherTimer _pollTimer;

    private bool _isHydratingOutputDevice;
    private bool _disposed;

    public VoiceCommViewModel(VoiceCommService commService, Action<NavigationTab> navigateTabAction)
    {
        _commService = commService ?? throw new ArgumentNullException(nameof(commService));
        _navigateTabAction = navigateTabAction ?? throw new ArgumentNullException(nameof(navigateTabAction));
        _dispatcher = Application.Current?.Dispatcher ?? Dispatcher.CurrentDispatcher;

        PlatformCards =
        [
            new CommPlatformCardItem(VoiceCommPlatform.Oopz),
            new CommPlatformCardItem(VoiceCommPlatform.Discord),
            new CommPlatformCardItem(VoiceCommPlatform.Kook)
        ];

        _commService.StateChanged += OnCommServiceStateChanged;
        _commService.UserscriptStatusChanged += OnCommServiceStateChanged;
        _commService.Start();

        _pollTimer = new DispatcherTimer(DispatcherPriority.Background, _dispatcher)
        {
            Interval = TimeSpan.FromMilliseconds(1200)
        };
        _pollTimer.Tick += OnPollTimerTick;

        RefreshBrowsers();
        RefreshOutputDevices();
    }

    public IReadOnlyList<CommPlatformCardItem> PlatformCards { get; }
    public ObservableCollection<CommBrowserCardViewModel> DetectedBrowsers { get; } = [];
    public ObservableCollection<CommSpeakerItemViewModel> Speakers { get; } = [];
    public ObservableCollection<AudioDeviceInfo> CommOutputDevices { get; } = [];

    [ObservableProperty]
    private VoiceCommPageMode _pageMode = VoiceCommPageMode.Overview;

    [ObservableProperty]
    private bool _hasNoSupportedBrowsers;

    [ObservableProperty]
    private CommBrowserCardViewModel? _selectedBrowser;

    [ObservableProperty]
    private CommPlatformCardItem? _selectedPlatformCard;

    [ObservableProperty]
    private string _activeChannelDisplayName = string.Empty;

    [ObservableProperty]
    private int _activeSpeakerCount;

    [ObservableProperty]
    private AudioDeviceInfo? _selectedCommOutputDevice;

    [ObservableProperty]
    private bool _isScriptReadyForSelectedBrowser;

    [ObservableProperty]
    private string _scriptReadyHintText = string.Empty;

    [ObservableProperty]
    private bool _isSelectedBrowserItselfReady;

    [ObservableProperty]
    private bool _isSelectedPlatformConnected;

    [ObservableProperty]
    private string _waitingConnectionHintText = string.Empty;

    [ObservableProperty]
    private bool _showWaitingExtensionsButton;

    [ObservableProperty]
    private bool _hasNoActiveSpeakersInChannel;

    public bool IsOverviewMode => PageMode == VoiceCommPageMode.Overview;
    public bool IsBrowserSetupMode => PageMode == VoiceCommPageMode.BrowserSetup;
    public bool IsRequirePluginMode => PageMode == VoiceCommPageMode.RequirePlugin;
    public bool IsWaitingChannelMode => PageMode == VoiceCommPageMode.WaitingVoiceChannel;
    public bool IsActiveChannelMode => PageMode == VoiceCommPageMode.ActiveChannel;

    public bool IsSelectedBrowserTampermonkeyInstalled => SelectedBrowser?.IsTampermonkeyInstalled ?? false;
    public bool IsSelectedBrowserTampermonkeyMissing => !IsSelectedBrowserTampermonkeyInstalled;
    public bool IsSelectedPlatformDisconnected => !IsSelectedPlatformConnected;
    public bool SelectedBrowserNeedsMv3Help => SelectedBrowser?.IsChromiumUserScriptsWarningNeeded ?? false;
    public bool IsSelectedBrowserChromium => SelectedBrowser?.Info.Kernel == BrowserKernel.Chromium;
    public bool IsSelectedBrowserFirefox => SelectedBrowser?.Info.Kernel == BrowserKernel.Firefox;
    public bool ShowSelectedBrowserExtensionsButton => IsSelectedBrowserChromium && (SelectedBrowser?.HasExtensionsPageUrl ?? false);

    internal bool SuppressAutoBrowserLaunch { get; set; }

    public event EventHandler<VoiceCommPlatform>? PlatformOpened;

    public void OnNavigatedToOverview()
    {
        SelectedPlatformCard = null;
        RefreshBrowsers();
        PageMode = VoiceCommPageMode.Overview;
        _pollTimer.Stop();
    }

    public void OnNavigatedToPlatform(VoiceCommPlatform platform, bool autoOpenBrowserIfNeeded = true)
    {
        SelectedPlatformCard = PlatformCards.FirstOrDefault(c => c.Platform == platform)
            ?? PlatformCards[0];
        RefreshBrowsers();

        if (!_commService.IsUserscriptInstalled)
        {
            PageMode = VoiceCommPageMode.RequirePlugin;
            _pollTimer.Start();
            return;
        }

        bool alreadyInChannel = _commService.IsPlatformInVoiceChannel(platform);
        if (!SuppressAutoBrowserLaunch && autoOpenBrowserIfNeeded && !alreadyInChannel)
        {
            _ = _commService.OpenOrActivatePlatformAsync(platform, DetectedBrowsers.Select(b => b.Info).ToList());
            PlatformOpened?.Invoke(this, platform);
        }

        SyncPlatformState(platform);
        _pollTimer.Start();
    }

    [RelayCommand]
    private void SelectPlatform(VoiceCommPlatform platform)
    {
        NavigationTab targetTab = platform switch
        {
            VoiceCommPlatform.Oopz => NavigationTab.VoiceCommOopz,
            VoiceCommPlatform.Kook => NavigationTab.VoiceCommKook,
            VoiceCommPlatform.Discord => NavigationTab.VoiceCommDiscord,
            _ => NavigationTab.VoiceComm
        };
        _navigateTabAction(targetTab);
    }

    [RelayCommand]
    private void SelectBrowser(CommBrowserCardViewModel? browser)
    {
        if (browser is null)
        {
            return;
        }

        _commService.RefreshBrowserStatus(browser.Info);
        browser.SyncFromInfo();
        SelectedBrowser = browser;
        UpdateBrowserSetupScriptHint();
        PageMode = VoiceCommPageMode.BrowserSetup;
        NotifyBrowserSetupFlags();
        _pollTimer.Start();
    }

    [RelayCommand]
    private void InstallTampermonkey()
    {
        if (SelectedBrowser is null || SelectedBrowser.IsTampermonkeyInstalled)
        {
            return;
        }

        _commService.OpenTampermonkeyStoreForBrowser(SelectedBrowser.Info);
    }

    [RelayCommand]
    private void InstallVoicierScript()
    {
        if (SelectedBrowser is null || !SelectedBrowser.IsTampermonkeyInstalled)
        {
            return;
        }

        _commService.InstallUserscriptInBrowser(SelectedBrowser.Info);
    }

    [RelayCommand]
    private void BackToOverview()
    {
        _navigateTabAction(NavigationTab.VoiceComm);
        OnNavigatedToOverview();
    }

    [RelayCommand]
    private void RefreshDevices()
    {
        RefreshOutputDevices();
    }

    [RelayCommand]
    private void OpenBrowserExtensionsPage()
    {
        _commService.OpenExtensionsPageInBrowser(
            PageMode == VoiceCommPageMode.BrowserSetup ? SelectedBrowser?.Info : null,
            DetectedBrowsers.Select(b => b.Info).ToList());
    }

    [RelayCommand]
    private void ReinstallUserscript()
    {
        _commService.ReinstallUserscriptInPreferredBrowser(DetectedBrowsers.Select(b => b.Info).ToList());
    }

    public void RefreshBrowsers()
    {
        IReadOnlyList<DetectedBrowserInfo> found = _commService.DiscoverBrowsersAndRefreshInstallFlag();
        string? prevExe = SelectedBrowser?.ExecutablePath;

        DetectedBrowsers.Clear();
        foreach (DetectedBrowserInfo b in found)
        {
            var vm = new CommBrowserCardViewModel(b);
            vm.SyncFromInfo();
            DetectedBrowsers.Add(vm);
            if (!string.IsNullOrEmpty(prevExe) &&
                string.Equals(prevExe, b.ExecutablePath, StringComparison.OrdinalIgnoreCase))
            {
                SelectedBrowser = vm;
            }
        }

        HasNoSupportedBrowsers = DetectedBrowsers.Count == 0;
        UpdateBrowserSetupScriptHint();
        NotifyBrowserSetupFlags();
    }

    public void RefreshOutputDevices()
    {
        _isHydratingOutputDevice = true;
        try
        {
            IReadOnlyList<AudioDeviceInfo> devices = _commService.GetCommOutputDevices();
            CommOutputDevices.Clear();
            foreach (AudioDeviceInfo d in devices)
            {
                CommOutputDevices.Add(d);
            }

            AudioDeviceInfo? preferred = _commService.GetPreferredOutputDevice();
            SelectedCommOutputDevice = preferred is not null
                ? CommOutputDevices.FirstOrDefault(d => string.Equals(d.DeviceId, preferred.DeviceId, StringComparison.OrdinalIgnoreCase)) ?? CommOutputDevices.FirstOrDefault()
                : CommOutputDevices.FirstOrDefault();
        }
        finally
        {
            _isHydratingOutputDevice = false;
        }
    }

    public void RefreshLocalization()
    {
        OnPropertyChanged(nameof(ActiveChannelDisplayName));
        UpdateBrowserSetupScriptHint();
        if (SelectedPlatformCard is not null && PageMode is VoiceCommPageMode.ActiveChannel or VoiceCommPageMode.WaitingVoiceChannel or VoiceCommPageMode.RequirePlugin)
        {
            SyncPlatformState(SelectedPlatformCard.Platform);
        }
    }

    private void UpdateBrowserSetupScriptHint()
    {
        var installedNames = new List<string>();
        foreach (CommBrowserCardViewModel card in DetectedBrowsers)
        {
            if (card.IsUserscriptInstalled && !string.IsNullOrWhiteSpace(card.DisplayName) &&
                !installedNames.Contains(card.DisplayName, StringComparer.OrdinalIgnoreCase))
            {
                installedNames.Add(card.DisplayName);
            }
        }

        if (SelectedBrowser is { IsUserscriptInstalled: true } &&
            !string.IsNullOrWhiteSpace(SelectedBrowser.DisplayName) &&
            !installedNames.Contains(SelectedBrowser.DisplayName, StringComparer.OrdinalIgnoreCase))
        {
            installedNames.Add(SelectedBrowser.DisplayName);
        }

        if (installedNames.Count == 0 && _commService.IsUserscriptInstalled)
        {
            DetectedBrowserInfo? preferred = _commService.ResolvePreferredOrDetectedBrowser(DetectedBrowsers.Select(b => b.Info).ToList());
            if (preferred is not null && !string.IsNullOrWhiteSpace(preferred.DisplayName))
            {
                installedNames.Add(preferred.DisplayName);
            }
        }

        if (SelectedBrowser is { IsUserscriptInstalled: true })
        {
            IsScriptReadyForSelectedBrowser = true;
            IsSelectedBrowserItselfReady = true;
            ScriptReadyHintText = AppStrings.Current.FormatVoiceCommInstallDoneForBrowser(string.Join(" / ", installedNames));
        }
        else if (installedNames.Count > 0)
        {
            IsScriptReadyForSelectedBrowser = true;
            IsSelectedBrowserItselfReady = false;
            ScriptReadyHintText = AppStrings.Current.FormatVoiceCommInstallDoneInOtherBrowser(
                string.Join(" / ", installedNames),
                SelectedBrowser?.DisplayName ?? string.Empty);
        }
        else
        {
            IsScriptReadyForSelectedBrowser = false;
            IsSelectedBrowserItselfReady = false;
            ScriptReadyHintText = string.Empty;
        }
    }

    partial void OnPageModeChanged(VoiceCommPageMode value)
    {
        OnPropertyChanged(nameof(IsOverviewMode));
        OnPropertyChanged(nameof(IsBrowserSetupMode));
        OnPropertyChanged(nameof(IsRequirePluginMode));
        OnPropertyChanged(nameof(IsWaitingChannelMode));
        OnPropertyChanged(nameof(IsActiveChannelMode));
    }

    partial void OnSelectedBrowserChanged(CommBrowserCardViewModel? value)
    {
        NotifyBrowserSetupFlags();
    }

    partial void OnSelectedCommOutputDeviceChanged(AudioDeviceInfo? value)
    {
        if (_isHydratingOutputDevice || value is null)
        {
            return;
        }

        _commService.SetCommOutputDevice(value.DeviceId);
    }

    private void NotifyBrowserSetupFlags()
    {
        OnPropertyChanged(nameof(IsSelectedBrowserTampermonkeyInstalled));
        OnPropertyChanged(nameof(IsSelectedBrowserTampermonkeyMissing));
        OnPropertyChanged(nameof(SelectedBrowserNeedsMv3Help));
        OnPropertyChanged(nameof(IsSelectedBrowserChromium));
        OnPropertyChanged(nameof(IsSelectedBrowserFirefox));
        OnPropertyChanged(nameof(ShowSelectedBrowserExtensionsButton));
    }

    partial void OnIsSelectedPlatformConnectedChanged(bool value)
    {
        OnPropertyChanged(nameof(IsSelectedPlatformDisconnected));
    }

    private void OnPollTimerTick(object? sender, EventArgs e)
    {
        if (_disposed)
        {
            return;
        }

        if (PageMode == VoiceCommPageMode.BrowserSetup && SelectedBrowser is not null)
        {
            _commService.RefreshBrowserStatus(SelectedBrowser.Info);
            SelectedBrowser.SyncFromInfo();
            UpdateBrowserSetupScriptHint();
            NotifyBrowserSetupFlags();
            return;
        }

        if (SelectedPlatformCard is not null)
        {
            if (PageMode == VoiceCommPageMode.RequirePlugin && _commService.IsUserscriptInstalled)
            {
                OnNavigatedToPlatform(SelectedPlatformCard.Platform, autoOpenBrowserIfNeeded: true);
            }
            else if (PageMode is VoiceCommPageMode.WaitingVoiceChannel or VoiceCommPageMode.ActiveChannel)
            {
                SyncPlatformState(SelectedPlatformCard.Platform);
            }
        }
    }

    private void OnCommServiceStateChanged(object? sender, EventArgs e)
    {
        if (_disposed)
        {
            return;
        }

        _dispatcher.BeginInvoke(DispatcherPriority.DataBind, () =>
        {
            if (_disposed)
            {
                return;
            }

            if (PageMode == VoiceCommPageMode.BrowserSetup && SelectedBrowser is not null)
            {
                _commService.RefreshBrowserStatus(SelectedBrowser.Info);
                SelectedBrowser.SyncFromInfo();
                UpdateBrowserSetupScriptHint();
                NotifyBrowserSetupFlags();
                return;
            }

            if (SelectedPlatformCard is not null &&
                PageMode is VoiceCommPageMode.RequirePlugin or VoiceCommPageMode.WaitingVoiceChannel or VoiceCommPageMode.ActiveChannel)
            {
                if (PageMode == VoiceCommPageMode.RequirePlugin && _commService.IsUserscriptInstalled)
                {
                    OnNavigatedToPlatform(SelectedPlatformCard.Platform, autoOpenBrowserIfNeeded: true);
                }
                else
                {
                    SyncPlatformState(SelectedPlatformCard.Platform);
                }
            }
        });
    }

    private void SyncPlatformState(VoiceCommPlatform platform)
    {
        if (!_commService.IsUserscriptInstalled)
        {
            PageMode = VoiceCommPageMode.RequirePlugin;
            Speakers.Clear();
            ActiveSpeakerCount = 0;
            return;
        }

        CommPlatformRuntimeState state = _commService.GetPlatformState(platform);
        IsSelectedPlatformConnected = state.IsConnected;
        string platformName = platform.GetDisplayName();

        if (!state.InVoiceChannel)
        {
            PageMode = VoiceCommPageMode.WaitingVoiceChannel;
            Speakers.Clear();
            ActiveSpeakerCount = 0;
            HasNoActiveSpeakersInChannel = false;
            WaitingConnectionHintText = state.IsConnected
                ? AppStrings.Current.FormatVoiceCommBridgeConnected(platformName)
                : AppStrings.Current.FormatVoiceCommBridgeDisconnected(platformName);
            DetectedBrowserInfo? preferredBrowser = _commService.ResolvePreferredOrDetectedBrowser(DetectedBrowsers.Select(b => b.Info).ToList());
            ShowWaitingExtensionsButton = !state.IsConnected && !string.IsNullOrWhiteSpace(preferredBrowser?.ExtensionsPageUrl);
            return;
        }

        PageMode = VoiceCommPageMode.ActiveChannel;
        ActiveChannelDisplayName = string.IsNullOrWhiteSpace(state.ChannelName)
            ? AppStrings.Current.VoiceCommChannelDefaultName
            : state.ChannelName;

        // Reconcile Speakers collection smoothly in-place so slider drags & toggles don't lose focus
        var incomingByKey = state.Speakers.ToDictionary(s => s.TrackKey, StringComparer.Ordinal);
        for (int i = Speakers.Count - 1; i >= 0; i--)
        {
            if (!incomingByKey.ContainsKey(Speakers[i].TrackKey))
            {
                Speakers.RemoveAt(i);
            }
        }

        foreach (CommSpeakerSnapshot snap in state.Speakers)
        {
            CommSpeakerItemViewModel? existing = Speakers.FirstOrDefault(s => string.Equals(s.TrackKey, snap.TrackKey, StringComparison.Ordinal));
            if (existing is not null)
            {
                existing.UpdateFromSnapshot(snap);
            }
            else
            {
                Speakers.Add(new CommSpeakerItemViewModel(_commService, snap));
            }
        }

        ActiveSpeakerCount = Speakers.Count;
        HasNoActiveSpeakersInChannel = ActiveSpeakerCount == 0;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _pollTimer.Stop();
        _commService.StateChanged -= OnCommServiceStateChanged;
        _commService.UserscriptStatusChanged -= OnCommServiceStateChanged;
        _commService.Dispose();
    }
}
