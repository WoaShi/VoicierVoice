using System.Collections.Concurrent;
using System.Collections.ObjectModel;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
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

    public DetectedBrowserInfo Info { get; private set; }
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

    public void UpdateFromInfo(DetectedBrowserInfo info)
    {
        Info = info;
        SyncFromInfo();
    }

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
    public string SpeakerId { get; private set; }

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
    private bool _svGateEnabled;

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
    private bool _canToggleSvGate;

    [ObservableProperty]
    private string? _svGateDisabledTooltip;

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

    private const int MaxAvatarCacheEntries = 256;
    private const int MaxAvatarDownloadBytes = 2 * 1024 * 1024;
    private const int MaxAvatarRedirects = 3;
    private static readonly HttpClient AvatarHttpClient = CreateAvatarHttpClient();
    private static readonly ConcurrentDictionary<string, BitmapSource> AvatarCache = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, Task<BitmapSource?>> InFlightAvatarLoads = new(StringComparer.Ordinal);
    private static readonly object SpeakerVoiceprintActionLock = new();

    private static string BuildAvatarCacheKey(string url)
    {
        if (url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(url));
            return "sha256:" + Convert.ToHexStringLower(hash);
        }
        return url;
    }

    private static void CacheAvatar(string cacheKey, BitmapSource decoded)
    {
        if (AvatarCache.Count >= MaxAvatarCacheEntries)
        {
            AvatarCache.Clear();
        }
        AvatarCache[cacheKey] = decoded;
    }

    private string _lastAvatarUrl = string.Empty;

    private static HttpClient CreateAvatarHttpClient()
    {
        var handler = new SocketsHttpHandler
        {
            AllowAutoRedirect = false,
            UseCookies = false,
            PooledConnectionLifetime = TimeSpan.FromMinutes(5),
            ConnectCallback = async (context, cancellationToken) =>
            {
                string host = context.DnsEndPoint.Host.Trim().TrimEnd('.');
                if (string.IsNullOrEmpty(host) ||
                    string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase) ||
                    host.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase) ||
                    host.EndsWith(".local", StringComparison.OrdinalIgnoreCase) ||
                    host.EndsWith(".internal", StringComparison.OrdinalIgnoreCase))
                {
                    throw new HttpRequestException("Avatar host blocked by local/private policy.");
                }

                IPAddress[] addresses = IPAddress.TryParse(host, out IPAddress? literalIp)
                    ? [literalIp]
                    : await Dns.GetHostAddressesAsync(host, cancellationToken).ConfigureAwait(false);

                if (addresses.Length == 0)
                {
                    throw new HttpRequestException("Avatar host DNS resolution returned no addresses.");
                }

                // Refuse connection if ANY resolved IP points to loopback/private/local space (defeats DNS rebinding).
                foreach (IPAddress addr in addresses)
                {
                    if (CommWebSocketServer.IsPrivateOrLocalAddress(addr))
                    {
                        throw new HttpRequestException("Avatar host resolved to a private or local address.");
                    }
                }

                Exception? lastEx = null;
                foreach (IPAddress addr in addresses)
                {
                    var socket = new Socket(addr.AddressFamily, SocketType.Stream, ProtocolType.Tcp)
                    {
                        NoDelay = true
                    };
                    try
                    {
                        await socket.ConnectAsync(addr, context.DnsEndPoint.Port, cancellationToken).ConfigureAwait(false);
                        return new NetworkStream(socket, ownsSocket: true);
                    }
                    catch (Exception ex)
                    {
                        socket.Dispose();
                        lastEx = ex;
                    }
                }

                throw lastEx ?? new HttpRequestException("Failed to connect to avatar host.");
            }
        };
        var client = new HttpClient(handler)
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
            if (!string.IsNullOrWhiteSpace(s.SpeakerId))
            {
                SpeakerId = s.SpeakerId;
            }
            DisplayName = string.IsNullOrWhiteSpace(s.DisplayName) ? "Speaker" : s.DisplayName;
            Initials = DisplayName.Length > 0 ? DisplayName[..1].ToUpperInvariant() : "?";
            IsSpeaking = s.IsSpeaking;
            LevelPercent = RmsToPercent(s.Rms);

            VadEnabled = s.VadEnabled;
            GtcrnEnabled = s.GtcrnEnabled;
            VoxLockEnabled = s.VoxLockEnabled;
            SvGateEnabled = s.SvGateEnabled;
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
            RefreshSvGateToggleState();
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
            _commService.UpdateSpeakerSettings(TrackKey, vadEnabled: value, platform: Platform, speakerId: SpeakerId, displayName: DisplayName);
        }
    }

    partial void OnGtcrnEnabledChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, gtcrnEnabled: value, platform: Platform, speakerId: SpeakerId, displayName: DisplayName);
        }
    }

    partial void OnVoxLockEnabledChanged(bool value)
    {
        RefreshSvGateToggleState();
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, voxLockEnabled: value, platform: Platform, speakerId: SpeakerId, displayName: DisplayName);
        }
    }

    partial void OnSvGateEnabledChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, svGateEnabled: value, platform: Platform, speakerId: SpeakerId, displayName: DisplayName);
        }
    }

    private void RefreshSvGateToggleState()
    {
        bool isDomOnly = TrackKey.StartsWith("dom:", StringComparison.Ordinal);
        bool voiceReady = HasSavedVoiceprint || IsVoiceprintEnrolled;
        CanToggleSvGate = voiceReady && !isDomOnly && VoxLockEnabled;
        SvGateDisabledTooltip = CanToggleSvGate
            ? null
            : (!voiceReady || isDomOnly)
                ? AppStrings.Current.VoiceCommSvGateNeedsVoiceprintTooltip
                : AppStrings.Current.VoiceCommSvGateNeedsVoxLockTooltip;
    }

    partial void OnVolumePercentChanged(double value)
    {
        double clamped = Math.Clamp(value, 0.0, 200.0);
        VolumeText = $"{clamped:0}%";
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, volume: (float)(clamped / 100.0), platform: Platform, speakerId: SpeakerId, displayName: DisplayName);
        }
    }

    partial void OnIsMutedChanged(bool value)
    {
        if (!_isHydrating)
        {
            _commService.UpdateSpeakerSettings(TrackKey, isMuted: value, platform: Platform, speakerId: SpeakerId, displayName: DisplayName);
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
        string trackKey = TrackKey;
        VoiceCommPlatform platform = Platform;
        string speakerId = SpeakerId;
        string displayName = DisplayName;
        _ = Task.Run(() =>
        {
            lock (SpeakerVoiceprintActionLock)
            {
                try
                {
                    _commService.ToggleSpeakerVoiceprintPlayback(trackKey, displayName, platform, speakerId);
                }
                catch
                {
                    // Ignore transient playback errors.
                }
            }
        });
    }

    [RelayCommand]
    private void DeleteVoiceprint()
    {
        string trackKey = TrackKey;
        VoiceCommPlatform platform = Platform;
        string speakerId = SpeakerId;
        string displayName = DisplayName;
        _ = Task.Run(() =>
        {
            lock (SpeakerVoiceprintActionLock)
            {
                try
                {
                    _commService.DeleteSpeakerVoiceprint(trackKey, displayName, platform, speakerId);
                }
                catch
                {
                    // Ignore transient delete errors.
                }
            }
        });
    }

    private void LoadAvatarAsync(string url)
    {
        string sanitized = CommWebSocketServer.SanitizeAvatarUrl(url);
        if (string.IsNullOrEmpty(sanitized))
        {
            AvatarImage = null;
            HasAvatarImage = false;
            return;
        }

        string cacheKey = BuildAvatarCacheKey(sanitized);
        if (AvatarCache.TryGetValue(cacheKey, out BitmapSource? cached))
        {
            AvatarImage = cached;
            HasAvatarImage = true;
            return;
        }

        if (sanitized.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase))
        {
            _ = DecodeAndApplyDataUriAsync(url, sanitized, cacheKey);
            return;
        }

        if (!Uri.TryCreate(sanitized, UriKind.Absolute, out Uri? uri) ||
            !string.Equals(uri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
        {
            AvatarImage = null;
            HasAvatarImage = false;
            return;
        }

        AvatarImage = null;
        HasAvatarImage = false;
        _ = DownloadAndApplyAvatarAsync(url, uri, cacheKey);
    }

    private async Task DecodeAndApplyDataUriAsync(string expectedUrl, string sanitizedDataUrl, string cacheKey)
    {
        Task<BitmapSource?> loadTask = InFlightAvatarLoads.GetOrAdd(cacheKey, _ => Task.Run(() =>
        {
            try
            {
                int commaIdx = sanitizedDataUrl.IndexOf(',');
                if (commaIdx <= 0 || sanitizedDataUrl.IndexOf(";base64", 0, commaIdx, StringComparison.OrdinalIgnoreCase) < 0)
                {
                    return null;
                }

                byte[] bytes = Convert.FromBase64String(sanitizedDataUrl[(commaIdx + 1)..]);
                if (bytes.Length == 0 || bytes.Length > MaxAvatarDownloadBytes)
                {
                    return null;
                }
                return DecodeFrozenBitmap(bytes);
            }
            catch
            {
                return null;
            }
        }));

        try
        {
            BitmapSource? decoded = await loadTask.ConfigureAwait(false);
            if (decoded is null)
            {
                return;
            }

            CacheAvatar(cacheKey, decoded);
            ApplyDecodedAvatarOnUi(expectedUrl, decoded);
        }
        catch
        {
            // Keep initials fallback when inline avatar fails to decode.
        }
        finally
        {
            InFlightAvatarLoads.TryRemove(new KeyValuePair<string, Task<BitmapSource?>>(cacheKey, loadTask));
        }
    }

    private async Task DownloadAndApplyAvatarAsync(string expectedUrl, Uri uri, string cacheKey)
    {
        Task<BitmapSource?> loadTask = InFlightAvatarLoads.GetOrAdd(cacheKey, _ => FetchAndDecodeAvatarAsync(uri));
        try
        {
            BitmapSource? decoded = await loadTask.ConfigureAwait(false);
            if (decoded is null)
            {
                return;
            }

            CacheAvatar(cacheKey, decoded);
            ApplyDecodedAvatarOnUi(expectedUrl, decoded);
        }
        catch
        {
            // Keep initials fallback when avatar download/decode fails.
        }
        finally
        {
            InFlightAvatarLoads.TryRemove(new KeyValuePair<string, Task<BitmapSource?>>(cacheKey, loadTask));
        }
    }

    private static async Task<BitmapSource?> FetchAndDecodeAvatarAsync(Uri initialUri)
    {
        using var totalTimeoutCts = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        CancellationToken ct = totalTimeoutCts.Token;

        try
        {
            Uri currentUri = initialUri;
            HttpResponseMessage? response = null;
            try
            {
                for (int hop = 0; hop <= MaxAvatarRedirects; hop++)
                {
                    using var req = new HttpRequestMessage(HttpMethod.Get, currentUri);
                    response = await AvatarHttpClient.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);

                    if ((int)response.StatusCode is >= 300 and <= 399 && response.Headers.Location is Uri loc)
                    {
                        Uri nextUri = loc.IsAbsoluteUri ? loc : new Uri(currentUri, loc);
                        response.Dispose();
                        response = null;

                        string safeNext = CommWebSocketServer.SanitizeAvatarUrl(nextUri.AbsoluteUri);
                        if (string.IsNullOrEmpty(safeNext) || !Uri.TryCreate(safeNext, UriKind.Absolute, out Uri? validated))
                        {
                            return null;
                        }
                        currentUri = validated;
                        continue;
                    }
                    break;
                }

                if (response is null || !response.IsSuccessStatusCode)
                {
                    return null;
                }

                if (response.Content.Headers.ContentLength is long contentLength &&
                    (contentLength <= 0 || contentLength > MaxAvatarDownloadBytes))
                {
                    return null;
                }

                await using Stream bodyStream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                using var ms = new MemoryStream(capacity: 32 * 1024);
                byte[] chunk = new byte[16 * 1024];
                int totalRead = 0;
                while (true)
                {
                    int read = await bodyStream.ReadAsync(chunk, ct).ConfigureAwait(false);
                    if (read <= 0)
                    {
                        break;
                    }

                    totalRead += read;
                    if (totalRead > MaxAvatarDownloadBytes)
                    {
                        return null;
                    }
                    ms.Write(chunk, 0, read);
                }

                byte[] bytes = ms.ToArray();
                return await Task.Run(() => DecodeFrozenBitmap(bytes), ct).ConfigureAwait(false);
            }
            finally
            {
                response?.Dispose();
            }
        }
        catch
        {
            return null;
        }
    }

    private static BitmapSource? DecodeFrozenBitmap(byte[] bytes)
    {
        if (bytes.Length == 0 || bytes.Length > MaxAvatarDownloadBytes)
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
        if (dispatcher is null || dispatcher.HasShutdownStarted || dispatcher.HasShutdownFinished)
        {
            return;
        }

        if (!dispatcher.CheckAccess())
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
    private readonly Action _applyCommStateSyncAction;
    private readonly object _browserRefreshLock = new();
    private readonly object _outputDeviceSyncLock = new();
    private string? _pendingOutputDeviceId;
    private bool _outputDeviceWorkerRunning;

    private Task? _activeBrowserRefreshTask;
    private int _selectedBrowserRefreshInFlight;
    private int _commStateSyncQueued;
    private volatile bool _isVoiceCommTabActive;
    private volatile bool _isWindowActive = true;
    private bool _isHydratingOutputDevice;
    private volatile bool _disposed;

    public VoiceCommViewModel(VoiceCommService commService, Action<NavigationTab> navigateTabAction)
    {
        _commService = commService ?? throw new ArgumentNullException(nameof(commService));
        _navigateTabAction = navigateTabAction ?? throw new ArgumentNullException(nameof(navigateTabAction));
        _dispatcher = Application.Current?.Dispatcher ?? Dispatcher.CurrentDispatcher;
        _applyCommStateSyncAction = ApplyCommStateSync;

        PlatformCards =
        [
            new CommPlatformCardItem(VoiceCommPlatform.Oopz),
            new CommPlatformCardItem(VoiceCommPlatform.Discord),
            new CommPlatformCardItem(VoiceCommPlatform.Kook)
        ];

        _commService.StateChanged += OnCommServiceStateChanged;
        _commService.UserscriptStatusChanged += OnCommServiceUserscriptStatusChanged;
        _commService.Start();

        _pollTimer = new DispatcherTimer(DispatcherPriority.Background, _dispatcher)
        {
            Interval = TimeSpan.FromMilliseconds(1200)
        };
        _pollTimer.Tick += OnPollTimerTick;
    }

    private bool IsUiVisiblyActive => _isVoiceCommTabActive && _isWindowActive && !_disposed;

    public void SetSectionAndWindowActive(bool isVoiceCommTabActive, bool isWindowActive, bool suppressImmediateSync = false)
    {
        bool wasVisiblyActive = IsUiVisiblyActive;
        _isVoiceCommTabActive = isVoiceCommTabActive;
        _isWindowActive = isWindowActive;

        if (!IsUiVisiblyActive)
        {
            _pollTimer.Stop();
            return;
        }

        if (!wasVisiblyActive && !suppressImmediateSync)
        {
            if (PageMode == VoiceCommPageMode.BrowserSetup && SelectedBrowser is not null)
            {
                RefreshSelectedBrowserStatusAsync();
                _pollTimer.Start();
            }
            else if (SelectedPlatformCard is not null &&
                     PageMode is VoiceCommPageMode.RequirePlugin or VoiceCommPageMode.WaitingVoiceChannel or VoiceCommPageMode.ActiveChannel)
            {
                SyncPlatformState(SelectedPlatformCard.Platform);
                _pollTimer.Start();
            }
        }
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
        _ = RefreshBrowsersAsync();
        PageMode = VoiceCommPageMode.Overview;
        _pollTimer.Stop();
    }

    public void OnNavigatedToPlatform(VoiceCommPlatform platform, bool autoOpenBrowserIfNeeded = true)
    {
        SelectedPlatformCard = PlatformCards.FirstOrDefault(c => c.Platform == platform)
            ?? PlatformCards[0];
        _ = RefreshBrowsersAsync();

        if (!_commService.IsUserscriptInstalled)
        {
            PageMode = VoiceCommPageMode.RequirePlugin;
            if (IsUiVisiblyActive)
            {
                _pollTimer.Start();
            }
            return;
        }

        bool alreadyInChannel = _commService.IsPlatformInVoiceChannel(platform);
        if (!SuppressAutoBrowserLaunch && autoOpenBrowserIfNeeded && !alreadyInChannel)
        {
            _ = _commService.OpenOrActivatePlatformAsync(platform, DetectedBrowsers.Select(b => b.Info).ToList());
            PlatformOpened?.Invoke(this, platform);
        }

        SyncPlatformState(platform);
        if (IsUiVisiblyActive)
        {
            _pollTimer.Start();
        }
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

        SelectedBrowser = browser;
        UpdateBrowserSetupScriptHint();
        PageMode = VoiceCommPageMode.BrowserSetup;
        NotifyBrowserSetupFlags();
        RefreshSelectedBrowserStatusAsync();
        if (IsUiVisiblyActive)
        {
            _pollTimer.Start();
        }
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
        if (PageMode != VoiceCommPageMode.Overview)
        {
            OnNavigatedToOverview();
        }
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
        if (_disposed)
        {
            return;
        }

        IReadOnlyList<DetectedBrowserInfo> found = _commService.DiscoverBrowsersAndRefreshInstallFlag();
        ApplyDiscoveredBrowsers(found);
    }

    public Task RefreshBrowsersAsync()
    {
        if (_disposed)
        {
            return Task.CompletedTask;
        }

        lock (_browserRefreshLock)
        {
            if (_activeBrowserRefreshTask is { IsCompleted: false } existing)
            {
                return existing;
            }

            Task refreshTask = RefreshBrowsersCoreAsync();
            _activeBrowserRefreshTask = refreshTask;
            return refreshTask;
        }
    }

    private async Task RefreshBrowsersCoreAsync()
    {
        try
        {
            IReadOnlyList<DetectedBrowserInfo> found = await Task
                .Run(() => _commService.DiscoverBrowsersAndRefreshInstallFlag())
                .ConfigureAwait(false);
            if (_disposed)
            {
                return;
            }

            if (_dispatcher.CheckAccess())
            {
                ApplyDiscoveredBrowsers(found);
            }
            else
            {
                await _dispatcher.InvokeAsync(() =>
                {
                    if (!_disposed)
                    {
                        ApplyDiscoveredBrowsers(found);
                    }
                }, DispatcherPriority.DataBind);
            }
        }
        catch
        {
            // Keep existing list on transient discovery failures.
        }
    }

    private void ApplyDiscoveredBrowsers(IReadOnlyList<DetectedBrowserInfo> found)
    {
        string? prevExe = SelectedBrowser?.ExecutablePath;

        var incomingByExe = new Dictionary<string, DetectedBrowserInfo>(found.Count, StringComparer.OrdinalIgnoreCase);
        foreach (DetectedBrowserInfo b in found)
        {
            incomingByExe[b.ExecutablePath] = b;
        }

        for (int i = DetectedBrowsers.Count - 1; i >= 0; i--)
        {
            if (!incomingByExe.ContainsKey(DetectedBrowsers[i].ExecutablePath))
            {
                DetectedBrowsers.RemoveAt(i);
            }
        }

        var existingByExe = new Dictionary<string, CommBrowserCardViewModel>(DetectedBrowsers.Count, StringComparer.OrdinalIgnoreCase);
        foreach (CommBrowserCardViewModel vm in DetectedBrowsers)
        {
            existingByExe[vm.ExecutablePath] = vm;
        }

        CommBrowserCardViewModel? nextSelected = null;
        foreach (DetectedBrowserInfo b in found)
        {
            if (existingByExe.TryGetValue(b.ExecutablePath, out CommBrowserCardViewModel? existing))
            {
                existing.UpdateFromInfo(b);
                if (!string.IsNullOrEmpty(prevExe) &&
                    string.Equals(prevExe, b.ExecutablePath, StringComparison.OrdinalIgnoreCase))
                {
                    nextSelected = existing;
                }
            }
            else
            {
                var vm = new CommBrowserCardViewModel(b);
                vm.SyncFromInfo();
                DetectedBrowsers.Add(vm);
                if (!string.IsNullOrEmpty(prevExe) &&
                    string.Equals(prevExe, b.ExecutablePath, StringComparison.OrdinalIgnoreCase))
                {
                    nextSelected = vm;
                }
            }
        }

        if (nextSelected is not null)
        {
            SelectedBrowser = nextSelected;
        }

        HasNoSupportedBrowsers = DetectedBrowsers.Count == 0;
        UpdateBrowserSetupScriptHint();
        NotifyBrowserSetupFlags();
    }

    private int _selectedBrowserRefreshPending;

    private void RefreshSelectedBrowserStatusAsync()
    {
        CommBrowserCardViewModel? targetVm = SelectedBrowser;
        if (_disposed || targetVm is null)
        {
            return;
        }

        if (Interlocked.CompareExchange(ref _selectedBrowserRefreshInFlight, 1, 0) != 0)
        {
            Interlocked.Exchange(ref _selectedBrowserRefreshPending, 1);
            return;
        }

        DetectedBrowserInfo sourceInfo = targetVm.Info;
        var probeCopy = new DetectedBrowserInfo
        {
            Id = sourceInfo.Id,
            DisplayName = sourceInfo.DisplayName,
            ExecutablePath = sourceInfo.ExecutablePath,
            Kernel = sourceInfo.Kernel,
            ProfileRoots = sourceInfo.ProfileRoots,
            TampermonkeyStoreUrl = sourceInfo.TampermonkeyStoreUrl,
            ExtensionsPageUrl = sourceInfo.ExtensionsPageUrl,
            IsTampermonkeyInstalled = sourceInfo.IsTampermonkeyInstalled,
            IsUserscriptInstalled = sourceInfo.IsUserscriptInstalled,
            IsChromiumUserScriptsWarningNeeded = sourceInfo.IsChromiumUserScriptsWarningNeeded,
            Icon = sourceInfo.Icon
        };

        _ = Task.Run(() =>
        {
            try
            {
                if (_disposed)
                {
                    return;
                }

                _commService.RefreshBrowserStatus(probeCopy);
                _dispatcher.BeginInvoke(DispatcherPriority.DataBind, () =>
                {
                    if (_disposed || !ReferenceEquals(SelectedBrowser, targetVm))
                    {
                        return;
                    }

                    targetVm.Info.IsTampermonkeyInstalled = probeCopy.IsTampermonkeyInstalled;
                    targetVm.Info.IsUserscriptInstalled = probeCopy.IsUserscriptInstalled;
                    targetVm.Info.IsChromiumUserScriptsWarningNeeded = probeCopy.IsChromiumUserScriptsWarningNeeded;
                    targetVm.SyncFromInfo();
                    UpdateBrowserSetupScriptHint();
                    NotifyBrowserSetupFlags();
                });
            }
            catch
            {
                // Ignore transient filesystem errors during background browser status probing.
            }
            finally
            {
                Interlocked.Exchange(ref _selectedBrowserRefreshInFlight, 0);
                if (!_disposed && Interlocked.Exchange(ref _selectedBrowserRefreshPending, 0) != 0)
                {
                    _dispatcher.BeginInvoke(DispatcherPriority.DataBind, RefreshSelectedBrowserStatusAsync);
                }
            }
        });
    }

    public void RefreshOutputDevices(IReadOnlyList<AudioDeviceInfo>? preloadedRenderDevices = null)
    {
        _isHydratingOutputDevice = true;
        try
        {
            IReadOnlyList<AudioDeviceInfo> devices = preloadedRenderDevices is not null
                ? _commService.GetCommOutputDevices(preloadedRenderDevices)
                : _commService.GetCommOutputDevices();
            CommOutputDevices.Clear();
            foreach (AudioDeviceInfo d in devices)
            {
                CommOutputDevices.Add(d);
            }

            AudioDeviceInfo? preferred = _commService.GetPreferredOutputDevice(devices);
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
        if (_isHydratingOutputDevice || value is null || _disposed)
        {
            return;
        }

        string deviceId = value.DeviceId;
        bool shouldStartWorker;
        lock (_outputDeviceSyncLock)
        {
            _pendingOutputDeviceId = deviceId;
            shouldStartWorker = !_outputDeviceWorkerRunning;
            if (shouldStartWorker)
            {
                _outputDeviceWorkerRunning = true;
            }
        }

        if (shouldStartWorker)
        {
            _ = Task.Run(DrainCommOutputDeviceUpdates);
        }
    }

    private void DrainCommOutputDeviceUpdates()
    {
        while (true)
        {
            string? nextDeviceId;
            lock (_outputDeviceSyncLock)
            {
                if (_disposed || _pendingOutputDeviceId is null)
                {
                    _pendingOutputDeviceId = null;
                    _outputDeviceWorkerRunning = false;
                    return;
                }

                nextDeviceId = _pendingOutputDeviceId;
                _pendingOutputDeviceId = null;
            }

            try
            {
                if (!_disposed)
                {
                    _commService.SetCommOutputDevice(nextDeviceId);
                }
            }
            catch
            {
                // Keep worker alive to apply any subsequent device choice.
            }
        }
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
        if (_disposed || !IsUiVisiblyActive)
        {
            return;
        }

        if (PageMode == VoiceCommPageMode.BrowserSetup && SelectedBrowser is not null)
        {
            RefreshSelectedBrowserStatusAsync();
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

    private void OnCommServiceUserscriptStatusChanged(object? sender, EventArgs e)
    {
        if (_disposed || !IsUiVisiblyActive)
        {
            return;
        }

        _dispatcher.BeginInvoke(DispatcherPriority.DataBind, () =>
        {
            if (_disposed || !IsUiVisiblyActive)
            {
                return;
            }

            if (PageMode == VoiceCommPageMode.BrowserSetup && SelectedBrowser is not null)
            {
                RefreshSelectedBrowserStatusAsync();
            }
        });

        OnCommServiceStateChanged(sender, e);
    }

    private void OnCommServiceStateChanged(object? sender, EventArgs e)
    {
        if (_disposed || !IsUiVisiblyActive)
        {
            return;
        }

        if (Interlocked.CompareExchange(ref _commStateSyncQueued, 1, 0) == 0)
        {
            _dispatcher.BeginInvoke(DispatcherPriority.DataBind, _applyCommStateSyncAction);
        }
    }

    private void ApplyCommStateSync()
    {
        Interlocked.Exchange(ref _commStateSyncQueued, 0);
        if (_disposed || !IsUiVisiblyActive)
        {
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

        // Reconcile Speakers collection smoothly in-place so slider drags & toggles don't lose focus.
        // Deduplicate by TrackKey with indexer assignment so duplicate DOM keys can never throw ArgumentException.
        var incomingByKey = new Dictionary<string, CommSpeakerSnapshot>(state.Speakers.Count, StringComparer.Ordinal);
        foreach (CommSpeakerSnapshot snap in state.Speakers)
        {
            incomingByKey[snap.TrackKey] = snap;
        }

        for (int i = Speakers.Count - 1; i >= 0; i--)
        {
            if (!incomingByKey.ContainsKey(Speakers[i].TrackKey))
            {
                Speakers.RemoveAt(i);
            }
        }

        var existingByKey = new Dictionary<string, CommSpeakerItemViewModel>(Speakers.Count, StringComparer.Ordinal);
        foreach (CommSpeakerItemViewModel vm in Speakers)
        {
            existingByKey[vm.TrackKey] = vm;
        }

        foreach (CommSpeakerSnapshot snap in incomingByKey.Values)
        {
            if (existingByKey.TryGetValue(snap.TrackKey, out CommSpeakerItemViewModel? existing))
            {
                existing.UpdateFromSnapshot(snap);
            }
            else
            {
                var added = new CommSpeakerItemViewModel(_commService, snap);
                existingByKey[snap.TrackKey] = added;
                Speakers.Add(added);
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
        _pollTimer.Tick -= OnPollTimerTick;
        _commService.StateChanged -= OnCommServiceStateChanged;
        _commService.UserscriptStatusChanged -= OnCommServiceUserscriptStatusChanged;
        _commService.Dispose();
    }
}
