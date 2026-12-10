using System.Collections.Concurrent;
using System.IO;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;
using VoiceLockStudio.Services.Backends;

namespace VoiceLockStudio.Services.Comm;

public sealed record CommSpeakerSnapshot(
    string TrackKey,
    VoiceCommPlatform Platform,
    string SpeakerId,
    string DisplayName,
    string AvatarUrl,
    float Rms,
    bool IsSpeaking,
    bool VadEnabled,
    bool GtcrnEnabled,
    bool VoxLockEnabled,
    float Volume,
    bool IsMuted,
    bool IsVoiceprintEnrolled,
    bool IsEnrolling,
    double BufferedSpeechSeconds,
    bool IsRecordingVoiceprint = false,
    double RecordingProgress = 0.0,
    double RecordedSeconds = 0.0,
    bool HasSavedVoiceprint = false,
    bool IsPlayingVoiceprint = false,
    bool SvGateEnabled = false);

public sealed record CommPlatformRuntimeState(
    VoiceCommPlatform Platform,
    bool IsConnected,
    bool InVoiceChannel,
    string ChannelName,
    IReadOnlyList<CommSpeakerSnapshot> Speakers);

/// <summary>
/// Central coordinator for incoming voice-communication denoising across Oopz, KOOK, and Discord.
/// Ties together browser/Tampermonkey discovery, ephemeral HTTP userscript delivery,
/// loopback WebSocket streaming, isolated per-speaker DSP contexts, and headphone playback mixing.
/// </summary>
public sealed class VoiceCommService : IDisposable
{
    private const int MaxTracksPerSession = 32;
    private const int MaxTotalTracks = 48;
    private const int MaxCachedSpeakerPrefs = 512;

    private sealed class SpeakerUserPrefs
    {
        public bool VadEnabled { get; set; }
        public bool GtcrnEnabled { get; set; }
        public bool VoxLockEnabled { get; set; }
        public bool SvGateEnabled { get; set; }
        public float Volume { get; set; } = 1.0f;
        public bool IsMuted { get; set; }
    }

    private sealed class SessionRuntime
    {
        public required Guid SessionId { get; init; }
        public VoiceCommPlatform Platform { get; set; }
        public string TabTitle { get; set; } = string.Empty;
        public bool HasReceivedState { get; set; }
        public bool InVoiceChannel { get; set; }
        public string ChannelName { get; set; } = string.Empty;
        public string SelfName { get; set; } = string.Empty;
        public IReadOnlyList<CommTrackDto> Tracks { get; set; } = [];
        public IReadOnlyList<CommParticipantDto> Participants { get; set; } = [];
        public HashSet<ushort> ActiveTrackSlots { get; set; } = [];
        public ConcurrentDictionary<ushort, CommAudioTrackContext> TracksBySlot { get; } = new();
    }

    private readonly VoiceLockController _mainController;
    private readonly AudioDeviceService _deviceService = new();
    private readonly BrowserDiscoveryService _browserDiscovery = new();
    private readonly UserscriptHttpInstallerService _installerServer = new();
    private readonly CommWebSocketServer _wsServer;
    private readonly CommAudioMixerEngine _mixerEngine;
    private readonly VoiceprintRecorderService _samplePlayer;

    private readonly ConcurrentDictionary<Guid, SessionRuntime> _sessions = new();
    private readonly ConcurrentDictionary<string, CommAudioTrackContext> _trackContexts = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, SpeakerUserPrefs> _speakerPrefs = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentQueue<CommAudioTrackContext> _disposeQueue = new();
    private int _disposeWorkerRunning;
    private Task? _disposeWorkerTask;
    private readonly object _trackCreateLock = new();
    private readonly object _settingsLock = new();
    private readonly object _playbackLock = new();
    private readonly Dictionary<VoiceCommPlatform, DateTimeOffset> _lastAutoLaunchUtc = new();

    private string? _playingVoiceprintTrackKey;
    private volatile bool _disposed;

    public VoiceCommService(VoiceLockController mainController, int wsPort = CommWebSocketServer.DefaultPort)
    {
        _mainController = mainController ?? throw new ArgumentNullException(nameof(mainController));
        _wsServer = new CommWebSocketServer(wsPort);
        _mixerEngine = new CommAudioMixerEngine(_deviceService);
        _samplePlayer = new VoiceprintRecorderService(_deviceService);
        _samplePlayer.PlaybackStopped += OnSamplePlaybackStopped;

        if (!string.IsNullOrWhiteSpace(_mainController.Settings.SelectedCommOutputDeviceId))
        {
            _mixerEngine.SetOutputDevice(_mainController.Settings.SelectedCommOutputDeviceId);
        }

        _installerServer.ScriptServed += OnInstallerScriptServed;
        _wsServer.ClientHelloReceived += OnWsClientHello;
        _wsServer.ClientDisconnected += OnWsClientDisconnected;
        _wsServer.StateReceived += OnWsStateReceived;
        _wsServer.AudioFrameSpanReceived += OnWsAudioFrameSpanReceived;
        _mainController.BackendStateChanged += OnMainBackendStateChanged;
    }

    public BrowserDiscoveryService BrowserDiscovery => _browserDiscovery;
    public UserscriptHttpInstallerService InstallerServer => _installerServer;
    public CommWebSocketServer WebSocketServer => _wsServer;
    public CommAudioMixerEngine MixerEngine => _mixerEngine;

    public bool IsUserscriptInstalled
    {
        get
        {
            if (_mainController.Settings.CommUserscriptInstalled || !_sessions.IsEmpty)
            {
                return true;
            }
            return false;
        }
    }

    public event EventHandler? StateChanged;
    public event EventHandler? UserscriptStatusChanged;

    public void Start()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _wsServer.TryStart();
    }

    public IReadOnlyList<DetectedBrowserInfo> DiscoverBrowsersAndRefreshInstallFlag()
    {
        IReadOnlyList<DetectedBrowserInfo> browsers = _browserDiscovery.DiscoverInstalledBrowsers();
        if (_browserDiscovery.DetectAnyUserscriptInstalled(browsers))
        {
            MarkUserscriptInstalledPersisted();
        }
        else if (_mainController.Settings.CommUserscriptInstalled)
        {
            // Keep persisted flag true if previously connected or served, and mirror onto browsers where TM is present
            foreach (DetectedBrowserInfo b in browsers)
            {
                if (b.IsTampermonkeyInstalled &&
                    string.Equals(b.ExecutablePath, _mainController.Settings.PreferredCommBrowserPath, StringComparison.OrdinalIgnoreCase))
                {
                    b.IsUserscriptInstalled = true;
                }
            }
        }

        return browsers;
    }

    public void RefreshBrowserStatus(DetectedBrowserInfo browser)
    {
        _browserDiscovery.RefreshInstallationStatus(browser);
        if (browser.IsUserscriptInstalled)
        {
            MarkUserscriptInstalledPersisted();
        }
    }

    public bool OpenTampermonkeyStoreForBrowser(DetectedBrowserInfo browser)
    {
        ArgumentNullException.ThrowIfNull(browser);
        SavePreferredBrowser(browser.ExecutablePath);
        return UserscriptHttpInstallerService.LaunchUrlInBrowser(browser.ExecutablePath, browser.TampermonkeyStoreUrl);
    }

    public string? InstallUserscriptInBrowser(DetectedBrowserInfo browser)
    {
        ArgumentNullException.ThrowIfNull(browser);
        SavePreferredBrowser(browser.ExecutablePath);
        string scriptUrl = _installerServer.EnsureStartedAndGetScriptUrl();
        bool launched = UserscriptHttpInstallerService.LaunchUrlInBrowser(browser.ExecutablePath, scriptUrl);
        return launched ? scriptUrl : null;
    }

    public string? ReinstallUserscriptInPreferredBrowser(IReadOnlyList<DetectedBrowserInfo>? knownBrowsers = null)
    {
        DetectedBrowserInfo? target = ResolvePreferredOrDetectedBrowser(knownBrowsers);
        if (target is not null)
        {
            return InstallUserscriptInBrowser(target);
        }

        string scriptUrl = _installerServer.EnsureStartedAndGetScriptUrl();
        bool launched = UserscriptHttpInstallerService.LaunchUrlInBrowser(_mainController.Settings.PreferredCommBrowserPath, scriptUrl);
        return launched ? scriptUrl : null;
    }

    public bool OpenExtensionsPageInBrowser(DetectedBrowserInfo? browser, IReadOnlyList<DetectedBrowserInfo>? knownBrowsers = null)
    {
        DetectedBrowserInfo? target = browser ?? ResolvePreferredOrDetectedBrowser(knownBrowsers);
        if (target is null || string.IsNullOrWhiteSpace(target.ExtensionsPageUrl))
        {
            return false;
        }

        string url = target.ExtensionsPageUrl;
        if (url.StartsWith("edge://", StringComparison.OrdinalIgnoreCase) ||
            url.StartsWith("chrome://", StringComparison.OrdinalIgnoreCase) ||
            url.StartsWith("brave://", StringComparison.OrdinalIgnoreCase) ||
            url.StartsWith("vivaldi://", StringComparison.OrdinalIgnoreCase) ||
            url.StartsWith("opera://", StringComparison.OrdinalIgnoreCase))
        {
            _ = Task.Run(() => BrowserTabActivator.TryOpenInternalBrowserUrl(target.ExecutablePath, url));
            return true;
        }

        return UserscriptHttpInstallerService.LaunchUrlInBrowser(target.ExecutablePath, url);
    }

    public DetectedBrowserInfo? ResolvePreferredOrDetectedBrowser(IReadOnlyList<DetectedBrowserInfo>? knownBrowsers = null)
    {
        if (knownBrowsers is null || knownBrowsers.Count == 0)
        {
            return null;
        }

        string? preferredPath = _mainController.Settings.PreferredCommBrowserPath;
        if (!string.IsNullOrWhiteSpace(preferredPath))
        {
            DetectedBrowserInfo? match = knownBrowsers.FirstOrDefault(b =>
                string.Equals(b.ExecutablePath, preferredPath, StringComparison.OrdinalIgnoreCase));
            if (match is not null)
            {
                return match;
            }
        }

        return knownBrowsers.FirstOrDefault(b => b.IsUserscriptInstalled)
            ?? knownBrowsers.FirstOrDefault(b => b.IsTampermonkeyInstalled)
            ?? knownBrowsers.FirstOrDefault();
    }

    public Task OpenOrActivatePlatformAsync(VoiceCommPlatform platform, IReadOnlyList<DetectedBrowserInfo>? knownBrowsers = null)
    {
        if (IsPlatformInVoiceChannel(platform))
        {
            return Task.CompletedTask;
        }

        return Task.Run(() =>
        {
            string? knownTabTitle = _sessions.Values
                .Where(s => s.Platform == platform && !string.IsNullOrWhiteSpace(s.TabTitle))
                .Select(s => s.TabTitle)
                .FirstOrDefault();

            bool isConnected = IsPlatformConnected(platform);

            string? browserExe = _mainController.Settings.PreferredCommBrowserPath;
            if (string.IsNullOrWhiteSpace(browserExe) && knownBrowsers is not null)
            {
                browserExe = knownBrowsers.FirstOrDefault(b => b.IsUserscriptInstalled)?.ExecutablePath
                    ?? knownBrowsers.FirstOrDefault(b => b.IsTampermonkeyInstalled)?.ExecutablePath
                    ?? knownBrowsers.FirstOrDefault()?.ExecutablePath;
            }

            // 1. Try switching directly to an already-open tab for this platform across running browsers.
            if (BrowserTabActivator.TryActivateExistingPlatformTab(platform, knownTabTitle, browserExe))
            {
                if (isConnected)
                {
                    _wsServer.TrySendFocusTab(platform);
                }
                return;
            }

            // 2. If WebSocket reports an active connected tab for this platform, focus its browser instead of duplicating.
            if (isConnected)
            {
                _wsServer.TrySendFocusTab(platform);
                BrowserTabActivator.TryFocusBrowserWindow(browserExe);
                return;
            }

            // 3. Cooldown guard: avoid spawning duplicate tabs while a recently opened platform page is still loading.
            lock (_lastAutoLaunchUtc)
            {
                DateTimeOffset now = DateTimeOffset.UtcNow;
                if (_lastAutoLaunchUtc.TryGetValue(platform, out DateTimeOffset prev) &&
                    (now - prev).TotalSeconds < 8.0)
                {
                    BrowserTabActivator.TryFocusBrowserWindow(browserExe);
                    return;
                }
                _lastAutoLaunchUtc[platform] = now;
            }

            // 4. No existing tab found -> open platform URL once.
            UserscriptHttpInstallerService.LaunchUrlInBrowser(browserExe, platform.GetWebUrl());
        });
    }

    public bool IsPlatformConnected(VoiceCommPlatform platform) =>
        _sessions.Values.Any(s => s.Platform == platform);

    public bool IsPlatformInVoiceChannel(VoiceCommPlatform platform) =>
        _sessions.Values.Any(s => s.Platform == platform && s.InVoiceChannel);

    public CommPlatformRuntimeState GetPlatformState(VoiceCommPlatform platform)
    {
        List<SessionRuntime> matching = _sessions.Values
            .Where(s => s.Platform == platform)
            .ToList();

        bool connected = matching.Count > 0;
        bool inChannel = matching.Any(s => s.InVoiceChannel);
        string channelName = matching.Select(s => s.ChannelName).FirstOrDefault(c => !string.IsNullOrWhiteSpace(c)) ?? string.Empty;

        var speakers = new List<CommSpeakerSnapshot>();
        string? playingTrackKey = GetPlayingVoiceprintTrackKey();
        foreach (SessionRuntime session in matching)
        {
            if (!session.InVoiceChannel)
            {
                continue;
            }

            // Include every active remote audio track context (never self, because RTCPeerConnection receivers are remote only)
            foreach (CommAudioTrackContext ctx in session.TracksBySlot.Values.OrderBy(c => c.TrackSlot))
            {
                speakers.Add(new CommSpeakerSnapshot(
                    TrackKey: ctx.TrackKey,
                    Platform: platform,
                    SpeakerId: ctx.SpeakerId,
                    DisplayName: ctx.DisplayName,
                    AvatarUrl: ctx.AvatarUrl,
                    Rms: ctx.CurrentRms,
                    IsSpeaking: ctx.CurrentRms > 0.008f,
                    VadEnabled: ctx.VadEnabled,
                    GtcrnEnabled: ctx.GtcrnEnabled,
                    VoxLockEnabled: ctx.VoxLockEnabled,
                    Volume: ctx.Volume,
                    IsMuted: ctx.IsMuted,
                    IsVoiceprintEnrolled: ctx.IsVoiceprintEnrolled,
                    IsEnrolling: ctx.IsEnrolling,
                    BufferedSpeechSeconds: ctx.BufferedSpeechSeconds,
                    IsRecordingVoiceprint: ctx.IsRecordingVoiceprint,
                    RecordingProgress: ctx.RecordingProgress,
                    RecordedSeconds: ctx.RecordedSeconds,
                    HasSavedVoiceprint: ctx.HasSavedVoiceprint,
                    IsPlayingVoiceprint: string.Equals(playingTrackKey, ctx.TrackKey, StringComparison.Ordinal),
                    SvGateEnabled: ctx.SvGateEnabled));
            }

            // Also include any DOM-scraped non-self participants who are in channel and don't yet have an active track mapped
            foreach (CommParticipantDto p in session.Participants.Where(p => !p.IsSelf))
            {
                bool pHasRealId = SpeakerVoiceprintStore.IsUsableSpeakerId(p.SpeakerId);
                bool alreadyRepresented = speakers.Any(s =>
                    (pHasRealId && string.Equals(s.SpeakerId, p.SpeakerId, StringComparison.OrdinalIgnoreCase)) ||
                    ((!pHasRealId || !SpeakerVoiceprintStore.IsUsableSpeakerId(s.SpeakerId)) &&
                     string.Equals(s.DisplayName, p.DisplayName, StringComparison.OrdinalIgnoreCase)));
                if (!alreadyRepresented)
                {
                    string domTrackKey = pHasRealId
                        ? $"dom:{session.SessionId:N}:{p.SpeakerId}"
                        : $"dom:{session.SessionId:N}:name:{p.DisplayName.Trim().ToLowerInvariant()}";
                    SpeakerUserPrefs? prefs = TryGetSpeakerPrefs(platform, p.SpeakerId, p.DisplayName);
                    bool prefVad = false, prefGtcrn = false, prefVox = false, prefSvGate = false, prefMuted = false;
                    float prefVol = 1.0f;
                    if (prefs is not null)
                    {
                        lock (prefs)
                        {
                            prefVad = prefs.VadEnabled;
                            prefGtcrn = prefs.GtcrnEnabled;
                            prefVox = prefs.VoxLockEnabled;
                            prefSvGate = prefs.SvGateEnabled;
                            prefVol = prefs.Volume;
                            prefMuted = prefs.IsMuted;
                        }
                    }

                    speakers.Add(new CommSpeakerSnapshot(
                        TrackKey: domTrackKey,
                        Platform: platform,
                        SpeakerId: p.SpeakerId,
                        DisplayName: p.DisplayName,
                        AvatarUrl: p.AvatarUrl,
                        Rms: 0f,
                        IsSpeaking: p.IsSpeaking,
                        VadEnabled: prefVad,
                        GtcrnEnabled: prefGtcrn,
                        VoxLockEnabled: prefVox,
                        Volume: prefVol,
                        IsMuted: prefMuted,
                        IsVoiceprintEnrolled: false,
                        IsEnrolling: false,
                        BufferedSpeechSeconds: 0.0,
                        IsRecordingVoiceprint: false,
                        RecordingProgress: 0.0,
                        RecordedSeconds: 0.0,
                        HasSavedVoiceprint: SpeakerVoiceprintStore.HasVoiceprint(platform, p.SpeakerId, p.DisplayName),
                        IsPlayingVoiceprint: string.Equals(playingTrackKey, domTrackKey, StringComparison.Ordinal),
                        SvGateEnabled: prefSvGate));
                }
            }
        }

        return new CommPlatformRuntimeState(platform, connected, inChannel, channelName, speakers);
    }

    public void UpdateSpeakerSettings(
        string trackKey,
        bool? vadEnabled = null,
        bool? gtcrnEnabled = null,
        bool? voxLockEnabled = null,
        float? volume = null,
        bool? isMuted = null,
        VoiceCommPlatform? platform = null,
        string? speakerId = null,
        string? displayName = null,
        bool? svGateEnabled = null)
    {
        if (_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            if (vadEnabled.HasValue) ctx.VadEnabled = vadEnabled.Value;
            if (gtcrnEnabled.HasValue) ctx.GtcrnEnabled = gtcrnEnabled.Value;
            if (voxLockEnabled.HasValue) ctx.VoxLockEnabled = voxLockEnabled.Value;
            if (svGateEnabled.HasValue) ctx.SvGateEnabled = svGateEnabled.Value;
            if (volume.HasValue) ctx.Volume = volume.Value;
            if (isMuted.HasValue) ctx.IsMuted = isMuted.Value;

            if (ctx.Platform.HasValue)
            {
                SaveSpeakerPrefs(
                    ctx.Platform.Value,
                    ctx.SpeakerId,
                    ctx.DisplayName,
                    ctx.VadEnabled,
                    ctx.GtcrnEnabled,
                    ctx.VoxLockEnabled,
                    ctx.SvGateEnabled,
                    ctx.Volume,
                    ctx.IsMuted);
            }
            return;
        }

        if (platform.HasValue)
        {
            string? key = BuildSpeakerPrefsKey(platform.Value, speakerId, displayName);
            if (!string.IsNullOrEmpty(key))
            {
                if (_speakerPrefs.Count >= MaxCachedSpeakerPrefs && !_speakerPrefs.ContainsKey(key))
                {
                    _speakerPrefs.Clear();
                }

                SpeakerUserPrefs prefs = _speakerPrefs.GetOrAdd(key, _ => new SpeakerUserPrefs());
                lock (prefs)
                {
                    if (vadEnabled.HasValue) prefs.VadEnabled = vadEnabled.Value;
                    if (gtcrnEnabled.HasValue) prefs.GtcrnEnabled = gtcrnEnabled.Value;
                    if (voxLockEnabled.HasValue) prefs.VoxLockEnabled = voxLockEnabled.Value;
                    if (svGateEnabled.HasValue) prefs.SvGateEnabled = svGateEnabled.Value;
                    if (volume.HasValue) prefs.Volume = Math.Clamp(volume.Value, 0f, 2f);
                    if (isMuted.HasValue) prefs.IsMuted = isMuted.Value;
                }
            }
        }
    }

    private static string? BuildSpeakerPrefsKey(VoiceCommPlatform platform, string? speakerId, string? displayName)
    {
        if (SpeakerVoiceprintStore.IsUsableSpeakerId(speakerId))
        {
            return $"{platform.ToProtocolKey()}:id:{speakerId!.Trim().ToLowerInvariant()}";
        }
        if (!string.IsNullOrWhiteSpace(displayName))
        {
            string trimmed = displayName.Trim();
            if (!trimmed.StartsWith("发言人 ", StringComparison.Ordinal) &&
                !trimmed.Equals("Speaker", StringComparison.OrdinalIgnoreCase))
            {
                return $"{platform.ToProtocolKey()}:name:{trimmed.ToLowerInvariant()}";
            }
        }
        return null;
    }

    private SpeakerUserPrefs? TryGetSpeakerPrefs(VoiceCommPlatform platform, string? speakerId, string? displayName)
    {
        string? primaryKey = BuildSpeakerPrefsKey(platform, speakerId, null);
        if (!string.IsNullOrEmpty(primaryKey) && _speakerPrefs.TryGetValue(primaryKey, out SpeakerUserPrefs? prefs))
        {
            return prefs;
        }

        string? fallbackKey = BuildSpeakerPrefsKey(platform, null, displayName);
        if (!string.IsNullOrEmpty(fallbackKey) && _speakerPrefs.TryGetValue(fallbackKey, out SpeakerUserPrefs? namePrefs))
        {
            return namePrefs;
        }

        return null;
    }

    private void SaveSpeakerPrefs(
        VoiceCommPlatform platform,
        string? speakerId,
        string? displayName,
        bool vadEnabled,
        bool gtcrnEnabled,
        bool voxLockEnabled,
        bool svGateEnabled,
        float volume,
        bool isMuted)
    {
        string? key = BuildSpeakerPrefsKey(platform, speakerId, displayName);
        if (string.IsNullOrEmpty(key))
        {
            return;
        }

        if (_speakerPrefs.Count >= MaxCachedSpeakerPrefs && !_speakerPrefs.ContainsKey(key))
        {
            _speakerPrefs.Clear();
        }

        SpeakerUserPrefs prefs = _speakerPrefs.GetOrAdd(key, _ => new SpeakerUserPrefs());
        lock (prefs)
        {
            prefs.VadEnabled = vadEnabled;
            prefs.GtcrnEnabled = gtcrnEnabled;
            prefs.VoxLockEnabled = voxLockEnabled;
            prefs.SvGateEnabled = svGateEnabled;
            prefs.Volume = Math.Clamp(volume, 0f, 2f);
            prefs.IsMuted = isMuted;
        }

        // Keep any prior display-name fallback entry synchronized when writing an ID-keyed entry
        // so reconnects prior to speakerId resolution do not re-apply stale preferences.
        string? nameKey = BuildSpeakerPrefsKey(platform, null, displayName);
        if (!string.IsNullOrEmpty(nameKey) &&
            !string.Equals(nameKey, key, StringComparison.OrdinalIgnoreCase) &&
            _speakerPrefs.TryGetValue(nameKey, out SpeakerUserPrefs? namePrefs))
        {
            lock (namePrefs)
            {
                namePrefs.VadEnabled = vadEnabled;
                namePrefs.GtcrnEnabled = gtcrnEnabled;
                namePrefs.VoxLockEnabled = voxLockEnabled;
                namePrefs.SvGateEnabled = svGateEnabled;
                namePrefs.Volume = Math.Clamp(volume, 0f, 2f);
                namePrefs.IsMuted = isMuted;
            }
        }
    }

    private void ApplySavedSpeakerPrefsIfPresent(CommAudioTrackContext ctx)
    {
        if (!ctx.Platform.HasValue)
        {
            return;
        }

        SpeakerUserPrefs? prefs = TryGetSpeakerPrefs(ctx.Platform.Value, ctx.SpeakerId, ctx.DisplayName);
        if (prefs is null)
        {
            return;
        }

        bool vad, gtcrn, vox, svGate, muted;
        float vol;
        lock (prefs)
        {
            vad = prefs.VadEnabled;
            gtcrn = prefs.GtcrnEnabled;
            vox = prefs.VoxLockEnabled;
            svGate = prefs.SvGateEnabled;
            vol = prefs.Volume;
            muted = prefs.IsMuted;
        }

        ctx.VadEnabled = vad;
        ctx.GtcrnEnabled = gtcrn;
        ctx.SvGateEnabled = svGate;
        ctx.VoxLockEnabled = vox;
        ctx.Volume = vol;
        ctx.IsMuted = muted;
    }

    public Task<bool> EnrollSpeakerVoiceprintAsync(string trackKey)
    {
        if (_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            return ctx.EnrollFromRollingBufferAsync();
        }

        return Task.FromResult(false);
    }

    public void ToggleSpeakerVoiceprintRecording(string trackKey)
    {
        if (_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            ctx.ToggleVoiceprintRecording();
        }
    }

    public void ToggleSpeakerVoiceprintPlayback(
        string trackKey,
        string speakerDisplayName,
        VoiceCommPlatform? platform = null,
        string? speakerId = null)
    {
        if (_disposed)
        {
            return;
        }

        bool shouldStopOnly;
        lock (_playbackLock)
        {
            shouldStopOnly = _samplePlayer.IsPlaying &&
                             string.Equals(_playingVoiceprintTrackKey, trackKey, StringComparison.Ordinal);
        }

        if (shouldStopOnly)
        {
            lock (_playbackLock)
            {
                _samplePlayer.StopPlayback();
                _playingVoiceprintTrackKey = null;
            }
            StateChanged?.Invoke(this, EventArgs.Empty);
            return;
        }

        VoiceCommPlatform? effPlatform = platform;
        string? effSpeakerId = speakerId;
        string effDisplayName = speakerDisplayName;
        if (_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            effPlatform ??= ctx.Platform;
            if (SpeakerVoiceprintStore.IsUsableSpeakerId(ctx.SpeakerId) || !SpeakerVoiceprintStore.IsUsableSpeakerId(effSpeakerId))
            {
                effSpeakerId = ctx.SpeakerId;
            }
            if (!string.IsNullOrWhiteSpace(ctx.DisplayName))
            {
                effDisplayName = ctx.DisplayName;
            }
        }

        string wavPath = SpeakerVoiceprintStore.ResolveExistingVoiceprintPath(effPlatform, effSpeakerId, effDisplayName);
        if (string.IsNullOrEmpty(wavPath) || !File.Exists(wavPath))
        {
            return;
        }

        string? renderDeviceId = GetPreferredOutputDevice()?.DeviceId;
        lock (_playbackLock)
        {
            if (_disposed)
            {
                return;
            }

            try
            {
                _playingVoiceprintTrackKey = trackKey;
                _samplePlayer.StartPlayback(wavPath, renderDeviceId);
            }
            catch
            {
                _playingVoiceprintTrackKey = null;
            }
        }

        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    public void DeleteSpeakerVoiceprint(
        string trackKey,
        string speakerDisplayName,
        VoiceCommPlatform? platform = null,
        string? speakerId = null)
    {
        if (_disposed)
        {
            return;
        }

        lock (_playbackLock)
        {
            if (_samplePlayer.IsPlaying)
            {
                _samplePlayer.StopPlayback();
                _playingVoiceprintTrackKey = null;
            }
        }

        VoiceCommPlatform? effPlatform = platform;
        string? effSpeakerId = speakerId;
        string effDisplayName = speakerDisplayName;
        if (_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            effPlatform ??= ctx.Platform;
            if (SpeakerVoiceprintStore.IsUsableSpeakerId(ctx.SpeakerId) || !SpeakerVoiceprintStore.IsUsableSpeakerId(effSpeakerId))
            {
                effSpeakerId = ctx.SpeakerId;
            }
            if (!string.IsNullOrWhiteSpace(ctx.DisplayName))
            {
                effDisplayName = ctx.DisplayName;
            }
        }

        SpeakerVoiceprintStore.DeleteVoiceprint(effPlatform, effSpeakerId, effDisplayName);

        // Clear persisted VoxLockEnabled preference so reconnecting speakers don't re-enable VoxLock without a voiceprint.
        if (effPlatform.HasValue)
        {
            ClearSpeakerVoxLockPref(effPlatform.Value, effSpeakerId, effDisplayName);
        }

        if (ctx is not null)
        {
            ctx.ClearVoiceprint();
        }

        bool hasRealId = effPlatform.HasValue && SpeakerVoiceprintStore.IsUsableSpeakerId(effSpeakerId);
        foreach (CommAudioTrackContext other in _trackContexts.Values)
        {
            if (string.Equals(other.TrackKey, trackKey, StringComparison.Ordinal))
            {
                continue;
            }

            bool sameSpeaker = hasRealId
                ? (other.Platform == effPlatform &&
                   string.Equals(other.SpeakerId, effSpeakerId?.Trim(), StringComparison.OrdinalIgnoreCase))
                : (!string.IsNullOrWhiteSpace(effDisplayName) &&
                   string.Equals(other.DisplayName, effDisplayName.Trim(), StringComparison.OrdinalIgnoreCase));

            if (sameSpeaker)
            {
                other.ClearVoiceprint();
            }
        }

        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    private void ClearSpeakerVoxLockPref(VoiceCommPlatform platform, string? speakerId, string? displayName)
    {
        string? primaryKey = BuildSpeakerPrefsKey(platform, speakerId, null);
        if (!string.IsNullOrEmpty(primaryKey) && _speakerPrefs.TryGetValue(primaryKey, out SpeakerUserPrefs? p1))
        {
            lock (p1)
            {
                p1.VoxLockEnabled = false;
                p1.SvGateEnabled = false;
            }
        }

        string? nameKey = BuildSpeakerPrefsKey(platform, null, displayName);
        if (!string.IsNullOrEmpty(nameKey) && _speakerPrefs.TryGetValue(nameKey, out SpeakerUserPrefs? p2))
        {
            lock (p2)
            {
                p2.VoxLockEnabled = false;
                p2.SvGateEnabled = false;
            }
        }
    }

    private string? GetPlayingVoiceprintTrackKey()
    {
        lock (_playbackLock)
        {
            return _samplePlayer.IsPlaying ? _playingVoiceprintTrackKey : null;
        }
    }

    private void OnSamplePlaybackStopped(object? sender, EventArgs e)
    {
        lock (_playbackLock)
        {
            if (!_samplePlayer.IsPlaying)
            {
                _playingVoiceprintTrackKey = null;
            }
        }

        if (!_disposed)
        {
            StateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    public IReadOnlyList<AudioDeviceInfo> GetCommOutputDevices() =>
        _mixerEngine.GetPhysicalPreferredRenderDevices();

    public IReadOnlyList<AudioDeviceInfo> GetCommOutputDevices(IReadOnlyList<AudioDeviceInfo> preloadedRenderDevices) =>
        CommAudioMixerEngine.SortPhysicalPreferredDevices(preloadedRenderDevices);

    public AudioDeviceInfo? GetPreferredOutputDevice() =>
        _mixerEngine.ResolvePreferredPlaybackDeviceInfo(_mainController.Settings.SelectedCommOutputDeviceId);

    public AudioDeviceInfo? GetPreferredOutputDevice(IReadOnlyList<AudioDeviceInfo> orderedDevices) =>
        CommAudioMixerEngine.ResolvePreferredPlaybackDeviceInfo(_mainController.Settings.SelectedCommOutputDeviceId, orderedDevices);

    public void SetCommOutputDevice(string? deviceId)
    {
        lock (_settingsLock)
        {
            _mainController.Settings.SelectedCommOutputDeviceId = deviceId;
            _mainController.Settings.Save();
        }
        _mixerEngine.SetOutputDevice(deviceId);
    }

    private void OnInstallerScriptServed(object? sender, EventArgs e)
    {
        // Do NOT permanently persist CommUserscriptInstalled on HTTP download alone (user may click Cancel
        // in Tampermonkey's install prompt). Trigger a UI/disk refresh instead; persistence happens when
        // BrowserDiscoveryService verifies disk storage or the userscript connects over WebSocket.
        if (!_disposed)
        {
            UserscriptStatusChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void OnWsClientHello(object? sender, (Guid SessionId, VoiceCommPlatform Platform, string TabTitle) info)
    {
        if (_disposed)
        {
            return;
        }

        MarkUserscriptInstalledPersisted();
        _sessions.AddOrUpdate(
            info.SessionId,
            _ => new SessionRuntime
            {
                SessionId = info.SessionId,
                Platform = info.Platform,
                TabTitle = info.TabTitle
            },
            (_, existing) =>
            {
                existing.Platform = info.Platform;
                if (!string.IsNullOrWhiteSpace(info.TabTitle))
                {
                    existing.TabTitle = info.TabTitle;
                }
                return existing;
            });
        if (!_disposed)
        {
            StateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void OnWsClientDisconnected(object? sender, Guid sessionId)
    {
        if (_disposed)
        {
            return;
        }

        if (_sessions.TryRemove(sessionId, out SessionRuntime? removedSession))
        {
            RemoveSessionTracks(removedSession);
        }
        // Always perform a fallback sweep by sessionId so no orphaned tracks remain.
        RemoveSessionTracks(sessionId);
        if (!_disposed)
        {
            StateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void OnWsStateReceived(object? sender, CommStateMessage msg)
    {
        if (_disposed)
        {
            return;
        }

        MarkUserscriptInstalledPersisted();

        IReadOnlyList<CommTrackDto> boundedTracks = msg.Tracks.Count > MaxTracksPerSession
            ? msg.Tracks.Take(MaxTracksPerSession).ToList()
            : msg.Tracks;

        var activeSlots = msg.InVoiceChannel
            ? boundedTracks.Select(t => t.TrackSlot).ToHashSet()
            : [];

        SessionRuntime session = _sessions.AddOrUpdate(
            msg.SessionId,
            _ => new SessionRuntime
            {
                SessionId = msg.SessionId,
                Platform = msg.Platform,
                TabTitle = msg.TabTitle,
                HasReceivedState = true,
                InVoiceChannel = msg.InVoiceChannel,
                ChannelName = msg.ChannelName,
                SelfName = msg.SelfName,
                Tracks = boundedTracks,
                Participants = msg.Participants,
                ActiveTrackSlots = activeSlots
            },
            (_, existing) =>
            {
                existing.Platform = msg.Platform;
                if (!string.IsNullOrWhiteSpace(msg.TabTitle))
                {
                    existing.TabTitle = msg.TabTitle;
                }
                existing.HasReceivedState = true;
                existing.InVoiceChannel = msg.InVoiceChannel;
                existing.ChannelName = msg.ChannelName;
                existing.SelfName = msg.SelfName;
                existing.Tracks = boundedTracks;
                existing.Participants = msg.Participants;
                existing.ActiveTrackSlots = activeSlots;
                return existing;
            });

        if (!session.InVoiceChannel)
        {
            RemoveSessionTracks(session);
        }
        else
        {
            // Clean up tracks whose WebRTC receiver ended BEFORE creating new tracks so slot churn
            // does not transiently double total active tracks or hit MaxTotalTracks unnecessarily.
            List<CommAudioTrackContext>? toDispose = null;
            foreach (KeyValuePair<ushort, CommAudioTrackContext> kv in session.TracksBySlot)
            {
                if (!activeSlots.Contains(kv.Key) && session.TracksBySlot.TryRemove(kv.Key, out CommAudioTrackContext? removed))
                {
                    _trackContexts.TryRemove(removed.TrackKey, out _);
                    _mixerEngine.RemoveTrack(removed.TrackKey, disposeTrack: false);
                    removed.VoiceprintStateChanged -= OnTrackVoiceprintStateChanged;
                    toDispose ??= [];
                    toDispose.Add(removed);
                }
            }

            DisposeTracksAsync(toDispose);

            foreach (CommTrackDto t in boundedTracks)
            {
                bool existed = session.TracksBySlot.TryGetValue(t.TrackSlot, out CommAudioTrackContext? ctx);
                if (!existed || ctx is null)
                {
                    ctx = GetOrCreateTrackContext(
                        session,
                        BuildTrackKey(msg.SessionId, t.TrackSlot),
                        t.TrackSlot,
                        t.SpeakerId,
                        t.DisplayName,
                        t.AvatarUrl);
                }

                if (ctx is not null)
                {
                    string prevId = ctx.SpeakerId;
                    string prevName = ctx.DisplayName;
                    ctx.UpdateSpeakerIdentity(t.SpeakerId, t.DisplayName);
                    ctx.AvatarUrl = t.AvatarUrl;

                    if (!existed ||
                        !string.Equals(prevId, ctx.SpeakerId, StringComparison.OrdinalIgnoreCase) ||
                        !string.Equals(prevName, ctx.DisplayName, StringComparison.OrdinalIgnoreCase))
                    {
                        ApplySavedSpeakerPrefsIfPresent(ctx);
                    }
                }
            }
        }

        if (!_disposed)
        {
            StateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void OnWsAudioFrameSpanReceived(
        Guid sessionId,
        VoiceCommPlatform platform,
        ushort trackSlot,
        int sampleRate,
        ReadOnlySpan<float> samples)
    {
        if (_disposed || !_sessions.TryGetValue(sessionId, out SessionRuntime? session))
        {
            return;
        }

        // Security & resource guard: reject binary audio before a valid voice-channel state message
        // or for unannounced track slots.
        if (!session.HasReceivedState || !session.InVoiceChannel || !session.ActiveTrackSlots.Contains(trackSlot))
        {
            return;
        }

        if (!session.TracksBySlot.TryGetValue(trackSlot, out CommAudioTrackContext? ctx))
        {
            if (session.TracksBySlot.Count >= MaxTracksPerSession)
            {
                return;
            }

            string key = BuildTrackKey(sessionId, trackSlot);
            ctx = GetOrCreateTrackContext(
                session,
                key,
                trackSlot,
                $"track:{trackSlot}",
                $"发言人 {trackSlot}",
                string.Empty);
        }

        ctx?.PushIncomingAudio(sampleRate, samples);
    }

    private CommAudioTrackContext? GetOrCreateTrackContext(
        SessionRuntime session,
        string trackKey,
        ushort trackSlot,
        string speakerId,
        string displayName,
        string avatarUrl)
    {
        if (_disposed)
        {
            return null;
        }

        CommAudioTrackContext? ctx;
        bool createdNew = false;
        lock (_trackCreateLock)
        {
            if (_disposed)
            {
                return null;
            }

            if (!_trackContexts.TryGetValue(trackKey, out ctx))
            {
                if (_trackContexts.Count >= MaxTotalTracks)
                {
                    return null;
                }

                var created = new CommAudioTrackContext(
                    trackKey,
                    session.SessionId,
                    trackSlot,
                    speakerId,
                    displayName,
                    avatarUrl,
                    _mixerEngine.ActiveSampleRate,
                    AppContext.BaseDirectory,
                    () => _mainController.Settings.ComputeBackend,
                    () => _mainController.Settings.VoxLockVariant,
                    platform: session.Platform,
                    sharedSvEmbedder: _mainController.SharedSvEmbedder,
                    ensureSvEmbedderInitialized: _mainController.EnsureSharedSvEmbedderInitialized);
                created.VoiceprintStateChanged += OnTrackVoiceprintStateChanged;
                try
                {
                    _mixerEngine.RegisterOrUpdateTrack(created, startOutputAsync: true);
                }
                catch
                {
                    created.VoiceprintStateChanged -= OnTrackVoiceprintStateChanged;
                    created.Dispose();
                    throw;
                }

                _trackContexts[trackKey] = created;
                ctx = created;
                createdNew = true;
            }
        }

        if (createdNew && ctx is not null)
        {
            ApplySavedSpeakerPrefsIfPresent(ctx);
        }

        if (ctx is not null)
        {
            session.TracksBySlot[trackSlot] = ctx;
        }
        return ctx;
    }

    private void OnTrackVoiceprintStateChanged(object? sender, EventArgs e)
    {
        if (!_disposed)
        {
            StateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void RemoveSessionTracks(SessionRuntime session)
    {
        if (session.TracksBySlot.IsEmpty)
        {
            return;
        }

        List<CommAudioTrackContext>? toDispose = null;
        foreach (ushort slot in session.TracksBySlot.Keys)
        {
            if (session.TracksBySlot.TryRemove(slot, out CommAudioTrackContext? removed))
            {
                _trackContexts.TryRemove(removed.TrackKey, out _);
                _mixerEngine.RemoveTrack(removed.TrackKey, disposeTrack: false);
                removed.VoiceprintStateChanged -= OnTrackVoiceprintStateChanged;
                toDispose ??= [];
                toDispose.Add(removed);
            }
        }

        DisposeTracksAsync(toDispose);
    }

    private void RemoveSessionTracks(Guid sessionId)
    {
        List<CommAudioTrackContext>? toDispose = null;
        foreach (KeyValuePair<string, CommAudioTrackContext> kv in _trackContexts)
        {
            if (kv.Value.SessionId == sessionId && _trackContexts.TryRemove(kv.Key, out CommAudioTrackContext? removed))
            {
                _mixerEngine.RemoveTrack(kv.Key, disposeTrack: false);
                removed.VoiceprintStateChanged -= OnTrackVoiceprintStateChanged;
                toDispose ??= [];
                toDispose.Add(removed);
            }
        }

        DisposeTracksAsync(toDispose);
    }

    private void DisposeTracksAsync(List<CommAudioTrackContext>? tracks)
    {
        if (tracks is null || tracks.Count == 0)
        {
            return;
        }

        for (int i = 0; i < tracks.Count; i++)
        {
            _disposeQueue.Enqueue(tracks[i]);
        }

        StartDisposeWorkerIfNeeded();
    }

    private void StartDisposeWorkerIfNeeded()
    {
        if (Interlocked.CompareExchange(ref _disposeWorkerRunning, 1, 0) != 0)
        {
            return;
        }

        OnnxSessionFactory.BeginTrackedOrtActivity();
        Task worker = Task.Run(() =>
        {
            try
            {
                while (true)
                {
                    while (_disposeQueue.TryDequeue(out CommAudioTrackContext? track))
                    {
                        try { track.Dispose(); } catch { }
                    }

                    Interlocked.Exchange(ref _disposeWorkerRunning, 0);
                    if (_disposeQueue.IsEmpty || Interlocked.CompareExchange(ref _disposeWorkerRunning, 1, 0) != 0)
                    {
                        break;
                    }
                }
            }
            finally
            {
                OnnxSessionFactory.EndTrackedOrtActivity();
            }
        });
        Volatile.Write(ref _disposeWorkerTask, worker);
    }

    private static string BuildTrackKey(Guid sessionId, ushort trackSlot) =>
        $"{sessionId:N}:{trackSlot}";

    private void MarkUserscriptInstalledPersisted()
    {
        if (_mainController.Settings.CommUserscriptInstalled)
        {
            return;
        }

        bool changed = false;
        lock (_settingsLock)
        {
            if (!_mainController.Settings.CommUserscriptInstalled)
            {
                _mainController.Settings.CommUserscriptInstalled = true;
                _mainController.Settings.Save();
                changed = true;
            }
        }

        if (changed && !_disposed)
        {
            UserscriptStatusChanged?.Invoke(this, EventArgs.Empty);
            StateChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    private void SavePreferredBrowser(string executablePath)
    {
        lock (_settingsLock)
        {
            if (!string.Equals(_mainController.Settings.PreferredCommBrowserPath, executablePath, StringComparison.OrdinalIgnoreCase))
            {
                _mainController.Settings.PreferredCommBrowserPath = executablePath;
                _mainController.Settings.Save();
            }
        }
    }

    private void OnMainBackendStateChanged(object? sender, EventArgs e)
    {
        foreach (CommAudioTrackContext ctx in _trackContexts.Values)
        {
            ctx.NotifyComputeConfigChanged();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _mainController.BackendStateChanged -= OnMainBackendStateChanged;
        _installerServer.ScriptServed -= OnInstallerScriptServed;
        _wsServer.ClientHelloReceived -= OnWsClientHello;
        _wsServer.ClientDisconnected -= OnWsClientDisconnected;
        _wsServer.StateReceived -= OnWsStateReceived;
        _wsServer.AudioFrameSpanReceived -= OnWsAudioFrameSpanReceived;
        _samplePlayer.PlaybackStopped -= OnSamplePlaybackStopped;

        lock (_playbackLock)
        {
            _playingVoiceprintTrackKey = null;
            _samplePlayer.Dispose();
        }
        _wsServer.Dispose();
        _installerServer.Dispose();
        _mixerEngine.Dispose();

        lock (_trackCreateLock)
        {
            foreach (CommAudioTrackContext ctx in _trackContexts.Values)
            {
                ctx.VoiceprintStateChanged -= OnTrackVoiceprintStateChanged;
                try { ctx.Dispose(); } catch { }
            }
            _trackContexts.Clear();
        }
        _sessions.Clear();

        while (_disposeQueue.TryDequeue(out CommAudioTrackContext? queuedTrack))
        {
            try { queuedTrack.Dispose(); } catch { }
        }

        Task? disposeWorker = Volatile.Read(ref _disposeWorkerTask);
        if (disposeWorker is not null && !disposeWorker.IsCompleted)
        {
            try { disposeWorker.Wait(2000); } catch { }
        }
    }
}
