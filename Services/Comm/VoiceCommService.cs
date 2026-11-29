using System.Collections.Concurrent;
using System.IO;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;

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
    bool IsPlayingVoiceprint = false);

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
    private sealed class SessionRuntime
    {
        public required Guid SessionId { get; init; }
        public VoiceCommPlatform Platform { get; set; }
        public string TabTitle { get; set; } = string.Empty;
        public bool HasReceivedState { get; set; }
        public bool InVoiceChannel { get; set; }
        public string ChannelName { get; set; } = string.Empty;
        public string SelfName { get; set; } = string.Empty;
        public List<CommTrackDto> Tracks { get; set; } = [];
        public List<CommParticipantDto> Participants { get; set; } = [];
        public HashSet<ushort> ActiveTrackSlots { get; set; } = [];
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
    private readonly object _settingsLock = new();
    private readonly object _playbackLock = new();
    private readonly Dictionary<VoiceCommPlatform, DateTimeOffset> _lastAutoLaunchUtc = new();

    private string? _playingVoiceprintTrackKey;
    private bool _disposed;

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
        _wsServer.AudioFrameReceived += OnWsAudioFrameReceived;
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
        foreach (SessionRuntime session in matching)
        {
            if (!session.InVoiceChannel)
            {
                continue;
            }

            // Include every active remote audio track context (never self, because RTCPeerConnection receivers are remote only)
            foreach (CommAudioTrackContext ctx in _trackContexts.Values.Where(c => c.SessionId == session.SessionId).OrderBy(c => c.TrackSlot))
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
                    IsPlayingVoiceprint: IsTrackPlayingVoiceprint(ctx.TrackKey)));
            }

            // Also include any DOM-scraped non-self participants who are in channel and don't yet have an active track mapped
            foreach (CommParticipantDto p in session.Participants.Where(p => !p.IsSelf))
            {
                bool alreadyRepresented = speakers.Any(s =>
                    string.Equals(s.SpeakerId, p.SpeakerId, StringComparison.Ordinal) ||
                    string.Equals(s.DisplayName, p.DisplayName, StringComparison.OrdinalIgnoreCase));
                if (!alreadyRepresented)
                {
                    string domTrackKey = $"dom:{session.SessionId:N}:{p.SpeakerId}";
                    speakers.Add(new CommSpeakerSnapshot(
                        TrackKey: domTrackKey,
                        Platform: platform,
                        SpeakerId: p.SpeakerId,
                        DisplayName: p.DisplayName,
                        AvatarUrl: p.AvatarUrl,
                        Rms: 0f,
                        IsSpeaking: p.IsSpeaking,
                        VadEnabled: false,
                        GtcrnEnabled: false,
                        VoxLockEnabled: false,
                        Volume: 1.0f,
                        IsMuted: false,
                        IsVoiceprintEnrolled: false,
                        IsEnrolling: false,
                        BufferedSpeechSeconds: 0.0,
                        IsRecordingVoiceprint: false,
                        RecordingProgress: 0.0,
                        RecordedSeconds: 0.0,
                        HasSavedVoiceprint: SpeakerVoiceprintStore.HasVoiceprint(p.DisplayName),
                        IsPlayingVoiceprint: IsTrackPlayingVoiceprint(domTrackKey)));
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
        bool? isMuted = null)
    {
        if (!_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            return;
        }

        if (vadEnabled.HasValue) ctx.VadEnabled = vadEnabled.Value;
        if (gtcrnEnabled.HasValue) ctx.GtcrnEnabled = gtcrnEnabled.Value;
        if (voxLockEnabled.HasValue) ctx.VoxLockEnabled = voxLockEnabled.Value;
        if (volume.HasValue) ctx.Volume = volume.Value;
        if (isMuted.HasValue) ctx.IsMuted = isMuted.Value;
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

    public void ToggleSpeakerVoiceprintPlayback(string trackKey, string speakerDisplayName)
    {
        if (_disposed)
        {
            return;
        }

        lock (_playbackLock)
        {
            if (_samplePlayer.IsPlaying && string.Equals(_playingVoiceprintTrackKey, trackKey, StringComparison.Ordinal))
            {
                _samplePlayer.StopPlayback();
                _playingVoiceprintTrackKey = null;
                StateChanged?.Invoke(this, EventArgs.Empty);
                return;
            }

            string wavPath = SpeakerVoiceprintStore.GetVoiceprintFilePath(speakerDisplayName);
            if (string.IsNullOrEmpty(wavPath) || !File.Exists(wavPath))
            {
                return;
            }

            string? renderDeviceId = GetPreferredOutputDevice()?.DeviceId;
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

    public void DeleteSpeakerVoiceprint(string trackKey, string speakerDisplayName)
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

        SpeakerVoiceprintStore.DeleteVoiceprint(speakerDisplayName);

        if (_trackContexts.TryGetValue(trackKey, out CommAudioTrackContext? ctx))
        {
            ctx.ClearVoiceprint();
        }

        if (!string.IsNullOrWhiteSpace(speakerDisplayName))
        {
            foreach (CommAudioTrackContext other in _trackContexts.Values)
            {
                if (!string.Equals(other.TrackKey, trackKey, StringComparison.Ordinal) &&
                    string.Equals(other.DisplayName, speakerDisplayName.Trim(), StringComparison.OrdinalIgnoreCase))
                {
                    other.ClearVoiceprint();
                }
            }
        }

        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    private bool IsTrackPlayingVoiceprint(string trackKey)
    {
        lock (_playbackLock)
        {
            return _samplePlayer.IsPlaying &&
                   string.Equals(_playingVoiceprintTrackKey, trackKey, StringComparison.Ordinal);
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

    public AudioDeviceInfo? GetPreferredOutputDevice() =>
        _mixerEngine.ResolvePreferredPlaybackDeviceInfo(_mainController.Settings.SelectedCommOutputDeviceId);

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
        MarkUserscriptInstalledPersisted();
    }

    private void OnWsClientHello(object? sender, (Guid SessionId, VoiceCommPlatform Platform, string TabTitle) info)
    {
        MarkUserscriptInstalledPersisted();
        _sessions[info.SessionId] = new SessionRuntime
        {
            SessionId = info.SessionId,
            Platform = info.Platform,
            TabTitle = info.TabTitle
        };
        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    private void OnWsClientDisconnected(object? sender, Guid sessionId)
    {
        _sessions.TryRemove(sessionId, out _);
        RemoveSessionTracks(sessionId);
        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    private void OnWsStateReceived(object? sender, CommStateMessage msg)
    {
        MarkUserscriptInstalledPersisted();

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
                Tracks = msg.Tracks.ToList(),
                Participants = msg.Participants.ToList(),
                ActiveTrackSlots = msg.InVoiceChannel ? msg.Tracks.Select(t => t.TrackSlot).ToHashSet() : []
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
                existing.Tracks = msg.Tracks.ToList();
                existing.Participants = msg.Participants.ToList();
                existing.ActiveTrackSlots = msg.InVoiceChannel ? msg.Tracks.Select(t => t.TrackSlot).ToHashSet() : [];
                return existing;
            });

        if (!session.InVoiceChannel)
        {
            RemoveSessionTracks(msg.SessionId);
        }
        else
        {
            var activeSlots = new HashSet<ushort>();
            foreach (CommTrackDto t in msg.Tracks)
            {
                activeSlots.Add(t.TrackSlot);
                string key = BuildTrackKey(msg.SessionId, t.TrackSlot);
                CommAudioTrackContext ctx = GetOrCreateTrackContext(
                    key,
                    msg.SessionId,
                    t.TrackSlot,
                    t.SpeakerId,
                    t.DisplayName,
                    t.AvatarUrl);

                ctx.SpeakerId = t.SpeakerId;
                ctx.UpdateSpeakerName(t.DisplayName);
                ctx.AvatarUrl = t.AvatarUrl;
            }

            // Clean up tracks whose WebRTC receiver ended
            foreach (string key in _trackContexts.Keys.ToList())
            {
                if (_trackContexts.TryGetValue(key, out CommAudioTrackContext? ctx) &&
                    ctx.SessionId == msg.SessionId &&
                    !activeSlots.Contains(ctx.TrackSlot))
                {
                    if (_trackContexts.TryRemove(key, out CommAudioTrackContext? removed))
                    {
                        _mixerEngine.RemoveTrack(key, disposeTrack: false);
                        removed.Dispose();
                    }
                }
            }
        }

        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    private void OnWsAudioFrameReceived(object? sender, CommAudioPacket packet)
    {
        if (!_sessions.TryGetValue(packet.SessionId, out SessionRuntime? session))
        {
            return;
        }

        if (session.HasReceivedState && (!session.InVoiceChannel || !session.ActiveTrackSlots.Contains(packet.TrackSlot)))
        {
            return;
        }

        string key = BuildTrackKey(packet.SessionId, packet.TrackSlot);
        if (!_trackContexts.TryGetValue(key, out CommAudioTrackContext? ctx))
        {
            ctx = GetOrCreateTrackContext(
                key,
                packet.SessionId,
                packet.TrackSlot,
                $"track:{packet.TrackSlot}",
                $"发言人 {packet.TrackSlot}",
                string.Empty);
        }

        ctx.PushIncomingAudio(packet.SampleRate, packet.Samples);
    }

    private CommAudioTrackContext GetOrCreateTrackContext(
        string trackKey,
        Guid sessionId,
        ushort trackSlot,
        string speakerId,
        string displayName,
        string avatarUrl)
    {
        return _trackContexts.GetOrAdd(trackKey, _ =>
        {
            var created = new CommAudioTrackContext(
                trackKey,
                sessionId,
                trackSlot,
                speakerId,
                displayName,
                avatarUrl,
                _mixerEngine.ActiveSampleRate,
                AppContext.BaseDirectory,
                () => _mainController.Settings.ComputeBackend,
                () => _mainController.Settings.VoxLockVariant);
            created.VoiceprintStateChanged += (_, _) => StateChanged?.Invoke(this, EventArgs.Empty);
            _mixerEngine.RegisterOrUpdateTrack(created);
            return created;
        });
    }

    private void RemoveSessionTracks(Guid sessionId)
    {
        foreach (string key in _trackContexts.Keys.ToList())
        {
            if (_trackContexts.TryGetValue(key, out CommAudioTrackContext? ctx) && ctx.SessionId == sessionId)
            {
                if (_trackContexts.TryRemove(key, out CommAudioTrackContext? removed))
                {
                    _mixerEngine.RemoveTrack(key, disposeTrack: false);
                    removed.Dispose();
                }
            }
        }
    }

    private static string BuildTrackKey(Guid sessionId, ushort trackSlot) =>
        $"{sessionId:N}:{trackSlot}";

    private void MarkUserscriptInstalledPersisted()
    {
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

        if (changed)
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
        _wsServer.AudioFrameReceived -= OnWsAudioFrameReceived;
        _samplePlayer.PlaybackStopped -= OnSamplePlaybackStopped;

        _samplePlayer.Dispose();
        _wsServer.Dispose();
        _installerServer.Dispose();
        _mixerEngine.Dispose();

        foreach (CommAudioTrackContext ctx in _trackContexts.Values)
        {
            ctx.Dispose();
        }
        _trackContexts.Clear();
        _sessions.Clear();
    }
}
