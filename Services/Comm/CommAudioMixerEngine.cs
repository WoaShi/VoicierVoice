using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using VoiceLockStudio.Services.Audio;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Multi-track software mixer and WASAPI render output for processed incoming voice-comm tracks.
/// Defaults to the user's physical (non-virtual) playback device (headphones/speakers) and stays
/// stopped when zero tracks are active so idle overhead is 0%.
/// </summary>
public sealed class CommAudioMixerEngine : IDisposable
{
    private sealed class MixerSampleProvider : ISampleProvider
    {
        private readonly CommAudioMixerEngine _engine;
        private float[] _monoScratch = new float[2048];
        private float[] _mixScratch = new float[2048];

        public MixerSampleProvider(WaveFormat waveFormat, CommAudioMixerEngine engine)
        {
            WaveFormat = waveFormat;
            _engine = engine;
        }

        public WaveFormat WaveFormat { get; }

        public int Read(float[] buffer, int offset, int count)
        {
            int channels = Math.Max(1, WaveFormat.Channels);
            int frames = count / channels;
            if (frames <= 0)
            {
                Array.Clear(buffer, offset, count);
                return count;
            }

            ReadOnlySpan<CommAudioTrackContext> snapshot = _engine.GetTrackSnapshot();
            MixIntoStereoOrMultiChannel(snapshot, buffer.AsSpan(offset, frames * channels), frames, channels, ref _monoScratch, ref _mixScratch);
            return frames * channels;
        }
    }

    private readonly AudioDeviceService _deviceService;
    private readonly ConcurrentDictionary<string, CommAudioTrackContext> _tracks = new(StringComparer.Ordinal);
    private readonly object _trackSnapshotLock = new();
    private readonly object _playbackLock = new();
    private readonly CancellationTokenSource _disposeCts = new();

    private const int MaxConsecutiveRecoveryAttempts = 5;
    private static readonly long HealthyRunResetTicks = Stopwatch.Frequency * 5;

    private volatile CommAudioTrackContext[] _trackSnapshot = [];
    private MMDevice? _renderDevice;
    private volatile WasapiOut? _wasapiOut;
    private string? _selectedOutputDeviceId;
    private int _activeSampleRate = 48000;
    private int _faultRecoveryScheduled;
    private int _consecutiveRecoveryAttempts;
    private long _lastOutputStartTick;
    private volatile bool _disposed;

    public CommAudioMixerEngine(AudioDeviceService deviceService)
    {
        _deviceService = deviceService;
    }

    public int ActiveSampleRate => Volatile.Read(ref _activeSampleRate);
    public string? SelectedOutputDeviceId => _selectedOutputDeviceId;
    public bool IsPlaying => _wasapiOut is { PlaybackState: PlaybackState.Playing };

    public event EventHandler<Exception>? OutputFaulted;

    internal CommAudioTrackContext[] GetTrackSnapshot() => _trackSnapshot;

    private void RebuildTrackSnapshotLocked()
    {
        _trackSnapshot = _tracks.IsEmpty ? [] : [.. _tracks.Values];
    }

    public void RegisterOrUpdateTrack(CommAudioTrackContext track, bool startOutputAsync = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_trackSnapshotLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _tracks[track.TrackKey] = track;
            RebuildTrackSnapshotLocked();
            track.UpdatePlaybackSampleRate(ActiveSampleRate);
        }

        if (startOutputAsync)
        {
            // Always dispatch EnsureOutputStartedIfNeeded rather than checking _wasapiOut lock-free
            // so a concurrent StopOutputIfEmpty cannot leave active tracks with a stopped mixer.
            _ = Task.Run(EnsureOutputStartedIfNeeded);
        }
        else
        {
            EnsureOutputStartedIfNeeded();
        }
    }

    public bool TryGetTrack(string trackKey, out CommAudioTrackContext? track) =>
        _tracks.TryGetValue(trackKey, out track);

    public bool RemoveTrack(string trackKey, bool disposeTrack = true)
    {
        CommAudioTrackContext? removed;
        lock (_trackSnapshotLock)
        {
            if (!_tracks.TryRemove(trackKey, out removed))
            {
                return false;
            }
            RebuildTrackSnapshotLocked();
        }

        if (disposeTrack)
        {
            removed.Dispose();
        }

        StopOutputIfEmpty();
        return true;
    }

    public void ClearAllTracks()
    {
        CommAudioTrackContext[] all;
        lock (_trackSnapshotLock)
        {
            all = _trackSnapshot;
            _tracks.Clear();
            _trackSnapshot = [];
        }
        StopOutput();
        foreach (CommAudioTrackContext t in all)
        {
            t.Dispose();
        }
    }

    public void SetOutputDevice(string? deviceId)
    {
        if (_disposed)
        {
            return;
        }

        Exception? startFault = null;
        lock (_playbackLock)
        {
            if (_disposed)
            {
                return;
            }

            bool sameDevice = string.Equals(_selectedOutputDeviceId, deviceId, StringComparison.OrdinalIgnoreCase);
            if (sameDevice && (_wasapiOut is not null || _tracks.IsEmpty))
            {
                return;
            }

            _selectedOutputDeviceId = deviceId;
            Volatile.Write(ref _consecutiveRecoveryAttempts, 0);
            if (_wasapiOut is not null)
            {
                StopOutputLocked();
            }

            if (!_tracks.IsEmpty)
            {
                startFault = StartOutputLocked();
            }
        }

        if (startFault is not null)
        {
            OutputFaulted?.Invoke(this, startFault);
        }
    }

    public static IReadOnlyList<AudioDeviceInfo> SortPhysicalPreferredDevices(IReadOnlyList<AudioDeviceInfo> all) =>
        all
            .OrderBy(d => d.IsVirtualAudioDevice ? 1 : 0)
            .ThenByDescending(d => d.IsDefault)
            .ThenBy(d => d.FriendlyName, StringComparer.OrdinalIgnoreCase)
            .ToList();

    public IReadOnlyList<AudioDeviceInfo> GetPhysicalPreferredRenderDevices() =>
        SortPhysicalPreferredDevices(_deviceService.GetRenderDevices());

    public AudioDeviceInfo? ResolvePreferredPlaybackDeviceInfo(string? savedDeviceId) =>
        ResolvePreferredPlaybackDeviceInfo(savedDeviceId, GetPhysicalPreferredRenderDevices());

    public static AudioDeviceInfo? ResolvePreferredPlaybackDeviceInfo(string? savedDeviceId, IReadOnlyList<AudioDeviceInfo> ordered)
    {
        if (!string.IsNullOrWhiteSpace(savedDeviceId))
        {
            AudioDeviceInfo? saved = ordered.FirstOrDefault(d =>
                string.Equals(d.DeviceId, savedDeviceId, StringComparison.OrdinalIgnoreCase));
            if (saved is not null)
            {
                return saved;
            }
        }

        return ordered.FirstOrDefault(d => !d.IsVirtualAudioDevice && d.IsDefault)
            ?? ordered.FirstOrDefault(d => !d.IsVirtualAudioDevice)
            ?? ordered.FirstOrDefault();
    }

    private void EnsureOutputStartedIfNeeded()
    {
        if (_disposed || _tracks.IsEmpty)
        {
            return;
        }

        Exception? startFault = null;
        lock (_playbackLock)
        {
            if (!_disposed && !_tracks.IsEmpty && _wasapiOut is null)
            {
                startFault = StartOutputLocked();
            }
        }

        if (startFault is not null)
        {
            OutputFaulted?.Invoke(this, startFault);
        }
    }

    private Exception? StartOutputLocked()
    {
        try
        {
            AudioDeviceInfo? target = ResolvePreferredPlaybackDeviceInfo(_selectedOutputDeviceId);
            MMDevice? device = target is not null
                ? _deviceService.ResolveDevice(target.DeviceId, DataFlow.Render)
                : _deviceService.ResolveDevice(null, DataFlow.Render);
            if (device is null)
            {
                return null;
            }

            _renderDevice = device;
            WaveFormat mixFormat;
            using (AudioClient audioClient = device.AudioClient)
            {
                mixFormat = audioClient.MixFormat;
            }

            int channels = Math.Max(1, mixFormat.Channels);
            WaveFormat providerFormat = WaveFormat.CreateIeeeFloatWaveFormat(mixFormat.SampleRate, channels);
            lock (_trackSnapshotLock)
            {
                Volatile.Write(ref _activeSampleRate, mixFormat.SampleRate);
                foreach (CommAudioTrackContext t in _trackSnapshot)
                {
                    t.UpdatePlaybackSampleRate(mixFormat.SampleRate);
                }
            }

            var provider = new MixerSampleProvider(providerFormat, this);
            WasapiOut? output = null;
            try
            {
                output = new WasapiOut(device, AudioClientShareMode.Shared, useEventSync: true, latency: 20);
                output.PlaybackStopped += OnWasapiPlaybackStopped;
                output.Init(provider);
                _wasapiOut = output;
                Interlocked.Exchange(ref _lastOutputStartTick, Stopwatch.GetTimestamp());
                output.Play();
            }
            catch
            {
                if (ReferenceEquals(_wasapiOut, output))
                {
                    _wasapiOut = null;
                }
                if (output is not null)
                {
                    output.PlaybackStopped -= OnWasapiPlaybackStopped;
                    try { output.Dispose(); } catch { }
                    output = null;
                }
                try
                {
                    output = new WasapiOut(device, AudioClientShareMode.Shared, useEventSync: false, latency: 35);
                    output.PlaybackStopped += OnWasapiPlaybackStopped;
                    output.Init(provider);
                    _wasapiOut = output;
                    Interlocked.Exchange(ref _lastOutputStartTick, Stopwatch.GetTimestamp());
                    output.Play();
                }
                catch
                {
                    if (ReferenceEquals(_wasapiOut, output))
                    {
                        _wasapiOut = null;
                    }
                    if (output is not null)
                    {
                        output.PlaybackStopped -= OnWasapiPlaybackStopped;
                        try { output.Dispose(); } catch { }
                    }
                    throw;
                }
            }
            return null;
        }
        catch (Exception ex)
        {
            StopOutputLocked();
            return ex;
        }
    }

    private void OnWasapiPlaybackStopped(object? sender, StoppedEventArgs e)
    {
        if (_disposed || sender is not WasapiOut stoppedOut || !ReferenceEquals(stoppedOut, _wasapiOut))
        {
            return;
        }

        if (Interlocked.CompareExchange(ref _faultRecoveryScheduled, 1, 0) != 0)
        {
            return;
        }

        Exception? fault = e.Exception;
        CancellationToken disposeToken;
        try
        {
            disposeToken = _disposeCts.Token;
        }
        catch (ObjectDisposedException)
        {
            Interlocked.Exchange(ref _faultRecoveryScheduled, 0);
            return;
        }

        _ = Task.Run(async () =>
        {
            try
            {
                lock (_playbackLock)
                {
                    if (_disposed || !ReferenceEquals(_wasapiOut, stoppedOut))
                    {
                        return;
                    }
                    StopOutputLocked();
                }

                if (fault is not null)
                {
                    OutputFaulted?.Invoke(this, fault);
                }

                long now = Stopwatch.GetTimestamp();
                long startedAt = Interlocked.Read(ref _lastOutputStartTick);
                if (startedAt > 0 && now - startedAt >= HealthyRunResetTicks)
                {
                    Volatile.Write(ref _consecutiveRecoveryAttempts, 0);
                }

                while (!_disposed && !_tracks.IsEmpty && _wasapiOut is null)
                {
                    int attempt = Interlocked.Increment(ref _consecutiveRecoveryAttempts);
                    if (attempt > MaxConsecutiveRecoveryAttempts)
                    {
                        break;
                    }

                    int delayMs = Math.Min(8000, 500 << Math.Min(attempt - 1, 4));
                    await Task.Delay(delayMs, disposeToken).ConfigureAwait(false);

                    Exception? restartFault = null;
                    bool started = false;
                    lock (_playbackLock)
                    {
                        if (_disposed || _tracks.IsEmpty)
                        {
                            break;
                        }

                        if (_wasapiOut is not null)
                        {
                            started = true;
                        }
                        else
                        {
                            restartFault = StartOutputLocked();
                            started = _wasapiOut is not null;
                        }
                    }

                    if (started)
                    {
                        break;
                    }

                    if (restartFault is not null)
                    {
                        OutputFaulted?.Invoke(this, restartFault);
                    }
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch
            {
                // Best-effort WASAPI render recovery.
            }
            finally
            {
                Interlocked.Exchange(ref _faultRecoveryScheduled, 0);
            }
        }, CancellationToken.None);
    }

    private void StopOutputIfEmpty()
    {
        Exception? restartFault = null;
        lock (_playbackLock)
        {
            if (_tracks.IsEmpty)
            {
                StopOutputLocked();
                if (!_disposed && !_tracks.IsEmpty && _wasapiOut is null)
                {
                    restartFault = StartOutputLocked();
                }
            }
        }

        if (restartFault is not null)
        {
            OutputFaulted?.Invoke(this, restartFault);
        }
    }

    public void StopOutput()
    {
        lock (_playbackLock)
        {
            StopOutputLocked();
        }
    }

    private void StopOutputLocked()
    {
        WasapiOut? current = _wasapiOut;
        if (current is not null)
        {
            _wasapiOut = null;
            current.PlaybackStopped -= OnWasapiPlaybackStopped;
            try { current.Stop(); } catch { }
            try { current.Dispose(); } catch { }
        }

        if (_renderDevice is not null)
        {
            try { _renderDevice.Dispose(); } catch { }
            _renderDevice = null;
        }
    }

    public static void MixIntoStereoOrMultiChannel(
        ReadOnlySpan<CommAudioTrackContext> tracks,
        Span<float> interleavedDestination,
        int frames,
        int channels,
        ref float[] monoScratch,
        ref float[] mixScratch)
    {
        if (frames <= 0 || channels <= 0)
        {
            interleavedDestination.Clear();
            return;
        }

        if (monoScratch.Length < frames)
        {
            monoScratch = new float[frames];
        }
        if (mixScratch.Length < frames)
        {
            mixScratch = new float[frames];
        }

        Span<float> mix = mixScratch.AsSpan(0, frames);
        mix.Clear();
        Span<float> mono = monoScratch.AsSpan(0, frames);

        for (int t = 0; t < tracks.Length; t++)
        {
            CommAudioTrackContext track = tracks[t];
            int read = track.ReadPlaybackSamples(mono);
            if (read <= 0 || track.IsMuted)
            {
                continue;
            }

            float gain = track.Volume;
            if (gain <= 0.0001f)
            {
                continue;
            }

            for (int i = 0; i < read; i++)
            {
                float s = mono[i];
                if (float.IsFinite(s))
                {
                    mix[i] += s * gain;
                }
            }
        }

        WriteLimitedInterleavedOutput(mix, interleavedDestination, frames, channels);
    }

    public static void MixIntoStereoOrMultiChannel(
        IEnumerable<CommAudioTrackContext> tracks,
        Span<float> interleavedDestination,
        int frames,
        int channels,
        ref float[] monoScratch,
        ref float[] mixScratch)
    {
        if (frames <= 0 || channels <= 0)
        {
            interleavedDestination.Clear();
            return;
        }

        if (monoScratch.Length < frames)
        {
            monoScratch = new float[frames];
        }
        if (mixScratch.Length < frames)
        {
            mixScratch = new float[frames];
        }

        Span<float> mix = mixScratch.AsSpan(0, frames);
        mix.Clear();
        Span<float> mono = monoScratch.AsSpan(0, frames);

        foreach (CommAudioTrackContext track in tracks)
        {
            int read = track.ReadPlaybackSamples(mono);
            if (read <= 0 || track.IsMuted)
            {
                continue;
            }

            float gain = track.Volume;
            if (gain <= 0.0001f)
            {
                continue;
            }

            for (int i = 0; i < read; i++)
            {
                float s = mono[i];
                if (float.IsFinite(s))
                {
                    mix[i] += s * gain;
                }
            }
        }

        WriteLimitedInterleavedOutput(mix, interleavedDestination, frames, channels);
    }

    private static void WriteLimitedInterleavedOutput(
        ReadOnlySpan<float> mix,
        Span<float> interleavedDestination,
        int frames,
        int channels)
    {
        if (channels == 1)
        {
            for (int i = 0; i < frames; i++)
            {
                interleavedDestination[i] = SoftLimit(mix[i]);
            }
        }
        else if (channels == 2)
        {
            for (int i = 0; i < frames; i++)
            {
                float s = SoftLimit(mix[i]);
                int dst = i * 2;
                interleavedDestination[dst] = s;
                interleavedDestination[dst + 1] = s;
            }
        }
        else
        {
            for (int i = 0; i < frames; i++)
            {
                float s = SoftLimit(mix[i]);
                int dst = i * channels;
                interleavedDestination[dst] = s;
                interleavedDestination[dst + 1] = s;
                for (int c = 2; c < channels; c++)
                {
                    interleavedDestination[dst + c] = 0f;
                }
            }
        }
    }

    /// <summary>
    /// Smooth soft-knee limiter protecting headphones against clipping when multiple speakers overlap.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float SoftLimit(float x)
    {
        if (!float.IsFinite(x))
        {
            return 0f;
        }

        const float threshold = 0.90f;
        const float knee = 0.095f;
        float abs = MathF.Abs(x);
        if (abs <= threshold)
        {
            return x;
        }

        float excess = abs - threshold;
        float limited = threshold + knee * MathF.Tanh(excess / knee);
        return x >= 0f ? limited : -limited;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        try { _disposeCts.Cancel(); } catch { }
        ClearAllTracks();
        try { _disposeCts.Dispose(); } catch { }
    }
}
