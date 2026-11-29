using System.Collections.Concurrent;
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
        private readonly ConcurrentDictionary<string, CommAudioTrackContext> _tracks;
        private float[] _monoScratch = new float[2048];
        private float[] _mixScratch = new float[2048];

        public MixerSampleProvider(WaveFormat waveFormat, ConcurrentDictionary<string, CommAudioTrackContext> tracks)
        {
            WaveFormat = waveFormat;
            _tracks = tracks;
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

            MixIntoStereoOrMultiChannel(_tracks.Values, buffer.AsSpan(offset, frames * channels), frames, channels, ref _monoScratch, ref _mixScratch);
            return frames * channels;
        }
    }

    private readonly AudioDeviceService _deviceService;
    private readonly ConcurrentDictionary<string, CommAudioTrackContext> _tracks = new(StringComparer.Ordinal);
    private readonly object _playbackLock = new();

    private MMDevice? _renderDevice;
    private WasapiOut? _wasapiOut;
    private string? _selectedOutputDeviceId;
    private int _activeSampleRate = 48000;
    private bool _disposed;

    public CommAudioMixerEngine(AudioDeviceService deviceService)
    {
        _deviceService = deviceService;
    }

    public int ActiveSampleRate => _activeSampleRate;
    public string? SelectedOutputDeviceId => _selectedOutputDeviceId;
    public bool IsPlaying => _wasapiOut is { PlaybackState: PlaybackState.Playing };

    public event EventHandler<Exception>? OutputFaulted;

    public void RegisterOrUpdateTrack(CommAudioTrackContext track)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _tracks[track.TrackKey] = track;
        track.UpdatePlaybackSampleRate(_activeSampleRate);
        EnsureOutputStartedIfNeeded();
    }

    public bool TryGetTrack(string trackKey, out CommAudioTrackContext? track) =>
        _tracks.TryGetValue(trackKey, out track);

    public bool RemoveTrack(string trackKey, bool disposeTrack = true)
    {
        if (!_tracks.TryRemove(trackKey, out CommAudioTrackContext? removed))
        {
            return false;
        }

        if (disposeTrack)
        {
            removed.Dispose();
        }

        if (_tracks.IsEmpty)
        {
            StopOutput();
        }

        return true;
    }

    public void ClearAllTracks()
    {
        List<CommAudioTrackContext> all = _tracks.Values.ToList();
        _tracks.Clear();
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

        lock (_playbackLock)
        {
            if (string.Equals(_selectedOutputDeviceId, deviceId, StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            _selectedOutputDeviceId = deviceId;
            if (_wasapiOut is not null)
            {
                StopOutputLocked();
                if (!_tracks.IsEmpty)
                {
                    StartOutputLocked();
                }
            }
        }
    }

    public IReadOnlyList<AudioDeviceInfo> GetPhysicalPreferredRenderDevices()
    {
        IReadOnlyList<AudioDeviceInfo> all = _deviceService.GetRenderDevices();
        return all
            .OrderBy(d => d.IsVirtualAudioDevice ? 1 : 0)
            .ThenByDescending(d => d.IsDefault)
            .ThenBy(d => d.FriendlyName, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public AudioDeviceInfo? ResolvePreferredPlaybackDeviceInfo(string? savedDeviceId)
    {
        IReadOnlyList<AudioDeviceInfo> ordered = GetPhysicalPreferredRenderDevices();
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

        lock (_playbackLock)
        {
            if (!_disposed && !_tracks.IsEmpty && _wasapiOut is null)
            {
                StartOutputLocked();
            }
        }
    }

    private void StartOutputLocked()
    {
        try
        {
            AudioDeviceInfo? target = ResolvePreferredPlaybackDeviceInfo(_selectedOutputDeviceId);
            MMDevice? device = target is not null
                ? _deviceService.ResolveDevice(target.DeviceId, DataFlow.Render)
                : _deviceService.ResolveDevice(null, DataFlow.Render);
            if (device is null)
            {
                return;
            }

            _renderDevice = device;
            WaveFormat mixFormat = device.AudioClient.MixFormat;
            int channels = Math.Max(1, mixFormat.Channels);
            WaveFormat providerFormat = WaveFormat.CreateIeeeFloatWaveFormat(mixFormat.SampleRate, channels);
            _activeSampleRate = mixFormat.SampleRate;

            foreach (CommAudioTrackContext t in _tracks.Values)
            {
                t.UpdatePlaybackSampleRate(_activeSampleRate);
            }

            var provider = new MixerSampleProvider(providerFormat, _tracks);
            WasapiOut? output = null;
            try
            {
                output = new WasapiOut(device, AudioClientShareMode.Shared, useEventSync: true, latency: 20);
                output.Init(provider);
                output.Play();
            }
            catch
            {
                try { output?.Dispose(); } catch { }
                output = new WasapiOut(device, AudioClientShareMode.Shared, useEventSync: false, latency: 35);
                output.Init(provider);
                output.Play();
            }

            _wasapiOut = output;
        }
        catch (Exception ex)
        {
            StopOutputLocked();
            OutputFaulted?.Invoke(this, ex);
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
        if (_wasapiOut is not null)
        {
            try { _wasapiOut.Stop(); } catch { }
            try { _wasapiOut.Dispose(); } catch { }
            _wasapiOut = null;
        }

        if (_renderDevice is not null)
        {
            try { _renderDevice.Dispose(); } catch { }
            _renderDevice = null;
        }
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
            mono.Clear();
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
                mix[i] += mono[i] * gain;
            }
        }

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
        ClearAllTracks();
    }
}
