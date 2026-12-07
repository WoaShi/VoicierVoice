using System.Buffers;
using System.Collections.Concurrent;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using NAudio.Wave;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Persists and retrieves per-speaker 16 kHz mono WAV voiceprint samples inside
/// <c>%LocalAppData%\VoicierVoice\SpeakerVoiceprints</c>, keyed primarily by <c>(platform, speakerId)</c>
/// with automatic backward-compatible fallback and migration from legacy display-name-keyed WAVs,
/// keeping the user's own <c>user_raw_voice.wav</c> and caches completely isolated.
/// </summary>
public static class SpeakerVoiceprintStore
{
    public const int SampleRate = CommAudioTrackContext.DspSampleRate;
    private const int MinValidSamples = SampleRate; // >= 1.0s
    private const int MaxCacheEntries = 1024;

    private static readonly string CachedStoreDirectory =
        Path.Combine(AppSettings.GetAppDataDirectory(), "SpeakerVoiceprints");
    private static readonly SearchValues<char> InvalidFileChars =
        SearchValues.Create(Path.GetInvalidFileNameChars());
    private static readonly ConcurrentDictionary<string, bool> HasVoiceprintCache =
        new(StringComparer.OrdinalIgnoreCase);

    public static string StoreDirectory => CachedStoreDirectory;

    public static bool IsUsableSpeakerId(string? speakerId)
    {
        if (string.IsNullOrWhiteSpace(speakerId))
        {
            return false;
        }

        string trimmed = speakerId.Trim();
        return !trimmed.StartsWith("track:", StringComparison.OrdinalIgnoreCase) &&
               !trimmed.Equals("unknown", StringComparison.OrdinalIgnoreCase) &&
               !trimmed.Equals("speaker", StringComparison.OrdinalIgnoreCase);
    }

    public static string GetVoiceprintFilePath(VoiceCommPlatform? platform, string? speakerId, string? speakerDisplayName)
    {
        if (platform.HasValue && IsUsableSpeakerId(speakerId))
        {
            string platKey = platform.Value.ToProtocolKey();
            string trimmedId = speakerId!.Trim();
            byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes($"{platKey}:{trimmedId.ToLowerInvariant()}"));
            string hash8 = Convert.ToHexStringLower(hash.AsSpan(0, 4));
            string prefix = BuildSafePrefix(trimmedId, maxLength: 24, fallback: "id");
            return Path.Combine(StoreDirectory, $"{platKey}_{prefix}_{hash8}.wav");
        }

        return GetVoiceprintFilePath(speakerDisplayName);
    }

    public static string GetVoiceprintFilePath(string? speakerDisplayName)
    {
        if (string.IsNullOrWhiteSpace(speakerDisplayName))
        {
            return string.Empty;
        }

        string trimmed = speakerDisplayName.Trim();
        if (trimmed.StartsWith("发言人 ", StringComparison.Ordinal) ||
            trimmed.Equals("Speaker", StringComparison.OrdinalIgnoreCase))
        {
            return string.Empty;
        }

        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(trimmed.ToLowerInvariant()));
        string hash8 = Convert.ToHexStringLower(hash.AsSpan(0, 4));
        string prefix = BuildSafePrefix(trimmed, maxLength: 32, fallback: "speaker");
        return Path.Combine(StoreDirectory, $"{prefix}_{hash8}.wav");
    }

    public static string ResolveExistingVoiceprintPath(VoiceCommPlatform? platform, string? speakerId, string? speakerDisplayName)
    {
        string primary = GetVoiceprintFilePath(platform, speakerId, speakerDisplayName);
        if (!string.IsNullOrEmpty(primary) && HasValidFileCached(primary))
        {
            return primary;
        }

        string legacy = GetVoiceprintFilePath(speakerDisplayName);
        if (!string.IsNullOrEmpty(legacy) &&
            !string.Equals(legacy, primary, StringComparison.OrdinalIgnoreCase) &&
            HasValidFileCached(legacy))
        {
            return legacy;
        }

        return string.Empty;
    }

    public static bool HasVoiceprint(string? speakerDisplayName) =>
        HasVoiceprint(platform: null, speakerId: null, speakerDisplayName: speakerDisplayName);

    public static bool HasVoiceprint(VoiceCommPlatform? platform, string? speakerId, string? speakerDisplayName)
    {
        string primary = GetVoiceprintFilePath(platform, speakerId, speakerDisplayName);
        if (!string.IsNullOrEmpty(primary) && HasValidFileCached(primary))
        {
            return true;
        }

        string legacy = GetVoiceprintFilePath(speakerDisplayName);
        if (!string.IsNullOrEmpty(legacy) &&
            !string.Equals(legacy, primary, StringComparison.OrdinalIgnoreCase) &&
            HasValidFileCached(legacy))
        {
            return true;
        }

        return false;
    }

    public static string SaveVoiceprint16k(string speakerDisplayName, ReadOnlySpan<float> mono16kSamples) =>
        SaveVoiceprint16k(platform: null, speakerId: null, speakerDisplayName: speakerDisplayName, mono16kSamples: mono16kSamples);

    public static string SaveVoiceprint16k(
        VoiceCommPlatform? platform,
        string? speakerId,
        string? speakerDisplayName,
        ReadOnlySpan<float> mono16kSamples)
    {
        string path = GetVoiceprintFilePath(platform, speakerId, speakerDisplayName);
        if (string.IsNullOrEmpty(path))
        {
            return string.Empty;
        }

        WriteWavAtomically(path, mono16kSamples);
        return path;
    }

    public static bool TryLoadVoiceprint16k(string? speakerDisplayName, out float[] mono16kSamples) =>
        TryLoadVoiceprint16k(platform: null, speakerId: null, speakerDisplayName: speakerDisplayName, out mono16kSamples);

    public static bool TryLoadVoiceprint16k(
        VoiceCommPlatform? platform,
        string? speakerId,
        string? speakerDisplayName,
        out float[] mono16kSamples)
    {
        mono16kSamples = [];
        string primary = GetVoiceprintFilePath(platform, speakerId, speakerDisplayName);
        if (!string.IsNullOrEmpty(primary) && TryLoadFromPath(primary, out mono16kSamples))
        {
            return true;
        }

        string legacy = GetVoiceprintFilePath(speakerDisplayName);
        if (!string.IsNullOrEmpty(legacy) &&
            !string.Equals(legacy, primary, StringComparison.OrdinalIgnoreCase) &&
            TryLoadFromPath(legacy, out mono16kSamples))
        {
            // Auto-migrate legacy display-name WAV to isolated (platform, speakerId) primary path.
            if (!string.IsNullOrEmpty(primary))
            {
                try
                {
                    WriteWavAtomically(primary, mono16kSamples);
                }
                catch
                {
                    // Best-effort migration; keep loaded samples even if disk copy fails.
                }
            }
            return true;
        }

        return false;
    }

    public static void DeleteVoiceprint(string? speakerDisplayName) =>
        DeleteVoiceprint(platform: null, speakerId: null, speakerDisplayName: speakerDisplayName);

    public static void DeleteVoiceprint(VoiceCommPlatform? platform, string? speakerId, string? speakerDisplayName)
    {
        string primary = GetVoiceprintFilePath(platform, speakerId, speakerDisplayName);
        if (!string.IsNullOrEmpty(primary))
        {
            DeletePathSafe(primary);
        }

        string legacy = GetVoiceprintFilePath(speakerDisplayName);
        if (!string.IsNullOrEmpty(legacy) &&
            !string.Equals(legacy, primary, StringComparison.OrdinalIgnoreCase))
        {
            DeletePathSafe(legacy);
        }
    }

    private static string BuildSafePrefix(string input, int maxLength, string fallback)
    {
        var sb = new StringBuilder(maxLength);
        for (int i = 0; i < input.Length; i++)
        {
            char ch = input[i];
            if (char.IsHighSurrogate(ch))
            {
                if (i + 1 < input.Length && char.IsLowSurrogate(input[i + 1]))
                {
                    if (sb.Length + 2 > maxLength)
                    {
                        break;
                    }
                    sb.Append(ch);
                    sb.Append(input[i + 1]);
                    i++;
                }
                continue;
            }

            if (char.IsLowSurrogate(ch))
            {
                continue;
            }

            if (sb.Length >= maxLength)
            {
                break;
            }

            if (char.IsWhiteSpace(ch) || InvalidFileChars.Contains(ch) || ch is '.' or '/')
            {
                if (sb.Length > 0 && sb[^1] != '_')
                {
                    sb.Append('_');
                }
            }
            else
            {
                sb.Append(ch);
            }
        }

        string prefix = sb.ToString().Trim('_');
        return string.IsNullOrEmpty(prefix) ? fallback : prefix;
    }

    private static void SetCacheEntry(string path, bool exists)
    {
        if (HasVoiceprintCache.Count >= MaxCacheEntries)
        {
            HasVoiceprintCache.Clear();
        }
        HasVoiceprintCache[path] = exists;
    }

    private static bool HasValidFileCached(string path)
    {
        if (HasVoiceprintCache.TryGetValue(path, out bool cached))
        {
            return cached;
        }

        bool valid = false;
        if (File.Exists(path))
        {
            try
            {
                valid = new FileInfo(path).Length > 1024;
            }
            catch
            {
                valid = false;
            }
        }

        SetCacheEntry(path, valid);
        return valid;
    }

    private static void WriteWavAtomically(string path, ReadOnlySpan<float> mono16kSamples)
    {
        Directory.CreateDirectory(StoreDirectory);
        string tempPath = $"{path}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            WaveFormat format = WaveFormat.CreateIeeeFloatWaveFormat(SampleRate, 1);
            using (var writer = new WaveFileWriter(tempPath, format))
            {
                float[] copy = mono16kSamples.ToArray();
                writer.WriteSamples(copy, 0, copy.Length);
                writer.Flush();
            }

            File.Move(tempPath, path, overwrite: true);
            SetCacheEntry(path, true);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                try { File.Delete(tempPath); } catch { }
            }
        }
    }

    private static bool TryLoadFromPath(string path, out float[] mono16kSamples)
    {
        mono16kSamples = [];
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            if (!string.IsNullOrEmpty(path))
            {
                SetCacheEntry(path, false);
            }
            return false;
        }

        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (fs.Length > 32 * 1024 * 1024)
            {
                return false;
            }
            using var waveReader = new WaveFileReader(fs);
            ISampleProvider reader = waveReader.ToSampleProvider();
            int srcChannels = reader.WaveFormat.Channels;
            int srcRate = reader.WaveFormat.SampleRate;
            if (srcRate is < 8000 or > 384000 || srcChannels is < 1 or > 16)
            {
                return false;
            }

            int maxMonoSamples = Math.Min(384000 * 60, srcRate * 60);
            int initialCapacity = Math.Clamp(srcRate * 5, MinValidSamples, Math.Min(maxMonoSamples, 1024 * 1024));
            var monoList = new List<float>(initialCapacity);
            float[] readBuf = new float[srcChannels * 2048];
            int samplesRead;
            while (monoList.Count < maxMonoSamples && (samplesRead = reader.Read(readBuf, 0, readBuf.Length)) > 0)
            {
                int frames = Math.Min(samplesRead / srcChannels, maxMonoSamples - monoList.Count);
                for (int f = 0; f < frames; f++)
                {
                    if (srcChannels == 1)
                    {
                        float s = readBuf[f];
                        monoList.Add(float.IsFinite(s) ? s : 0f);
                    }
                    else
                    {
                        float sum = 0f;
                        int baseIdx = f * srcChannels;
                        for (int c = 0; c < srcChannels; c++)
                        {
                            float s = readBuf[baseIdx + c];
                            if (float.IsFinite(s))
                            {
                                sum += s;
                            }
                        }
                        monoList.Add(sum / srcChannels);
                    }
                }
            }

            float[] mono = monoList.ToArray();
            if (srcRate != SampleRate && mono.Length > 0)
            {
                var resampler = new StreamingResampler(srcRate, SampleRate);
                int maxOut = (int)Math.Ceiling((double)mono.Length * SampleRate / srcRate) + 64;
                float[] dst = new float[maxOut];
                int offset = 0;
                int writtenTotal = 0;
                while (offset < mono.Length)
                {
                    int take = Math.Min(2048, mono.Length - offset);
                    resampler.Process(mono.AsSpan(offset, take), dst.AsSpan(writtenTotal), out int consumed, out int written);
                    offset += consumed;
                    writtenTotal += written;
                    if (consumed == 0 && written == 0)
                    {
                        break;
                    }
                }
                mono = dst.AsSpan(0, writtenTotal).ToArray();
            }

            if (mono.Length < MinValidSamples)
            {
                return false;
            }

            mono16kSamples = mono;
            SetCacheEntry(path, true);
            return true;
        }
        catch
        {
            mono16kSamples = [];
            return false;
        }
    }

    private static void DeletePathSafe(string path)
    {
        if (File.Exists(path))
        {
            try
            {
                File.Delete(path);
            }
            catch
            {
                // Best-effort cleanup; only clear cache if deletion actually succeeded.
            }
        }

        SetCacheEntry(path, File.Exists(path));
    }
}
