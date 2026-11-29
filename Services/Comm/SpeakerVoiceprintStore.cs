using System.IO;
using System.Security.Cryptography;
using System.Text;
using NAudio.Wave;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Persists and retrieves per-speaker 16 kHz mono WAV voiceprint samples keyed by
/// the remote participant's display name inside <c>%LocalAppData%\VoicierVoice\SpeakerVoiceprints</c>,
/// keeping the user's own <c>user_raw_voice.wav</c> and caches completely isolated.
/// </summary>
public static class SpeakerVoiceprintStore
{
    public const int SampleRate = CommAudioTrackContext.DspSampleRate;
    private const int MinValidSamples = SampleRate; // >= 1.0s

    public static string StoreDirectory =>
        Path.Combine(AppSettings.GetAppDataDirectory(), "SpeakerVoiceprints");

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

        char[] invalidChars = Path.GetInvalidFileNameChars();
        var sb = new StringBuilder(32);
        foreach (char ch in trimmed)
        {
            if (sb.Length >= 32)
            {
                break;
            }

            if (char.IsWhiteSpace(ch) || Array.IndexOf(invalidChars, ch) >= 0 || ch is '.' or '/')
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
        if (string.IsNullOrEmpty(prefix))
        {
            prefix = "speaker";
        }

        return Path.Combine(StoreDirectory, $"{prefix}_{hash8}.wav");
    }

    public static bool HasVoiceprint(string? speakerDisplayName)
    {
        string path = GetVoiceprintFilePath(speakerDisplayName);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            return false;
        }

        try
        {
            return new FileInfo(path).Length > 1024;
        }
        catch
        {
            return false;
        }
    }

    public static string SaveVoiceprint16k(string speakerDisplayName, ReadOnlySpan<float> mono16kSamples)
    {
        string path = GetVoiceprintFilePath(speakerDisplayName);
        if (string.IsNullOrEmpty(path))
        {
            return string.Empty;
        }

        Directory.CreateDirectory(StoreDirectory);
        string tempPath = $"{path}.{Environment.ProcessId}.tmp";

        WaveFormat format = WaveFormat.CreateIeeeFloatWaveFormat(SampleRate, 1);
        using (var writer = new WaveFileWriter(tempPath, format))
        {
            float[] copy = mono16kSamples.ToArray();
            writer.WriteSamples(copy, 0, copy.Length);
            writer.Flush();
        }

        File.Move(tempPath, path, overwrite: true);
        return path;
    }

    public static bool TryLoadVoiceprint16k(string? speakerDisplayName, out float[] mono16kSamples)
    {
        mono16kSamples = [];
        string path = GetVoiceprintFilePath(speakerDisplayName);
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            return false;
        }

        try
        {
            using var reader = new AudioFileReader(path);
            int srcChannels = Math.Max(1, reader.WaveFormat.Channels);
            int srcRate = reader.WaveFormat.SampleRate;

            var monoList = new List<float>(Math.Max(MinValidSamples, srcRate * 5));
            float[] readBuf = new float[srcChannels * 2048];
            int samplesRead;
            while ((samplesRead = reader.Read(readBuf, 0, readBuf.Length)) > 0)
            {
                int frames = samplesRead / srcChannels;
                for (int f = 0; f < frames; f++)
                {
                    if (srcChannels == 1)
                    {
                        monoList.Add(readBuf[f]);
                    }
                    else
                    {
                        float sum = 0f;
                        int baseIdx = f * srcChannels;
                        for (int c = 0; c < srcChannels; c++)
                        {
                            sum += readBuf[baseIdx + c];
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
            return true;
        }
        catch
        {
            mono16kSamples = [];
            return false;
        }
    }

    public static void DeleteVoiceprint(string? speakerDisplayName)
    {
        string path = GetVoiceprintFilePath(speakerDisplayName);
        if (!string.IsNullOrEmpty(path) && File.Exists(path))
        {
            try
            {
                File.Delete(path);
            }
            catch
            {
                // Best-effort cleanup.
            }
        }
    }
}
