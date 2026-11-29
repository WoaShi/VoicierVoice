using System.Windows.Media;

namespace VoiceLockStudio.Models;

public enum VoiceCommPlatform
{
    Oopz,
    Kook,
    Discord
}

public enum BrowserKernel
{
    Chromium,
    Firefox
}

public static class VoiceCommPlatformExtensions
{
    public static string ToProtocolKey(this VoiceCommPlatform platform) => platform switch
    {
        VoiceCommPlatform.Oopz => "oopz",
        VoiceCommPlatform.Kook => "kook",
        VoiceCommPlatform.Discord => "discord",
        _ => "oopz"
    };

    public static string GetDisplayName(this VoiceCommPlatform platform) => platform switch
    {
        VoiceCommPlatform.Oopz => "Oopz",
        VoiceCommPlatform.Kook => "KOOK",
        VoiceCommPlatform.Discord => "Discord",
        _ => platform.ToString()
    };

    public static string GetWebUrl(this VoiceCommPlatform platform) => platform switch
    {
        VoiceCommPlatform.Oopz => "https://web.oopz.cn/",
        VoiceCommPlatform.Kook => "https://www.kookapp.cn/app/",
        VoiceCommPlatform.Discord => "https://discord.com/app",
        _ => "https://web.oopz.cn/"
    };

    public static string GetLogoResourceUri(this VoiceCommPlatform platform) => platform switch
    {
        VoiceCommPlatform.Oopz => "pack://application:,,,/VoicierVoice;component/Assets/Icons/Platforms/oopz.png",
        VoiceCommPlatform.Kook => "pack://application:,,,/VoicierVoice;component/Assets/Icons/Platforms/kook.png",
        VoiceCommPlatform.Discord => "pack://application:,,,/VoicierVoice;component/Assets/Icons/Platforms/discord.png",
        _ => "pack://application:,,,/VoicierVoice;component/Assets/Icons/Platforms/oopz.png"
    };

    public static bool TryParseProtocolKey(string? key, out VoiceCommPlatform platform)
    {
        switch (key?.Trim().ToLowerInvariant())
        {
            case "oopz":
                platform = VoiceCommPlatform.Oopz;
                return true;
            case "kook":
                platform = VoiceCommPlatform.Kook;
                return true;
            case "discord":
                platform = VoiceCommPlatform.Discord;
                return true;
            default:
                platform = VoiceCommPlatform.Oopz;
                return false;
        }
    }
}

public sealed class DetectedBrowserInfo
{
    public required string Id { get; init; }
    public required string DisplayName { get; init; }
    public required string ExecutablePath { get; init; }
    public required BrowserKernel Kernel { get; init; }
    public required IReadOnlyList<string> ProfileRoots { get; init; }
    public required string TampermonkeyStoreUrl { get; init; }
    public string ExtensionsPageUrl { get; init; } = string.Empty;
    public bool IsTampermonkeyInstalled { get; set; }
    public bool IsUserscriptInstalled { get; set; }
    public bool IsChromiumUserScriptsWarningNeeded { get; set; }
    public ImageSource? Icon { get; init; }
}

public sealed record CommParticipantDto(
    string SpeakerId,
    string DisplayName,
    string AvatarUrl,
    bool IsSelf,
    bool IsSpeaking);

public sealed record CommTrackDto(
    ushort TrackSlot,
    string TrackId,
    int SampleRate,
    string SpeakerId,
    string DisplayName,
    string AvatarUrl,
    bool IsSpeaking);
