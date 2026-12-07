using System.Buffers;
using System.Collections.Concurrent;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;
using VoiceLockStudio.Models;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Discovers installed Chromium- and Firefox-based browsers on Windows and checks
/// whether Tampermonkey and the VoicierVoice Comm Bridge userscript are installed.
/// </summary>
public sealed class BrowserDiscoveryService
{
    public const string UserscriptMarker = "VoicierVoice-Comm-Bridge-v1";
    private const string UserscriptNameFallback = "VoicierVoice Comm Bridge";
    private static readonly byte[] MarkerUtf8 = Encoding.UTF8.GetBytes(UserscriptMarker);
    private static readonly byte[] NameFallbackUtf8 = Encoding.UTF8.GetBytes(UserscriptNameFallback);
    private static readonly string[] ChromiumExtensionSettingsFolders = ["Local Extension Settings", "Sync Extension Settings"];

    private sealed record PrefInspectCacheEntry(
        long Length,
        long LastWriteTicks,
        bool Allowed,
        bool Denied,
        bool DevMode,
        HashSet<string>? DisabledTmIds,
        HashSet<string>? KnownStateTmIds);

    private static readonly ConcurrentDictionary<string, (long Length, long LastWriteTicks, bool ContainsMarker)> MarkerScanCache =
        new(StringComparer.OrdinalIgnoreCase);
    private static readonly ConcurrentDictionary<string, PrefInspectCacheEntry> PrefInspectCache =
        new(StringComparer.OrdinalIgnoreCase);
    private static readonly ConcurrentDictionary<string, ImageSource?> IconCache =
        new(StringComparer.OrdinalIgnoreCase);

    private static readonly string[] ChromiumTampermonkeyIds =
    [
        "dhdgffkkebhmkfjojejmpbldmpobfkfo", // Chrome Web Store (Stable)
        "gcalenpjmijncebpfijmoaglllgpjagf", // Chrome Web Store (Beta)
        "iikmkjmpaadaobahmlepeloendndfphd", // Microsoft Edge Add-ons
        "fcmfnpggmnlmfebfghbfnillijihnkoh", // Microsoft Edge Add-ons (Beta)
        "lcmdkjmdacodmoeokjbbbflllecgncda"  // Legacy MV2
    ];

    private sealed record KnownBrowserSpec(
        string Id,
        string DefaultDisplayName,
        string ExeName,
        BrowserKernel Kernel,
        string TampermonkeyStoreUrl,
        Func<IReadOnlyList<string>> ProfileRootsResolver,
        Func<IReadOnlyList<string>> ProbeExePathsResolver);

    private static readonly KnownBrowserSpec[] KnownSpecs =
    [
        new(
            "msedge",
            "Microsoft Edge",
            "msedge.exe",
            BrowserKernel.Chromium,
            "https://microsoftedge.microsoft.com/addons/detail/tampermonkey/iikmkjmpaadaobahmlepeloendndfphd",
            () => [Path.Combine(LocalAppData, "Microsoft", "Edge", "User Data")],
            () =>
            [
                Path.Combine(ProgramFilesX86, "Microsoft", "Edge", "Application", "msedge.exe"),
                Path.Combine(ProgramFiles, "Microsoft", "Edge", "Application", "msedge.exe"),
                Path.Combine(LocalAppData, "Microsoft", "Edge", "Application", "msedge.exe")
            ]),
        new(
            "chrome",
            "Google Chrome",
            "chrome.exe",
            BrowserKernel.Chromium,
            "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
            () => [Path.Combine(LocalAppData, "Google", "Chrome", "User Data")],
            () =>
            [
                Path.Combine(ProgramFiles, "Google", "Chrome", "Application", "chrome.exe"),
                Path.Combine(ProgramFilesX86, "Google", "Chrome", "Application", "chrome.exe"),
                Path.Combine(LocalAppData, "Google", "Chrome", "Application", "chrome.exe")
            ]),
        new(
            "brave",
            "Brave",
            "brave.exe",
            BrowserKernel.Chromium,
            "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
            () => [Path.Combine(LocalAppData, "BraveSoftware", "Brave-Browser", "User Data")],
            () =>
            [
                Path.Combine(ProgramFiles, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
                Path.Combine(ProgramFilesX86, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
                Path.Combine(LocalAppData, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")
            ]),
        new(
            "vivaldi",
            "Vivaldi",
            "vivaldi.exe",
            BrowserKernel.Chromium,
            "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
            () => [Path.Combine(LocalAppData, "Vivaldi", "User Data")],
            () =>
            [
                Path.Combine(LocalAppData, "Vivaldi", "Application", "vivaldi.exe"),
                Path.Combine(ProgramFiles, "Vivaldi", "Application", "vivaldi.exe")
            ]),
        new(
            "opera",
            "Opera",
            "opera.exe",
            BrowserKernel.Chromium,
            "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
            () => [Path.Combine(RoamingAppData, "Opera Software", "Opera Stable")],
            () =>
            [
                Path.Combine(LocalAppData, "Programs", "Opera", "opera.exe"),
                Path.Combine(ProgramFiles, "Opera", "opera.exe")
            ]),
        new(
            "operagx",
            "Opera GX",
            "opera.exe",
            BrowserKernel.Chromium,
            "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
            () => [Path.Combine(RoamingAppData, "Opera Software", "Opera GX Stable")],
            () =>
            [
                Path.Combine(LocalAppData, "Programs", "Opera GX", "opera.exe"),
                Path.Combine(ProgramFiles, "Opera GX", "opera.exe")
            ]),
        new(
            "arc",
            "Arc",
            "arc.exe",
            BrowserKernel.Chromium,
            "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
            () => [Path.Combine(LocalAppData, "Packages", "TheBrowserCompany.Arc_ttt1ap7aakyb4", "LocalCache", "Local", "Arc", "User Data")],
            () => []),
        new(
            "firefox",
            "Mozilla Firefox",
            "firefox.exe",
            BrowserKernel.Firefox,
            "https://addons.mozilla.org/firefox/addon/tampermonkey/",
            () => [Path.Combine(RoamingAppData, "Mozilla", "Firefox", "Profiles")],
            () =>
            [
                Path.Combine(ProgramFiles, "Mozilla Firefox", "firefox.exe"),
                Path.Combine(ProgramFilesX86, "Mozilla Firefox", "firefox.exe"),
                Path.Combine(LocalAppData, "Mozilla Firefox", "firefox.exe")
            ]),
        new(
            "zen",
            "Zen Browser",
            "zen.exe",
            BrowserKernel.Firefox,
            "https://addons.mozilla.org/firefox/addon/tampermonkey/",
            () => [Path.Combine(RoamingAppData, "zen", "Profiles")],
            () =>
            [
                Path.Combine(ProgramFiles, "Zen Browser", "zen.exe"),
                Path.Combine(LocalAppData, "Programs", "Zen Browser", "zen.exe")
            ]),
        new(
            "floorp",
            "Floorp",
            "floorp.exe",
            BrowserKernel.Firefox,
            "https://addons.mozilla.org/firefox/addon/tampermonkey/",
            () => [Path.Combine(RoamingAppData, "Floorp", "Profiles")],
            () =>
            [
                Path.Combine(ProgramFiles, "Ablaze Floorp", "floorp.exe"),
                Path.Combine(LocalAppData, "Programs", "Ablaze Floorp", "floorp.exe")
            ]),
        new(
            "waterfox",
            "Waterfox",
            "waterfox.exe",
            BrowserKernel.Firefox,
            "https://addons.mozilla.org/firefox/addon/tampermonkey/",
            () => [Path.Combine(RoamingAppData, "Waterfox", "Profiles")],
            () => [Path.Combine(ProgramFiles, "Waterfox", "waterfox.exe")]),
        new(
            "librewolf",
            "LibreWolf",
            "librewolf.exe",
            BrowserKernel.Firefox,
            "https://addons.mozilla.org/firefox/addon/tampermonkey/",
            () => [Path.Combine(RoamingAppData, "librewolf", "Profiles")],
            () => [Path.Combine(ProgramFiles, "LibreWolf", "librewolf.exe")])
    ];

    private static string LocalAppData => Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    private static string RoamingAppData => Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
    private static string ProgramFiles => Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
    private static string ProgramFilesX86 => Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86);

    public IReadOnlyList<DetectedBrowserInfo> DiscoverInstalledBrowsers()
    {
        var byPath = new Dictionary<string, DetectedBrowserInfo>(StringComparer.OrdinalIgnoreCase);

        foreach (RegistryHive hive in new[] { RegistryHive.LocalMachine, RegistryHive.CurrentUser })
        {
            TryCollectFromStartMenuInternet(hive, byPath);
        }

        // Also probe known standard paths in case portable/per-user installs omitted StartMenuInternet.
        foreach (KnownBrowserSpec spec in KnownSpecs)
        {
            foreach (string candidate in spec.ProbeExePathsResolver())
            {
                if (!File.Exists(candidate))
                {
                    continue;
                }

                string normalized = NormalizePath(candidate);
                if (!byPath.ContainsKey(normalized))
                {
                    byPath[normalized] = BuildBrowserInfo(spec.DefaultDisplayName, normalized, spec);
                }
            }
        }

        List<DetectedBrowserInfo> results = byPath.Values
            .OrderByDescending(b => b.IsTampermonkeyInstalled)
            .ThenBy(b => b.DisplayName, StringComparer.OrdinalIgnoreCase)
            .ToList();

        return results;
    }

    public void RefreshInstallationStatus(DetectedBrowserInfo browser)
    {
        ArgumentNullException.ThrowIfNull(browser);
        RefreshStatusCore(browser);
    }

    private static void RefreshStatusCore(DetectedBrowserInfo browser)
    {
        if (browser.Kernel == BrowserKernel.Firefox)
        {
            List<string> profileDirs = EnumerateFirefoxProfileDirectories(browser.ProfileRoots).ToList();
            browser.IsTampermonkeyInstalled = DetectFirefoxTampermonkey(profileDirs);
            browser.IsUserscriptInstalled = browser.IsTampermonkeyInstalled && DetectFirefoxUserscript(profileDirs);
            browser.IsChromiumUserScriptsWarningNeeded = false;
            return;
        }

        List<string> chromiumProfiles = EnumerateChromiumProfileDirectories(browser.ProfileRoots).ToList();
        browser.IsTampermonkeyInstalled = DetectChromiumTampermonkey(chromiumProfiles);
        browser.IsUserscriptInstalled = browser.IsTampermonkeyInstalled && DetectChromiumUserscript(chromiumProfiles);
        browser.IsChromiumUserScriptsWarningNeeded = DetectChromiumUserScriptsGateWarningCore(browser, chromiumProfiles);
    }

    public bool DetectAnyUserscriptInstalled(IEnumerable<DetectedBrowserInfo> browsers)
    {
        foreach (DetectedBrowserInfo browser in browsers)
        {
            if (browser.IsUserscriptInstalled)
            {
                return true;
            }
        }

        return false;
    }

    private static void TryCollectFromStartMenuInternet(
        RegistryHive hive,
        Dictionary<string, DetectedBrowserInfo> byPath)
    {
        foreach (RegistryView view in new[] { RegistryView.Registry64, RegistryView.Registry32 })
        {
            TryCollectFromStartMenuInternetView(hive, view, byPath);
        }
    }

    private static void TryCollectFromStartMenuInternetView(
        RegistryHive hive,
        RegistryView view,
        Dictionary<string, DetectedBrowserInfo> byPath)
    {
        try
        {
            using RegistryKey baseKey = RegistryKey.OpenBaseKey(hive, view);
            using RegistryKey? root = baseKey.OpenSubKey(@"SOFTWARE\Clients\StartMenuInternet");
            if (root is null)
            {
                return;
            }

            foreach (string subKeyName in root.GetSubKeyNames())
            {
                using RegistryKey? clientKey = root.OpenSubKey(subKeyName);
                if (clientKey is null)
                {
                    continue;
                }

                string? rawCmd;
                using (RegistryKey? cmdKey = clientKey.OpenSubKey(@"shell\open\command"))
                {
                    rawCmd = cmdKey?.GetValue(null) as string;
                }

                string? exePath = ExtractExecutablePath(rawCmd);
                if (string.IsNullOrWhiteSpace(exePath) || !File.Exists(exePath))
                {
                    continue;
                }

                string fileName = Path.GetFileName(exePath);
                if (string.Equals(fileName, "iexplore.exe", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string displayName = (clientKey.GetValue(null) as string)?.Trim() ?? string.Empty;
                KnownBrowserSpec? spec = MatchSpec(fileName, exePath, subKeyName, displayName);
                if (spec is null)
                {
                    continue;
                }

                string normalized = NormalizePath(exePath);
                if (!byPath.ContainsKey(normalized))
                {
                    string finalName = string.IsNullOrWhiteSpace(displayName) ? spec.DefaultDisplayName : displayName;
                    byPath[normalized] = BuildBrowserInfo(finalName, normalized, spec);
                }
            }
        }
        catch
        {
            // Registry read failure should not crash browser discovery.
        }
    }

    private static DetectedBrowserInfo BuildBrowserInfo(
        string displayName,
        string executablePath,
        KnownBrowserSpec spec)
    {
        IReadOnlyList<string> profileRoots = spec.ProfileRootsResolver();
        string extensionsPageUrl = spec.Kernel == BrowserKernel.Chromium
            ? (string.Equals(spec.Id, "msedge", StringComparison.OrdinalIgnoreCase)
                ? "edge://extensions/"
                : "chrome://extensions/")
            : string.Empty;
        var info = new DetectedBrowserInfo
        {
            Id = spec.Id,
            DisplayName = displayName,
            ExecutablePath = executablePath,
            Kernel = spec.Kernel,
            ProfileRoots = profileRoots,
            TampermonkeyStoreUrl = spec.TampermonkeyStoreUrl,
            ExtensionsPageUrl = extensionsPageUrl,
            Icon = TryExtractFileIcon(executablePath)
        };
        RefreshStatusCore(info);
        return info;
    }

    private static KnownBrowserSpec? MatchSpec(string exeFileName, string exePath, string subKeyName, string displayName)
    {
        if (string.Equals(exeFileName, "opera.exe", StringComparison.OrdinalIgnoreCase))
        {
            bool isGx = exePath.Contains("Opera GX", StringComparison.OrdinalIgnoreCase) ||
                        displayName.Contains("GX", StringComparison.OrdinalIgnoreCase) ||
                        subKeyName.Contains("GX", StringComparison.OrdinalIgnoreCase);
            return KnownSpecs.First(s => s.Id == (isGx ? "operagx" : "opera"));
        }

        foreach (KnownBrowserSpec spec in KnownSpecs)
        {
            if (string.Equals(exeFileName, spec.ExeName, StringComparison.OrdinalIgnoreCase))
            {
                return spec;
            }
        }

        // Generic Chromium / Gecko fallback based on known identifiers in registry subkey or exe name.
        string combined = $"{subKeyName} {displayName} {exeFileName}".ToLowerInvariant();
        if (combined.Contains("firefox"))
        {
            return KnownSpecs.First(s => s.Id == "firefox");
        }
        if (combined.Contains("zen"))
        {
            return KnownSpecs.First(s => s.Id == "zen");
        }
        if (combined.Contains("gecko"))
        {
            string baseName = Path.GetFileNameWithoutExtension(exeFileName);
            return new KnownBrowserSpec(
                Id: baseName.ToLowerInvariant(),
                DefaultDisplayName: string.IsNullOrWhiteSpace(displayName) ? exeFileName : displayName,
                ExeName: exeFileName,
                Kernel: BrowserKernel.Firefox,
                TampermonkeyStoreUrl: "https://addons.mozilla.org/firefox/addon/tampermonkey/",
                ProfileRootsResolver: () => [Path.Combine(RoamingAppData, baseName, "Profiles")],
                ProbeExePathsResolver: () => []);
        }

        if (combined.Contains("chrome") || combined.Contains("chromium") || combined.Contains("360") || combined.Contains("qqbrowser"))
        {
            return new KnownBrowserSpec(
                Id: Path.GetFileNameWithoutExtension(exeFileName).ToLowerInvariant(),
                DefaultDisplayName: string.IsNullOrWhiteSpace(displayName) ? exeFileName : displayName,
                ExeName: exeFileName,
                Kernel: BrowserKernel.Chromium,
                TampermonkeyStoreUrl: "https://chromewebstore.google.com/detail/tampermonkey/dhdgffkkebhmkfjojejmpbldmpobfkfo",
                ProfileRootsResolver: () =>
                {
                    string name = Path.GetFileNameWithoutExtension(exeFileName);
                    return [Path.Combine(LocalAppData, name, "User Data")];
                },
                ProbeExePathsResolver: () => []);
        }

        return null;
    }

    public static bool DetectTampermonkey(DetectedBrowserInfo browser)
    {
        return browser.Kernel == BrowserKernel.Firefox
            ? DetectFirefoxTampermonkey(EnumerateFirefoxProfileDirectories(browser.ProfileRoots))
            : DetectChromiumTampermonkey(EnumerateChromiumProfileDirectories(browser.ProfileRoots));
    }

    public static bool DetectUserscriptInstalled(DetectedBrowserInfo browser)
    {
        return browser.Kernel == BrowserKernel.Firefox
            ? DetectFirefoxUserscript(EnumerateFirefoxProfileDirectories(browser.ProfileRoots))
            : DetectChromiumUserscript(EnumerateChromiumProfileDirectories(browser.ProfileRoots));
    }

    public static bool DetectChromiumUserScriptsGateWarning(DetectedBrowserInfo browser)
    {
        if (browser.Kernel != BrowserKernel.Chromium || !browser.IsTampermonkeyInstalled)
        {
            return false;
        }

        return DetectChromiumUserScriptsGateWarningCore(browser, EnumerateChromiumProfileDirectories(browser.ProfileRoots));
    }

    private static bool DetectChromiumUserScriptsGateWarningCore(
        DetectedBrowserInfo browser,
        IEnumerable<string> profileDirs)
    {
        if (browser.Kernel != BrowserKernel.Chromium || !browser.IsTampermonkeyInstalled)
        {
            return false;
        }

        bool foundProfileWithTm = false;
        foreach (string profileDir in profileDirs)
        {
            string extensionsRoot = Path.Combine(profileDir, "Extensions");
            bool hasTmInProfile = ChromiumTampermonkeyIds.Any(id =>
            {
                string dir = Path.Combine(extensionsRoot, id);
                return HasAnySubdirectorySafe(dir) &&
                       !IsChromiumExtensionExplicitlyDisabled(profileDir, id);
            });
            if (!hasTmInProfile)
            {
                continue;
            }

            foundProfileWithTm = true;
            bool explicitlyAllowed = false;
            bool explicitlyDenied = false;
            bool developerModeEnabled = false;

            InspectChromiumPreferenceFile(
                Path.Combine(profileDir, "Secure Preferences"),
                ref explicitlyAllowed,
                ref explicitlyDenied,
                ref developerModeEnabled);

            if (explicitlyAllowed)
            {
                return false;
            }

            InspectChromiumPreferenceFile(
                Path.Combine(profileDir, "Preferences"),
                ref explicitlyAllowed,
                ref explicitlyDenied,
                ref developerModeEnabled);

            if (explicitlyAllowed || (developerModeEnabled && !explicitlyDenied))
            {
                return false;
            }
        }

        return foundProfileWithTm;
    }

    private static PrefInspectCacheEntry? GetOrInspectChromiumPreferenceFile(string prefPath)
    {
        long length;
        long lastWriteTicks;
        try
        {
            var fi = new FileInfo(prefPath);
            if (!fi.Exists || fi.Length == 0 || fi.Length > 32 * 1024 * 1024)
            {
                return null;
            }
            length = fi.Length;
            lastWriteTicks = fi.LastWriteTimeUtc.Ticks;
        }
        catch
        {
            return null;
        }

        if (PrefInspectCache.TryGetValue(prefPath, out PrefInspectCacheEntry? cached) &&
            cached.Length == length &&
            cached.LastWriteTicks == lastWriteTicks)
        {
            return cached;
        }

        bool fileAllowed = false;
        bool fileDenied = false;
        bool fileDevMode = false;
        HashSet<string>? disabledIds = null;
        HashSet<string>? knownStateIds = null;

        try
        {
            using var fs = new FileStream(prefPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using JsonDocument doc = JsonDocument.Parse(fs);
            JsonElement root = doc.RootElement;

            if (root.TryGetProperty("extensions", out JsonElement extObj))
            {
                // Chromium Dev Mode
                if (extObj.TryGetProperty("ui", out JsonElement uiObj) &&
                    uiObj.TryGetProperty("developer_mode", out JsonElement devEl) &&
                    devEl.ValueKind == JsonValueKind.True)
                {
                    fileDevMode = true;
                }

                // Chromium 138+ per-extension "Allow user scripts" toggle + extension enabled state
                if (extObj.TryGetProperty("settings", out JsonElement settingsObj) &&
                    settingsObj.ValueKind == JsonValueKind.Object)
                {
                    foreach (string tmId in ChromiumTampermonkeyIds)
                    {
                        if (!settingsObj.TryGetProperty(tmId, out JsonElement tmEntry) ||
                            tmEntry.ValueKind != JsonValueKind.Object)
                        {
                            continue;
                        }

                        if (tmEntry.TryGetProperty("state", out JsonElement stateEl) &&
                            stateEl.ValueKind == JsonValueKind.Number &&
                            stateEl.TryGetInt32(out int stateVal))
                        {
                            knownStateIds ??= new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                            knownStateIds.Add(tmId);
                            if (stateVal == 0)
                            {
                                disabledIds ??= new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                                disabledIds.Add(tmId);
                            }
                        }

                        if (HasTrueBooleanProperty(tmEntry, "user_scripts_enabled") ||
                            HasTrueBooleanProperty(tmEntry, "allow_user_scripts") ||
                            HasTrueBooleanProperty(tmEntry, "user_scripts") ||
                            HasTrueBooleanProperty(tmEntry, "user_scripts_allowed"))
                        {
                            fileAllowed = true;
                        }

                        if (tmEntry.TryGetProperty("user_scripts_enabled", out JsonElement useEl) &&
                            useEl.ValueKind == JsonValueKind.False)
                        {
                            fileDenied = true;
                        }

                        if (tmEntry.TryGetProperty("user_scripts_worlds", out JsonElement worldsEl) &&
                            worldsEl.ValueKind == JsonValueKind.Object &&
                            worldsEl.TryGetProperty("configuration", out JsonElement cfgEl) &&
                            cfgEl.ValueKind == JsonValueKind.Object &&
                            cfgEl.EnumerateObject().Any())
                        {
                            fileAllowed = true;
                        }
                    }
                }
            }
        }
        catch
        {
            // Only fall back to developer_mode from raw text; never mark per-extension user_scripts allowed
            // without scoped JSON inspection because another unrelated extension could set that key.
            string? raw = TryReadTextShared(prefPath);
            if (!string.IsNullOrEmpty(raw) && raw.Contains("\"developer_mode\":true", StringComparison.Ordinal))
            {
                fileDevMode = true;
            }
        }

        if (PrefInspectCache.Count >= 128)
        {
            PrefInspectCache.Clear();
        }
        var entry = new PrefInspectCacheEntry(length, lastWriteTicks, fileAllowed, fileDenied, fileDevMode, disabledIds, knownStateIds);
        PrefInspectCache[prefPath] = entry;
        return entry;
    }

    private static void InspectChromiumPreferenceFile(
        string prefPath,
        ref bool explicitlyAllowed,
        ref bool explicitlyDenied,
        ref bool developerModeEnabled)
    {
        PrefInspectCacheEntry? entry = GetOrInspectChromiumPreferenceFile(prefPath);
        if (entry is null)
        {
            return;
        }

        if (entry.Allowed) explicitlyAllowed = true;
        if (entry.Denied) explicitlyDenied = true;
        if (entry.DevMode) developerModeEnabled = true;
    }

    private static bool HasTrueBooleanProperty(JsonElement obj, string propertyName) =>
        obj.TryGetProperty(propertyName, out JsonElement el) && el.ValueKind == JsonValueKind.True;

    private static bool DetectChromiumTampermonkey(IEnumerable<string> profileDirs)
    {
        foreach (string profileDir in profileDirs)
        {
            string extensionsRoot = Path.Combine(profileDir, "Extensions");
            if (!Directory.Exists(extensionsRoot))
            {
                continue;
            }

            foreach (string tmId in ChromiumTampermonkeyIds)
            {
                string tmDir = Path.Combine(extensionsRoot, tmId);
                if (HasAnySubdirectorySafe(tmDir) &&
                    !IsChromiumExtensionExplicitlyDisabled(profileDir, tmId))
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool IsChromiumExtensionExplicitlyDisabled(string profileDir, string extensionId)
    {
        foreach (string fileName in new[] { "Secure Preferences", "Preferences" })
        {
            string prefPath = Path.Combine(profileDir, fileName);
            PrefInspectCacheEntry? entry = GetOrInspectChromiumPreferenceFile(prefPath);
            if (entry?.KnownStateTmIds is not null && entry.KnownStateTmIds.Contains(extensionId))
            {
                return entry.DisabledTmIds is not null && entry.DisabledTmIds.Contains(extensionId);
            }
        }

        return false;
    }

    private static bool DetectFirefoxTampermonkey(IEnumerable<string> profileDirs)
    {
        foreach (string profileDir in profileDirs)
        {
            string extJson = Path.Combine(profileDir, "extensions.json");
            if (!File.Exists(extJson))
            {
                continue;
            }

            string? raw = TryReadTextShared(extJson);
            if (string.IsNullOrWhiteSpace(raw))
            {
                continue;
            }

            try
            {
                using JsonDocument doc = JsonDocument.Parse(raw);
                if (!doc.RootElement.TryGetProperty("addons", out JsonElement addons) ||
                    addons.ValueKind != JsonValueKind.Array)
                {
                    continue;
                }

                foreach (JsonElement addon in addons.EnumerateArray())
                {
                    string? id = addon.TryGetProperty("id", out JsonElement idProp) ? idProp.GetString() : null;
                    if (!string.IsNullOrEmpty(id) &&
                        id.Contains("tampermonkey", StringComparison.OrdinalIgnoreCase))
                    {
                        bool active = !addon.TryGetProperty("active", out JsonElement actProp) || actProp.GetBoolean();
                        if (active)
                        {
                            return true;
                        }
                    }
                }
            }
            catch
            {
                if (raw.Contains("firefox@tampermonkey.net", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool DetectChromiumUserscript(IEnumerable<string> profileDirs)
    {
        foreach (string profileDir in profileDirs)
        {
            foreach (string folderName in ChromiumExtensionSettingsFolders)
            {
                string settingsRoot = Path.Combine(profileDir, folderName);
                if (!Directory.Exists(settingsRoot))
                {
                    continue;
                }

                foreach (string tmId in ChromiumTampermonkeyIds)
                {
                    string tmStorage = Path.Combine(settingsRoot, tmId);
                    if (DirectoryContainsUserscriptMarker(tmStorage))
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    private static bool DetectFirefoxUserscript(IEnumerable<string> profileDirs)
    {
        foreach (string profileDir in profileDirs)
        {
            string storageDefault = Path.Combine(profileDir, "storage", "default");
            if (!Directory.Exists(storageDefault))
            {
                continue;
            }

            List<string> tmUuids = ExtractFirefoxTampermonkeyUuids(Path.Combine(profileDir, "prefs.js"));
            if (tmUuids.Count == 0)
            {
                continue;
            }

            try
            {
                foreach (string uuid in tmUuids)
                {
                    string pattern = $"moz-extension+++{uuid}*";
                    foreach (string extStorageDir in Directory.EnumerateDirectories(storageDefault, pattern))
                    {
                        if (DirectoryContainsUserscriptMarker(extStorageDir, recursive: true))
                        {
                            return true;
                        }
                    }
                }
            }
            catch
            {
                // Ignore transient locked or partially-deleted extension storage directories.
            }
        }

        return false;
    }

    private static List<string> ExtractFirefoxTampermonkeyUuids(string prefsPath)
    {
        var uuids = new List<string>();
        string? prefsText = TryReadTextShared(prefsPath);
        if (string.IsNullOrEmpty(prefsText))
        {
            return uuids;
        }

        // Primary: accurately parse user_pref("extensions.webextensions.uuids", "{...}"); JSON map.
        Match prefMatch = Regex.Match(
            prefsText,
            @"user_pref\(\s*""extensions\.webextensions\.uuids""\s*,\s*(""([^""\\]|\\.)*"")\s*\)\s*;");
        if (prefMatch.Success)
        {
            try
            {
                string? unescapedJson = JsonSerializer.Deserialize<string>(prefMatch.Groups[1].Value);
                if (!string.IsNullOrWhiteSpace(unescapedJson))
                {
                    using JsonDocument doc = JsonDocument.Parse(unescapedJson);
                    if (doc.RootElement.ValueKind == JsonValueKind.Object)
                    {
                        foreach (JsonProperty prop in doc.RootElement.EnumerateObject())
                        {
                            if (prop.Name.Contains("tampermonkey", StringComparison.OrdinalIgnoreCase) &&
                                prop.Value.ValueKind == JsonValueKind.String)
                            {
                                string? val = prop.Value.GetString()?.Trim();
                                if (!string.IsNullOrEmpty(val) && !uuids.Any(u => string.Equals(u, val, StringComparison.OrdinalIgnoreCase)))
                                {
                                    uuids.Add(val);
                                }
                            }
                        }
                    }
                }
            }
            catch
            {
                // Fall through to legacy substring fallback below.
            }
        }

        if (uuids.Count == 0)
        {
            int idx = prefsText.IndexOf("tampermonkey", StringComparison.OrdinalIgnoreCase);
            if (idx >= 0)
            {
                int sliceLen = Math.Min(180, prefsText.Length - idx);
                Match m = Regex.Match(
                    prefsText.Substring(idx, sliceLen),
                    @"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}");
                if (m.Success)
                {
                    uuids.Add(m.Value);
                }
            }
        }

        return uuids;
    }

    private static IEnumerable<string> EnumerateChromiumProfileDirectories(IReadOnlyList<string> profileRoots)
    {
        foreach (string root in profileRoots)
        {
            if (string.IsNullOrWhiteSpace(root) || !Directory.Exists(root))
            {
                continue;
            }

            if (File.Exists(Path.Combine(root, "Preferences")) || Directory.Exists(Path.Combine(root, "Extensions")))
            {
                yield return root;
            }

            IEnumerable<string> children;
            try
            {
                children = Directory.EnumerateDirectories(root);
            }
            catch
            {
                continue;
            }

            foreach (string child in children)
            {
                string name = Path.GetFileName(child);
                if (string.Equals(name, "Default", StringComparison.OrdinalIgnoreCase) ||
                    name.StartsWith("Profile ", StringComparison.OrdinalIgnoreCase) ||
                    File.Exists(Path.Combine(child, "Preferences")))
                {
                    yield return child;
                }
            }
        }
    }

    private static IEnumerable<string> EnumerateFirefoxProfileDirectories(IReadOnlyList<string> profileRoots)
    {
        foreach (string root in profileRoots)
        {
            if (string.IsNullOrWhiteSpace(root) || !Directory.Exists(root))
            {
                continue;
            }

            IEnumerable<string> children;
            try
            {
                children = Directory.EnumerateDirectories(root);
            }
            catch
            {
                continue;
            }

            foreach (string child in children)
            {
                yield return child;
            }
        }
    }

    private static bool DirectoryContainsUserscriptMarker(string dir, bool recursive = false)
    {
        if (!Directory.Exists(dir))
        {
            return false;
        }

        try
        {
            SearchOption option = recursive ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly;
            foreach (string file in Directory.EnumerateFiles(dir, "*", option))
            {
                string fileName = Path.GetFileName(file);
                if (fileName.Equals("LOCK", StringComparison.OrdinalIgnoreCase) ||
                    fileName.Equals("CURRENT", StringComparison.OrdinalIgnoreCase) ||
                    fileName.EndsWith(".lock", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                var fi = new FileInfo(file);
                if (fi.Length == 0 || fi.Length > 16 * 1024 * 1024)
                {
                    continue;
                }

                long length = fi.Length;
                long lastWriteTicks = fi.LastWriteTimeUtc.Ticks;
                if (MarkerScanCache.TryGetValue(file, out var cached) &&
                    cached.Length == length &&
                    cached.LastWriteTicks == lastWriteTicks)
                {
                    if (cached.ContainsMarker)
                    {
                        return true;
                    }
                    continue;
                }

                bool found = FileContainsUserscriptMarker(file);
                if (MarkerScanCache.Count >= 4096)
                {
                    int evicted = 0;
                    foreach (string key in MarkerScanCache.Keys)
                    {
                        if (MarkerScanCache.TryRemove(key, out _) && ++evicted >= 1024)
                        {
                            break;
                        }
                    }
                }
                MarkerScanCache[file] = (length, lastWriteTicks, found);
                if (found)
                {
                    return true;
                }
            }
        }
        catch
        {
            // Ignore locked or inaccessible extension storage directories.
        }

        return false;
    }

    private static bool FileContainsUserscriptMarker(string path)
    {
        const int ChunkSize = 65536;
        int overlap = Math.Max(MarkerUtf8.Length, NameFallbackUtf8.Length) - 1;
        byte[] buffer = ArrayPool<byte>.Shared.Rent(overlap + ChunkSize);
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (fs.Length == 0 || fs.Length > 16 * 1024 * 1024)
            {
                return false;
            }

            int carry = 0;
            while (true)
            {
                int read = fs.Read(buffer, carry, ChunkSize);
                if (read <= 0)
                {
                    break;
                }

                int total = carry + read;
                ReadOnlySpan<byte> window = buffer.AsSpan(0, total);
                if (window.IndexOf(MarkerUtf8) >= 0 || window.IndexOf(NameFallbackUtf8) >= 0)
                {
                    return true;
                }

                carry = Math.Min(overlap, total);
                if (carry > 0)
                {
                    window.Slice(total - carry, carry).CopyTo(buffer.AsSpan(0, carry));
                }
            }

            return false;
        }
        catch
        {
            return false;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static bool HasAnySubdirectorySafe(string dir)
    {
        try
        {
            return Directory.Exists(dir) && Directory.EnumerateDirectories(dir).Any();
        }
        catch
        {
            return false;
        }
    }

    private static string? TryReadTextShared(string path)
    {
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (fs.Length > 32 * 1024 * 1024)
            {
                return null;
            }
            using var reader = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            return reader.ReadToEnd();
        }
        catch
        {
            return null;
        }
    }

    private static string? ExtractExecutablePath(string? command)
    {
        if (string.IsNullOrWhiteSpace(command))
        {
            return null;
        }

        string trimmed = command.Trim();
        if (trimmed.StartsWith('"'))
        {
            int endQuote = trimmed.IndexOf('"', 1);
            return endQuote > 1 ? trimmed[1..endQuote] : null;
        }

        int exeIdx = trimmed.IndexOf(".exe", StringComparison.OrdinalIgnoreCase);
        if (exeIdx >= 0)
        {
            return trimmed[..(exeIdx + 4)].Trim();
        }

        int spaceIdx = trimmed.IndexOf(' ');
        return spaceIdx > 0 ? trimmed[..spaceIdx] : trimmed;
    }

    private static string NormalizePath(string path)
    {
        try
        {
            return Path.GetFullPath(path);
        }
        catch
        {
            return path;
        }
    }

    private static ImageSource? TryExtractFileIcon(string exePath)
    {
        if (string.IsNullOrWhiteSpace(exePath))
        {
            return null;
        }

        return IconCache.GetOrAdd(exePath, static path =>
        {
            try
            {
                var shfi = new SHFILEINFO();
                IntPtr result = SHGetFileInfo(
                    path,
                    0,
                    ref shfi,
                    (uint)Marshal.SizeOf<SHFILEINFO>(),
                    SHGFI_ICON | SHGFI_LARGEICON);
                if (result == IntPtr.Zero || shfi.hIcon == IntPtr.Zero)
                {
                    return null;
                }

                try
                {
                    BitmapSource source = Imaging.CreateBitmapSourceFromHIcon(
                        shfi.hIcon,
                        Int32Rect.Empty,
                        BitmapSizeOptions.FromWidthAndHeight(32, 32));
                    source.Freeze();
                    return source;
                }
                finally
                {
                    DestroyIcon(shfi.hIcon);
                }
            }
            catch
            {
                return null;
            }
        });
    }

    private const uint SHGFI_ICON = 0x000000100;
    private const uint SHGFI_LARGEICON = 0x000000000;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct SHFILEINFO
    {
        public IntPtr hIcon;
        public int iIcon;
        public uint dwAttributes;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)]
        public string szDisplayName;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 80)]
        public string szTypeName;
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr SHGetFileInfo(
        string pszPath,
        uint dwFileAttributes,
        ref SHFILEINFO psfi,
        uint cbFileInfo,
        uint uFlags);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool DestroyIcon(IntPtr hIcon);
}
