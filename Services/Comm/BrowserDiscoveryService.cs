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
            () =>
            [
                Path.Combine(RoamingAppData, "Opera Software", "Opera Stable"),
                Path.Combine(RoamingAppData, "Opera Software", "Opera GX Stable")
            ],
            () =>
            [
                Path.Combine(LocalAppData, "Programs", "Opera", "opera.exe"),
                Path.Combine(LocalAppData, "Programs", "Opera GX", "opera.exe"),
                Path.Combine(ProgramFiles, "Opera", "opera.exe")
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
        browser.IsTampermonkeyInstalled = DetectTampermonkey(browser);
        browser.IsUserscriptInstalled = browser.IsTampermonkeyInstalled && DetectUserscriptInstalled(browser);
        browser.IsChromiumUserScriptsWarningNeeded = DetectChromiumUserScriptsGateWarning(browser);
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
        try
        {
            using RegistryKey baseKey = RegistryKey.OpenBaseKey(hive, RegistryView.Default);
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
                KnownBrowserSpec? spec = MatchSpec(fileName, subKeyName, displayName);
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
        info.IsTampermonkeyInstalled = DetectTampermonkey(info);
        info.IsUserscriptInstalled = info.IsTampermonkeyInstalled && DetectUserscriptInstalled(info);
        info.IsChromiumUserScriptsWarningNeeded = DetectChromiumUserScriptsGateWarning(info);
        return info;
    }

    private static KnownBrowserSpec? MatchSpec(string exeFileName, string subKeyName, string displayName)
    {
        foreach (KnownBrowserSpec spec in KnownSpecs)
        {
            if (string.Equals(exeFileName, spec.ExeName, StringComparison.OrdinalIgnoreCase))
            {
                return spec;
            }
        }

        // Generic Chromium / Gecko fallback based on known identifiers in registry subkey or exe name.
        string combined = $"{subKeyName} {displayName} {exeFileName}".ToLowerInvariant();
        if (combined.Contains("firefox") || combined.Contains("gecko") || combined.Contains("zen"))
        {
            return KnownSpecs.First(s => s.Id == "firefox");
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
                    return
                    [
                        Path.Combine(LocalAppData, name, "User Data"),
                        Path.Combine(LocalAppData, "Google", "Chrome", "User Data")
                    ];
                },
                ProbeExePathsResolver: () => []);
        }

        return null;
    }

    public static bool DetectTampermonkey(DetectedBrowserInfo browser)
    {
        return browser.Kernel == BrowserKernel.Firefox
            ? DetectFirefoxTampermonkey(browser.ProfileRoots)
            : DetectChromiumTampermonkey(browser.ProfileRoots);
    }

    public static bool DetectUserscriptInstalled(DetectedBrowserInfo browser)
    {
        return browser.Kernel == BrowserKernel.Firefox
            ? DetectFirefoxUserscript(browser.ProfileRoots)
            : DetectChromiumUserscript(browser.ProfileRoots);
    }

    public static bool DetectChromiumUserScriptsGateWarning(DetectedBrowserInfo browser)
    {
        if (browser.Kernel != BrowserKernel.Chromium || !browser.IsTampermonkeyInstalled)
        {
            return false;
        }

        bool foundProfileWithTm = false;
        foreach (string profileDir in EnumerateChromiumProfileDirectories(browser.ProfileRoots))
        {
            string extensionsRoot = Path.Combine(profileDir, "Extensions");
            bool hasTmInProfile = ChromiumTampermonkeyIds.Any(id =>
            {
                string dir = Path.Combine(extensionsRoot, id);
                return Directory.Exists(dir) && Directory.EnumerateDirectories(dir).Any();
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

    private static void InspectChromiumPreferenceFile(
        string prefPath,
        ref bool explicitlyAllowed,
        ref bool explicitlyDenied,
        ref bool developerModeEnabled)
    {
        string? raw = TryReadTextShared(prefPath);
        if (string.IsNullOrWhiteSpace(raw))
        {
            return;
        }

        try
        {
            using JsonDocument doc = JsonDocument.Parse(raw);
            JsonElement root = doc.RootElement;

            if (root.TryGetProperty("extensions", out JsonElement extObj))
            {
                // Chromium Dev Mode
                if (extObj.TryGetProperty("ui", out JsonElement uiObj) &&
                    uiObj.TryGetProperty("developer_mode", out JsonElement devEl) &&
                    devEl.ValueKind == JsonValueKind.True)
                {
                    developerModeEnabled = true;
                }

                // Chromium 138+ per-extension "Allow user scripts" toggle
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

                        if (HasTrueBooleanProperty(tmEntry, "user_scripts_enabled") ||
                            HasTrueBooleanProperty(tmEntry, "allow_user_scripts") ||
                            HasTrueBooleanProperty(tmEntry, "user_scripts") ||
                            HasTrueBooleanProperty(tmEntry, "user_scripts_allowed"))
                        {
                            explicitlyAllowed = true;
                        }

                        if (tmEntry.TryGetProperty("user_scripts_enabled", out JsonElement useEl) &&
                            useEl.ValueKind == JsonValueKind.False)
                        {
                            explicitlyDenied = true;
                        }

                        if (tmEntry.TryGetProperty("user_scripts_worlds", out JsonElement worldsEl) &&
                            worldsEl.ValueKind == JsonValueKind.Object &&
                            worldsEl.TryGetProperty("configuration", out JsonElement cfgEl) &&
                            cfgEl.ValueKind == JsonValueKind.Object &&
                            cfgEl.EnumerateObject().Any())
                        {
                            explicitlyAllowed = true;
                        }
                    }
                }
            }
        }
        catch
        {
            if (raw.Contains("\"user_scripts_enabled\":true", StringComparison.Ordinal) ||
                raw.Contains("\"allow_user_scripts\":true", StringComparison.Ordinal))
            {
                explicitlyAllowed = true;
            }

            if (raw.Contains("\"developer_mode\":true", StringComparison.Ordinal))
            {
                developerModeEnabled = true;
            }
        }
    }

    private static bool HasTrueBooleanProperty(JsonElement obj, string propertyName) =>
        obj.TryGetProperty(propertyName, out JsonElement el) && el.ValueKind == JsonValueKind.True;

    private static bool DetectChromiumTampermonkey(IReadOnlyList<string> profileRoots)
    {
        foreach (string profileDir in EnumerateChromiumProfileDirectories(profileRoots))
        {
            string extensionsRoot = Path.Combine(profileDir, "Extensions");
            if (!Directory.Exists(extensionsRoot))
            {
                continue;
            }

            foreach (string tmId in ChromiumTampermonkeyIds)
            {
                string tmDir = Path.Combine(extensionsRoot, tmId);
                if (Directory.Exists(tmDir) && Directory.EnumerateDirectories(tmDir).Any())
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool DetectFirefoxTampermonkey(IReadOnlyList<string> profileRoots)
    {
        foreach (string profileDir in EnumerateFirefoxProfileDirectories(profileRoots))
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

    private static bool DetectChromiumUserscript(IReadOnlyList<string> profileRoots)
    {
        foreach (string profileDir in EnumerateChromiumProfileDirectories(profileRoots))
        {
            foreach (string folderName in new[] { "Local Extension Settings", "Sync Extension Settings" })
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

    private static bool DetectFirefoxUserscript(IReadOnlyList<string> profileRoots)
    {
        foreach (string profileDir in EnumerateFirefoxProfileDirectories(profileRoots))
        {
            // Look up Tampermonkey internal moz-extension UUID in prefs.js (handles escaped JSON quotes)
            string prefsPath = Path.Combine(profileDir, "prefs.js");
            string? tmUuid = null;
            string? prefsText = TryReadTextShared(prefsPath);
            if (!string.IsNullOrEmpty(prefsText))
            {
                int idx = prefsText.IndexOf("firefox@tampermonkey.net", StringComparison.OrdinalIgnoreCase);
                if (idx >= 0)
                {
                    int sliceLen = Math.Min(160, prefsText.Length - idx);
                    Match m = Regex.Match(
                        prefsText.Substring(idx, sliceLen),
                        @"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}");
                    if (m.Success)
                    {
                        tmUuid = m.Value;
                    }
                }
            }

            string storageDefault = Path.Combine(profileDir, "storage", "default");
            if (!Directory.Exists(storageDefault) || string.IsNullOrEmpty(tmUuid))
            {
                continue;
            }

            try
            {
                string pattern = $"moz-extension+++{tmUuid}*";
                foreach (string extStorageDir in Directory.EnumerateDirectories(storageDefault, pattern))
                {
                    if (DirectoryContainsUserscriptMarker(extStorageDir, recursive: true))
                    {
                        return true;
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

        byte[] markerAscii = Encoding.UTF8.GetBytes(UserscriptMarker);
        byte[] nameAscii = Encoding.UTF8.GetBytes(UserscriptNameFallback);

        try
        {
            SearchOption option = recursive ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly;
            foreach (string file in Directory.EnumerateFiles(dir, "*", option))
            {
                var fi = new FileInfo(file);
                if (fi.Length == 0 || fi.Length > 16 * 1024 * 1024)
                {
                    continue;
                }

                byte[]? bytes = TryReadBytesShared(file);
                if (bytes is null)
                {
                    continue;
                }

                ReadOnlySpan<byte> span = bytes;
                if (span.IndexOf(markerAscii) >= 0 || span.IndexOf(nameAscii) >= 0)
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

    private static string? TryReadTextShared(string path)
    {
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var reader = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            return reader.ReadToEnd();
        }
        catch
        {
            return null;
        }
    }

    private static byte[]? TryReadBytesShared(string path)
    {
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (fs.Length > 16 * 1024 * 1024)
            {
                return null;
            }

            byte[] buffer = new byte[fs.Length];
            int offset = 0;
            while (offset < buffer.Length)
            {
                int read = fs.Read(buffer, offset, buffer.Length - offset);
                if (read <= 0)
                {
                    break;
                }
                offset += read;
            }

            return offset == buffer.Length ? buffer : buffer[..offset];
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
        try
        {
            var shfi = new SHFILEINFO();
            IntPtr result = SHGetFileInfo(
                exePath,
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
