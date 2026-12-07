using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Automation;
using VoiceLockStudio.Models;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Finds an already-open tab for Oopz / KOOK / Discord in running Chromium or Firefox browsers
/// via Win32 window enumeration + UI Automation, switches to it and focuses the browser window
/// so clicking a platform repeatedly never creates duplicate tabs.
/// </summary>
public static class BrowserTabActivator
{
    private static readonly HashSet<string> SupportedBrowserProcessNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "msedge",
        "msedge_beta",
        "msedge_dev",
        "chrome",
        "chrome_beta",
        "chromium",
        "firefox",
        "firefox-esr",
        "zen",
        "brave",
        "opera",
        "opera_gx",
        "vivaldi",
        "floorp",
        "waterfox",
        "librewolf",
        "arc",
        "360chrome",
        "360se",
        "qqbrowser",
        "centbrowser"
    };

    public static bool TryActivateExistingPlatformTab(
        VoiceCommPlatform platform,
        string? knownTabTitle,
        string? preferredBrowserExePath)
    {
        List<BrowserWindowInfo> windows = EnumerateBrowserWindows(preferredBrowserExePath);
        if (windows.Count == 0)
        {
            return false;
        }

        // Step A: Fast check — the active tab's title is already reflected in the top-level window title.
        foreach (BrowserWindowInfo w in windows)
        {
            if (MatchesPlatformTab(w.Title, platform, knownTabTitle))
            {
                ActivateWindow(w.Hwnd);
                return true;
            }
        }

        // Step B: Inspect UIA TabItems inside each browser window to find background tabs.
        foreach (BrowserWindowInfo w in windows)
        {
            if (TrySelectMatchingUiaTab(w.Hwnd, platform, knownTabTitle))
            {
                return true;
            }
        }

        return false;
    }

    public static bool TryFocusBrowserWindow(string? preferredBrowserExePath)
    {
        List<BrowserWindowInfo> windows = EnumerateBrowserWindows(preferredBrowserExePath);
        if (windows.Count == 0)
        {
            return false;
        }

        ActivateWindow(windows[0].Hwnd);
        return true;
    }

    internal static int InputStructSize => Marshal.SizeOf<NativeMethods.INPUT>();

    private static int _internalUrlOpenInFlight;

    private static readonly string[] AllowedInternalUrlSchemes =
    [
        "edge://",
        "chrome://",
        "brave://",
        "vivaldi://",
        "opera://"
    ];

    private static bool IsValidInternalBrowserUrl(string url)
    {
        if (string.IsNullOrWhiteSpace(url) || url.Length > 256)
        {
            return false;
        }

        bool allowedScheme = false;
        for (int i = 0; i < AllowedInternalUrlSchemes.Length; i++)
        {
            if (url.StartsWith(AllowedInternalUrlSchemes[i], StringComparison.OrdinalIgnoreCase))
            {
                allowedScheme = true;
                break;
            }
        }

        if (!allowedScheme)
        {
            return false;
        }

        for (int i = 0; i < url.Length; i++)
        {
            if (char.IsControl(url[i]))
            {
                return false;
            }
        }

        return true;
    }

    public static bool TryOpenInternalBrowserUrl(string? browserExecutablePath, string internalUrl)
    {
        string trimmedUrl = internalUrl?.Trim() ?? string.Empty;
        if (!IsValidInternalBrowserUrl(trimmedUrl))
        {
            return false;
        }

        if (Interlocked.CompareExchange(ref _internalUrlOpenInFlight, 1, 0) != 0)
        {
            return false;
        }

        try
        {
            return TryOpenInternalBrowserUrlCore(browserExecutablePath, trimmedUrl);
        }
        finally
        {
            Interlocked.Exchange(ref _internalUrlOpenInFlight, 0);
        }
    }

    private static bool TryOpenInternalBrowserUrlCore(string? browserExecutablePath, string internalUrl)
    {

        string? targetProcName = !string.IsNullOrWhiteSpace(browserExecutablePath)
            ? Path.GetFileNameWithoutExtension(browserExecutablePath)
            : null;

        List<BrowserWindowInfo> GetTargetWindows()
        {
            List<BrowserWindowInfo> all = EnumerateBrowserWindows(browserExecutablePath);
            if (!string.IsNullOrWhiteSpace(targetProcName))
            {
                return all.Where(w => w.IsPreferred).ToList();
            }
            return all;
        }

        List<BrowserWindowInfo> matchingWindows = GetTargetWindows();

        // Fast path: if an Extensions tab is already open in the target browser, activate it directly.
        if (internalUrl.Contains("extensions", StringComparison.OrdinalIgnoreCase))
        {
            foreach (BrowserWindowInfo w in matchingWindows)
            {
                if (IsExtensionsTabTitle(w.Title))
                {
                    ActivateWindow(w.Hwnd);
                    return true;
                }
            }

            foreach (BrowserWindowInfo w in matchingWindows)
            {
                if (TrySelectMatchingUiaTabByPredicate(w.Hwnd, IsExtensionsTabTitle))
                {
                    return true;
                }
            }
        }

        IntPtr hwnd = IntPtr.Zero;
        bool openedNewWindow = false;
        if (matchingWindows.Count > 0)
        {
            hwnd = matchingWindows[0].Hwnd;
        }
        else if (!string.IsNullOrWhiteSpace(browserExecutablePath) &&
                 browserExecutablePath.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) &&
                 File.Exists(browserExecutablePath))
        {
            try
            {
                using Process? _ = Process.Start(new ProcessStartInfo
                {
                    FileName = browserExecutablePath,
                    UseShellExecute = false
                });
                openedNewWindow = true;

                for (int waited = 0; waited < 4000; waited += 150)
                {
                    Thread.Sleep(150);
                    matchingWindows = GetTargetWindows();
                    if (matchingWindows.Count > 0)
                    {
                        hwnd = matchingWindows[0].Hwnd;
                        Thread.Sleep(300);
                        break;
                    }
                }
            }
            catch
            {
                return false;
            }
        }

        if (hwnd == IntPtr.Zero)
        {
            return false;
        }

        if (!EnsureWindowForeground(hwnd))
        {
            return false;
        }

        if (!openedNewWindow)
        {
            if (NativeMethods.GetForegroundWindow() != hwnd)
            {
                return false;
            }
            if (!SendCtrlKeyCombo(NativeMethods.VkT))
            {
                return false;
            }
            Thread.Sleep(200);
        }

        if (NativeMethods.GetForegroundWindow() != hwnd)
        {
            return false;
        }
        if (!SendCtrlKeyCombo(NativeMethods.VkL))
        {
            return false;
        }
        Thread.Sleep(100);

        if (NativeMethods.GetForegroundWindow() != hwnd)
        {
            return false;
        }

        if (!SendUnicodeString(internalUrl))
        {
            return false;
        }
        Thread.Sleep(60);

        if (NativeMethods.GetForegroundWindow() != hwnd)
        {
            return false;
        }
        return SendVirtualKey(NativeMethods.VkReturn);
    }

    private static bool IsExtensionsTabTitle(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        return text.Contains("扩展", StringComparison.OrdinalIgnoreCase) ||
               text.Contains("extensions", StringComparison.OrdinalIgnoreCase);
    }

    private static bool EnsureWindowForeground(IntPtr hwnd)
    {
        ActivateWindow(hwnd);
        Thread.Sleep(150);
        if (NativeMethods.GetForegroundWindow() == hwnd)
        {
            return true;
        }

        ActivateWindow(hwnd);
        Thread.Sleep(100);
        return NativeMethods.GetForegroundWindow() == hwnd;
    }

    private static bool TrySelectMatchingUiaTabByPredicate(IntPtr hwnd, Func<string?, bool> predicate) =>
        TrySelectMatchingUiaTabCore(hwnd, predicate);

    private static bool TrySelectMatchingUiaTabCore(IntPtr hwnd, Func<string?, bool> predicate)
    {
        const int MaxDepth = 12;
        const int MaxVisitedNodes = 800;

        try
        {
            AutomationElement? root = AutomationElement.FromHandle(hwnd);
            if (root is null)
            {
                return false;
            }

            TreeWalker walker = TreeWalker.ControlViewWalker;
            // BFS finds shallow tab-strip TabItems quickly without getting trapped inside large bookmark/toolbar subtrees.
            var queue = new Queue<(AutomationElement Element, int Depth)>(64);
            queue.Enqueue((root, 0));
            int visited = 0;

            while (queue.Count > 0 && visited < MaxVisitedNodes)
            {
                (AutomationElement current, int depth) = queue.Dequeue();
                visited++;

                ControlType? controlType;
                try
                {
                    controlType = current.Current.ControlType;
                }
                catch
                {
                    continue;
                }

                // Never descend into web page Document subtrees or status/menu bars
                // (keep ToolBar traversable because Firefox hosts its TabStrip inside a ToolBar).
                if (controlType == ControlType.Document ||
                    controlType == ControlType.StatusBar ||
                    controlType == ControlType.Menu ||
                    controlType == ControlType.MenuBar)
                {
                    continue;
                }

                if (controlType == ControlType.TabItem)
                {
                    string? name;
                    try
                    {
                        name = current.Current.Name;
                    }
                    catch
                    {
                        continue;
                    }

                    if (predicate(name))
                    {
                        ActivateWindow(hwnd);
                        try
                        {
                            if (current.TryGetCurrentPattern(SelectionItemPattern.Pattern, out object? selObj) &&
                                selObj is SelectionItemPattern selPattern)
                            {
                                selPattern.Select();
                                return true;
                            }

                            if (current.TryGetCurrentPattern(InvokePattern.Pattern, out object? invObj) &&
                                invObj is InvokePattern invPattern)
                            {
                                invPattern.Invoke();
                                return true;
                            }
                        }
                        catch
                        {
                            // Selection/invoke failed on this node; continue scanning remaining tabs.
                        }
                    }

                    // TabItem children are title text / close button; skip descending into them.
                    continue;
                }

                if (depth >= MaxDepth)
                {
                    continue;
                }

                AutomationElement? child;
                try
                {
                    child = walker.GetFirstChild(current);
                }
                catch
                {
                    continue;
                }

                while (child is not null && visited + queue.Count < MaxVisitedNodes)
                {
                    queue.Enqueue((child, depth + 1));
                    try
                    {
                        child = walker.GetNextSibling(child);
                    }
                    catch
                    {
                        break;
                    }
                }
            }
        }
        catch
        {
            // Browser UIA tree unavailable or process exiting.
        }

        return false;
    }

    private static bool SendCtrlKeyCombo(ushort vkKey)
    {
        NativeMethods.INPUT[] inputs =
        [
            CreateKeyInput(NativeMethods.VkControl, 0, 0),
            CreateKeyInput(vkKey, 0, 0),
            CreateKeyInput(vkKey, 0, NativeMethods.KeyeventfKeyup),
            CreateKeyInput(NativeMethods.VkControl, 0, NativeMethods.KeyeventfKeyup)
        ];
        return NativeMethods.SendInput((uint)inputs.Length, inputs, Marshal.SizeOf<NativeMethods.INPUT>()) == inputs.Length;
    }

    private static bool SendVirtualKey(ushort vkKey)
    {
        NativeMethods.INPUT[] inputs =
        [
            CreateKeyInput(vkKey, 0, 0),
            CreateKeyInput(vkKey, 0, NativeMethods.KeyeventfKeyup)
        ];
        return NativeMethods.SendInput((uint)inputs.Length, inputs, Marshal.SizeOf<NativeMethods.INPUT>()) == inputs.Length;
    }

    private static bool SendUnicodeString(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return true;
        }

        var inputs = new NativeMethods.INPUT[text.Length * 2];
        for (int i = 0; i < text.Length; i++)
        {
            ushort ch = text[i];
            inputs[i * 2] = CreateKeyInput(0, ch, NativeMethods.KeyeventfUnicode);
            inputs[i * 2 + 1] = CreateKeyInput(0, ch, NativeMethods.KeyeventfUnicode | NativeMethods.KeyeventfKeyup);
        }

        return NativeMethods.SendInput((uint)inputs.Length, inputs, Marshal.SizeOf<NativeMethods.INPUT>()) == inputs.Length;
    }

    private static NativeMethods.INPUT CreateKeyInput(ushort wVk, ushort wScan, uint dwFlags) => new()
    {
        type = NativeMethods.InputKeyboard,
        u = new NativeMethods.InputUnion
        {
            ki = new NativeMethods.KEYBDINPUT
            {
                wVk = wVk,
                wScan = wScan,
                dwFlags = dwFlags,
                time = 0,
                dwExtraInfo = IntPtr.Zero
            }
        }
    };

    internal static bool MatchesPlatformTab(string? text, VoiceCommPlatform platform, string? knownTabTitle)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        if (!string.IsNullOrWhiteSpace(knownTabTitle) &&
            knownTabTitle.Trim().Length >= 2 &&
            text.Contains(knownTabTitle.Trim(), StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return platform switch
        {
            VoiceCommPlatform.Oopz => text.Contains("oopz", StringComparison.OrdinalIgnoreCase),
            VoiceCommPlatform.Kook => text.Contains("kook", StringComparison.OrdinalIgnoreCase) ||
                                      text.Contains("开黑啦", StringComparison.OrdinalIgnoreCase),
            VoiceCommPlatform.Discord => text.Contains("discord", StringComparison.OrdinalIgnoreCase),
            _ => false
        };
    }

    private static bool TrySelectMatchingUiaTab(IntPtr hwnd, VoiceCommPlatform platform, string? knownTabTitle) =>
        TrySelectMatchingUiaTabCore(hwnd, name => MatchesPlatformTab(name, platform, knownTabTitle));

    private sealed record BrowserWindowInfo(IntPtr Hwnd, string ProcessName, string Title, bool IsPreferred);

    private static List<BrowserWindowInfo> EnumerateBrowserWindows(string? preferredBrowserExePath)
    {
        string? preferredProcName = !string.IsNullOrWhiteSpace(preferredBrowserExePath)
            ? Path.GetFileNameWithoutExtension(preferredBrowserExePath)
            : null;

        var procNameCache = new Dictionary<uint, string>();
        var list = new List<BrowserWindowInfo>();

        NativeMethods.EnumWindows((hwnd, _) =>
        {
            if (!NativeMethods.IsWindowVisible(hwnd))
            {
                return true;
            }

            int titleLen = NativeMethods.GetWindowTextLengthW(hwnd);
            if (titleLen <= 0)
            {
                return true;
            }

            NativeMethods.GetWindowThreadProcessId(hwnd, out uint pid);
            if (pid == 0)
            {
                return true;
            }

            if (!procNameCache.TryGetValue(pid, out string? procName))
            {
                try
                {
                    using Process p = Process.GetProcessById((int)pid);
                    procName = p.ProcessName;
                }
                catch
                {
                    procName = string.Empty;
                }
                procNameCache[pid] = procName;
            }

            if (string.IsNullOrEmpty(procName) || !IsSupportedBrowserProcess(procName))
            {
                return true;
            }

            var sb = new StringBuilder(titleLen + 2);
            NativeMethods.GetWindowTextW(hwnd, sb, sb.Capacity);
            string title = sb.ToString().Trim();
            if (string.IsNullOrEmpty(title))
            {
                return true;
            }

            bool isPreferred = !string.IsNullOrWhiteSpace(preferredProcName) &&
                string.Equals(procName, preferredProcName, StringComparison.OrdinalIgnoreCase);

            list.Add(new BrowserWindowInfo(hwnd, procName, title, isPreferred));
            return true;
        }, IntPtr.Zero);

        return list
            .OrderByDescending(w => w.IsPreferred)
            .ToList();
    }

    private static bool IsSupportedBrowserProcess(string processName) =>
        SupportedBrowserProcessNames.Contains(processName);

    private static void ActivateWindow(IntPtr hwnd)
    {
        if (hwnd == IntPtr.Zero)
        {
            return;
        }

        if (NativeMethods.IsIconic(hwnd))
        {
            NativeMethods.ShowWindow(hwnd, NativeMethods.SwRestore);
        }

        NativeMethods.SetForegroundWindow(hwnd);
        NativeMethods.BringWindowToTop(hwnd);
    }

    private static class NativeMethods
    {
        public const int SwRestore = 9;
        public const uint InputKeyboard = 1;
        public const uint KeyeventfKeyup = 0x0002;
        public const uint KeyeventfUnicode = 0x0004;
        public const ushort VkReturn = 0x0D;
        public const ushort VkControl = 0x11;
        public const ushort VkL = 0x4C;
        public const ushort VkT = 0x54;

        [StructLayout(LayoutKind.Sequential)]
        public struct INPUT
        {
            public uint type;
            public InputUnion u;
        }

        [StructLayout(LayoutKind.Explicit)]
        public struct InputUnion
        {
            [FieldOffset(0)]
            public MOUSEINPUT mi;

            [FieldOffset(0)]
            public KEYBDINPUT ki;

            [FieldOffset(0)]
            public HARDWAREINPUT hi;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct MOUSEINPUT
        {
            public int dx;
            public int dy;
            public uint mouseData;
            public uint dwFlags;
            public uint time;
            public IntPtr dwExtraInfo;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct KEYBDINPUT
        {
            public ushort wVk;
            public ushort wScan;
            public uint dwFlags;
            public uint time;
            public IntPtr dwExtraInfo;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct HARDWAREINPUT
        {
            public uint uMsg;
            public ushort wParamL;
            public ushort wParamH;
        }

        public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool IsWindowVisible(IntPtr hWnd);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool IsIconic(IntPtr hWnd);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        public static extern int GetWindowTextLengthW(IntPtr hWnd);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        public static extern int GetWindowTextW(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

        [DllImport("user32.dll")]
        public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool SetForegroundWindow(IntPtr hWnd);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool BringWindowToTop(IntPtr hWnd);

        [DllImport("user32.dll")]
        public static extern IntPtr GetForegroundWindow();

        [DllImport("user32.dll", SetLastError = true)]
        public static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);
    }
}
