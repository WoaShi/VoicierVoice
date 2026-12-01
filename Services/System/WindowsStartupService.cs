using System.IO;
using Microsoft.Win32;

namespace VoiceLockStudio.Services.System;

/// <summary>
/// Manages per-user Windows logon startup registration under
/// <c>HKCU\Software\Microsoft\Windows\CurrentVersion\Run</c>.
/// </summary>
public static class WindowsStartupService
{
    private const string RunSubKeyPath = @"Software\Microsoft\Windows\CurrentVersion\Run";
    private const string StartupApprovedRunSubKeyPath = @"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";
    private const string AppValueName = "VoicierVoice";

    /// <summary>
    /// Returns <see langword="true"/> when a valid, non-disabled startup entry for VoicierVoice
    /// exists in the current user's Run key and points to an existing executable.
    /// </summary>
    public static bool IsStartupEnabled()
    {
        try
        {
            using RegistryKey? key = Registry.CurrentUser.OpenSubKey(RunSubKeyPath, writable: false);
            string? value = key?.GetValue(AppValueName) as string;
            if (string.IsNullOrWhiteSpace(value))
            {
                return false;
            }

            if (IsDisabledInStartupApproved())
            {
                return false;
            }

            string? registeredExe = ExtractExecutablePathFromCommand(value);
            if (!string.IsNullOrWhiteSpace(registeredExe) && !File.Exists(registeredExe))
            {
                return false;
            }

            return true;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Enables or disables automatic launch of VoicierVoice when the current Windows user signs in.
    /// </summary>
    public static bool SetStartupEnabled(bool enabled)
    {
        try
        {
            using RegistryKey? key = Registry.CurrentUser.OpenSubKey(RunSubKeyPath, writable: true)
                ?? (enabled ? Registry.CurrentUser.CreateSubKey(RunSubKeyPath, writable: true) : null);

            if (key is null)
            {
                return !enabled;
            }

            if (enabled)
            {
                string? exePath = ResolveExecutablePath();
                if (string.IsNullOrWhiteSpace(exePath))
                {
                    return false;
                }

                key.SetValue(AppValueName, $"\"{exePath}\" --minimized", RegistryValueKind.String);
                TryClearStartupApprovedDisabledState();
                return true;
            }

            key.DeleteValue(AppValueName, throwOnMissingValue: false);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static bool IsDisabledInStartupApproved()
    {
        try
        {
            using RegistryKey? approvedKey = Registry.CurrentUser.OpenSubKey(StartupApprovedRunSubKeyPath, writable: false);
            if (approvedKey?.GetValue(AppValueName) is byte[] bytes && bytes.Length > 0)
            {
                // Windows marks Task Manager / Settings disabled startup items with an odd first byte (e.g. 0x03).
                return (bytes[0] & 0x01) != 0;
            }
        }
        catch
        {
            // Ignore StartupApproved query errors.
        }

        return false;
    }

    private static void TryClearStartupApprovedDisabledState()
    {
        try
        {
            using RegistryKey? approvedKey = Registry.CurrentUser.OpenSubKey(StartupApprovedRunSubKeyPath, writable: true);
            if (approvedKey?.GetValue(AppValueName) is byte[] bytes && bytes.Length > 0 && (bytes[0] & 0x01) != 0)
            {
                approvedKey.DeleteValue(AppValueName, throwOnMissingValue: false);
            }
        }
        catch
        {
            // Best-effort cleanup of Task Manager disabled flag.
        }
    }

    private static string? ExtractExecutablePathFromCommand(string command)
    {
        string trimmed = command.Trim();
        if (trimmed.StartsWith('"'))
        {
            int closing = trimmed.IndexOf('"', 1);
            return closing > 1 ? trimmed.Substring(1, closing - 1) : null;
        }

        int space = trimmed.IndexOf(' ');
        return space > 0 ? trimmed[..space] : trimmed;
    }

    private static string? ResolveExecutablePath()
    {
        string? processPath = Environment.ProcessPath;
        if (string.IsNullOrWhiteSpace(processPath) || !File.Exists(processPath))
        {
            return null;
        }

        // Avoid registering dotnet.exe if launched via `dotnet run`.
        string fileName = Path.GetFileName(processPath);
        if (string.Equals(fileName, "dotnet.exe", StringComparison.OrdinalIgnoreCase))
        {
            string baseDirExe = Path.Combine(AppContext.BaseDirectory, "VoicierVoice.exe");
            return File.Exists(baseDirExe) ? baseDirExe : null;
        }

        return processPath;
    }
}
