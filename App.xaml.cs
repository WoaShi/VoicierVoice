using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Threading;
using Microsoft.ML.OnnxRuntime;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services;
using VoiceLockStudio.Services.Backends;
using VoiceLockStudio.Services.Localization;
using VoiceLockStudio.Services.System;
using VoiceLockStudio.ViewModels;

namespace VoiceLockStudio;

public partial class App : Application
{
    private const string SingleInstanceMutexName = @"Local\VoicierVoice.SingleInstance.Mutex";
    private const string SingleInstanceActivateEventName = @"Local\VoicierVoice.SingleInstance.ActivateEvent";

    private Mutex? _singleInstanceMutex;
    private EventWaitHandle? _activateEvent;
    private RegisteredWaitHandle? _activateWaitRegistration;
    private VoiceLockController? _controller;
    private MainViewModel? _viewModel;
    private TrayIconService? _trayIconService;
    private MainWindow? _mainWindow;
    private volatile bool _isExiting;

    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        ShutdownMode = ShutdownMode.OnExplicitShutdown;

        DispatcherUnhandledException += OnDispatcherUnhandledException;
        AppDomain.CurrentDomain.UnhandledException += OnDomainUnhandledException;
        TaskScheduler.UnobservedTaskException += OnUnobservedTaskException;

        try
        {
            if (IsSelfTestRequested(e.Args))
            {
                int exitCode = await SelfTestRunner.RunAsync(e.Args);
                Shutdown(exitCode);
                return;
            }

            _singleInstanceMutex = new Mutex(initiallyOwned: true, SingleInstanceMutexName, out bool createdNew);
            if (!createdNew)
            {
                bool acquiredOwnership = TrySignalExistingOrAcquireMutex(_singleInstanceMutex);
                if (!acquiredOwnership)
                {
                    try
                    {
                        _singleInstanceMutex.Dispose();
                    }
                    catch
                    {
                        // Ignore cleanup failure.
                    }
                    _singleInstanceMutex = null;
                    Shutdown(0);
                    return;
                }
            }

            _activateEvent = new EventWaitHandle(false, EventResetMode.AutoReset, SingleInstanceActivateEventName);
            _activateWaitRegistration = ThreadPool.RegisterWaitForSingleObject(
                _activateEvent,
                static (state, timedOut) =>
                {
                    if (!timedOut && state is App app && !app._isExiting)
                    {
                        app.Dispatcher.BeginInvoke(app.ShowMainWindow);
                    }
                },
                this,
                Timeout.Infinite,
                executeOnlyOnce: false);

            _controller = new VoiceLockController();
            AppStrings.Current.SetLanguage(_controller.Settings.Language);
            DwmBackdropHelper.ApplyThemePreference(_controller.Settings.ThemePreference);
            AppStrings.Current.LanguageChanged += OnLanguageChanged;

            _viewModel = new MainViewModel(_controller);
            _trayIconService = new TrayIconService();

            _trayIconService.ShowWindowRequested += (_, _) => Dispatcher.BeginInvoke(ShowMainWindow);
            _trayIconService.TogglePipelineRequested += (_, _) => Dispatcher.BeginInvoke(() =>
            {
                if (_viewModel is not null && _viewModel.TogglePipelineCommand.CanExecute(null))
                {
                    _viewModel.TogglePipelineCommand.Execute(null);
                }
            });
            _trayIconService.ExitRequested += (_, _) => Dispatcher.BeginInvoke(() => ExitApplication());

            _viewModel.ShowWindowRequested += (_, _) => ShowMainWindow();
            _viewModel.ExitRequested += (_, _) => ExitApplication();
            _viewModel.PropertyChanged += OnViewModelPropertyChanged;

            _mainWindow = new MainWindow
            {
                DataContext = _viewModel
            };
            _mainWindow.Closing += OnMainWindowClosing;

            MainWindow = _mainWindow;
            bool startMinimized = HasArgument(e.Args, "--minimized");
            if (startMinimized && _viewModel.MinimizeToTrayEnabled)
            {
                // Keep hidden in tray on Windows logon autostart when minimize-to-tray is enabled.
            }
            else
            {
                if (startMinimized)
                {
                    _mainWindow.WindowState = WindowState.Minimized;
                }
                _mainWindow.Show();
            }

            _trayIconService.UpdateStatus(_viewModel.StatusBadgeText, _viewModel.IsPipelineRunning);

            await _viewModel.InitializeAsync(restorePipelineState: true);
        }
        catch (Exception ex)
        {
            WriteCrashLog("OnStartup", ex);
            _trayIconService?.TryRemoveTrayIconOnCrash();
            Shutdown(1);
        }
    }

    private static bool TrySignalExistingOrAcquireMutex(Mutex mutex)
    {
        // Alternate quickly between signaling an already-running primary instance and waiting on the mutex
        // so simultaneous launches activate immediately while relaunches during primary teardown take over cleanly.
        const int maxWaitMs = 5000;
        const int stepMs = 150;
        for (int waited = 0; waited < maxWaitMs; waited += stepMs)
        {
            try
            {
                using EventWaitHandle existingEvent = EventWaitHandle.OpenExisting(SingleInstanceActivateEventName);
                existingEvent.Set();
                return false;
            }
            catch (WaitHandleCannotBeOpenedException)
            {
                // Primary is either still initializing or tearing down.
            }
            catch
            {
                return false;
            }

            try
            {
                if (mutex.WaitOne(stepMs))
                {
                    return true;
                }
            }
            catch (AbandonedMutexException)
            {
                return true;
            }
            catch
            {
                return false;
            }
        }

        try
        {
            using EventWaitHandle existingEvent = EventWaitHandle.OpenExisting(SingleInstanceActivateEventName);
            existingEvent.Set();
        }
        catch
        {
        }

        return false;
    }

    private void OnDispatcherUnhandledException(object sender, DispatcherUnhandledExceptionEventArgs e)
    {
        WriteCrashLog("DispatcherUnhandledException", e.Exception);
        _trayIconService?.TryRemoveTrayIconOnCrash();
        try { _controller?.Settings.TrySave(); } catch { }
    }

    private void OnDomainUnhandledException(object sender, UnhandledExceptionEventArgs e)
    {
        WriteCrashLog("AppDomain.UnhandledException", e.ExceptionObject as Exception ?? new Exception(e.ExceptionObject?.ToString() ?? "Unknown fatal error"));
        // Safe from any background thread (uses cached raw HWND via Shell_NotifyIconW without touching HwndSource).
        _trayIconService?.TryRemoveTrayIconOnCrash();
        try { _controller?.Settings.TrySave(); } catch { }
    }

    private static void OnUnobservedTaskException(object? sender, UnobservedTaskExceptionEventArgs e)
    {
        WriteCrashLog("UnobservedTaskException", e.Exception);
        e.SetObserved();
    }

    private static void WriteCrashLog(string source, Exception ex)
    {
        try
        {
            string dir = AppSettings.GetAppDataDirectory();
            Directory.CreateDirectory(dir);
            string logPath = Path.Combine(dir, "crash.log");
            string entry = $"[{DateTimeOffset.Now:yyyy-MM-dd HH:mm:ss.fff zzz}] {source}: {ex}{Environment.NewLine}{new string('-', 60)}{Environment.NewLine}";
            File.AppendAllText(logPath, entry);
        }
        catch
        {
            // Never throw from crash logging.
        }
    }

    private void OnViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (_trayIconService is null || _viewModel is null)
        {
            return;
        }

        if (e.PropertyName is nameof(MainViewModel.StatusBadgeText) or nameof(MainViewModel.IsPipelineRunning))
        {
            _trayIconService.UpdateStatus(_viewModel.StatusBadgeText, _viewModel.IsPipelineRunning);
        }
    }

    private void OnLanguageChanged(object? sender, EventArgs e)
    {
        if (_trayIconService is null)
        {
            return;
        }

        Dispatcher.BeginInvoke(() =>
        {
            if (_trayIconService is null)
            {
                return;
            }

            if (_viewModel is not null)
            {
                _trayIconService.UpdateStatus(_viewModel.StatusBadgeText, _viewModel.IsPipelineRunning);
            }
            else
            {
                _trayIconService.UpdateLocalization();
            }
        });
    }

    private void OnMainWindowClosing(object? sender, CancelEventArgs e)
    {
        if (!_isExiting && _viewModel is { MinimizeToTrayEnabled: true } && _mainWindow is not null)
        {
            e.Cancel = true;
            _mainWindow.Hide();
            return;
        }

        if (!_isExiting)
        {
            ExitApplication(fromWindowClosing: true);
        }
    }

    private void ShowMainWindow()
    {
        if (_mainWindow is null || _isExiting)
        {
            return;
        }

        bool wasMinimized = _mainWindow.WindowState == WindowState.Minimized;
        if (!_mainWindow.IsVisible)
        {
            _mainWindow.Show();
        }

        if (wasMinimized)
        {
            _mainWindow.WindowState = WindowState.Normal;
        }

        IntPtr hwnd = new WindowInteropHelper(_mainWindow).Handle;
        if (hwnd != IntPtr.Zero)
        {
            NativeMethods.ShowWindow(hwnd, wasMinimized ? NativeMethods.SwRestore : NativeMethods.SwShow);
            NativeMethods.SetForegroundWindow(hwnd);
        }

        if (!_mainWindow.IsActive)
        {
            _mainWindow.Topmost = true;
            _mainWindow.Topmost = false;
        }

        _mainWindow.Activate();
        _mainWindow.Focus();
    }

    private void ExitApplication(bool fromWindowClosing = false)
    {
        if (_isExiting)
        {
            return;
        }

        _isExiting = true;

        if (!fromWindowClosing && _mainWindow is not null)
        {
            _mainWindow.Closing -= OnMainWindowClosing;
            _mainWindow.Close();
        }

        Shutdown();
    }

    protected override void OnExit(ExitEventArgs e)
    {
        _isExiting = true;

        DispatcherUnhandledException -= OnDispatcherUnhandledException;
        AppDomain.CurrentDomain.UnhandledException -= OnDomainUnhandledException;
        TaskScheduler.UnobservedTaskException -= OnUnobservedTaskException;
        AppStrings.Current.LanguageChanged -= OnLanguageChanged;

        if (_activateWaitRegistration is not null)
        {
            try
            {
                using var unregistered = new ManualResetEvent(false);
                if (_activateWaitRegistration.Unregister(unregistered))
                {
                    unregistered.WaitOne(1000);
                }
            }
            catch
            {
                // Best-effort wait-handle unregister.
            }
            _activateWaitRegistration = null;
        }
        _activateEvent?.Dispose();
        _activateEvent = null;

        if (_viewModel is not null)
        {
            _viewModel.PropertyChanged -= OnViewModelPropertyChanged;
            _viewModel.Dispose();
            _viewModel = null;
        }

        _trayIconService?.Dispose();
        _trayIconService = null;

        bool controllerOrtDrained = true;
        if (_controller is not null)
        {
            _controller.Dispose();
            controllerOrtDrained = _controller.AllOrtTasksDrainedOnDispose;
            _controller = null;
        }

        GC.Collect();
        GC.WaitForPendingFinalizers();

        // Preserve v1.0.2 CUDA 11.8 DLL_PROCESS_DETACH crash fix (b55c0cf), but ONLY dispose global OrtEnv
        // when all tracked background ORT workers and controller gates drained cleanly with zero timeouts.
        bool backgroundOrtDrained = OnnxSessionFactory.WaitAllOrtActivitiesDrained(2500);
        if (controllerOrtDrained && backgroundOrtDrained &&
            NativeMethods.GetModuleHandleW("onnxruntime.dll") != IntPtr.Zero)
        {
            try
            {
                OrtEnv.Instance().Dispose();
            }
            catch
            {
                // Best-effort native OrtEnv teardown before process exit.
            }
        }

        if (_singleInstanceMutex is not null)
        {
            try
            {
                _singleInstanceMutex.ReleaseMutex();
            }
            catch
            {
                // Ignore if mutex ownership was already released.
            }

            _singleInstanceMutex.Dispose();
            _singleInstanceMutex = null;
        }

        base.OnExit(e);
    }

    private static class NativeMethods
    {
        public const int SwShow = 5;
        public const int SwRestore = 9;

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
        public static extern IntPtr GetModuleHandleW(string lpModuleName);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool SetForegroundWindow(IntPtr hWnd);

        [DllImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    }

    private static bool IsSelfTestRequested(string[] args)
    {
        return HasArgument(args, "--self-test") ||
               HasArgument(args, "/selftest") ||
               HasArgument(args, "--self-test-ui") ||
               HasArgument(args, "/selftest-ui");
    }

    private static bool HasArgument(string[] args, string flag)
    {
        foreach (string arg in args)
        {
            if (string.Equals(arg, flag, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }
}
