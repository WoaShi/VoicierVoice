using System.ComponentModel;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Animation;
using VoiceLockStudio.Controls;
using VoiceLockStudio.Services.System;
using VoiceLockStudio.ViewModels;

namespace VoiceLockStudio;

public partial class MainWindow : Window
{
    private MainViewModel? _subscribedViewModel;
    private bool _splashStarted;

    public MainWindow()
    {
        InitializeComponent();
        HeaderKaomoji.SetFlightTargetsHidden(true);
        DataContextChanged += OnMainWindowDataContextChanged;
        ContentRendered += OnMainWindowContentRendered;
        StateChanged += OnWindowStateChanged;
        IsVisibleChanged += OnWindowIsVisibleChanged;
        Closed += OnMainWindowClosed;
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);

        bool micaApplied = DwmBackdropHelper.ApplyBackdrop(this, attachThemeListener: true);
        if (micaApplied)
        {
            Background = Brushes.Transparent;
        }
        else
        {
            SetResourceReference(BackgroundProperty, "SolidBackgroundFillColorBaseBrush");
        }

        UpdateMaximizedLayoutState();
    }

    private void OnMainWindowContentRendered(object? sender, EventArgs e)
    {
        if (_splashStarted)
        {
            return;
        }

        _splashStarted = true;
        StartLaunchSplashAnimation();
    }

    private void StartLaunchSplashAnimation()
    {
        if (WindowState == WindowState.Minimized || !IsVisible)
        {
            CompleteSplashImmediately();
            return;
        }

        UpdateLayout();

        if (!HeaderKaomoji.TryGetMouthVCenters(RootLayoutGrid, out Point v1Target, out Point v2Target) ||
            SplashV1.ActualWidth <= 0 ||
            SplashV2.ActualWidth <= 0)
        {
            CompleteSplashImmediately();
            return;
        }

        Point v1Start = SplashV1.TransformToAncestor(RootLayoutGrid)
            .Transform(new Point(SplashV1.ActualWidth / 2.0, SplashV1.ActualHeight / 2.0));
        Point v2Start = SplashV2.TransformToAncestor(RootLayoutGrid)
            .Transform(new Point(SplashV2.ActualWidth / 2.0, SplashV2.ActualHeight / 2.0));

        double dx1 = v1Target.X - v1Start.X;
        double dy1 = v1Target.Y - v1Start.Y;
        double dx2 = v2Target.X - v2Start.X;
        double dy2 = v2Target.Y - v2Start.Y;

        double targetScale = KaomojiStatusView.KaomojiFontSize / SplashV1.FontSize;

        Color splashInk = Color.FromRgb(0x1A, 0x1A, 0x1A);
        Color targetInk = TryFindResource("TextFillColorPrimaryBrush") is SolidColorBrush textBrush
            ? textBrush.Color
            : splashInk;

        var v1Brush = new SolidColorBrush(splashInk);
        var v2Brush = new SolidColorBrush(splashInk);
        SplashV1.Foreground = v1Brush;
        SplashV2.Foreground = v2Brush;

        TimeSpan holdDuration = TimeSpan.FromMilliseconds(200);
        TimeSpan flightDuration = TimeSpan.FromMilliseconds(720);
        TimeSpan textFadeDuration = TimeSpan.FromMilliseconds(480);

        var flightEase = new QuarticEase { EasingMode = EasingMode.EaseInOut };
        var fadeEase = new CubicEase { EasingMode = EasingMode.EaseInOut };

        DoubleAnimation MakeDoubleAnim(double from, double to, TimeSpan begin, TimeSpan duration, IEasingFunction easing) =>
            new()
            {
                From = from,
                To = to,
                BeginTime = begin,
                Duration = duration,
                EasingFunction = easing
            };

        ColorAnimation MakeColorAnim() =>
            new()
            {
                From = splashInk,
                To = targetInk,
                BeginTime = holdDuration,
                Duration = flightDuration,
                EasingFunction = fadeEase
            };

        // Straight-line nonlinear motion of both 'v's into "( • vv • )"
        SplashV1Translate.BeginAnimation(TranslateTransform.XProperty, MakeDoubleAnim(0, dx1, holdDuration, flightDuration, flightEase));
        DoubleAnimation flightY1 = MakeDoubleAnim(0, dy1, holdDuration, flightDuration, flightEase);
        flightY1.Completed += (_, _) => CompleteSplashImmediately();
        SplashV1Translate.BeginAnimation(TranslateTransform.YProperty, flightY1);
        SplashV1Scale.BeginAnimation(ScaleTransform.ScaleXProperty, MakeDoubleAnim(1, targetScale, holdDuration, flightDuration, flightEase));
        SplashV1Scale.BeginAnimation(ScaleTransform.ScaleYProperty, MakeDoubleAnim(1, targetScale, holdDuration, flightDuration, flightEase));

        SplashV2Translate.BeginAnimation(TranslateTransform.XProperty, MakeDoubleAnim(0, dx2, holdDuration, flightDuration, flightEase));
        SplashV2Translate.BeginAnimation(TranslateTransform.YProperty, MakeDoubleAnim(0, dy2, holdDuration, flightDuration, flightEase));
        SplashV2Scale.BeginAnimation(ScaleTransform.ScaleXProperty, MakeDoubleAnim(1, targetScale, holdDuration, flightDuration, flightEase));
        SplashV2Scale.BeginAnimation(ScaleTransform.ScaleYProperty, MakeDoubleAnim(1, targetScale, holdDuration, flightDuration, flightEase));

        // Smooth color alignment to active theme foreground
        v1Brush.BeginAnimation(SolidColorBrush.ColorProperty, MakeColorAnim());
        v2Brush.BeginAnimation(SolidColorBrush.ColorProperty, MakeColorAnim());

        // Gradually increase transparency (fade out) of white background and remaining wordmark characters
        SplashWhiteBackdrop.BeginAnimation(OpacityProperty, MakeDoubleAnim(1.0, 0.0, holdDuration, flightDuration, fadeEase));
        SplashRest1.BeginAnimation(OpacityProperty, MakeDoubleAnim(1.0, 0.0, holdDuration, textFadeDuration, fadeEase));
        SplashRest2.BeginAnimation(OpacityProperty, MakeDoubleAnim(1.0, 0.0, holdDuration, textFadeDuration, fadeEase));
    }

    private void CompleteSplashImmediately()
    {
        SplashV1Translate.BeginAnimation(TranslateTransform.XProperty, null);
        SplashV1Translate.BeginAnimation(TranslateTransform.YProperty, null);
        SplashV1Scale.BeginAnimation(ScaleTransform.ScaleXProperty, null);
        SplashV1Scale.BeginAnimation(ScaleTransform.ScaleYProperty, null);
        SplashV2Translate.BeginAnimation(TranslateTransform.XProperty, null);
        SplashV2Translate.BeginAnimation(TranslateTransform.YProperty, null);
        SplashV2Scale.BeginAnimation(ScaleTransform.ScaleXProperty, null);
        SplashV2Scale.BeginAnimation(ScaleTransform.ScaleYProperty, null);
        SplashWhiteBackdrop.BeginAnimation(OpacityProperty, null);
        SplashRest1.BeginAnimation(OpacityProperty, null);
        SplashRest2.BeginAnimation(OpacityProperty, null);
        if (SplashV1.Foreground is SolidColorBrush b1 && !b1.IsFrozen)
        {
            b1.BeginAnimation(SolidColorBrush.ColorProperty, null);
        }
        if (SplashV2.Foreground is SolidColorBrush b2 && !b2.IsFrozen)
        {
            b2.BeginAnimation(SolidColorBrush.ColorProperty, null);
        }

        HeaderKaomoji.SetFlightTargetsHidden(false);
        SplashOverlay.Visibility = Visibility.Collapsed;
        SplashOverlay.IsHitTestVisible = false;
    }

    private void OnMainWindowDataContextChanged(object sender, DependencyPropertyChangedEventArgs e)
    {
        if (_subscribedViewModel is not null)
        {
            _subscribedViewModel.GuidanceRequested -= OnGuidanceRequested;
            _subscribedViewModel.PropertyChanged -= OnViewModelPropertyChanged;
            _subscribedViewModel = null;
        }

        if (e.NewValue is MainViewModel vm)
        {
            _subscribedViewModel = vm;
            _subscribedViewModel.GuidanceRequested += OnGuidanceRequested;
            _subscribedViewModel.PropertyChanged += OnViewModelPropertyChanged;
            SyncVoiceCommSubMenuImmediate(vm.IsVoiceCommNavExpanded);
            UpdateTelemetryWindowActivity();
        }
    }

    private void OnMainWindowClosed(object? sender, EventArgs e)
    {
        if (_subscribedViewModel is not null)
        {
            _subscribedViewModel.GuidanceRequested -= OnGuidanceRequested;
            _subscribedViewModel.PropertyChanged -= OnViewModelPropertyChanged;
            _subscribedViewModel = null;
        }
    }

    private void OnViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(MainViewModel.ActiveTab))
        {
            PageScrollViewer?.ScrollToHome();
            PlayPageEntranceAnimation();
        }
        else if (e.PropertyName == nameof(MainViewModel.IsVoiceCommNavExpanded) && _subscribedViewModel is not null)
        {
            AnimateVoiceCommSubMenu(_subscribedViewModel.IsVoiceCommNavExpanded);
        }
    }

    private void PlayPageEntranceAnimation()
    {
        if (PageContentHost is null)
        {
            return;
        }

        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };
        var fadeIn = new DoubleAnimation(0.0, 1.0, TimeSpan.FromMilliseconds(180)) { EasingFunction = ease };
        var slideUp = new DoubleAnimation(14.0, 0.0, TimeSpan.FromMilliseconds(220)) { EasingFunction = ease };

        PageContentHost.BeginAnimation(OpacityProperty, fadeIn);
        PageContentTranslate.BeginAnimation(TranslateTransform.YProperty, slideUp);
    }

    private void SyncVoiceCommSubMenuImmediate(bool expanded)
    {
        if (VoiceCommSubMenuHost is null)
        {
            return;
        }

        VoiceCommSubMenuHost.BeginAnimation(HeightProperty, null);
        VoiceCommSubMenuHost.BeginAnimation(OpacityProperty, null);
        VoiceCommSubMenuTranslate.BeginAnimation(TranslateTransform.YProperty, null);

        if (expanded)
        {
            VoiceCommSubMenuPanel.Measure(new Size(double.PositiveInfinity, double.PositiveInfinity));
            double targetHeight = VoiceCommSubMenuPanel.DesiredSize.Height > 0
                ? VoiceCommSubMenuPanel.DesiredSize.Height
                : 114.0;
            VoiceCommSubMenuHost.Visibility = Visibility.Visible;
            VoiceCommSubMenuHost.Height = targetHeight;
            VoiceCommSubMenuHost.Opacity = 1.0;
            VoiceCommSubMenuTranslate.Y = 0.0;
        }
        else
        {
            VoiceCommSubMenuHost.Height = 0.0;
            VoiceCommSubMenuHost.Opacity = 0.0;
            VoiceCommSubMenuTranslate.Y = -8.0;
            VoiceCommSubMenuHost.Visibility = Visibility.Collapsed;
        }
    }

    private void AnimateVoiceCommSubMenu(bool expand)
    {
        if (VoiceCommSubMenuHost is null)
        {
            return;
        }

        if (expand)
        {
            VoiceCommSubMenuHost.Visibility = Visibility.Visible;
            VoiceCommSubMenuPanel.Measure(new Size(double.PositiveInfinity, double.PositiveInfinity));
            double targetHeight = VoiceCommSubMenuPanel.DesiredSize.Height > 0
                ? VoiceCommSubMenuPanel.DesiredSize.Height
                : 114.0;

            double currentHeight = double.IsNaN(VoiceCommSubMenuHost.Height)
                ? VoiceCommSubMenuHost.ActualHeight
                : VoiceCommSubMenuHost.Height;

            var easeOut = new CubicEase { EasingMode = EasingMode.EaseOut };
            var heightAnim = new DoubleAnimation(currentHeight, targetHeight, TimeSpan.FromMilliseconds(220)) { EasingFunction = easeOut };
            heightAnim.Completed += (_, _) =>
            {
                if (_subscribedViewModel is { IsVoiceCommNavExpanded: true })
                {
                    VoiceCommSubMenuHost.BeginAnimation(HeightProperty, null);
                    VoiceCommSubMenuHost.Height = double.NaN;
                }
            };

            VoiceCommSubMenuHost.BeginAnimation(HeightProperty, heightAnim);
            VoiceCommSubMenuHost.BeginAnimation(OpacityProperty, new DoubleAnimation(VoiceCommSubMenuHost.Opacity, 1.0, TimeSpan.FromMilliseconds(180)) { EasingFunction = easeOut });
            VoiceCommSubMenuTranslate.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(VoiceCommSubMenuTranslate.Y, 0.0, TimeSpan.FromMilliseconds(220)) { EasingFunction = easeOut });
        }
        else
        {
            double currentHeight = double.IsNaN(VoiceCommSubMenuHost.Height) || VoiceCommSubMenuHost.Height <= 0
                ? VoiceCommSubMenuHost.ActualHeight
                : VoiceCommSubMenuHost.Height;

            var easeInOut = new CubicEase { EasingMode = EasingMode.EaseInOut };
            var heightAnim = new DoubleAnimation(currentHeight, 0.0, TimeSpan.FromMilliseconds(190)) { EasingFunction = easeInOut };
            heightAnim.Completed += (_, _) =>
            {
                if (_subscribedViewModel is { IsVoiceCommNavExpanded: false })
                {
                    VoiceCommSubMenuHost.Visibility = Visibility.Collapsed;
                }
            };

            VoiceCommSubMenuHost.BeginAnimation(HeightProperty, heightAnim);
            VoiceCommSubMenuHost.BeginAnimation(OpacityProperty, new DoubleAnimation(VoiceCommSubMenuHost.Opacity, 0.0, TimeSpan.FromMilliseconds(140)) { EasingFunction = easeInOut });
            VoiceCommSubMenuTranslate.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(VoiceCommSubMenuTranslate.Y, -8.0, TimeSpan.FromMilliseconds(190)) { EasingFunction = easeInOut });
        }
    }

    private void OnGuidanceRequested(object? sender, GuidanceTarget target)
    {
        if (target == GuidanceTarget.MasterSwitch)
        {
            GuidanceAnimationHelper.PlayOutlinePulse(MasterSwitchGuideOverlay);
        }
    }

    private void OnNavItemChecked(object sender, RoutedEventArgs e)
    {
        PageScrollViewer?.ScrollToHome();
    }

    private void OnWindowStateChanged(object? sender, EventArgs e)
    {
        UpdateMaximizedLayoutState();
        UpdateTelemetryWindowActivity();
    }

    private void OnWindowIsVisibleChanged(object sender, DependencyPropertyChangedEventArgs e)
    {
        UpdateTelemetryWindowActivity();
    }

    private void UpdateTelemetryWindowActivity()
    {
        bool active = IsVisible && WindowState != WindowState.Minimized;
        _subscribedViewModel?.SetWindowActiveForTelemetry(active);
    }

    private void UpdateMaximizedLayoutState()
    {
        bool isMaximized = WindowState == WindowState.Maximized;
        RootLayoutGrid.Margin = isMaximized ? new Thickness(7) : new Thickness(0);
    }
}
