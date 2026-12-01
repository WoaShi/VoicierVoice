using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Animation;
using VoiceLockStudio.ViewModels;

namespace VoiceLockStudio.Views;

public partial class VoiceCommView : UserControl
{
    private VoiceCommViewModel? _subscribedViewModel;

    public VoiceCommView()
    {
        InitializeComponent();
        DataContextChanged += OnDataContextChanged;
        Loaded += OnLoaded;
        Unloaded += OnUnloaded;
    }

    private void OnLoaded(object sender, RoutedEventArgs e)
    {
        if (_subscribedViewModel is null && DataContext is VoiceCommViewModel vm)
        {
            _subscribedViewModel = vm;
            _subscribedViewModel.PropertyChanged += OnViewModelPropertyChanged;
        }
    }

    private void OnDataContextChanged(object sender, DependencyPropertyChangedEventArgs e)
    {
        if (_subscribedViewModel is not null)
        {
            _subscribedViewModel.PropertyChanged -= OnViewModelPropertyChanged;
            _subscribedViewModel = null;
        }

        if (e.NewValue is VoiceCommViewModel vm)
        {
            _subscribedViewModel = vm;
            _subscribedViewModel.PropertyChanged += OnViewModelPropertyChanged;
        }
    }

    private void OnUnloaded(object sender, RoutedEventArgs e)
    {
        if (_subscribedViewModel is not null)
        {
            _subscribedViewModel.PropertyChanged -= OnViewModelPropertyChanged;
            _subscribedViewModel = null;
        }
    }

    private void OnViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(VoiceCommViewModel.PageMode))
        {
            PlaySubPageEntranceAnimation();
        }
    }

    private void PlaySubPageEntranceAnimation()
    {
        if (VoiceCommRootHost is null || !IsVisible)
        {
            return;
        }

        var ease = new CubicEase { EasingMode = EasingMode.EaseOut };
        VoiceCommRootHost.BeginAnimation(OpacityProperty, new DoubleAnimation(0.0, 1.0, TimeSpan.FromMilliseconds(170)) { EasingFunction = ease });
        VoiceCommRootTranslate.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(12.0, 0.0, TimeSpan.FromMilliseconds(210)) { EasingFunction = ease });
    }
}
