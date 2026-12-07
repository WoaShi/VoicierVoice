using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;

namespace VoiceLockStudio.Services.Backends;

/// <summary>
/// Streaming Silero-VAD v5 voice activity detection stage operating on 512-sample (32 ms)
/// 16 kHz mono frames with a 64-sample context prefix and persistent recurrent state.
/// </summary>
public sealed class SileroVadStage : IAudioFilterStage
{
    private const string DefaultModelKey = "silero_vad.onnx";

    private readonly object _lifecycleLock = new();
    private readonly object _inferenceLock = new(); // Always acquire _lifecycleLock before _inferenceLock.

    private OnnxSessionResult? _sessionResult;
    private RunOptions? _runOptions;

    private int _sampleRate = 16000;
    private int _frameSizeSamples = 512;
    private int _contextSamples = 64;
    private int _effectiveInputSamples = 576;

    private float[] _inputBuffer = [];
    private float[] _stateBufferA = [];
    private float[] _stateBufferB = [];
    private long[] _sampleRateBuffer = [];
    private float[] _outputProbBuffer = [];

    private OrtValue? _ortInput;
    private OrtValue? _ortStateA;
    private OrtValue? _ortStateB;
    private OrtValue? _ortSampleRate;
    private OrtValue? _ortOutputProb;
    private OrtIoBinding? _ioBindingA;
    private OrtIoBinding? _ioBindingB;

    private string[] _inputNames = [];
    private OrtValue[] _inputValues = [];
    private string[] _outputNames = [];
    private OrtValue[] _outputValues = [];
    private int _stateInputSlot;
    private int _stateOutputSlot;
    private bool _stateIsA = true;

    private float _lastSpeechProbability;
    private bool _isInitialized;
    private volatile bool _disposed;

    public string Name => "Silero-VAD";
    public int FrameSizeSamples => _frameSizeSamples;
    public int SampleRate => _sampleRate;
    public bool IsInitialized => Volatile.Read(ref _isInitialized);

    /// <summary>
    /// Speech probability in [0, 1] from the most recent <see cref="ProcessFrame"/> invocation.
    /// </summary>
    public float LastSpeechProbability => Volatile.Read(ref _lastSpeechProbability);

    public string ActiveProviderName => _sessionResult?.ActiveProviderName ?? string.Empty;
    public string? ProviderFallbackMessage => _sessionResult?.FallbackMessage;

    public void Initialize(AudioStageOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ObjectDisposedException.ThrowIf(_disposed, this);

        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            lock (_inferenceLock)
            {
                ReleaseResourcesLocked();
            }

            try
            {
                ModelManifest manifest = OnnxSessionFactory.ResolveManifest(options);
                ModelEntry entry = ResolveVadModelEntry(manifest);

                ModelAudioParams audio = entry.AudioParams ?? throw new InvalidDataException(
                    $"Model '{entry.Filename}' is missing audio_params in model_manifest.json.");

                _sampleRate = audio.SampleRate > 0
                    ? audio.SampleRate
                    : throw new InvalidDataException($"Model '{entry.Filename}' has invalid sample_rate.");

                _frameSizeSamples = audio.WindowSizeSamples16k
                    ?? throw new InvalidDataException($"Model '{entry.Filename}' is missing window_size_samples_16k.");

                _contextSamples = audio.ContextSamples16k
                    ?? throw new InvalidDataException($"Model '{entry.Filename}' is missing context_samples_16k.");

                _effectiveInputSamples = audio.EffectiveModelInputSamples16k
                    ?? (_frameSizeSamples + _contextSamples);

                if (_effectiveInputSamples != _frameSizeSamples + _contextSamples)
                {
                    throw new InvalidDataException(
                        $"Model '{entry.Filename}' effective input ({_effectiveInputSamples}) != frame ({_frameSizeSamples}) + context ({_contextSamples}).");
                }

                IReadOnlyList<TensorDescriptor> inputs = entry.GetEffectiveInputs();
                IReadOnlyList<TensorDescriptor> outputs = entry.GetEffectiveOutputs();
                if (inputs.Count < 3 || outputs.Count < 2)
                {
                    throw new InvalidDataException(
                        $"Model '{entry.Filename}' has unexpected I/O count ({inputs.Count} inputs, {outputs.Count} outputs).");
                }

                _sessionResult = OnnxSessionFactory.CreateSession(
                    manifest,
                    entry.Filename,
                    options.ModelsRootDirectory,
                    options.Backend);

                TensorDescriptor audioInDesc = inputs.First(d =>
                    d.Shape.Count == 2 && d.EffectiveType.Contains("float", StringComparison.OrdinalIgnoreCase));
                TensorDescriptor stateInDesc = inputs.First(d =>
                    d.Shape.Count == 3 && d.EffectiveType.Contains("float", StringComparison.OrdinalIgnoreCase));
                TensorDescriptor srInDesc = inputs.First(d =>
                    d.Shape.Count <= 1 && d.EffectiveType.Contains("int64", StringComparison.OrdinalIgnoreCase));

                TensorDescriptor probOutDesc = outputs.First(d =>
                    d.Shape.Count == 2 && d.EffectiveType.Contains("float", StringComparison.OrdinalIgnoreCase));
                TensorDescriptor stateOutDesc = outputs.First(d =>
                    d.Shape.Count == 3 && d.EffectiveType.Contains("float", StringComparison.OrdinalIgnoreCase));

                long[] inputShape = [1L, _effectiveInputSamples];
                long[] stateShape = OnnxSessionFactory.ResolveTensorShape(stateInDesc, dynamicFallback: 1);
                long[] srShape = OnnxSessionFactory.ResolveTensorShape(srInDesc, dynamicFallback: 1);
                long[] probShape = [1L, 1L];

                int stateElemCount = OnnxSessionFactory.ComputeElementCount(stateShape);
                int probElemCount = OnnxSessionFactory.ComputeElementCount(probShape);

                _inputBuffer = GC.AllocateArray<float>(_effectiveInputSamples, pinned: true);
                _stateBufferA = GC.AllocateArray<float>(stateElemCount, pinned: true);
                _stateBufferB = GC.AllocateArray<float>(stateElemCount, pinned: true);
                _sampleRateBuffer = GC.AllocateArray<long>(1, pinned: true);
                _sampleRateBuffer[0] = _sampleRate;
                _outputProbBuffer = GC.AllocateArray<float>(probElemCount, pinned: true);

                _ortInput = OrtValue.CreateTensorValueFromMemory(_inputBuffer, inputShape);
                _ortStateA = OrtValue.CreateTensorValueFromMemory(_stateBufferA, stateShape);
                _ortStateB = OrtValue.CreateTensorValueFromMemory(_stateBufferB, stateShape);
                _ortSampleRate = OrtValue.CreateTensorValueFromMemory(_sampleRateBuffer, srShape);
                _ortOutputProb = OrtValue.CreateTensorValueFromMemory(_outputProbBuffer, probShape);

                _runOptions = new RunOptions();
                _inputNames = [audioInDesc.Name, stateInDesc.Name, srInDesc.Name];
                _outputNames = [probOutDesc.Name, stateOutDesc.Name];
                _stateInputSlot = 1;
                _stateOutputSlot = 1;
                _stateIsA = true;

                _inputValues = [_ortInput, _ortStateA, _ortSampleRate];
                _outputValues = [_ortOutputProb, _ortStateB];

                TryBuildIoBindingsLocked();

                lock (_inferenceLock)
                {
                    WarmupCoreLocked();
                    Volatile.Write(ref _lastSpeechProbability, 0f);
                    Volatile.Write(ref _isInitialized, true);
                }
            }
            catch
            {
                lock (_inferenceLock)
                {
                    ReleaseResourcesLocked();
                }
                throw;
            }
        }
    }

    private void TryBuildIoBindingsLocked()
    {
        if (_sessionResult is null || _sessionResult.ActiveBackend != ComputeBackend.Cpu ||
            _ortInput is null || _ortStateA is null || _ortStateB is null || _ortSampleRate is null || _ortOutputProb is null)
        {
            return;
        }

        OrtIoBinding? bindingA = null;
        OrtIoBinding? bindingB = null;
        try
        {
            bindingA = _sessionResult.Session.CreateIoBinding();
            bindingA.BindInput(_inputNames[0], _ortInput);
            bindingA.BindInput(_inputNames[1], _ortStateA);
            bindingA.BindInput(_inputNames[2], _ortSampleRate);
            bindingA.BindOutput(_outputNames[0], _ortOutputProb);
            bindingA.BindOutput(_outputNames[1], _ortStateB);

            bindingB = _sessionResult.Session.CreateIoBinding();
            bindingB.BindInput(_inputNames[0], _ortInput);
            bindingB.BindInput(_inputNames[1], _ortStateB);
            bindingB.BindInput(_inputNames[2], _ortSampleRate);
            bindingB.BindOutput(_outputNames[0], _ortOutputProb);
            bindingB.BindOutput(_outputNames[1], _ortStateA);

            _ioBindingA = bindingA;
            _ioBindingB = bindingB;
        }
        catch
        {
            bindingA?.Dispose();
            bindingB?.Dispose();
            if (!ReferenceEquals(_ioBindingA, bindingA)) _ioBindingA?.Dispose();
            if (!ReferenceEquals(_ioBindingB, bindingB)) _ioBindingB?.Dispose();
            _ioBindingA = null;
            _ioBindingB = null;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void ProcessFrame(ReadOnlySpan<float> input, Span<float> output)
    {
        if (!Volatile.Read(ref _isInitialized))
        {
            throw new InvalidOperationException($"{Name} must be initialized before calling ProcessFrame.");
        }

        if (input.Length != _frameSizeSamples)
        {
            throw new ArgumentException($"Expected {_frameSizeSamples} input samples, got {input.Length}.", nameof(input));
        }

        if (output.Length != _frameSizeSamples)
        {
            throw new ArgumentException($"Expected {_frameSizeSamples} output samples, got {output.Length}.", nameof(output));
        }

        lock (_inferenceLock)
        {
            if (_disposed || !Volatile.Read(ref _isInitialized) || _sessionResult is null || _runOptions is null)
            {
                output.Clear();
                Volatile.Write(ref _lastSpeechProbability, 0f);
                return;
            }

            // Prepend previous 64-sample context (already at indices 0..63) with sanitized current 512-sample frame.
            Span<float> dstFrame = _inputBuffer.AsSpan(_contextSamples, _frameSizeSamples);
            for (int i = 0; i < _frameSizeSamples; i++)
            {
                float s = input[i];
                dstFrame[i] = float.IsFinite(s) ? s : 0f;
            }

            OrtIoBinding? binding = _stateIsA ? _ioBindingA : _ioBindingB;
            if (binding is not null)
            {
                _sessionResult.Session.RunWithBinding(_runOptions, binding);
            }
            else
            {
                _sessionResult.Session.Run(_runOptions, _inputNames, _inputValues, _outputNames, _outputValues);
            }

            float prob = _outputProbBuffer[0];
            if (!float.IsFinite(prob))
            {
                ResetStateCoreLocked();
                prob = 0f;
            }
            else
            {
                // Save trailing 64 samples of the current frame as context for the next hop.
                _inputBuffer.AsSpan(_frameSizeSamples, _contextSamples).CopyTo(_inputBuffer.AsSpan(0, _contextSamples));

                // Ping-pong recurrent state buffers without allocations.
                _stateIsA = !_stateIsA;
                if (_stateIsA)
                {
                    _inputValues[_stateInputSlot] = _ortStateA!;
                    _outputValues[_stateOutputSlot] = _ortStateB!;
                }
                else
                {
                    _inputValues[_stateInputSlot] = _ortStateB!;
                    _outputValues[_stateOutputSlot] = _ortStateA!;
                }
            }

            Volatile.Write(ref _lastSpeechProbability, prob);
        }

        if (!Unsafe.AreSame(
            ref MemoryMarshal.GetReference(input),
            ref MemoryMarshal.GetReference(output)))
        {
            input.CopyTo(output);
        }
    }

    public void ResetState()
    {
        lock (_inferenceLock)
        {
            if (_disposed || !Volatile.Read(ref _isInitialized))
            {
                return;
            }

            ResetStateCoreLocked();
        }
    }

    private void ResetStateCoreLocked()
    {
        Array.Clear(_inputBuffer);
        Array.Clear(_stateBufferA);
        Array.Clear(_stateBufferB);
        Array.Clear(_outputProbBuffer);

        _stateIsA = true;
        if (_ortStateA is not null && _ortStateB is not null && _inputValues.Length > _stateInputSlot && _outputValues.Length > _stateOutputSlot)
        {
            _inputValues[_stateInputSlot] = _ortStateA;
            _outputValues[_stateOutputSlot] = _ortStateB;
        }

        Volatile.Write(ref _lastSpeechProbability, 0f);
    }

    public void Warmup()
    {
        lock (_inferenceLock)
        {
            if (_disposed || !Volatile.Read(ref _isInitialized) || _sessionResult is null || _runOptions is null)
            {
                return;
            }

            WarmupCoreLocked();
        }
    }

    private void WarmupCoreLocked()
    {
        if (_sessionResult is null || _runOptions is null)
        {
            return;
        }

        Array.Clear(_inputBuffer);
        for (int i = 0; i < 2; i++)
        {
            if (_ioBindingA is not null)
            {
                _sessionResult.Session.RunWithBinding(_runOptions, _ioBindingA);
            }
            else
            {
                _sessionResult.Session.Run(_runOptions, _inputNames, _inputValues, _outputNames, _outputValues);
            }
        }
        ResetStateCoreLocked();
    }

    public void Dispose()
    {
        lock (_lifecycleLock)
        {
            if (_disposed)
            {
                return;
            }

            lock (_inferenceLock)
            {
                _disposed = true;
                ReleaseResourcesLocked();
            }
        }
    }

    private static ModelEntry ResolveVadModelEntry(ModelManifest manifest)
    {
        return manifest.FindByFilename(DefaultModelKey)
            ?? manifest.Models.FirstOrDefault(m =>
                m.Filename.Contains("silero", StringComparison.OrdinalIgnoreCase))
            ?? throw new FileNotFoundException("Silero-VAD model entry not found in model_manifest.json.", DefaultModelKey);
    }

    private void ReleaseResourcesLocked()
    {
        Volatile.Write(ref _isInitialized, false);
        Volatile.Write(ref _lastSpeechProbability, 0f);

        _ioBindingA?.Dispose();
        _ioBindingB?.Dispose();
        _ioBindingA = null;
        _ioBindingB = null;

        _ortInput?.Dispose();
        _ortStateA?.Dispose();
        _ortStateB?.Dispose();
        _ortSampleRate?.Dispose();
        _ortOutputProb?.Dispose();
        _runOptions?.Dispose();
        _sessionResult?.Dispose();

        _ortInput = null;
        _ortStateA = null;
        _ortStateB = null;
        _ortSampleRate = null;
        _ortOutputProb = null;
        _runOptions = null;
        _sessionResult = null;

        _inputBuffer = [];
        _stateBufferA = [];
        _stateBufferB = [];
        _sampleRateBuffer = [];
        _outputProbBuffer = [];

        _inputNames = [];
        _inputValues = [];
        _outputNames = [];
        _outputValues = [];
    }
}
