using System.Runtime.CompilerServices;

namespace VoiceLockStudio.Services.Audio;

/// <summary>
/// Zero-allocation streaming audio resampler using a Kaiser-windowed sinc polyphase FIR filter
/// with automatic anti-aliasing for arbitrary WASAPI sample rates (e.g. 44.1 kHz / 48 kHz &lt;-&gt; 16 kHz).
/// </summary>
public sealed class StreamingResampler
{
    private const int BaseHalfWidth = 12;
    private const int MaxHalfWidth = 144; // 288 taps max (covers 192 kHz -> 16 kHz)
    private const int NumPhases = 512;
    private const int MaxWorkChunk = 4096;
    private const double KaiserBeta = 7.0;

    private float[] _workBuffer = [];
    private float[] _coeffTable = [];
    private float[] _fastUp3Coeffs = [];

    private int _halfWidth = BaseHalfWidth;
    private int _taps = BaseHalfWidth * 2;
    private int _historyLength = BaseHalfWidth * 2;
    private int _inputSampleRate;
    private int _outputSampleRate;
    private double _step;
    private double _phase;
    private int _bufferedSamples;
    private bool _isFastDecimate3;
    private bool _isFastInterpolate3;
    private int _up3SubPhase;

    public StreamingResampler(int inputSampleRate = 48000, int outputSampleRate = 16000)
    {
        Configure(inputSampleRate, outputSampleRate);
    }

    public int InputSampleRate => _inputSampleRate;
    public int OutputSampleRate => _outputSampleRate;
    public bool IsIdentity => _inputSampleRate == _outputSampleRate;

    /// <summary>
    /// Algorithmic filter group delay in input samples.
    /// </summary>
    public double AlgorithmicDelaySamples => IsIdentity ? 0.0 : _halfWidth;

    /// <summary>
    /// Algorithmic filter group delay in milliseconds.
    /// </summary>
    public double AlgorithmicDelayMs => IsIdentity ? 0.0 : AlgorithmicDelaySamples * 1000.0 / _inputSampleRate;

    /// <summary>
    /// Reconfigures sample rates and precomputes the anti-aliased windowed-sinc phase table.
    /// </summary>
    public void Configure(int inputSampleRate, int outputSampleRate)
    {
        if (inputSampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(inputSampleRate), "Sample rate must be positive.");
        }

        if (outputSampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(outputSampleRate), "Sample rate must be positive.");
        }

        if (_inputSampleRate == inputSampleRate && _outputSampleRate == outputSampleRate)
        {
            Reset();
            return;
        }

        _inputSampleRate = inputSampleRate;
        _outputSampleRate = outputSampleRate;
        _step = (double)inputSampleRate / outputSampleRate;
        _isFastDecimate3 = (long)inputSampleRate == (long)outputSampleRate * 3L;
        _isFastInterpolate3 = (long)outputSampleRate == (long)inputSampleRate * 3L;

        int halfW;
        if (inputSampleRate > outputSampleRate)
        {
            double ratio = (double)inputSampleRate / outputSampleRate;
            halfW = Math.Clamp(((int)Math.Ceiling(BaseHalfWidth * ratio / 4.0)) * 4, BaseHalfWidth, MaxHalfWidth);
        }
        else
        {
            halfW = BaseHalfWidth;
        }

        _halfWidth = halfW;
        _taps = halfW * 2;
        _historyLength = _taps;

        int requiredWorkLen = _historyLength + MaxWorkChunk;
        if (_workBuffer.Length < requiredWorkLen)
        {
            _workBuffer = new float[requiredWorkLen];
        }

        if (!IsIdentity)
        {
            if (_isFastDecimate3)
            {
                if (_coeffTable.Length < _taps)
                {
                    _coeffTable = new float[_taps];
                }
                double fc = ResolveNormalizedCutoff(inputSampleRate, outputSampleRate);
                double invI0Beta = 1.0 / BesselI0(KaiserBeta);
                BuildKaiserSincRow(0.0, fc, _halfWidth, invI0Beta, _coeffTable.AsSpan(0, _taps));
            }
            else if (_isFastInterpolate3)
            {
                int requiredUp3 = 3 * _taps;
                if (_fastUp3Coeffs.Length < requiredUp3)
                {
                    _fastUp3Coeffs = new float[requiredUp3];
                }
                BuildFastUp3Table(inputSampleRate, outputSampleRate);
            }
            else
            {
                int requiredCoeffs = (NumPhases + 1) * _taps;
                if (_coeffTable.Length < requiredCoeffs)
                {
                    _coeffTable = new float[requiredCoeffs];
                }
                BuildKaiserSincTable(inputSampleRate, outputSampleRate);
            }
        }

        Reset();
    }

    /// <summary>
    /// Resets internal delay-line state and fractional phase accumulator without heap allocations.
    /// </summary>
    public void Reset()
    {
        Array.Clear(_workBuffer);
        _phase = 0.0;
        _bufferedSamples = 0;
        _up3SubPhase = 0;
    }

    /// <summary>
    /// Upper bound on the number of output samples that may be produced for <paramref name="inputSampleCount"/>
    /// new input samples (including any samples currently buffered internally).
    /// </summary>
    public int GetMaxOutputSamples(int inputSampleCount)
    {
        if (inputSampleCount < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(inputSampleCount));
        }

        if (IsIdentity)
        {
            return inputSampleCount;
        }

        return (int)Math.Ceiling((_bufferedSamples + inputSampleCount) / _step) + 2;
    }

    /// <summary>
    /// Resamples all samples from <paramref name="input"/> into <paramref name="output"/> without allocation.
    /// Throws <see cref="ArgumentException"/> if <paramref name="output"/> is smaller than required.
    /// </summary>
    public int Process(ReadOnlySpan<float> input, Span<float> output)
    {
        Process(input, output, out int consumed, out int written);
        if (consumed < input.Length || (!IsIdentity && _phase < _bufferedSamples))
        {
            throw new ArgumentException(
                $"Output buffer too small: consumed {consumed}/{input.Length} input samples (buffered={_bufferedSamples}).",
                nameof(output));
        }

        return written;
    }

    /// <summary>
    /// Streaming zero-allocation resample step. Consumes as much of <paramref name="input"/> as can be
    /// processed into <paramref name="output"/> without dropping samples.
    /// </summary>
    public void Process(
        ReadOnlySpan<float> input,
        Span<float> output,
        out int inputConsumed,
        out int outputWritten)
    {
        inputConsumed = 0;
        outputWritten = 0;

        if (output.IsEmpty)
        {
            return;
        }

        if (IsIdentity)
        {
            int copyLen = Math.Min(input.Length, output.Length);
            if (copyLen > 0)
            {
                input.Slice(0, copyLen).CopyTo(output);
                inputConsumed = copyLen;
                outputWritten = copyLen;
            }
            return;
        }

        while (outputWritten < output.Length)
        {
            int inputRemaining = input.Length - inputConsumed;
            int freeInWork = MaxWorkChunk - _bufferedSamples;
            int take = Math.Min(inputRemaining, freeInWork);

            if (take > 0)
            {
                input.Slice(inputConsumed, take)
                    .CopyTo(_workBuffer.AsSpan(_historyLength + _bufferedSamples, take));
                _bufferedSamples += take;
                inputConsumed += take;
            }

            if (_bufferedSamples == 0)
            {
                break;
            }

            int emittedBefore = outputWritten;
            ProcessWorkBuffer(output, ref outputWritten);

            if (outputWritten == emittedBefore && take == 0)
            {
                break;
            }

            if (inputConsumed >= input.Length && _phase >= _bufferedSamples)
            {
                break;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ProcessWorkBuffer(Span<float> output, ref int outputWritten)
    {
        if (_isFastDecimate3)
        {
            ProcessDecimate3(output, ref outputWritten);
            return;
        }

        if (_isFastInterpolate3)
        {
            ProcessInterpolate3(output, ref outputWritten);
            return;
        }

        double phase = _phase;
        double step = _step;
        int buffered = _bufferedSamples;
        int outLen = output.Length;
        int taps = _taps;
        int historyLen = _historyLength;

        float[] work = _workBuffer;
        float[] coeffs = _coeffTable;

        while (phase < buffered && outputWritten < outLen)
        {
            int intPos = (int)phase;
            double frac = phase - intPos;

            double phasePos = frac * NumPhases;
            int row0 = Math.Min((int)phasePos, NumPhases - 1);
            float alpha = Math.Clamp((float)(phasePos - row0), 0f, 1f);
            int row0Offset = row0 * taps;
            int row1Offset = row0Offset + taps;

            int windowStart = 1 + intPos;

            output[outputWritten++] = taps == 24
                ? WasapiPcmConverter.Dot24Interpolated(
                    work.AsSpan(windowStart, 24),
                    coeffs.AsSpan(row0Offset, 24),
                    coeffs.AsSpan(row1Offset, 24),
                    alpha)
                : WasapiPcmConverter.DotNInterpolated(
                    work.AsSpan(windowStart, taps),
                    coeffs.AsSpan(row0Offset, taps),
                    coeffs.AsSpan(row1Offset, taps),
                    alpha);

            phase += step;
        }

        int consumed = Math.Min(buffered, (int)Math.Floor(phase));
        if (consumed > 0)
        {
            int remainingTotal = historyLen + buffered - consumed;
            work.AsSpan(consumed, remainingTotal).CopyTo(work.AsSpan(0, remainingTotal));
            buffered -= consumed;
            phase -= consumed;
        }

        _bufferedSamples = buffered;
        _phase = phase;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ProcessDecimate3(Span<float> output, ref int outputWritten)
    {
        int intPos = (int)_phase;
        int buffered = _bufferedSamples;
        int outLen = output.Length;
        int taps = _taps;
        int historyLen = _historyLength;

        float[] work = _workBuffer;
        ReadOnlySpan<float> coeffsRow0 = _coeffTable.AsSpan(0, taps);
        const int baseOffset = 1;

        while (intPos < buffered && outputWritten < outLen)
        {
            output[outputWritten++] = taps == 24
                ? WasapiPcmConverter.Dot24(work.AsSpan(baseOffset + intPos, 24), coeffsRow0)
                : WasapiPcmConverter.DotN(work.AsSpan(baseOffset + intPos, taps), coeffsRow0);
            intPos += 3;
        }

        int consumed = Math.Min(buffered, intPos);
        if (consumed > 0)
        {
            int remainingTotal = historyLen + buffered - consumed;
            work.AsSpan(consumed, remainingTotal).CopyTo(work.AsSpan(0, remainingTotal));
            buffered -= consumed;
            intPos -= consumed;
        }

        _bufferedSamples = buffered;
        _phase = intPos;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ProcessInterpolate3(Span<float> output, ref int outputWritten)
    {
        const int taps = BaseHalfWidth * 2; // 24 taps
        const int historyLen = taps;
        const int baseOffset = 1;

        int buffered = _bufferedSamples;
        int outLen = output.Length;
        int intPos = 0;
        int subPhase = _up3SubPhase;

        float[] work = _workBuffer;
        float[] up3 = _fastUp3Coeffs;
        ReadOnlySpan<float> c0 = up3.AsSpan(0, taps);
        ReadOnlySpan<float> c1 = up3.AsSpan(taps, taps);
        ReadOnlySpan<float> c2 = up3.AsSpan(2 * taps, taps);

        // Align subPhase to 0 if resuming partway through a 1:3 triplet.
        while (subPhase != 0 && intPos < buffered && outputWritten < outLen)
        {
            ReadOnlySpan<float> win = work.AsSpan(baseOffset + intPos, taps);
            ReadOnlySpan<float> coeff = subPhase == 1 ? c1 : c2;
            output[outputWritten++] = WasapiPcmConverter.Dot24(win, coeff);
            if (++subPhase == 3)
            {
                subPhase = 0;
                intPos++;
            }
        }

        // Fast triplet emission: one 24-sample window reused across all 3 polyphase filters.
        while (intPos < buffered && outputWritten + 3 <= outLen)
        {
            ReadOnlySpan<float> win = work.AsSpan(baseOffset + intPos, taps);
            output[outputWritten] = WasapiPcmConverter.Dot24(win, c0);
            output[outputWritten + 1] = WasapiPcmConverter.Dot24(win, c1);
            output[outputWritten + 2] = WasapiPcmConverter.Dot24(win, c2);
            outputWritten += 3;
            intPos++;
        }

        // Remaining tail (1-2 output samples when output buffer fills mid-triplet).
        while (intPos < buffered && outputWritten < outLen)
        {
            ReadOnlySpan<float> win = work.AsSpan(baseOffset + intPos, taps);
            ReadOnlySpan<float> coeff = subPhase switch
            {
                0 => c0,
                1 => c1,
                _ => c2
            };
            output[outputWritten++] = WasapiPcmConverter.Dot24(win, coeff);
            if (++subPhase == 3)
            {
                subPhase = 0;
                intPos++;
            }
        }

        int consumed = Math.Min(buffered, intPos);
        if (consumed > 0)
        {
            int remainingTotal = historyLen + buffered - consumed;
            work.AsSpan(consumed, remainingTotal).CopyTo(work.AsSpan(0, remainingTotal));
            buffered -= consumed;
            intPos -= consumed;
        }

        _bufferedSamples = buffered;
        _up3SubPhase = subPhase;
        _phase = intPos + (subPhase / 3.0);
    }

    private void BuildKaiserSincTable(int inputSampleRate, int outputSampleRate)
    {
        double fc = ResolveNormalizedCutoff(inputSampleRate, outputSampleRate);
        double invI0Beta = 1.0 / BesselI0(KaiserBeta);
        int taps = _taps;
        int halfWidth = _halfWidth;

        for (int p = 0; p <= NumPhases; p++)
        {
            double frac = (double)p / NumPhases;
            BuildKaiserSincRow(frac, fc, halfWidth, invI0Beta, _coeffTable.AsSpan(p * taps, taps));
        }
    }

    private void BuildFastUp3Table(int inputSampleRate, int outputSampleRate)
    {
        double fc = ResolveNormalizedCutoff(inputSampleRate, outputSampleRate);
        double invI0Beta = 1.0 / BesselI0(KaiserBeta);
        int taps = _taps;
        int halfWidth = _halfWidth;

        for (int p = 0; p < 3; p++)
        {
            double frac = p / 3.0;
            BuildKaiserSincRow(frac, fc, halfWidth, invI0Beta, _fastUp3Coeffs.AsSpan(p * taps, taps));
        }
    }

    private static double ResolveNormalizedCutoff(int inputSampleRate, int outputSampleRate)
    {
        // Normalized cutoff relative to input sample rate (0.5 = Nyquist).
        return inputSampleRate > outputSampleRate
            ? 0.435 * outputSampleRate / inputSampleRate
            : 0.45;
    }

    private static void BuildKaiserSincRow(double frac, double fc, int halfWidth, double invI0Beta, Span<float> dst)
    {
        int taps = halfWidth * 2;
        double sum = 0.0;

        for (int k = 0; k < taps; k++)
        {
            double t = (k - (halfWidth - 1)) - frac;
            double norm = t / halfWidth;

            double window;
            if (Math.Abs(norm) >= 1.0)
            {
                window = 0.0;
            }
            else
            {
                double arg = KaiserBeta * Math.Sqrt(1.0 - norm * norm);
                window = BesselI0(arg) * invI0Beta;
            }

            double x = 2.0 * fc * t;
            double sinc = Math.Abs(x) < 1e-9
                ? 1.0
                : Math.Sin(Math.PI * x) / (Math.PI * x);

            double h = 2.0 * fc * sinc * window;
            dst[k] = (float)h;
            sum += h;
        }

        if (sum > 0.0)
        {
            float invSum = (float)(1.0 / sum);
            for (int k = 0; k < taps; k++)
            {
                dst[k] *= invSum;
            }
        }
    }

    private static double BesselI0(double x)
    {
        double sum = 1.0;
        double term = 1.0;
        double halfX = 0.5 * x;
        double halfXSq = halfX * halfX;

        for (int k = 1; k <= 20; k++)
        {
            term *= halfXSq / (k * k);
            sum += term;
            if (term < 1e-12 * sum)
            {
                break;
            }
        }

        return sum;
    }
}
