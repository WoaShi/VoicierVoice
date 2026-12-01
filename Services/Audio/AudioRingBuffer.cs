using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceLockStudio.Services.Audio;

/// <summary>
/// Lock-free, single-producer single-consumer (SPSC) ring buffer for 32-bit float PCM samples
/// with zero heap allocations on read, write, and clear paths.
/// Uses 32-bit wrapping counters (atomic on both 32-bit and 64-bit platforms) padded onto separate
/// 64-byte cache lines to prevent cross-core false sharing.
/// </summary>
public sealed class AudioRingBuffer
{
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    private struct PaddedCounters
    {
        [FieldOffset(0)]
        public uint WriteCount;

        [FieldOffset(64)]
        public uint ReadCount;
    }

    private readonly float[] _buffer;
    private readonly uint _mask;
    private PaddedCounters _counters;

    public AudioRingBuffer(int minCapacitySamples)
    {
        if (minCapacitySamples <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(minCapacitySamples), "Capacity must be positive.");
        }

        uint pow2 = BitOperations.RoundUpToPowerOf2((uint)Math.Max(2, minCapacitySamples));
        if (pow2 > (1u << 30))
        {
            throw new ArgumentOutOfRangeException(nameof(minCapacitySamples), "Capacity exceeds maximum supported power-of-two size.");
        }

        Capacity = (int)pow2;
        _mask = pow2 - 1u;
        _buffer = GC.AllocateUninitializedArray<float>(Capacity);
        Array.Clear(_buffer);
    }

    /// <summary>
    /// Total usable sample capacity (rounded up to a power of two).
    /// </summary>
    public int Capacity { get; }

    /// <summary>
    /// Number of samples currently available to read by the consumer.
    /// </summary>
    public int AvailableRead
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            uint write = Volatile.Read(ref _counters.WriteCount);
            uint read = Volatile.Read(ref _counters.ReadCount);
            int diff = unchecked((int)(write - read));
            return diff <= 0 ? 0 : (diff > Capacity ? Capacity : diff);
        }
    }

    /// <summary>
    /// Number of free sample slots currently available to write by the producer.
    /// </summary>
    public int AvailableWrite
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            uint write = Volatile.Read(ref _counters.WriteCount);
            uint read = Volatile.Read(ref _counters.ReadCount);
            int used = unchecked((int)(write - read));
            if (used <= 0)
            {
                return Capacity;
            }
            return used >= Capacity ? 0 : Capacity - used;
        }
    }

    /// <summary>
    /// Writes up to <paramref name="source"/>.Length samples from the producer thread.
    /// Returns the actual number of samples written (may be less than requested if full).
    /// </summary>
    public int Write(ReadOnlySpan<float> source)
    {
        if (source.IsEmpty)
        {
            return 0;
        }

        uint write = _counters.WriteCount;
        uint read = Volatile.Read(ref _counters.ReadCount);
        uint used = unchecked(write - read);
        if (used >= (uint)Capacity)
        {
            return 0;
        }

        int free = Capacity - (int)used;
        int toWrite = Math.Min(source.Length, free);
        int startIndex = (int)(write & _mask);
        int firstPart = Math.Min(toWrite, Capacity - startIndex);

        source.Slice(0, firstPart).CopyTo(_buffer.AsSpan(startIndex, firstPart));

        int secondPart = toWrite - firstPart;
        if (secondPart > 0)
        {
            source.Slice(firstPart, secondPart).CopyTo(_buffer.AsSpan(0, secondPart));
        }

        // Release semantics: ensure sample writes are visible before advancing WriteCount.
        Volatile.Write(ref _counters.WriteCount, unchecked(write + (uint)toWrite));
        return toWrite;
    }

    /// <summary>
    /// Reads up to <paramref name="destination"/>.Length samples from the consumer thread.
    /// Returns the actual number of samples read.
    /// </summary>
    public int Read(Span<float> destination)
    {
        if (destination.IsEmpty)
        {
            return 0;
        }

        uint read = _counters.ReadCount;
        uint write = Volatile.Read(ref _counters.WriteCount);
        uint availableU = unchecked(write - read);
        if (availableU == 0)
        {
            return 0;
        }

        int available = availableU > (uint)Capacity ? Capacity : (int)availableU;
        int toRead = Math.Min(destination.Length, available);
        CopyOut(read, toRead, destination);

        // Release semantics: ensure sample reads complete before freeing slots via ReadCount.
        Volatile.Write(ref _counters.ReadCount, unchecked(read + (uint)toRead));
        return toRead;
    }

    /// <summary>
    /// Copies up to <paramref name="destination"/>.Length available samples without advancing the read cursor.
    /// </summary>
    public int Peek(Span<float> destination)
    {
        if (destination.IsEmpty)
        {
            return 0;
        }

        uint read = _counters.ReadCount;
        uint write = Volatile.Read(ref _counters.WriteCount);
        uint availableU = unchecked(write - read);
        if (availableU == 0)
        {
            return 0;
        }

        int available = availableU > (uint)Capacity ? Capacity : (int)availableU;
        int toPeek = Math.Min(destination.Length, available);
        CopyOut(read, toPeek, destination);
        return toPeek;
    }

    /// <summary>
    /// Discards up to <paramref name="sampleCount"/> available samples from the consumer side.
    /// </summary>
    public int Skip(int sampleCount)
    {
        if (sampleCount <= 0)
        {
            return 0;
        }

        uint read = _counters.ReadCount;
        uint write = Volatile.Read(ref _counters.WriteCount);
        uint availableU = unchecked(write - read);
        if (availableU == 0)
        {
            return 0;
        }

        int available = availableU > (uint)Capacity ? Capacity : (int)availableU;
        int toSkip = Math.Min(sampleCount, available);
        Volatile.Write(ref _counters.ReadCount, unchecked(read + (uint)toSkip));
        return toSkip;
    }

    /// <summary>
    /// Consumer-safe clear: advances the read cursor to match the current write cursor without allocation.
    /// </summary>
    public void Clear()
    {
        uint write = Volatile.Read(ref _counters.WriteCount);
        Volatile.Write(ref _counters.ReadCount, write);
    }

    /// <summary>
    /// Resets both cursors and zeroes backing memory. Call only when producer and consumer are idle.
    /// </summary>
    public void Reset()
    {
        Volatile.Write(ref _counters.ReadCount, 0u);
        Volatile.Write(ref _counters.WriteCount, 0u);
        Array.Clear(_buffer);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void CopyOut(uint readCursor, int count, Span<float> destination)
    {
        int startIndex = (int)(readCursor & _mask);
        int firstPart = Math.Min(count, Capacity - startIndex);

        _buffer.AsSpan(startIndex, firstPart).CopyTo(destination.Slice(0, firstPart));

        int secondPart = count - firstPart;
        if (secondPart > 0)
        {
            _buffer.AsSpan(0, secondPart).CopyTo(destination.Slice(firstPart, secondPart));
        }
    }
}
