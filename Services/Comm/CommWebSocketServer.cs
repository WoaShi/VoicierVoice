using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using VoiceLockStudio.Models;

namespace VoiceLockStudio.Services.Comm;

public sealed record CommStateMessage(
    Guid SessionId,
    VoiceCommPlatform Platform,
    string TabTitle,
    bool InVoiceChannel,
    string ChannelName,
    string SelfName,
    IReadOnlyList<CommTrackDto> Tracks,
    IReadOnlyList<CommParticipantDto> Participants);

public sealed record CommAudioPacket(
    Guid SessionId,
    VoiceCommPlatform Platform,
    ushort TrackSlot,
    int SampleRate,
    float[] Samples);

public delegate void CommAudioFrameSpanHandler(
    Guid sessionId,
    VoiceCommPlatform platform,
    ushort trackSlot,
    int sampleRate,
    ReadOnlySpan<float> samples);

/// <summary>
/// Loopback WebSocket server backed by <see cref="TcpListener"/> + <see cref="WebSocket.CreateFromStream"/>
/// (requiring no Windows HTTP URL ACL or administrator privileges) receiving isolated WebRTC PCM frames
/// and DOM participant state from the Tampermonkey userscript.
/// </summary>
public sealed class CommWebSocketServer : IDisposable
{
    public const int DefaultPort = 41957;
    private const int MaxConnections = 16;
    private const int MaxHandshakeBytes = 16 * 1024;
    private const int MaxMessageBytes = 2 * 1024 * 1024;
    private const int MaxFragmentsPerMessage = 256;
    private const int SendCloseTimeoutMs = 1500;
    private const int MaxTracksPerState = 64;
    private const int MaxParticipantsPerState = 256;
    private const int MaxAvatarHttpsUrlLength = 2048;
    private const int MaxAvatarDataUrlLength = 512 * 1024;
    private const uint AudioMagicVva1 = 0x31415656; // Little-endian "VVA1" ('V','V','A','1')
    private const string WebSocketGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    private static readonly byte[] FocusTabPayload = "{\"type\":\"focus_tab\"}"u8.ToArray();
    private static readonly byte[] PassthroughRestorePayload = "{\"type\":\"passthrough_restore\",\"enabled\":true}"u8.ToArray();

    private static readonly Dictionary<string, VoiceCommPlatform> AllowedOriginPlatforms = new(StringComparer.OrdinalIgnoreCase)
    {
        ["https://web.oopz.cn"] = VoiceCommPlatform.Oopz,
        ["https://oopz.cn"] = VoiceCommPlatform.Oopz,
        ["https://discord.com"] = VoiceCommPlatform.Discord,
        ["https://ptb.discord.com"] = VoiceCommPlatform.Discord,
        ["https://canary.discord.com"] = VoiceCommPlatform.Discord,
        ["https://www.kookapp.cn"] = VoiceCommPlatform.Kook,
        ["https://kookapp.cn"] = VoiceCommPlatform.Kook,
        ["https://www.kaiheila.cn"] = VoiceCommPlatform.Kook,
        ["https://kaiheila.cn"] = VoiceCommPlatform.Kook
    };

    private sealed class PrefixedReadStream : Stream
    {
        private readonly Stream _inner;
        private readonly byte[] _prefix;
        private int _prefixOffset;
        private readonly int _prefixEnd;

        public PrefixedReadStream(Stream inner, byte[] prefix, int offset, int count)
        {
            _inner = inner;
            _prefix = prefix;
            _prefixOffset = offset;
            _prefixEnd = offset + count;
        }

        public override bool CanRead => _inner.CanRead;
        public override bool CanSeek => false;
        public override bool CanWrite => _inner.CanWrite;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override void Flush() => _inner.Flush();
        public override Task FlushAsync(CancellationToken cancellationToken) => _inner.FlushAsync(cancellationToken);
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => _inner.Write(buffer, offset, count);
        public override void Write(ReadOnlySpan<byte> buffer) => _inner.Write(buffer);
        public override Task WriteAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) =>
            _inner.WriteAsync(buffer, offset, count, cancellationToken);
        public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken cancellationToken = default) =>
            _inner.WriteAsync(buffer, cancellationToken);

        public override int Read(byte[] buffer, int offset, int count)
        {
            if (_prefixOffset < _prefixEnd)
            {
                int copy = Math.Min(count, _prefixEnd - _prefixOffset);
                Buffer.BlockCopy(_prefix, _prefixOffset, buffer, offset, copy);
                _prefixOffset += copy;
                return copy;
            }
            return _inner.Read(buffer, offset, count);
        }

        public override int Read(Span<byte> buffer)
        {
            if (_prefixOffset < _prefixEnd)
            {
                int copy = Math.Min(buffer.Length, _prefixEnd - _prefixOffset);
                _prefix.AsSpan(_prefixOffset, copy).CopyTo(buffer);
                _prefixOffset += copy;
                return copy;
            }
            return _inner.Read(buffer);
        }

        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken)
        {
            if (_prefixOffset < _prefixEnd)
            {
                int copy = Math.Min(count, _prefixEnd - _prefixOffset);
                Buffer.BlockCopy(_prefix, _prefixOffset, buffer, offset, copy);
                _prefixOffset += copy;
                return Task.FromResult(copy);
            }
            return _inner.ReadAsync(buffer, offset, count, cancellationToken);
        }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (_prefixOffset < _prefixEnd)
            {
                int copy = Math.Min(buffer.Length, _prefixEnd - _prefixOffset);
                _prefix.AsSpan(_prefixOffset, copy).CopyTo(buffer.Span);
                _prefixOffset += copy;
                return ValueTask.FromResult(copy);
            }
            return _inner.ReadAsync(buffer, cancellationToken);
        }
    }

    private sealed class ClientSession
    {
        public required Guid Id { get; init; }
        public required TcpClient TcpClient { get; init; }
        public required WebSocket WebSocket { get; init; }
        public required VoiceCommPlatform OriginBoundPlatform { get; init; }
        public SemaphoreSlim SendLock { get; } = new(1, 1);
        public VoiceCommPlatform Platform => OriginBoundPlatform;
        public bool HasPlatform { get; set; }
        public string TabTitle { get; set; } = string.Empty;
    }

    private readonly int _requestedPort;
    private readonly ConcurrentDictionary<Guid, ClientSession> _sessions = new();
    private readonly object _lifecycleLock = new();

    private TcpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _acceptTask;
    private int _boundPort;
    private int _activeConnections;
    private volatile bool _disposed;

    public CommWebSocketServer(int port = DefaultPort)
    {
        _requestedPort = port;
    }

    public int BoundPort => _boundPort;
    public bool IsRunning => _listener is not null && !_disposed;

    public static bool IsOriginAllowed(string? origin) =>
        TryResolveOriginPlatform(origin, out _);

    public static bool TryResolveOriginPlatform(string? origin, out VoiceCommPlatform platform)
    {
        if (!string.IsNullOrWhiteSpace(origin) &&
            AllowedOriginPlatforms.TryGetValue(origin.Trim(), out platform))
        {
            return true;
        }
        platform = default;
        return false;
    }

    public static string SanitizeAvatarUrl(string? rawUrl)
    {
        if (string.IsNullOrWhiteSpace(rawUrl))
        {
            return string.Empty;
        }

        string trimmed = rawUrl.Trim();
        if (trimmed.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase))
        {
            if (trimmed.Length > MaxAvatarDataUrlLength)
            {
                return string.Empty;
            }

            if (trimmed.StartsWith("data:image/png;base64,", StringComparison.OrdinalIgnoreCase) ||
                trimmed.StartsWith("data:image/jpeg;base64,", StringComparison.OrdinalIgnoreCase) ||
                trimmed.StartsWith("data:image/jpg;base64,", StringComparison.OrdinalIgnoreCase) ||
                trimmed.StartsWith("data:image/webp;base64,", StringComparison.OrdinalIgnoreCase) ||
                trimmed.StartsWith("data:image/gif;base64,", StringComparison.OrdinalIgnoreCase))
            {
                return trimmed;
            }
            return string.Empty;
        }

        if (trimmed.Length > MaxAvatarHttpsUrlLength)
        {
            return string.Empty;
        }

        if (!Uri.TryCreate(trimmed, UriKind.Absolute, out Uri? uri) ||
            !string.Equals(uri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase) ||
            uri.IsLoopback ||
            string.IsNullOrWhiteSpace(uri.DnsSafeHost))
        {
            return string.Empty;
        }

        string host = uri.DnsSafeHost.Trim().TrimEnd('.');
        if (string.IsNullOrEmpty(host))
        {
            return string.Empty;
        }

        if (IPAddress.TryParse(host, out IPAddress? ip) && IsPrivateOrLocalAddress(ip))
        {
            return string.Empty;
        }

        if (string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase) ||
            host.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase) ||
            host.EndsWith(".local", StringComparison.OrdinalIgnoreCase) ||
            host.EndsWith(".internal", StringComparison.OrdinalIgnoreCase))
        {
            return string.Empty;
        }

        return trimmed;
    }

    internal static bool IsPrivateOrLocalAddress(IPAddress ip)
    {
        if (IPAddress.IsLoopback(ip) ||
            ip.Equals(IPAddress.Any) ||
            ip.Equals(IPAddress.IPv6Any) ||
            ip.Equals(IPAddress.None) ||
            ip.Equals(IPAddress.IPv6None) ||
            ip.IsIPv6LinkLocal ||
            ip.IsIPv6SiteLocal ||
            ip.IsIPv6UniqueLocal ||
            ip.IsIPv6Multicast ||
            ip.IsIPv6Teredo)
        {
            return true;
        }

        if (ip.IsIPv4MappedToIPv6)
        {
            ip = ip.MapToIPv4();
        }

        if (ip.AddressFamily == AddressFamily.InterNetwork)
        {
            byte[] b = ip.GetAddressBytes();
            return b[0] == 0 ||
                   b[0] == 10 ||
                   b[0] == 127 ||
                   (b[0] == 100 && b[1] >= 64 && b[1] <= 127) ||
                   (b[0] == 169 && b[1] == 254) ||
                   (b[0] == 172 && b[1] >= 16 && b[1] <= 31) ||
                   (b[0] == 192 && b[1] == 0 && b[2] == 0) ||
                   (b[0] == 192 && b[1] == 168) ||
                   (b[0] == 198 && (b[1] == 18 || b[1] == 19)) ||
                   b[0] >= 224;
        }

        return false;
    }

    public event EventHandler<(Guid SessionId, VoiceCommPlatform Platform, string TabTitle)>? ClientHelloReceived;
    public event EventHandler<Guid>? ClientDisconnected;
    public event EventHandler<CommStateMessage>? StateReceived;
    public event EventHandler<CommAudioPacket>? AudioFrameReceived;
    public event CommAudioFrameSpanHandler? AudioFrameSpanReceived;

    public bool TrySendFocusTab(VoiceCommPlatform platform)
    {
        CancellationToken serverToken = CancellationToken.None;
        lock (_lifecycleLock)
        {
            if (_disposed)
            {
                return false;
            }
            if (_cts is not null)
            {
                try { serverToken = _cts.Token; } catch (ObjectDisposedException) { return false; }
            }
        }

        bool sent = false;
        foreach (ClientSession s in _sessions.Values)
        {
            if (s.HasPlatform && s.Platform == platform && s.WebSocket.State == WebSocketState.Open)
            {
                _ = SendTextSafeAsync(s, FocusTabPayload, serverToken);
                sent = true;
            }
        }
        return sent;
    }

    private static async Task SendTextSafeAsync(ClientSession session, ReadOnlyMemory<byte> payload, CancellationToken serverToken)
    {
        bool lockAcquired = false;
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(serverToken);
            timeoutCts.CancelAfter(SendCloseTimeoutMs);
            await session.SendLock.WaitAsync(timeoutCts.Token).ConfigureAwait(false);
            lockAcquired = true;
            if (session.WebSocket.State == WebSocketState.Open)
            {
                await session.WebSocket.SendAsync(payload, WebSocketMessageType.Text, endOfMessage: true, timeoutCts.Token)
                    .ConfigureAwait(false);
            }
        }
        catch
        {
            // Ignore transient send, timeout, or disposal races.
        }
        finally
        {
            if (lockAcquired)
            {
                try { session.SendLock.Release(); } catch { }
            }
        }
    }

    private static async Task CloseOutputSafeAsync(
        ClientSession session,
        WebSocketCloseStatus status,
        string statusDescription,
        CancellationToken cancellationToken)
    {
        bool lockAcquired = false;
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(SendCloseTimeoutMs);
            await session.SendLock.WaitAsync(timeoutCts.Token).ConfigureAwait(false);
            lockAcquired = true;
            if (session.WebSocket.State is WebSocketState.Open or WebSocketState.CloseReceived)
            {
                await session.WebSocket.CloseOutputAsync(status, statusDescription, timeoutCts.Token)
                    .ConfigureAwait(false);
            }
        }
        catch
        {
            // Ignore close handshake timeout or disposal races.
        }
        finally
        {
            if (lockAcquired)
            {
                try { session.SendLock.Release(); } catch { }
            }
        }
    }

    public bool TryStart()
    {
        lock (_lifecycleLock)
        {
            if (_disposed || _listener is not null)
            {
                return _listener is not null;
            }

            try
            {
                _listener = new TcpListener(IPAddress.Loopback, _requestedPort);
                _listener.Start();
                _boundPort = ((IPEndPoint)_listener.LocalEndpoint).Port;
                _cts = new CancellationTokenSource();
                _acceptTask = Task.Run(() => AcceptLoopAsync(_listener, _cts.Token));
                return true;
            }
            catch
            {
                try { _listener?.Stop(); } catch { }
                _listener = null;
                _cts?.Dispose();
                _cts = null;
                return false;
            }
        }
    }

    private async Task AcceptLoopAsync(TcpListener listener, CancellationToken cancellationToken)
    {
        while (!cancellationToken.IsCancellationRequested)
        {
            TcpClient? tcp = null;
            try
            {
                tcp = await listener.AcceptTcpClientAsync(cancellationToken).ConfigureAwait(false);
                if (Interlocked.Increment(ref _activeConnections) > MaxConnections)
                {
                    Interlocked.Decrement(ref _activeConnections);
                    try
                    {
                        using NetworkStream rejectStream = tcp.GetStream();
                        byte[] busy = "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n"u8.ToArray();
                        rejectStream.Write(busy, 0, busy.Length);
                    }
                    catch
                    {
                    }
                    tcp.Dispose();
                    continue;
                }

                tcp.NoDelay = true;
                TcpClient accepted = tcp;
                tcp = null;
                _ = Task.Run(() => HandleConnectionAsync(accepted, cancellationToken), CancellationToken.None);
            }
            catch (OperationCanceledException)
            {
                tcp?.Dispose();
                break;
            }
            catch (ObjectDisposedException)
            {
                tcp?.Dispose();
                break;
            }
            catch
            {
                tcp?.Dispose();
                if (cancellationToken.IsCancellationRequested)
                {
                    break;
                }
            }
        }
    }

    private async Task HandleConnectionAsync(TcpClient tcp, CancellationToken cancellationToken)
    {
        Guid sessionId = Guid.NewGuid();
        WebSocket? ws = null;
        ClientSession? session = null;
        bool registered = false;

        try
        {
            using (tcp)
            {
                using NetworkStream stream = tcp.GetStream();
                (string? secWebSocketKey, Stream? upgradeStream, VoiceCommPlatform originPlatform) =
                    await TryPerformHandshakeAsync(stream, _boundPort, cancellationToken).ConfigureAwait(false);
                if (string.IsNullOrEmpty(secWebSocketKey) || upgradeStream is null)
                {
                    return;
                }

                ws = WebSocket.CreateFromStream(
                    upgradeStream,
                    isServer: true,
                    subProtocol: null,
                    keepAliveInterval: TimeSpan.FromSeconds(15));

                session = new ClientSession
                {
                    Id = sessionId,
                    TcpClient = tcp,
                    WebSocket = ws,
                    OriginBoundPlatform = originPlatform
                };
                _sessions[sessionId] = session;
                registered = true;

                await ReceiveLoopAsync(session, cancellationToken).ConfigureAwait(false);
            }
        }
        catch
        {
            // Connection closed or reset by browser tab.
        }
        finally
        {
            Interlocked.Decrement(ref _activeConnections);
            if (registered)
            {
                _sessions.TryRemove(sessionId, out _);
            }
            ws?.Dispose();
            // Do not dispose SendLock here while concurrent SendTextSafeAsync/Dispose may still reference it;
            // SemaphoreSlim holds no OS kernel handle unless AvailableWaitHandle is accessed.
            if (registered)
            {
                ClientDisconnected?.Invoke(this, sessionId);
            }
        }
    }

    private static bool IsAllowedHostHeader(string? hostHeader, int boundPort)
    {
        if (string.IsNullOrWhiteSpace(hostHeader))
        {
            return false;
        }

        string trimmed = hostHeader.Trim();
        return string.Equals(trimmed, "127.0.0.1", StringComparison.OrdinalIgnoreCase) ||
               string.Equals(trimmed, "localhost", StringComparison.OrdinalIgnoreCase) ||
               (boundPort > 0 && (
                   string.Equals(trimmed, $"127.0.0.1:{boundPort}", StringComparison.OrdinalIgnoreCase) ||
                   string.Equals(trimmed, $"localhost:{boundPort}", StringComparison.OrdinalIgnoreCase)));
    }

    private static async Task<(string? Key, Stream? UpgradeStream, VoiceCommPlatform Platform)> TryPerformHandshakeAsync(
        NetworkStream stream,
        int boundPort,
        CancellationToken cancellationToken)
    {
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(5));
        CancellationToken token = timeoutCts.Token;

        byte[] buf = new byte[MaxHandshakeBytes];
        int total = 0;
        int headerEnd = -1;

        while (total < buf.Length)
        {
            int read = await stream.ReadAsync(buf.AsMemory(total, buf.Length - total), token).ConfigureAwait(false);
            if (read <= 0)
            {
                return (null, null, default);
            }
            total += read;

            headerEnd = buf.AsSpan(0, total).IndexOf("\r\n\r\n"u8);
            if (headerEnd >= 0)
            {
                break;
            }
        }

        if (headerEnd < 0)
        {
            byte[] tooLarge = "HTTP/1.1 431 Request Header Fields Too Large\r\nConnection: close\r\n\r\n"u8.ToArray();
            await stream.WriteAsync(tooLarge, token).ConfigureAwait(false);
            await stream.FlushAsync(token).ConfigureAwait(false);
            return (null, null, default);
        }

        string req = Encoding.ASCII.GetString(buf, 0, headerEnd);
        string[] lines = req.Split("\r\n", StringSplitOptions.RemoveEmptyEntries);
        if (lines.Length == 0 || !lines[0].StartsWith("GET ", StringComparison.Ordinal))
        {
            byte[] badMethod = "HTTP/1.1 405 Method Not Allowed\r\nConnection: close\r\n\r\n"u8.ToArray();
            await stream.WriteAsync(badMethod, token).ConfigureAwait(false);
            await stream.FlushAsync(token).ConfigureAwait(false);
            return (null, null, default);
        }

        string? wsKey = null;
        string? hostHeader = null;
        string? originHeader = null;
        bool sawWsKey = false;
        bool sawHost = false;
        bool sawOrigin = false;
        bool duplicateSensitiveHeader = false;
        bool isUpgrade = false;
        bool hasConnectionUpgrade = false;

        for (int i = 1; i < lines.Length; i++)
        {
            string line = lines[i];
            int colon = line.IndexOf(':');
            if (colon <= 0)
            {
                continue;
            }

            string name = line[..colon].Trim();
            string value = line[(colon + 1)..].Trim();

            if (name.Equals("Upgrade", StringComparison.OrdinalIgnoreCase) &&
                value.Contains("websocket", StringComparison.OrdinalIgnoreCase))
            {
                isUpgrade = true;
            }
            else if (name.Equals("Connection", StringComparison.OrdinalIgnoreCase) &&
                     value.Contains("upgrade", StringComparison.OrdinalIgnoreCase))
            {
                hasConnectionUpgrade = true;
            }
            else if (name.Equals("Sec-WebSocket-Key", StringComparison.OrdinalIgnoreCase))
            {
                if (sawWsKey) duplicateSensitiveHeader = true;
                sawWsKey = true;
                wsKey = value;
            }
            else if (name.Equals("Host", StringComparison.OrdinalIgnoreCase))
            {
                if (sawHost) duplicateSensitiveHeader = true;
                sawHost = true;
                hostHeader = value;
            }
            else if (name.Equals("Origin", StringComparison.OrdinalIgnoreCase))
            {
                if (sawOrigin) duplicateSensitiveHeader = true;
                sawOrigin = true;
                originHeader = value;
            }
        }

        if (duplicateSensitiveHeader)
        {
            byte[] badDup = "HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n"u8.ToArray();
            await stream.WriteAsync(badDup, token).ConfigureAwait(false);
            await stream.FlushAsync(token).ConfigureAwait(false);
            return (null, null, default);
        }

        if (!IsAllowedHostHeader(hostHeader, boundPort) || !TryResolveOriginPlatform(originHeader, out VoiceCommPlatform originPlatform))
        {
            byte[] forbidden = "HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n"u8.ToArray();
            await stream.WriteAsync(forbidden, token).ConfigureAwait(false);
            await stream.FlushAsync(token).ConfigureAwait(false);
            return (null, null, default);
        }

        if (!isUpgrade || !hasConnectionUpgrade || string.IsNullOrWhiteSpace(wsKey) || wsKey.Length > 128)
        {
            byte[] badReq = "HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n"u8.ToArray();
            await stream.WriteAsync(badReq, token).ConfigureAwait(false);
            await stream.FlushAsync(token).ConfigureAwait(false);
            return (null, null, default);
        }

        string acceptSource = wsKey + WebSocketGuid;
        byte[] sha1 = SHA1.HashData(Encoding.ASCII.GetBytes(acceptSource));
        string acceptKey = Convert.ToBase64String(sha1);

        string response =
            "HTTP/1.1 101 Switching Protocols\r\n" +
            "Connection: Upgrade\r\n" +
            "Upgrade: websocket\r\n" +
            $"Sec-WebSocket-Accept: {acceptKey}\r\n\r\n";
        byte[] respBytes = Encoding.ASCII.GetBytes(response);
        await stream.WriteAsync(respBytes, token).ConfigureAwait(false);
        await stream.FlushAsync(token).ConfigureAwait(false);

        int bodyStart = headerEnd + 4;
        Stream upgradeStream = total > bodyStart
            ? new PrefixedReadStream(stream, buf, bodyStart, total - bodyStart)
            : stream;
        return (wsKey, upgradeStream, originPlatform);
    }

    private async Task ReceiveLoopAsync(ClientSession session, CancellationToken cancellationToken)
    {
        byte[] chunk = new byte[64 * 1024];
        using var messageStream = new MemoryStream(64 * 1024);
        int fragmentCount = 0;

        while (!cancellationToken.IsCancellationRequested && session.WebSocket.State == WebSocketState.Open)
        {
            ValueWebSocketReceiveResult result = await session.WebSocket
                .ReceiveAsync(chunk.AsMemory(), cancellationToken)
                .ConfigureAwait(false);

            if (result.MessageType == WebSocketMessageType.Close)
            {
                await CloseOutputSafeAsync(session, WebSocketCloseStatus.NormalClosure, "Bye", cancellationToken)
                    .ConfigureAwait(false);
                break;
            }

            ReadOnlyMemory<byte> payloadMem;
            if (result.EndOfMessage && messageStream.Length == 0 && fragmentCount == 0)
            {
                payloadMem = chunk.AsMemory(0, result.Count);
            }
            else
            {
                fragmentCount++;
                if (fragmentCount > MaxFragmentsPerMessage)
                {
                    await CloseOutputSafeAsync(session, WebSocketCloseStatus.PolicyViolation, "Too many fragments", cancellationToken)
                        .ConfigureAwait(false);
                    break;
                }

                if (messageStream.Length + result.Count > MaxMessageBytes)
                {
                    await CloseOutputSafeAsync(session, WebSocketCloseStatus.MessageTooBig, "Message too large", cancellationToken)
                        .ConfigureAwait(false);
                    break;
                }

                if (result.Count > 0)
                {
                    messageStream.Write(chunk, 0, result.Count);
                }

                if (!result.EndOfMessage)
                {
                    continue;
                }

                payloadMem = messageStream.GetBuffer().AsMemory(0, (int)messageStream.Length);
                fragmentCount = 0;
            }

            if (result.MessageType == WebSocketMessageType.Binary)
            {
                HandleBinaryAudio(session, payloadMem.Span);
            }
            else if (result.MessageType == WebSocketMessageType.Text)
            {
                if (!HandleTextControl(session, payloadMem))
                {
                    await CloseOutputSafeAsync(session, WebSocketCloseStatus.PolicyViolation, "Platform mismatch with Origin", cancellationToken)
                        .ConfigureAwait(false);
                    break;
                }
            }

            if (messageStream.Length > 0)
            {
                messageStream.SetLength(0);
            }
        }
    }

    private void HandleBinaryAudio(ClientSession session, ReadOnlySpan<byte> payload)
    {
        CommAudioFrameSpanHandler? spanHandler = AudioFrameSpanReceived;
        EventHandler<CommAudioPacket>? packetHandler = AudioFrameReceived;
        if (spanHandler is null && packetHandler is null)
        {
            return;
        }

        if (payload.Length < 16)
        {
            return;
        }

        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(payload);
        if (magic != AudioMagicVva1)
        {
            return;
        }

        ushort trackSlot = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(4, 2));
        ushort channels = BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(6, 2));
        int sampleRate = BinaryPrimitives.ReadInt32LittleEndian(payload.Slice(8, 4));
        if (trackSlot == 0 || channels != 1 || sampleRate is < 8000 or > 384000)
        {
            return;
        }

        ReadOnlySpan<byte> floatBytes = payload.Slice(12);
        int sampleCount = floatBytes.Length / sizeof(float);
        if (sampleCount <= 0)
        {
            return;
        }

        ReadOnlySpan<float> sampleSpan = MemoryMarshal.Cast<byte, float>(floatBytes.Slice(0, sampleCount * sizeof(float)));
        spanHandler?.Invoke(session.Id, session.Platform, trackSlot, sampleRate, sampleSpan);

        if (packetHandler is not null)
        {
            float[] samples = sampleSpan.ToArray();
            packetHandler.Invoke(this, new CommAudioPacket(session.Id, session.Platform, trackSlot, sampleRate, samples));
        }
    }

    private static string? TryGetJsonString(JsonElement obj, string propertyName) =>
        obj.TryGetProperty(propertyName, out JsonElement el) && el.ValueKind == JsonValueKind.String
            ? el.GetString()
            : null;

    private static bool TryGetJsonBool(JsonElement obj, string propertyName) =>
        obj.TryGetProperty(propertyName, out JsonElement el) && el.ValueKind == JsonValueKind.True;

    private static bool TryGetJsonInt32(JsonElement obj, string propertyName, out int value)
    {
        if (obj.TryGetProperty(propertyName, out JsonElement el) &&
            el.ValueKind == JsonValueKind.Number &&
            el.TryGetInt32(out value))
        {
            return true;
        }
        value = 0;
        return false;
    }

    private bool HandleTextControl(ClientSession session, ReadOnlyMemory<byte> payload)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(payload);
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return true;
            }

            string? msgType = TryGetJsonString(root, "type");
            string? platformStr = TryGetJsonString(root, "platform");

            if (!string.IsNullOrWhiteSpace(platformStr))
            {
                if (!VoiceCommPlatformExtensions.TryParseProtocolKey(platformStr, out VoiceCommPlatform claimedPlatform) ||
                    claimedPlatform != session.OriginBoundPlatform)
                {
                    // Reject cross-platform spoofing or mid-session platform switching inconsistent with Origin.
                    return false;
                }
                session.HasPlatform = true;
            }
            else if (string.Equals(msgType, "hello", StringComparison.OrdinalIgnoreCase))
            {
                session.HasPlatform = true;
            }

            string? titleStr = TryGetJsonString(root, "title");
            if (!string.IsNullOrWhiteSpace(titleStr))
            {
                session.TabTitle = titleStr.Trim();
            }

            if (string.Equals(msgType, "hello", StringComparison.OrdinalIgnoreCase))
            {
                if (session.HasPlatform)
                {
                    ClientHelloReceived?.Invoke(this, (session.Id, session.Platform, session.TabTitle));
                }
                return true;
            }

            if (string.Equals(msgType, "state", StringComparison.OrdinalIgnoreCase) && session.HasPlatform)
            {
                bool inVoiceChannel = TryGetJsonBool(root, "inVoiceChannel");
                string channelName = TryGetJsonString(root, "channelName") ?? string.Empty;
                string selfName = TryGetJsonString(root, "selfName") ?? string.Empty;

                var tracks = new List<CommTrackDto>();
                if (root.TryGetProperty("tracks", out JsonElement tracksEl) && tracksEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement t in tracksEl.EnumerateArray())
                    {
                        if (tracks.Count >= MaxTracksPerState)
                        {
                            break;
                        }
                        if (t.ValueKind != JsonValueKind.Object)
                        {
                            continue;
                        }

                        if (!TryGetJsonInt32(t, "trackSlot", out int slotRaw) || slotRaw is < 1 or > ushort.MaxValue)
                        {
                            continue;
                        }

                        ushort slot = (ushort)slotRaw;
                        string trackId = TryGetJsonString(t, "trackId") ?? string.Empty;
                        if (string.IsNullOrEmpty(trackId))
                        {
                            continue;
                        }

                        int sr = TryGetJsonInt32(t, "sampleRate", out int srRaw) && srRaw is >= 8000 and <= 384000
                            ? srRaw
                            : 48000;
                        string spId = TryGetJsonString(t, "speakerId") ?? trackId;
                        string name = TryGetJsonString(t, "displayName") ?? "Speaker";
                        string avatar = SanitizeAvatarUrl(TryGetJsonString(t, "avatarUrl"));
                        bool speaking = TryGetJsonBool(t, "isSpeaking");

                        tracks.Add(new CommTrackDto(slot, trackId, sr, spId, name, avatar, speaking));
                    }
                }

                var participants = new List<CommParticipantDto>();
                if (root.TryGetProperty("participants", out JsonElement partEl) && partEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement p in partEl.EnumerateArray())
                    {
                        if (participants.Count >= MaxParticipantsPerState)
                        {
                            break;
                        }
                        if (p.ValueKind != JsonValueKind.Object)
                        {
                            continue;
                        }

                        string id = TryGetJsonString(p, "id") ?? string.Empty;
                        string name = TryGetJsonString(p, "name") ?? string.Empty;
                        string avatar = SanitizeAvatarUrl(TryGetJsonString(p, "avatarUrl"));
                        bool isSelf = TryGetJsonBool(p, "isSelf");
                        bool isSpeaking = TryGetJsonBool(p, "isSpeaking");

                        if (!string.IsNullOrEmpty(name))
                        {
                            participants.Add(new CommParticipantDto(id, name, avatar, isSelf, isSpeaking));
                        }
                    }
                }

                StateReceived?.Invoke(this, new CommStateMessage(
                    session.Id,
                    session.Platform,
                    session.TabTitle,
                    inVoiceChannel,
                    channelName,
                    selfName,
                    tracks,
                    participants));
            }
        }
        catch
        {
            // Ignore malformed JSON messages from page scripts.
        }
        return true;
    }

    public void Dispose()
    {
        TcpListener? listenerToStop;
        CancellationTokenSource? ctsToCancel;
        lock (_lifecycleLock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            listenerToStop = _listener;
            ctsToCancel = _cts;
            _listener = null;
            _cts = null;
        }

        // 1. Stop accepting new TCP connections first without aborting existing WebSockets.
        try { listenerToStop?.Stop(); } catch { }

        ClientSession[] activeSessions = [.. _sessions.Values];
        _sessions.Clear();

        // 2. Best-effort graceful passthrough_restore + CloseOutputAsync BEFORE cancelling ReceiveAsync's _cts,
        //    because cancelling ReceiveAsync immediately aborts ManagedWebSocket and tears down sockets.
        if (activeSessions.Length > 0)
        {
            Parallel.ForEach(activeSessions, s =>
            {
                try
                {
                    if (s.WebSocket.State == WebSocketState.Open && s.SendLock.Wait(200))
                    {
                        try
                        {
                            if (s.WebSocket.State == WebSocketState.Open)
                            {
                                var opCts = new CancellationTokenSource(250);
                                Task sendTask = s.WebSocket.SendAsync(
                                    PassthroughRestorePayload,
                                    WebSocketMessageType.Text,
                                    endOfMessage: true,
                                    opCts.Token);
                                if (sendTask.Wait(250) && sendTask.IsCompletedSuccessfully)
                                {
                                    opCts.Dispose();
                                    var closeCts = new CancellationTokenSource(200);
                                    Task closeTask = s.WebSocket.CloseOutputAsync(
                                        WebSocketCloseStatus.NormalClosure,
                                        "Server closing",
                                        closeCts.Token);
                                    if (!closeTask.Wait(200))
                                    {
                                        try { closeCts.Cancel(); } catch { }
                                        try { s.WebSocket.Abort(); } catch { }
                                    }
                                    else
                                    {
                                        closeCts.Dispose();
                                    }
                                }
                                else
                                {
                                    try { opCts.Cancel(); } catch { }
                                    try { s.WebSocket.Abort(); } catch { }
                                    if (sendTask.Wait(50))
                                    {
                                        opCts.Dispose();
                                    }
                                }
                            }
                        }
                        finally
                        {
                            try { s.SendLock.Release(); } catch { }
                        }
                    }
                }
                catch
                {
                    // Ignore best-effort shutdown restore.
                }
            });
        }

        // 3. Now cancel background accept/receive loops and dispose underlying sockets.
        try { ctsToCancel?.Cancel(); } catch { }

        foreach (ClientSession s in activeSessions)
        {
            try { s.WebSocket.Dispose(); } catch { }
            try { s.TcpClient.Dispose(); } catch { }
        }

        ctsToCancel?.Dispose();
    }
}
