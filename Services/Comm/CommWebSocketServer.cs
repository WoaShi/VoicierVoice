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

/// <summary>
/// Loopback WebSocket server backed by <see cref="TcpListener"/> + <see cref="WebSocket.CreateFromStream"/>
/// (requiring no Windows HTTP URL ACL or administrator privileges) receiving isolated WebRTC PCM frames
/// and DOM participant state from the Tampermonkey userscript.
/// </summary>
public sealed class CommWebSocketServer : IDisposable
{
    public const int DefaultPort = 41957;
    private const uint AudioMagicVva1 = 0x31415656; // Little-endian "VVA1" ('V','V','A','1')
    private const string WebSocketGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

    private sealed class ClientSession
    {
        public required Guid Id { get; init; }
        public required TcpClient TcpClient { get; init; }
        public required WebSocket WebSocket { get; init; }
        public VoiceCommPlatform Platform { get; set; } = VoiceCommPlatform.Oopz;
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
    private bool _disposed;

    public CommWebSocketServer(int port = DefaultPort)
    {
        _requestedPort = port;
    }

    public int BoundPort => _boundPort;
    public bool IsRunning => _listener is not null && !_disposed;

    public event EventHandler<(Guid SessionId, VoiceCommPlatform Platform, string TabTitle)>? ClientHelloReceived;
    public event EventHandler<Guid>? ClientDisconnected;
    public event EventHandler<CommStateMessage>? StateReceived;
    public event EventHandler<CommAudioPacket>? AudioFrameReceived;

    public bool TrySendFocusTab(VoiceCommPlatform platform)
    {
        byte[] payload = Encoding.UTF8.GetBytes("{\"type\":\"focus_tab\"}");
        bool sent = false;
        foreach (ClientSession s in _sessions.Values)
        {
            if (s.HasPlatform && s.Platform == platform && s.WebSocket.State == WebSocketState.Open)
            {
                try
                {
                    _ = s.WebSocket.SendAsync(payload, WebSocketMessageType.Text, endOfMessage: true, CancellationToken.None);
                    sent = true;
                }
                catch
                {
                    // Ignore transient send failures.
                }
            }
        }
        return sent;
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
                tcp.NoDelay = true;
                _ = Task.Run(() => HandleConnectionAsync(tcp, cancellationToken), CancellationToken.None);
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

        try
        {
            using (tcp)
            {
                using NetworkStream stream = tcp.GetStream();
                string? secWebSocketKey = await TryPerformHandshakeAsync(stream, cancellationToken).ConfigureAwait(false);
                if (string.IsNullOrEmpty(secWebSocketKey))
                {
                    return;
                }

                ws = WebSocket.CreateFromStream(
                    stream,
                    isServer: true,
                    subProtocol: null,
                    keepAliveInterval: TimeSpan.FromSeconds(15));

                var session = new ClientSession
                {
                    Id = sessionId,
                    TcpClient = tcp,
                    WebSocket = ws
                };
                _sessions[sessionId] = session;

                await ReceiveLoopAsync(session, cancellationToken).ConfigureAwait(false);
            }
        }
        catch
        {
            // Connection closed or reset by browser tab.
        }
        finally
        {
            _sessions.TryRemove(sessionId, out _);
            ws?.Dispose();
            ClientDisconnected?.Invoke(this, sessionId);
        }
    }

    private static async Task<string?> TryPerformHandshakeAsync(NetworkStream stream, CancellationToken cancellationToken)
    {
        byte[] buf = new byte[8192];
        int total = 0;

        while (total < buf.Length)
        {
            int read = await stream.ReadAsync(buf.AsMemory(total, buf.Length - total), cancellationToken).ConfigureAwait(false);
            if (read <= 0)
            {
                return null;
            }
            total += read;

            if (Encoding.ASCII.GetString(buf, 0, total).Contains("\r\n\r\n", StringComparison.Ordinal))
            {
                break;
            }
        }

        string req = Encoding.ASCII.GetString(buf, 0, total);
        string[] lines = req.Split("\r\n", StringSplitOptions.RemoveEmptyEntries);
        string? wsKey = null;
        bool isUpgrade = false;

        foreach (string line in lines)
        {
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
            else if (name.Equals("Sec-WebSocket-Key", StringComparison.OrdinalIgnoreCase))
            {
                wsKey = value;
            }
        }

        if (!isUpgrade || string.IsNullOrWhiteSpace(wsKey))
        {
            byte[] badReq = Encoding.ASCII.GetBytes("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
            await stream.WriteAsync(badReq, cancellationToken).ConfigureAwait(false);
            await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
            return null;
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
        await stream.WriteAsync(respBytes, cancellationToken).ConfigureAwait(false);
        await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
        return wsKey;
    }

    private async Task ReceiveLoopAsync(ClientSession session, CancellationToken cancellationToken)
    {
        byte[] chunk = new byte[64 * 1024];
        using var messageStream = new MemoryStream(64 * 1024);

        while (!cancellationToken.IsCancellationRequested && session.WebSocket.State == WebSocketState.Open)
        {
            ValueWebSocketReceiveResult result = await session.WebSocket
                .ReceiveAsync(chunk.AsMemory(), cancellationToken)
                .ConfigureAwait(false);

            if (result.MessageType == WebSocketMessageType.Close)
            {
                try
                {
                    await session.WebSocket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "Bye", CancellationToken.None)
                        .ConfigureAwait(false);
                }
                catch
                {
                    // Ignore close handshake errors.
                }
                break;
            }

            if (result.Count > 0)
            {
                messageStream.Write(chunk, 0, result.Count);
            }

            if (!result.EndOfMessage)
            {
                if (messageStream.Length > 2 * 1024 * 1024)
                {
                    messageStream.SetLength(0);
                }
                continue;
            }

            ReadOnlySpan<byte> payload = messageStream.GetBuffer().AsSpan(0, (int)messageStream.Length);
            if (result.MessageType == WebSocketMessageType.Binary)
            {
                HandleBinaryAudio(session, payload);
            }
            else if (result.MessageType == WebSocketMessageType.Text)
            {
                HandleTextControl(session, payload);
            }

            messageStream.SetLength(0);
        }
    }

    private void HandleBinaryAudio(ClientSession session, ReadOnlySpan<byte> payload)
    {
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
        if (trackSlot == 0 || channels == 0 || sampleRate is < 8000 or > 192000)
        {
            return;
        }

        ReadOnlySpan<byte> floatBytes = payload.Slice(12);
        int sampleCount = floatBytes.Length / sizeof(float);
        if (sampleCount <= 0)
        {
            return;
        }

        float[] samples = new float[sampleCount];
        MemoryMarshal.Cast<byte, float>(floatBytes.Slice(0, sampleCount * sizeof(float))).CopyTo(samples);
        AudioFrameReceived?.Invoke(this, new CommAudioPacket(session.Id, session.Platform, trackSlot, sampleRate, samples));
    }

    private void HandleTextControl(ClientSession session, ReadOnlySpan<byte> payload)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(Encoding.UTF8.GetString(payload));
            JsonElement root = doc.RootElement;
            string? msgType = root.TryGetProperty("type", out JsonElement typeEl) ? typeEl.GetString() : null;
            string? platformStr = root.TryGetProperty("platform", out JsonElement platEl) ? platEl.GetString() : null;

            if (VoiceCommPlatformExtensions.TryParseProtocolKey(platformStr, out VoiceCommPlatform platform))
            {
                session.Platform = platform;
                session.HasPlatform = true;
            }

            string? titleStr = root.TryGetProperty("title", out JsonElement titleEl) ? titleEl.GetString() : null;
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
                return;
            }

            if (string.Equals(msgType, "state", StringComparison.OrdinalIgnoreCase) && session.HasPlatform)
            {
                bool inVoiceChannel = root.TryGetProperty("inVoiceChannel", out JsonElement ivc) && ivc.GetBoolean();
                string channelName = root.TryGetProperty("channelName", out JsonElement chEl) ? (chEl.GetString() ?? string.Empty) : string.Empty;
                string selfName = root.TryGetProperty("selfName", out JsonElement selfEl) ? (selfEl.GetString() ?? string.Empty) : string.Empty;

                var tracks = new List<CommTrackDto>();
                if (root.TryGetProperty("tracks", out JsonElement tracksEl) && tracksEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement t in tracksEl.EnumerateArray())
                    {
                        ushort slot = t.TryGetProperty("trackSlot", out JsonElement slotEl) ? (ushort)slotEl.GetInt32() : (ushort)0;
                        string trackId = t.TryGetProperty("trackId", out JsonElement tidEl) ? (tidEl.GetString() ?? string.Empty) : string.Empty;
                        int sr = t.TryGetProperty("sampleRate", out JsonElement srEl) ? srEl.GetInt32() : 48000;
                        string spId = t.TryGetProperty("speakerId", out JsonElement spIdEl) ? (spIdEl.GetString() ?? trackId) : trackId;
                        string name = t.TryGetProperty("displayName", out JsonElement nameEl) ? (nameEl.GetString() ?? "Speaker") : "Speaker";
                        string avatar = t.TryGetProperty("avatarUrl", out JsonElement avEl) ? (avEl.GetString() ?? string.Empty) : string.Empty;
                        bool speaking = t.TryGetProperty("isSpeaking", out JsonElement spkEl) && spkEl.GetBoolean();

                        if (slot > 0 && !string.IsNullOrEmpty(trackId))
                        {
                            tracks.Add(new CommTrackDto(slot, trackId, sr, spId, name, avatar, speaking));
                        }
                    }
                }

                var participants = new List<CommParticipantDto>();
                if (root.TryGetProperty("participants", out JsonElement partEl) && partEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement p in partEl.EnumerateArray())
                    {
                        string id = p.TryGetProperty("id", out JsonElement idEl) ? (idEl.GetString() ?? string.Empty) : string.Empty;
                        string name = p.TryGetProperty("name", out JsonElement pNameEl) ? (pNameEl.GetString() ?? string.Empty) : string.Empty;
                        string avatar = p.TryGetProperty("avatarUrl", out JsonElement pAvEl) ? (pAvEl.GetString() ?? string.Empty) : string.Empty;
                        bool isSelf = p.TryGetProperty("isSelf", out JsonElement pSelfEl) && pSelfEl.GetBoolean();
                        bool isSpeaking = p.TryGetProperty("isSpeaking", out JsonElement pSpkEl) && pSpkEl.GetBoolean();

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
    }

    public void Dispose()
    {
        lock (_lifecycleLock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
        }

        byte[] restoreBytes = Encoding.UTF8.GetBytes("{\"type\":\"passthrough_restore\",\"enabled\":true}");
        foreach (ClientSession s in _sessions.Values)
        {
            try
            {
                if (s.WebSocket.State == WebSocketState.Open)
                {
                    s.WebSocket.SendAsync(restoreBytes, WebSocketMessageType.Text, endOfMessage: true, CancellationToken.None)
                        .Wait(250);
                    s.WebSocket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "Server closing", CancellationToken.None)
                        .Wait(250);
                }
            }
            catch
            {
                // Ignore best-effort shutdown restore.
            }

            try { s.WebSocket.Dispose(); } catch { }
            try { s.TcpClient.Dispose(); } catch { }
        }
        _sessions.Clear();

        try { _cts?.Cancel(); } catch { }
        try { _listener?.Stop(); } catch { }
        _listener = null;
        _cts?.Dispose();
        _cts = null;
    }
}
