using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;

namespace VoiceLockStudio.Services.Comm;

/// <summary>
/// Ephemeral in-process local HTTP server backed by <see cref="TcpListener"/> (zero admin privileges required)
/// that serves the bundled <c>voiciervoice-comm.user.js</c> userscript on <c>http://127.0.0.1:&lt;random-port&gt;/voiciervoice-comm.user.js</c>
/// so Tampermonkey automatically intercepts navigation and opens its installation UI.
/// </summary>
public sealed class UserscriptHttpInstallerService : IDisposable
{
    public const string ScriptFileName = "voiciervoice-comm.user.js";
    private const string MetaScriptFileName = "voiciervoice-comm.meta.js";
    private const int MaxConcurrentClients = 16;
    private const int MaxRequestHeaderBytes = 16 * 1024;
    private static readonly TimeSpan IdleShutdownTimeout = TimeSpan.FromMinutes(5);

    private readonly object _lock = new();
    private readonly byte[] _scriptBytes;

    private TcpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _acceptLoopTask;
    private Timer? _idleShutdownTimer;
    private string _sessionNonce = string.Empty;
    private int _port;
    private int _activeClients;
    private volatile bool _disposed;

    public UserscriptHttpInstallerService()
    {
        _scriptBytes = LoadBundledScriptUtf8Bytes();
    }

    public int Port => _port;

    public event EventHandler? ScriptServed;

    public string EnsureStartedAndGetScriptUrl()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_listener is null)
            {
                var listener = new TcpListener(IPAddress.Loopback, 0);
                try
                {
                    listener.Start();
                    int boundPort = ((IPEndPoint)listener.LocalEndpoint).Port;
                    var cts = new CancellationTokenSource();
                    string nonce = Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(16));
                    _listener = listener;
                    _port = boundPort;
                    _sessionNonce = nonce;
                    _cts = cts;
                    _acceptLoopTask = Task.Run(() => AcceptLoopAsync(listener, boundPort, nonce, cts.Token));
                    _idleShutdownTimer ??= new Timer(OnIdleShutdownTimer, null, Timeout.InfiniteTimeSpan, Timeout.InfiniteTimeSpan);
                }
                catch
                {
                    try { listener.Stop(); } catch { }
                    throw;
                }
            }

            ResetIdleTimerLocked();
            return $"http://127.0.0.1:{_port}/{_sessionNonce}/{ScriptFileName}";
        }
    }

    private void ResetIdleTimerLocked()
    {
        if (!_disposed && _listener is not null && _idleShutdownTimer is not null)
        {
            try { _idleShutdownTimer.Change(IdleShutdownTimeout, Timeout.InfiniteTimeSpan); } catch { }
        }
    }

    private void OnIdleShutdownTimer(object? state)
    {
        StopListener();
    }

    private void StopListener()
    {
        TcpListener? listener;
        CancellationTokenSource? cts;
        lock (_lock)
        {
            listener = _listener;
            cts = _cts;
            _listener = null;
            _cts = null;
            _port = 0;
            _sessionNonce = string.Empty;
            try { _idleShutdownTimer?.Change(Timeout.InfiniteTimeSpan, Timeout.InfiniteTimeSpan); } catch { }
        }

        try { cts?.Cancel(); } catch { }
        try { listener?.Stop(); } catch { }
        try { cts?.Dispose(); } catch { }
    }

    public static bool LaunchUrlInBrowser(string? browserExecutablePath, string url)
    {
        if (string.IsNullOrWhiteSpace(url))
        {
            return false;
        }

        string trimmedUrl = url.Trim();
        if (!Uri.TryCreate(trimmedUrl, UriKind.Absolute, out Uri? parsed) ||
            (!string.Equals(parsed.Scheme, Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) &&
             !string.Equals(parsed.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)))
        {
            return false;
        }

        try
        {
            if (!string.IsNullOrWhiteSpace(browserExecutablePath) && File.Exists(browserExecutablePath))
            {
                var psi = new ProcessStartInfo
                {
                    FileName = browserExecutablePath,
                    UseShellExecute = false
                };
                psi.ArgumentList.Add(trimmedUrl);
                using Process? _ = Process.Start(psi);
                return true;
            }

            using Process? __ = Process.Start(new ProcessStartInfo
            {
                FileName = trimmedUrl,
                UseShellExecute = true
            });
            return true;
        }
        catch
        {
            return false;
        }
    }

    private async Task AcceptLoopAsync(TcpListener listener, int boundPort, string expectedNonce, CancellationToken cancellationToken)
    {
        while (!cancellationToken.IsCancellationRequested)
        {
            TcpClient? client = null;
            try
            {
                client = await listener.AcceptTcpClientAsync(cancellationToken).ConfigureAwait(false);
                if (Interlocked.Increment(ref _activeClients) > MaxConcurrentClients)
                {
                    Interlocked.Decrement(ref _activeClients);
                    client.Dispose();
                    continue;
                }

                TcpClient accepted = client;
                client = null;
                _ = Task.Run(() => HandleClientAsync(accepted, boundPort, expectedNonce, cancellationToken), CancellationToken.None);
            }
            catch (OperationCanceledException)
            {
                client?.Dispose();
                break;
            }
            catch (ObjectDisposedException)
            {
                client?.Dispose();
                break;
            }
            catch
            {
                client?.Dispose();
                if (cancellationToken.IsCancellationRequested)
                {
                    break;
                }
            }
        }
    }

    private static bool IsAllowedHostHeader(string? hostHeader, int boundPort)
    {
        if (string.IsNullOrWhiteSpace(hostHeader) || boundPort <= 0)
        {
            return false;
        }

        string trimmed = hostHeader.Trim();
        return string.Equals(trimmed, $"127.0.0.1:{boundPort}", StringComparison.OrdinalIgnoreCase) ||
               string.Equals(trimmed, $"localhost:{boundPort}", StringComparison.OrdinalIgnoreCase);
    }

    private async Task HandleClientAsync(TcpClient client, int boundPort, string expectedNonce, CancellationToken cancellationToken)
    {
        try
        {
            using (client)
            {
                using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                timeoutCts.CancelAfter(TimeSpan.FromSeconds(5));
                CancellationToken token = timeoutCts.Token;

                using NetworkStream stream = client.GetStream();
                var requestBuf = new byte[MaxRequestHeaderBytes];
                int totalRead = 0;
                int headerEnd = -1;

                while (totalRead < requestBuf.Length)
                {
                    int read = await stream.ReadAsync(
                        requestBuf.AsMemory(totalRead, requestBuf.Length - totalRead),
                        token).ConfigureAwait(false);
                    if (read <= 0)
                    {
                        break;
                    }
                    totalRead += read;

                    headerEnd = requestBuf.AsSpan(0, totalRead).IndexOf("\r\n\r\n"u8);
                    if (headerEnd >= 0)
                    {
                        break;
                    }
                }

                if (totalRead <= 0)
                {
                    return;
                }

                if (headerEnd < 0)
                {
                    byte[] tooLarge = "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"u8.ToArray();
                    await stream.WriteAsync(tooLarge, token).ConfigureAwait(false);
                    await stream.FlushAsync(token).ConfigureAwait(false);
                    return;
                }

                string requestText = Encoding.ASCII.GetString(requestBuf, 0, headerEnd);
                string[] lines = requestText.Split("\r\n", StringSplitOptions.RemoveEmptyEntries);
                if (lines.Length == 0)
                {
                    return;
                }

                string[] parts = lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                string method = parts.Length > 0 ? parts[0].ToUpperInvariant() : string.Empty;
                string rawTarget = parts.Length > 1 ? parts[1] : string.Empty;

                string? hostHeader = null;
                bool sawHost = false;
                bool duplicateHost = false;
                for (int i = 1; i < lines.Length; i++)
                {
                    int colon = lines[i].IndexOf(':');
                    if (colon <= 0)
                    {
                        continue;
                    }
                    string name = lines[i][..colon].Trim();
                    if (name.Equals("Host", StringComparison.OrdinalIgnoreCase))
                    {
                        if (sawHost) duplicateHost = true;
                        sawHost = true;
                        hostHeader = lines[i][(colon + 1)..].Trim();
                    }
                }

                if (duplicateHost || !IsAllowedHostHeader(hostHeader, boundPort))
                {
                    byte[] forbidden = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"u8.ToArray();
                    await stream.WriteAsync(forbidden, token).ConfigureAwait(false);
                    await stream.FlushAsync(token).ConfigureAwait(false);
                    return;
                }

                int queryIdx = rawTarget.IndexOf('?');
                string path = queryIdx >= 0 ? rawTarget[..queryIdx] : rawTarget;

                if (method != "GET" && method != "HEAD")
                {
                    byte[] notAllowed = Encoding.ASCII.GetBytes(
                        "HTTP/1.1 405 Method Not Allowed\r\nAllow: GET, HEAD\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    await stream.WriteAsync(notAllowed, token).ConfigureAwait(false);
                    await stream.FlushAsync(token).ConfigureAwait(false);
                    return;
                }

                string expectedScriptPath = $"/{expectedNonce}/{ScriptFileName}";
                string expectedMetaPath = $"/{expectedNonce}/{MetaScriptFileName}";
                bool isScriptPath = string.Equals(path, expectedScriptPath, StringComparison.OrdinalIgnoreCase);
                bool isMetaPath = string.Equals(path, expectedMetaPath, StringComparison.OrdinalIgnoreCase);

                if (isScriptPath || isMetaPath)
                {
                    lock (_lock)
                    {
                        ResetIdleTimerLocked();
                    }

                    string headers =
                        "HTTP/1.1 200 OK\r\n" +
                        "Content-Type: text/javascript; charset=utf-8\r\n" +
                        $"Content-Length: {_scriptBytes.Length}\r\n" +
                        "Cache-Control: no-store, no-cache, must-revalidate\r\n" +
                        "X-Content-Type-Options: nosniff\r\n" +
                        "Cross-Origin-Resource-Policy: same-origin\r\n" +
                        "Connection: close\r\n\r\n";

                    byte[] headerBytes = Encoding.ASCII.GetBytes(headers);
                    await stream.WriteAsync(headerBytes, token).ConfigureAwait(false);
                    if (method == "GET")
                    {
                        await stream.WriteAsync(_scriptBytes, token).ConfigureAwait(false);
                        if (isScriptPath)
                        {
                            ScriptServed?.Invoke(this, EventArgs.Empty);
                        }
                    }
                    await stream.FlushAsync(token).ConfigureAwait(false);
                    return;
                }

                byte[] notFound = Encoding.ASCII.GetBytes(
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                await stream.WriteAsync(notFound, token).ConfigureAwait(false);
                await stream.FlushAsync(token).ConfigureAwait(false);
            }
        }
        catch
        {
            // Ignore transient client timeouts or disconnects.
        }
        finally
        {
            Interlocked.Decrement(ref _activeClients);
        }
    }

    private static byte[] LoadBundledScriptUtf8Bytes()
    {
        Assembly asm = typeof(UserscriptHttpInstallerService).Assembly;
        string? resName = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith(ScriptFileName, StringComparison.OrdinalIgnoreCase));
        if (resName is not null)
        {
            using Stream? s = asm.GetManifestResourceStream(resName);
            if (s is not null)
            {
                using var ms = new MemoryStream();
                s.CopyTo(ms);
                return ms.ToArray();
            }
        }

        string diskFallback = Path.Combine(AppContext.BaseDirectory, "Assets", "Userscripts", ScriptFileName);
        if (File.Exists(diskFallback))
        {
            return File.ReadAllBytes(diskFallback);
        }

        throw new FileNotFoundException($"Bundled userscript '{ScriptFileName}' not found.");
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;

            try { _idleShutdownTimer?.Dispose(); } catch { }
            _idleShutdownTimer = null;
            try { _cts?.Cancel(); } catch { }
            try { _listener?.Stop(); } catch { }
            _listener = null;
            _cts?.Dispose();
            _cts = null;
        }
    }
}
