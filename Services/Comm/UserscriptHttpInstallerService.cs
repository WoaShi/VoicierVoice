using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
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
    private const int MaxConcurrentClients = 16;
    private const int MaxRequestHeaderBytes = 16 * 1024;

    private readonly object _lock = new();
    private readonly byte[] _scriptBytes;

    private TcpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _acceptLoopTask;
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
                    _listener = listener;
                    _port = boundPort;
                    _cts = cts;
                    _acceptLoopTask = Task.Run(() => AcceptLoopAsync(listener, cts.Token));
                }
                catch
                {
                    try { listener.Stop(); } catch { }
                    throw;
                }
            }

            return $"http://127.0.0.1:{_port}/{ScriptFileName}";
        }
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

    private async Task AcceptLoopAsync(TcpListener listener, CancellationToken cancellationToken)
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
                _ = Task.Run(() => HandleClientAsync(accepted, cancellationToken), CancellationToken.None);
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

    private async Task HandleClientAsync(TcpClient client, CancellationToken cancellationToken)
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

                    if (requestBuf.AsSpan(0, totalRead).IndexOf("\r\n\r\n"u8) >= 0)
                    {
                        break;
                    }
                }

                if (totalRead <= 0)
                {
                    return;
                }

                string requestText = Encoding.ASCII.GetString(requestBuf, 0, totalRead);
                int lineEnd = requestText.IndexOf("\r\n", StringComparison.Ordinal);
                string requestLine = lineEnd > 0 ? requestText[..lineEnd] : requestText;
                string[] parts = requestLine.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                string method = parts.Length > 0 ? parts[0].ToUpperInvariant() : "GET";
                string rawTarget = parts.Length > 1 ? parts[1] : "/";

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

                if (path.EndsWith(".user.js", StringComparison.OrdinalIgnoreCase) ||
                    path.EndsWith(".meta.js", StringComparison.OrdinalIgnoreCase) ||
                    path == "/")
                {
                    string headers =
                        "HTTP/1.1 200 OK\r\n" +
                        "Content-Type: text/javascript; charset=utf-8\r\n" +
                        $"Content-Length: {_scriptBytes.Length}\r\n" +
                        "Cache-Control: no-store, no-cache, must-revalidate\r\n" +
                        "X-Content-Type-Options: nosniff\r\n" +
                        "Connection: close\r\n\r\n";

                    byte[] headerBytes = Encoding.ASCII.GetBytes(headers);
                    await stream.WriteAsync(headerBytes, token).ConfigureAwait(false);
                    if (method == "GET")
                    {
                        await stream.WriteAsync(_scriptBytes, token).ConfigureAwait(false);
                        if (path.EndsWith(".user.js", StringComparison.OrdinalIgnoreCase))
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

            try { _cts?.Cancel(); } catch { }
            try { _listener?.Stop(); } catch { }
            _listener = null;
            _cts?.Dispose();
            _cts = null;
        }
    }
}
