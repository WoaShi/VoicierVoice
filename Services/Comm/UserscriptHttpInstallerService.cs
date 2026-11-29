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

    private readonly object _lock = new();
    private readonly byte[] _scriptBytes;

    private TcpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _acceptLoopTask;
    private int _port;
    private bool _disposed;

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
                _listener = new TcpListener(IPAddress.Loopback, 0);
                _listener.Start();
                _port = ((IPEndPoint)_listener.LocalEndpoint).Port;
                _cts = new CancellationTokenSource();
                _acceptLoopTask = Task.Run(() => AcceptLoopAsync(_listener, _cts.Token));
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

        try
        {
            if (!string.IsNullOrWhiteSpace(browserExecutablePath) && File.Exists(browserExecutablePath))
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = browserExecutablePath,
                    Arguments = $"\"{url}\"",
                    UseShellExecute = false
                });
                return true;
            }

            Process.Start(new ProcessStartInfo
            {
                FileName = url,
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
                _ = Task.Run(() => HandleClientAsync(client, cancellationToken), CancellationToken.None);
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
        using (client)
        {
            client.ReceiveTimeout = 5000;
            client.SendTimeout = 5000;

            using NetworkStream stream = client.GetStream();
            var requestBuf = new byte[4096];
            int totalRead = 0;

            while (totalRead < requestBuf.Length)
            {
                int read = await stream.ReadAsync(
                    requestBuf.AsMemory(totalRead, requestBuf.Length - totalRead),
                    cancellationToken).ConfigureAwait(false);
                if (read <= 0)
                {
                    break;
                }
                totalRead += read;

                if (Encoding.ASCII.GetString(requestBuf, 0, totalRead).Contains("\r\n\r\n", StringComparison.Ordinal))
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

            if (method == "OPTIONS")
            {
                byte[] preflight = Encoding.ASCII.GetBytes(
                    "HTTP/1.1 204 No Content\r\n" +
                    "Access-Control-Allow-Origin: *\r\n" +
                    "Access-Control-Allow-Methods: GET, HEAD, OPTIONS\r\n" +
                    "Connection: close\r\n\r\n");
                await stream.WriteAsync(preflight, cancellationToken).ConfigureAwait(false);
                await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
                return;
            }

            if ((method == "GET" || method == "HEAD") &&
                (path.EndsWith(".user.js", StringComparison.OrdinalIgnoreCase) ||
                 path.EndsWith(".meta.js", StringComparison.OrdinalIgnoreCase) ||
                 path == "/"))
            {
                string headers =
                    "HTTP/1.1 200 OK\r\n" +
                    "Content-Type: text/javascript; charset=utf-8\r\n" +
                    $"Content-Length: {_scriptBytes.Length}\r\n" +
                    "Cache-Control: no-store, no-cache, must-revalidate\r\n" +
                    "Access-Control-Allow-Origin: *\r\n" +
                    "Connection: close\r\n\r\n";

                byte[] headerBytes = Encoding.ASCII.GetBytes(headers);
                await stream.WriteAsync(headerBytes, cancellationToken).ConfigureAwait(false);
                if (method == "GET")
                {
                    await stream.WriteAsync(_scriptBytes, cancellationToken).ConfigureAwait(false);
                    ScriptServed?.Invoke(this, EventArgs.Empty);
                }
                await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
                return;
            }

            byte[] notFound = Encoding.ASCII.GetBytes(
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            await stream.WriteAsync(notFound, cancellationToken).ConfigureAwait(false);
            await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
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
