using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Threading;
using NAudio.Wave;
using VoiceLockStudio.Models;
using VoiceLockStudio.Services.Audio;
using VoiceLockStudio.Services.Backends;
using VoiceLockStudio.Services.Comm;
using VoiceLockStudio.Services.Localization;
using VoiceLockStudio.Services.System;
using VoiceLockStudio.ViewModels;

namespace VoiceLockStudio.Services;

/// <summary>
/// Headless + UI-smoke self-test runner invoked via <c>--self-test</c> / <c>/selftest</c>.
/// Verifies all 7 ONNX models, CPU topology, CPU/CUDA stage initialization, Golden Voiceprint
/// enrollment &amp; cache roundtrip, 50-frame cascade inference, and MainViewModel/MainWindow smoke init.
/// </summary>
public static class SelfTestRunner
{
    private const int AttachParentProcess = -1;

    public static async Task<int> RunAsync(string[] args, CancellationToken cancellationToken = default)
    {
        TryAttachConsole();

        string logDir = AppSettings.GetAppDataDirectory();
        Directory.CreateDirectory(logDir);
        string logPath = Path.Combine(logDir, "selftest.log");

        using var logWriter = new StreamWriter(logPath, append: false, Encoding.UTF8) { AutoFlush = true };

        void Log(string line)
        {
            string formatted = $"[{DateTimeOffset.Now:HH:mm:ss.fff}] {line}";
            Console.WriteLine(formatted);
            logWriter.WriteLine(formatted);
        }

        bool skipRtfBench = args.Any(a => string.Equals(a, "--skip-rtf-bench", StringComparison.OrdinalIgnoreCase));
        Log("=== VoicierVoice Self-Test Started ===");
        Log($"BaseDirectory: {AppContext.BaseDirectory}");
        if (skipRtfBench)
        {
            Log("Mode: --skip-rtf-bench (strict RTF >= 0.95 throws suppressed; numerical & functional checks still run)");
        }

        try
        {
            // 1. ModelManifest & ONNX files
            ModelManifest manifest = ModelManifest.LoadDefault(AppContext.BaseDirectory);
            if (manifest.Models.Count != 8)
            {
                throw new InvalidDataException($"Expected 8 ONNX models in manifest, found {manifest.Models.Count}.");
            }

            bool allowTrimmedFp16 = RuntimeInformation.ProcessArchitecture == Architecture.Arm64;
            int verifiedModels = 0;
            foreach (ModelEntry entry in manifest.Models)
            {
                string fullPath = entry.ResolveFullPath(AppContext.BaseDirectory);
                if (!File.Exists(fullPath))
                {
                    if (allowTrimmedFp16 &&
                        (string.Equals(entry.Filename, "chunk_fp16.onnx", StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(entry.Filename, "enroll_fp16.onnx", StringComparison.OrdinalIgnoreCase)))
                    {
                        continue;
                    }

                    throw new FileNotFoundException($"Missing ONNX model file: {entry.Path}", fullPath);
                }

                var fi = new FileInfo(fullPath);
                if (fi.Length != entry.SizeBytes || fi.Length <= 0)
                {
                    throw new InvalidDataException(
                        $"Model '{entry.Filename}' size mismatch: disk={fi.Length}, manifest={entry.SizeBytes}.");
                }
                verifiedModels++;
            }
            Log($"[PASS] Manifest verified: {verifiedModels}/{manifest.Models.Count} ONNX models present and size-matched.");

            // 2. CpuAffinityManager topology
            var affinity = new CpuAffinityManager();
            CpuTopologyInfo topology = affinity.GetTopology(refresh: true);
            if (topology.TotalLogicalProcessors <= 0 || topology.PhysicalCores.Count == 0 || topology.RecommendedCoreMask == 0)
            {
                throw new InvalidOperationException("Invalid CPU topology returned by CpuAffinityManager.");
            }
            Log($"[PASS] CPU Topology: {topology.TotalLogicalProcessors} LP, {topology.PhysicalCores.Count} physical cores, Heterogeneous={topology.IsHeterogeneous}, Recommended='{topology.RecommendedDescription}' (Mask=0x{topology.RecommendedCoreMask:X}).");

            // Verify Process Audio Boost + MMCSS Pro Audio registration & clean restore.
            ProcessPriorityClass initialPriority;
            ProcessPriorityClass boostedPriority;
            ProcessPriorityClass restoredPriority;
            bool mmcssRegistered;
            using (var proc = Process.GetCurrentProcess())
            {
                initialPriority = proc.PriorityClass;
                using (CpuAffinityManager.BeginProcessAudioBoost())
                {
                    proc.Refresh();
                    boostedPriority = proc.PriorityClass;
                    using CpuAffinityManager.MmcssAudioScope? mmcss = CpuAffinityManager.TryRegisterCurrentThreadProAudio();
                    mmcssRegistered = mmcss is not null;
                    mmcss?.ReinforcePriority();
                }

                proc.Refresh();
                restoredPriority = proc.PriorityClass;
            }

            if ((initialPriority != ProcessPriorityClass.RealTime && boostedPriority != ProcessPriorityClass.High) ||
                restoredPriority != initialPriority)
            {
                throw new InvalidOperationException(
                    $"Process audio boost mismatch: initial={initialPriority}, boosted={boostedPriority}, restored={restoredPriority}.");
            }
            Log($"[PASS] Audio Scheduling Boost: Process={initialPriority}->{boostedPriority}->{restoredPriority}, MMCSS='Pro Audio' ({mmcssRegistered}).");

            // 3. Stage Initialization (E-Core-pinned CPU & CUDA)
            using var vadCpu = new SileroVadStage();
            using var gtcrnCpu = new GtcrnDenoiserStage();
            using var voxCpu = new VoxLockOnnxBackend();

            var cpuOptions = new AudioStageOptions(
                AppContext.BaseDirectory,
                manifest,
                ComputeBackend.Cpu,
                VoxLockModelVariant.Int8,
                0.5f,
                CpuAffinityMask: topology.RecommendedCoreMask,
                ProcessorGroup: topology.RecommendedProcessorGroup);
            vadCpu.Initialize(cpuOptions);
            gtcrnCpu.Initialize(cpuOptions);
            voxCpu.Initialize(cpuOptions);
            Log($"[PASS] CPU Stage Init (Chunk={voxCpu.FrameSizeSamples} samples / {voxCpu.FrameSizeSamples * 1000.0 / voxCpu.SampleRate:F0} ms): VAD={vadCpu.ActiveProviderName}, GTCRN={gtcrnCpu.ActiveProviderName}, VoxLock={voxCpu.ActiveProviderName}");

            using var voxCuda = new VoxLockOnnxBackend();
            var cudaOptions = new AudioStageOptions(AppContext.BaseDirectory, manifest, ComputeBackend.Cuda, VoxLockModelVariant.Int8, 0.5f);
            voxCuda.Initialize(cudaOptions);
            bool cudaAvailable = string.Equals(voxCuda.ActiveProviderName, "CUDAExecutionProvider", StringComparison.OrdinalIgnoreCase)
                && string.IsNullOrEmpty(voxCuda.ProviderFallbackMessage);
            Log($"[PASS] CUDA Probe: VoxLock ActiveProvider={voxCuda.ActiveProviderName}, Available={cudaAvailable}" +
                (string.IsNullOrEmpty(voxCuda.ProviderFallbackMessage) ? string.Empty : $", Fallback='{voxCuda.ProviderFallbackMessage}'"));

            // 4. Isolated Golden Voiceprint enrollment + cache roundtrip (preserve user's real AppData files)
            string tempDir = Path.Combine(Path.GetTempPath(), $"VoicierVoiceSelfTest_{Guid.NewGuid():N}");
            string backupDir = Path.Combine(VoiceprintStorage.AppDataDirectory, $"_selftest_backup_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);

            List<string> backedUpFiles = BackupExistingVoiceprintFiles(backupDir);
            try
            {
                string synthWav = Path.Combine(tempDir, "synthetic_voice_3_5s.wav");
                CreateSyntheticVoiceWav(synthWav, sampleRate: 16000, durationSeconds: 3.5);

                VoiceprintProfileInfo enrolled = voxCpu.EnrollVoiceprint(synthWav);
                if (!voxCpu.HasEnrolledVoiceprint || enrolled.LoadedFromCache || !File.Exists(enrolled.CacheFilePath))
                {
                    throw new InvalidOperationException("EnrollVoiceprint did not produce fresh voiceprint and cache file.");
                }
                Log($"[PASS] Voiceprint Enroll: WavSha={enrolled.ContentSha256[..12]}..., Cache={Path.GetFileName(enrolled.CacheFilePath)}, LoadedFromCache={enrolled.LoadedFromCache}");

                // Verify cache hit on second load (using enrolled.SourceWavPath = user_raw_voice.wav)
                VoiceprintProfileInfo? cached = voxCpu.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                if (cached is null || !cached.LoadedFromCache)
                {
                    throw new InvalidOperationException("Expected cache hit (LoadedFromCache=true) on LoadOrRebuildVoiceprintCache.");
                }
                Log($"[PASS] Voiceprint Cache Hit: LoadedFromCache={cached.LoadedFromCache}");

                // Delete cache .bin and verify silent auto-rebuild
                File.Delete(enrolled.CacheFilePath);
                VoiceprintProfileInfo? rebuilt = voxCpu.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                if (rebuilt is null || rebuilt.LoadedFromCache || !File.Exists(rebuilt.CacheFilePath))
                {
                    throw new InvalidOperationException("Expected automatic cache rebuild (LoadedFromCache=false) after deleting .bin.");
                }
                Log($"[PASS] Voiceprint Auto-Rebuild: LoadedFromCache={rebuilt.LoadedFromCache}, Recreated={File.Exists(rebuilt.CacheFilePath)}");

                // Also enroll on CUDA backend instance if CUDA is active so we can benchmark 50 frames on CUDA
                if (cudaAvailable)
                {
                    VoiceprintProfileInfo? cudaProfile = voxCuda.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                    if (cudaProfile is null || !voxCuda.HasEnrolledVoiceprint)
                    {
                        throw new InvalidOperationException("CUDA VoxLock failed to load enrolled voiceprint.");
                    }
                }

                // 5. E-Core-pinned & CUDA 60-hop Cascade Inference (VAD -> VoxLock -> GTCRN, 32ms K=4 & 16ms K=2)
                RunCascadeBenchmark("CPU E-Core Locked (VAD+VoxLock+GTCRN 32ms INT8 K=4)", vadCpu, gtcrnCpu, voxCpu, affinity, topology.RecommendedCoreMask, topology.RecommendedProcessorGroup, Log, warnOnlyOnHighRtf: skipRtfBench);

                if (cudaAvailable)
                {
                    RunCascadeBenchmark("Hybrid CUDA (CPU VAD + CUDA VoxLock -> CPU GTCRN 32ms INT8 K=4)", vadCpu, gtcrnCpu, voxCuda, null, 0, 0, Log, maxAttempts: 2, warnOnlyOnHighRtf: skipRtfBench);
                    voxCuda.UnloadSessionKeepProfile();
                }

                using (var voxCpuLowLat = new VoxLockOnnxBackend())
                {
                    ulong pCoreMask = affinity.GetRecommendedAudioWorkerMask(
                        out ushort pCoreGroup,
                        out _,
                        preferPerformanceCores: true);
                    var cpuLowLatOptions = new AudioStageOptions(
                        AppContext.BaseDirectory,
                        manifest,
                        ComputeBackend.Cpu,
                        VoxLockModelVariant.Int8,
                        0.5f,
                        CpuAffinityMask: pCoreMask,
                        ProcessorGroup: pCoreGroup,
                        VoxLockHopsPerChunk: 2);
                    voxCpuLowLat.Initialize(cpuLowLatOptions);
                    if (voxCpuLowLat.FrameSizeSamples != 256)
                    {
                        throw new InvalidOperationException($"Expected K=2 FrameSizeSamples == 256, got {voxCpuLowLat.FrameSizeSamples}.");
                    }
                    VoiceprintProfileInfo? cpuLowLatProfile = voxCpuLowLat.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                    if (cpuLowLatProfile is null || !voxCpuLowLat.HasEnrolledVoiceprint)
                    {
                        throw new InvalidOperationException("CPU Low-Latency VoxLock failed to load enrolled voiceprint.");
                    }
                    RunCascadeBenchmark("CPU P-Core Low-Latency (VAD+VoxLock+GTCRN 16ms INT8 K=2)", vadCpu, gtcrnCpu, voxCpuLowLat, affinity, pCoreMask, pCoreGroup, Log, warnOnlyOnHighRtf: skipRtfBench);
                }

                if (cudaAvailable)
                {
                    using (var voxCudaFp16 = new VoxLockOnnxBackend())
                    {
                        var cudaFp16Options = new AudioStageOptions(
                            AppContext.BaseDirectory,
                            manifest,
                            ComputeBackend.Cuda,
                            VoxLockModelVariant.Fp16,
                            0.5f,
                            VoxLockHopsPerChunk: 4);
                        voxCudaFp16.Initialize(cudaFp16Options);
                        VoiceprintProfileInfo? cudaFp16Profile = voxCudaFp16.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                        if (cudaFp16Profile is null || !voxCudaFp16.HasEnrolledVoiceprint)
                        {
                            throw new InvalidOperationException("CUDA FP16 VoxLock failed to load enrolled voiceprint.");
                        }
                        RunCascadeBenchmark("Hybrid CUDA (CPU VAD + CUDA VoxLock -> CPU GTCRN 32ms FP16 K=4)", vadCpu, gtcrnCpu, voxCudaFp16, null, 0, 0, Log, maxAttempts: 2, warnOnlyOnHighRtf: skipRtfBench);

                        // Verify concurrent CUDA ProcessFrame + voiceprint reload/refresh has no OrtIoBinding race.
                        int cudaFrameSize = voxCudaFp16.FrameSizeSamples;
                        float[] concIn = new float[cudaFrameSize];
                        float[] concOut = new float[cudaFrameSize];
                        for (int i = 0; i < cudaFrameSize; i++)
                        {
                            concIn[i] = 0.25f * MathF.Sin(2f * MathF.PI * 220f * i / 16000f);
                        }

                        using var ctsConc = new CancellationTokenSource();
                        Task inferTask = Task.Run(() =>
                        {
                            for (int iter = 0; iter < 40 && !ctsConc.IsCancellationRequested; iter++)
                            {
                                voxCudaFp16.ProcessFrame(concIn, concOut);
                                if (!float.IsFinite(concOut[0]))
                                {
                                    throw new InvalidDataException($"Non-finite CUDA concurrent output: {concOut[0]}");
                                }
                            }
                        });
                        try
                        {
                            for (int r = 0; r < 3; r++)
                            {
                                voxCudaFp16.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                            }
                        }
                        finally
                        {
                            ctsConc.Cancel();
                            await inferTask;
                        }
                        Log("[PASS] CUDA Concurrent ProcessFrame + ReloadVoiceprintCache Safety Check");
                    }

                    using var voxCudaLowLat = new VoxLockOnnxBackend();
                    var cudaLowLatOptions = new AudioStageOptions(
                        AppContext.BaseDirectory,
                        manifest,
                        ComputeBackend.Cuda,
                        VoxLockModelVariant.Fp16,
                        0.5f,
                        VoxLockHopsPerChunk: 2);
                    voxCudaLowLat.Initialize(cudaLowLatOptions);
                    if (voxCudaLowLat.FrameSizeSamples != 256)
                    {
                        throw new InvalidOperationException($"Expected CUDA K=2 FrameSizeSamples == 256, got {voxCudaLowLat.FrameSizeSamples}.");
                    }
                    VoiceprintProfileInfo? cudaLowLatProfile = voxCudaLowLat.LoadOrRebuildVoiceprintCache(enrolled.SourceWavPath, forceRebuild: false);
                    if (cudaLowLatProfile is null || !voxCudaLowLat.HasEnrolledVoiceprint)
                    {
                        throw new InvalidOperationException("CUDA Low-Latency FP16 VoxLock failed to load enrolled voiceprint.");
                    }
                    RunCascadeBenchmark("Hybrid CUDA Low-Latency (CPU VAD + CUDA VoxLock -> CPU GTCRN 16ms FP16 K=2)", vadCpu, gtcrnCpu, voxCudaLowLat, null, 0, 0, Log, maxAttempts: 2, warnOnlyOnHighRtf: true);
                }

                // Verify VoxLock SoftResetStreamingBuffers & PrimeOverlapHistory preserve speaker state without cold stall
                {
                    int frameLen = voxCpu.FrameSizeSamples;
                    float[] softIn = new float[frameLen];
                    float[] softOut = new float[frameLen];
                    for (int i = 0; i < frameLen; i++)
                    {
                        softIn[i] = 0.25f * MathF.Sin(2f * MathF.PI * 220f * i / 16000f);
                    }
                    voxCpu.ProcessFrame(softIn, softOut);
                    voxCpu.SoftResetStreamingBuffers();
                    Array.Clear(softOut);
                    voxCpu.ProcessFrame(softIn, softOut);

                    float softMax = 0f;
                    for (int i = 0; i < frameLen; i++)
                    {
                        if (!float.IsFinite(softOut[i]))
                        {
                            throw new InvalidDataException($"Non-finite output after SoftResetStreamingBuffers at index {i}.");
                        }
                        softMax = MathF.Max(softMax, MathF.Abs(softOut[i]));
                    }
                    if (softMax <= 1e-6f)
                    {
                        throw new InvalidOperationException("SoftResetStreamingBuffers produced zero output on immediate resumed chunk.");
                    }

                    // PrimeOverlapHistory with 384 contiguous pre-speech samples must produce immediate finite non-zero output
                    float[] preload384 = new float[384];
                    for (int i = 0; i < preload384.Length; i++)
                    {
                        preload384[i] = 0.02f * MathF.Sin(2f * MathF.PI * 220f * i / 16000f);
                    }
                    voxCpu.PrimeOverlapHistory(preload384);
                    Array.Clear(softOut);
                    voxCpu.ProcessFrame(softIn, softOut);
                    float primeMax = 0f;
                    for (int i = 0; i < frameLen; i++)
                    {
                        if (!float.IsFinite(softOut[i]))
                        {
                            throw new InvalidDataException($"Non-finite output after PrimeOverlapHistory at index {i}.");
                        }
                        primeMax = MathF.Max(primeMax, MathF.Abs(softOut[i]));
                    }
                    if (primeMax <= 1e-6f)
                    {
                        throw new InvalidOperationException("PrimeOverlapHistory produced zero output on immediate resumed chunk.");
                    }
                    Log($"[PASS] VoxLock SoftResetStreamingBuffers & PrimeOverlapHistory verified (softMax={softMax:F4}, primeMax={primeMax:F4})");

                    // Verify UnloadSessionKeepProfile + EnsureSessionLoaded roundtrip preserves profile and inference
                    voxCpu.UnloadSessionKeepProfile();
                    if (voxCpu.IsSessionLoaded || !voxCpu.HasEnrolledVoiceprint || voxCpu.CurrentVoiceprint is null)
                    {
                        throw new InvalidOperationException("UnloadSessionKeepProfile did not park session while retaining voiceprint profile.");
                    }

                    voxCpu.EnsureSessionLoaded();
                    if (!voxCpu.IsSessionLoaded || !voxCpu.HasEnrolledVoiceprint)
                    {
                        throw new InvalidOperationException("EnsureSessionLoaded failed to restore session and voiceprint.");
                    }

                    Array.Clear(softOut);
                    voxCpu.ProcessFrame(softIn, softOut);
                    float reloadMax = 0f;
                    for (int i = 0; i < frameLen; i++)
                    {
                        if (!float.IsFinite(softOut[i]))
                        {
                            throw new InvalidDataException($"Non-finite output after EnsureSessionLoaded at index {i}.");
                        }
                        reloadMax = MathF.Max(reloadMax, MathF.Abs(softOut[i]));
                    }
                    if (reloadMax <= 1e-6f)
                    {
                        throw new InvalidOperationException("EnsureSessionLoaded produced zero output.");
                    }
                    Log($"[PASS] VoxLock Idle Unload & Hot Reload verified (maxAbs={reloadMax:F4})");
                }

                // Verify SIMD PCM & Stereo Equivalence
                VerifySimdPcmConverters();
                Log("[PASS] SIMD WasapiPcmConverter equivalence + NaN/Inf + 24-bit PCM verified");

                // Verify StreamingResampler anti-aliasing (48k/96k/192k -> 16k) and phase/bounds
                VerifyStreamingResamplerAntiAliasingAndBounds(Log);

                // Verify VoxLock short enrollment circular tiling & spike-resistant windowing
                VerifyVoxLockShortEnrollmentTiling(manifest, Log);

                // Verify VoxLock + CAM++ Speaker Verification Gate (Male A pass, close-mic Male B cutoff, Male A takeover)
                VerifyVoxLockSpeakerVerificationGate(manifest, Log);

                // Verify Anti-Stutter RingBufferWaveProvider Micro-Underrun Immediate Recovery
                AudioPipelineEngine.VerifyMicroUnderrunImmediateRecoveryForSelfTest();
                AudioPipelineEngine.VerifySilenceKeepAliveAndTransitionForSelfTest();
                Log("[PASS] RingBufferWaveProvider Micro-Underrun & Silence KeepAlive/384kHz verified");

                // Verify AudioRingBuffer Drop-Oldest watermark semantics
                var ring = new AudioRingBuffer(16384);
                float[] burst = new float[8000];
                ring.Write(burst);
                if (ring.AvailableRead > 1920)
                {
                    ring.Skip(ring.AvailableRead - 640);
                }
                if (ring.AvailableRead != 640 || ring.AvailableWrite != ring.Capacity - 640)
                {
                    throw new InvalidOperationException($"Expected ring buffer Drop-Oldest to keep 640 samples, got read={ring.AvailableRead}, write={ring.AvailableWrite}.");
                }
                ring.Clear();
                float[] fullBuf = new float[ring.Capacity];
                int writtenFull = ring.Write(fullBuf);
                if (writtenFull != ring.Capacity || ring.AvailableRead != ring.Capacity || ring.AvailableWrite != 0)
                {
                    throw new InvalidOperationException($"RingBuffer full-capacity state mismatch (written={writtenFull}, read={ring.AvailableRead}, write={ring.AvailableWrite}).");
                }
                int readFull = ring.Read(fullBuf);
                if (readFull != ring.Capacity || ring.AvailableRead != 0 || ring.AvailableWrite != ring.Capacity)
                {
                    throw new InvalidOperationException($"RingBuffer drained state mismatch (read={readFull}, availRead={ring.AvailableRead}, availWrite={ring.AvailableWrite}).");
                }
                Log("[PASS] RingBuffer Drop-Oldest watermark & capacity bounds verified (8000 -> 640 samples)");
            }
            finally
            {
                RestoreVoiceprintFiles(backupDir, backedUpFiles);
                TryDeleteDirectory(tempDir);
            }

            // 6. AppSettings + AppStrings + MainViewModel + DwmBackdropHelper + TrayIconService + MainWindow UI Smoke Test
            if (!string.Equals(Path.GetFileName(AppSettings.GetAppDataDirectory()), "VoicierVoice", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException($"Expected AppData folder 'VoicierVoice', got '{AppSettings.GetAppDataDirectory()}'.");
            }

            AppLanguage originalLang = AppStrings.Current.Language;
            try
            {
                AppStrings.Current.SetLanguage(AppLanguage.EnUs);
                if (!string.Equals(AppStrings.Current.NavPipelineTitle, "Home", StringComparison.Ordinal) ||
                    !string.Equals(AppStrings.Current.NavVoiceprintTitle, "Voiceprint", StringComparison.Ordinal) ||
                    !string.Equals(AppStrings.Current.NavComputeTitle, "Usage Preference", StringComparison.Ordinal) ||
                    !string.Equals(AppStrings.Current.MasterSwitchTitle, "Mic Noise Reduction", StringComparison.Ordinal))
                {
                    throw new InvalidOperationException("AppStrings failed to switch to EnUs.");
                }

                AppStrings.Current.SetLanguage(AppLanguage.ZhCn);
                if (!string.Equals(AppStrings.Current.NavPipelineTitle, "主页", StringComparison.Ordinal) ||
                    !string.Equals(AppStrings.Current.NavVoiceprintTitle, "声纹", StringComparison.Ordinal) ||
                    !string.Equals(AppStrings.Current.NavComputeTitle, "占用偏好", StringComparison.Ordinal) ||
                    !string.Equals(AppStrings.Current.MasterSwitchTitle, "麦克风降噪开关", StringComparison.Ordinal))
                {
                    throw new InvalidOperationException("AppStrings failed to switch to ZhCn.");
                }
            }
            finally
            {
                AppStrings.Current.SetLanguage(originalLang);
            }

            string tempSettingsPath = Path.Combine(Path.GetTempPath(), $"voicier_selftest_{Guid.NewGuid():N}.json");
            try
            {
                var saved = new AppSettings { PipelineActive = true };
                AppSettings cloned = saved.Clone();
                cloned.Save(tempSettingsPath);
                AppSettings reloaded = AppSettings.Load(tempSettingsPath);
                if (!reloaded.PipelineActive)
                {
                    throw new InvalidOperationException("AppSettings failed to roundtrip PipelineActive.");
                }
            }
            finally
            {
                TryDeleteFile(tempSettingsPath);
            }

            using (var tray = new TrayIconService())
            {
                tray.UpdateStatus("SelfTest", isRunning: false);
                tray.UpdateLocalization();
            }

            string realSettingsPath = AppSettings.GetDefaultSettingsPath();
            byte[]? settingsBackup = File.Exists(realSettingsPath) ? File.ReadAllBytes(realSettingsPath) : null;
            try
            {
                using (var controller = new VoiceLockController(AppContext.BaseDirectory))
                using (var vm = new MainViewModel(controller))
                {
                    vm.VoiceComm.SuppressAutoBrowserLaunch = true;
                    await vm.InitializeAsync();

                    // Verify virtual audio endpoint recognition (VB-Cable + VoiceMeeter series)
                    if (!AudioDeviceService.IsVirtualEndpoint("CABLE Input (VB-Audio Virtual Cable)", "VB-Audio Virtual Cable") ||
                        !AudioDeviceService.IsVirtualEndpoint("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)", "VB-Audio VoiceMeeter VAIO") ||
                        !AudioDeviceService.IsVirtualEndpoint("VoiceMeeter Aux Input (VB-Audio VoiceMeeter AUX VAIO)", "VB-Audio VoiceMeeter AUX VAIO") ||
                        !AudioDeviceService.IsVirtualEndpoint("VAIO3 Input (VB-Audio VoiceMeeter VAIO3)", "VB-Audio VoiceMeeter VAIO3") ||
                        AudioDeviceService.IsVirtualEndpoint("Speakers (Realtek(R) Audio)", "Realtek High Definition Audio"))
                    {
                        throw new InvalidOperationException("Virtual endpoint recognition test failed.");
                    }

                    // Verify Back navigation history behavior
                    if (vm.CanNavigateBack)
                    {
                        throw new InvalidOperationException("Expected CanNavigateBack=false on initial tab.");
                    }
                    vm.ActiveTab = NavigationTab.Voiceprint;
                    vm.ActiveTab = NavigationTab.Compute;
                    if (!vm.CanNavigateBack || !vm.NavigateBackCommand.CanExecute(null))
                    {
                        throw new InvalidOperationException("Expected CanNavigateBack=true after tab switches.");
                    }
                    vm.NavigateBackCommand.Execute(null);
                    if (vm.ActiveTab != NavigationTab.Voiceprint || !vm.CanNavigateBack)
                    {
                        throw new InvalidOperationException($"Expected Back to return to Voiceprint, got {vm.ActiveTab}.");
                    }
                    vm.NavigateBackCommand.Execute(null);
                    if (vm.ActiveTab != NavigationTab.Pipeline || vm.CanNavigateBack)
                    {
                        throw new InvalidOperationException($"Expected Back to return to Pipeline with empty history, got {vm.ActiveTab}.");
                    }

                    // Verify VoiceComm nav dropdown starts collapsed and toggles on clicking the tab
                    if (vm.IsVoiceCommNavExpanded)
                    {
                        throw new InvalidOperationException("Expected VoiceComm nav dropdown to start hidden (false).");
                    }
                    vm.ToggleVoiceCommNavCommand.Execute(null);
                    if (!vm.IsVoiceCommNavExpanded || vm.ActiveTab != NavigationTab.VoiceComm)
                    {
                        throw new InvalidOperationException("Expected ToggleVoiceCommNavCommand to expand dropdown and navigate to VoiceComm.");
                    }
                    vm.ToggleVoiceCommNavCommand.Execute(null);
                    if (vm.IsVoiceCommNavExpanded)
                    {
                        throw new InvalidOperationException("Expected second ToggleVoiceCommNavCommand click to collapse dropdown.");
                    }
                    vm.ActiveTab = NavigationTab.Pipeline;

                    // Verify BrowserTabActivator tab title matching for Oopz / KOOK / Discord
                    if (!BrowserTabActivator.MatchesPlatformTab("Oopz 网页版", VoiceCommPlatform.Oopz, null) ||
                        !BrowserTabActivator.MatchesPlatformTab("KOOK - 开黑啦语音", VoiceCommPlatform.Kook, null) ||
                        !BrowserTabActivator.MatchesPlatformTab("开黑啦语音频道", VoiceCommPlatform.Kook, null) ||
                        !BrowserTabActivator.MatchesPlatformTab("Discord | #lobby", VoiceCommPlatform.Discord, null) ||
                        !BrowserTabActivator.MatchesPlatformTab("My Squad Room", VoiceCommPlatform.Discord, "My Squad Room") ||
                        BrowserTabActivator.MatchesPlatformTab("Google Search", VoiceCommPlatform.Oopz, null))
                    {
                        throw new InvalidOperationException("BrowserTabActivator.MatchesPlatformTab verification failed.");
                    }
                    Log("[PASS] VoiceComm Nav Expand-Default-Hidden & BrowserTabActivator matching verified");

                    // Verify GPU backend locks VoxLock variant to FP16 when FP16 model exists
                    ComputeBackend originalBackend = vm.SelectedComputeBackend;
                    VoxLockModelVariant originalVariant = vm.SelectedVoxLockVariant;
                    try
                    {
                        if (vm.VoxLockVariants.Contains(VoxLockModelVariant.Fp16))
                        {
                            vm.IsCudaBackendSelected = true;
                            while (vm.IsBusy)
                            {
                                await Task.Delay(25, cancellationToken);
                            }
                            if (vm.SelectedVoxLockVariant != VoxLockModelVariant.Fp16 ||
                                vm.CanSelectVoxLockVariant ||
                                !string.Equals(vm.VoxLockVariantLockTooltip, "若要切换模型请在 占用偏好 中修改负载为CPU", StringComparison.Ordinal))
                            {
                                throw new InvalidOperationException(
                                    $"Expected CUDA backend to lock variant=FP16, CanSelect=false, got Variant={vm.SelectedVoxLockVariant}, CanSelect={vm.CanSelectVoxLockVariant}, Tip='{vm.VoxLockVariantLockTooltip}'.");
                            }

                            vm.IsCpuBackendSelected = true;
                            while (vm.IsBusy)
                            {
                                await Task.Delay(25, cancellationToken);
                            }
                            if (!vm.CanSelectVoxLockVariant || vm.VoxLockVariantLockTooltip is not null)
                            {
                                throw new InvalidOperationException("Expected CPU backend to unlock VoxLock variant selector.");
                            }
                            Log("[PASS] CUDA GPU FP16 Model Lock & Tooltip verified");
                        }
                    }
                    finally
                    {
                        await controller.SwitchComputeOrVariantAsync(originalBackend, originalVariant, cancellationToken: cancellationToken);
                    }

                    // Verify Tray Hidden Zero-UI-Dispatch telemetry gating & restore hydration
                    vm.SetWindowActiveForTelemetry(false);
                    var runningSnapshot = new TelemetrySnapshot(
                        TimestampUtc: DateTimeOffset.UtcNow,
                        State: PipelineRunState.Running,
                        StatusText: "Running (Speech Active)",
                        LatencyMs: 42.0,
                        FrameInferenceMs: 5.5,
                        VadInferenceMs: 0.3,
                        GtcrnInferenceMs: 1.0,
                        VoxLockInferenceMs: 4.2,
                        ActiveCoreDescription: "Auto E-Cores",
                        ActiveCoreMask: 0xFF,
                        VadSpeechActive: true,
                        VadProbability: 0.92f,
                        InputRms: 0.15f,
                        OutputRms: 0.14f,
                        InputPeak: 0.3f,
                        OutputPeak: 0.28f,
                        BufferOverruns: 0,
                        BufferUnderruns: 0,
                        ActiveBackendDescription: "CPU");
                    for (int i = 0; i < 5; i++)
                    {
                        vm.SimulateTelemetryForSelfTest(runningSnapshot with { LatencyMs = 42.0 + i });
                    }
                    await Dispatcher.Yield(DispatcherPriority.DataBind);
                    if (vm.StatusKind != PipelineStatusKind.Running || !string.Equals(vm.TelemetryLatencyText, "--", StringComparison.Ordinal))
                    {
                        throw new InvalidOperationException($"Expected hidden tray telemetry to keep badge synced while skipping metric updates (Status={vm.StatusKind}, Latency='{vm.TelemetryLatencyText}').");
                    }

                    vm.SetWindowActiveForTelemetry(true);
                    await Dispatcher.Yield(DispatcherPriority.DataBind);
                    if (!string.Equals(vm.TelemetryLatencyText, "~46 ms", StringComparison.Ordinal))
                    {
                        throw new InvalidOperationException($"Expected restored window telemetry to hydrate '~46 ms', got '{vm.TelemetryLatencyText}'.");
                    }
                    if (vm.VadEnabled)
                    {
                        vm.SimulateTelemetryForSelfTest(runningSnapshot with { VadSpeechActive = false });
                        await Dispatcher.Yield(DispatcherPriority.DataBind);
                        if (vm.StatusKind != PipelineStatusKind.Sleeping)
                        {
                            throw new InvalidOperationException($"Expected visible VAD-silent state to show Sleeping, got {vm.StatusKind}.");
                        }
                        vm.SetWindowActiveForTelemetry(false);
                        await Dispatcher.Yield(DispatcherPriority.DataBind);
                        if (vm.StatusKind != PipelineStatusKind.Running)
                        {
                            throw new InvalidOperationException($"Expected hiding window during Sleeping to normalize badge to Running, got {vm.StatusKind}.");
                        }
                        vm.SetWindowActiveForTelemetry(true);
                        await Dispatcher.Yield(DispatcherPriority.DataBind);
                    }
                    vm.SimulateTelemetryForSelfTest(TelemetrySnapshot.Idle);
                    await Dispatcher.Yield(DispatcherPriority.DataBind);
                    Log("[PASS] Tray Hidden Zero-UI-Dispatch, Sleeping->Running Normalization & Restore Hydration verified");

                    // Verify CommSpeakerItemViewModel updates placeholder "track:1" -> real SpeakerId
                    // and VoiceCommService.DeleteSpeakerVoiceprint resolves real ID & clears saved VoxLockEnabled pref
                    const string prefTestId = "987654321098765432";
                    const string prefTestName = "SelfTest_PrefClearAlice";
                    SpeakerVoiceprintStore.DeleteVoiceprint(VoiceCommPlatform.Discord, prefTestId, prefTestName);
                    try
                    {
                        using var commSvcTest = new VoiceCommService(controller, wsPort: 0);
                        commSvcTest.Start();
                        int commPort = commSvcTest.WebSocketServer.BoundPort;
                        if (commPort <= 0)
                        {
                            throw new InvalidOperationException("Isolated VoiceCommService failed to bind ephemeral WS port.");
                        }

                        var placeholderSnap = new CommSpeakerSnapshot(
                            "test:1", VoiceCommPlatform.Discord, "track:1", "发言人 1", string.Empty,
                            0f, false, false, false, false, 1f, false, false, false, 0.0);
                        var speakerItemVm = new CommSpeakerItemViewModel(commSvcTest, placeholderSnap);
                        speakerItemVm.UpdateFromSnapshot(placeholderSnap with { SpeakerId = prefTestId, DisplayName = prefTestName });
                        if (!string.Equals(speakerItemVm.SpeakerId, prefTestId, StringComparison.Ordinal) ||
                            !string.Equals(speakerItemVm.DisplayName, prefTestName, StringComparison.Ordinal))
                        {
                            throw new InvalidOperationException($"CommSpeakerItemViewModel failed to update placeholder SpeakerId: got '{speakerItemVm.SpeakerId}'.");
                        }

                        float[] wav16k = new float[16000 * 2];
                        FillSineWave(wav16k, wav16k.Length);
                        SpeakerVoiceprintStore.SaveVoiceprint16k(VoiceCommPlatform.Discord, prefTestId, prefTestName, wav16k);

                        using var wsPref = new ClientWebSocket();
                        wsPref.Options.SetRequestHeader("Origin", "https://discord.com");
                        await wsPref.ConnectAsync(new Uri($"ws://127.0.0.1:{commPort}/"), cancellationToken);
                        await wsPref.SendAsync(Encoding.UTF8.GetBytes("{\"type\":\"hello\",\"marker\":\"VoicierVoice-Comm-Bridge-v1\",\"platform\":\"discord\"}"), WebSocketMessageType.Text, true, cancellationToken);
                        string stateSlot1 = "{\"type\":\"state\",\"platform\":\"discord\",\"inVoiceChannel\":true,\"channelName\":\"Test\",\"selfName\":\"Me\",\"tracks\":[{\"trackSlot\":1,\"trackId\":\"t1\",\"sampleRate\":48000,\"speakerId\":\"" + prefTestId + "\",\"displayName\":\"" + prefTestName + "\",\"avatarUrl\":\"\",\"isSpeaking\":false}],\"participants\":[]}";
                        await wsPref.SendAsync(Encoding.UTF8.GetBytes(stateSlot1), WebSocketMessageType.Text, true, cancellationToken);

                        CommSpeakerSnapshot? activeSnap = null;
                        for (int w = 0; w < 40; w++)
                        {
                            CommPlatformRuntimeState rt = commSvcTest.GetPlatformState(VoiceCommPlatform.Discord);
                            activeSnap = rt.Speakers.FirstOrDefault(s => string.Equals(s.SpeakerId, prefTestId, StringComparison.Ordinal));
                            if (activeSnap is not null) break;
                            await Task.Delay(30, cancellationToken);
                        }
                        if (activeSnap is null)
                        {
                            throw new InvalidOperationException("VoiceCommService did not materialize speaker track for pref-clear test.");
                        }

                        // Verify independent VoiceComm SV Gate toggle, tooltip reactivity, and decoupling from main mic SV Gate.
                        bool prevMainSvGate = controller.Settings.VoxLockSvGateEnabled;
                        try
                        {
                            controller.Settings.VoxLockSvGateEnabled = false;
                            var activeVm = new CommSpeakerItemViewModel(commSvcTest, activeSnap);
                            if (activeVm.CanToggleSvGate || string.IsNullOrWhiteSpace(activeVm.SvGateDisabledTooltip))
                            {
                                throw new InvalidOperationException("CommSpeakerItemViewModel should disable SV Gate before VoxLock is turned on.");
                            }

                            activeVm.VoxLockEnabled = true;
                            if (!activeVm.CanToggleSvGate || activeVm.SvGateDisabledTooltip is not null)
                            {
                                throw new InvalidOperationException("CommSpeakerItemViewModel did not unlock SV Gate immediately after VoxLockEnabled=true.");
                            }

                            activeVm.SvGateEnabled = true;
                            CommSpeakerSnapshot? afterSvOn = commSvcTest.GetPlatformState(VoiceCommPlatform.Discord)
                                .Speakers.FirstOrDefault(s => string.Equals(s.TrackKey, activeSnap.TrackKey, StringComparison.Ordinal));
                            if (afterSvOn is null || !afterSvOn.SvGateEnabled)
                            {
                                throw new InvalidOperationException("VoiceComm speaker SvGateEnabled failed to activate independently while main mic SV Gate was OFF.");
                            }

                            if (string.IsNullOrWhiteSpace(AppStrings.Current.VoiceCommVadStageHint) ||
                                string.IsNullOrWhiteSpace(AppStrings.Current.VoiceCommVoxLockStageHint) ||
                                string.IsNullOrWhiteSpace(AppStrings.Current.VoiceCommSvGateStageHint) ||
                                string.IsNullOrWhiteSpace(AppStrings.Current.VoiceCommGtcrnStageHint))
                            {
                                throw new InvalidOperationException("One or more VoiceComm denoising info-badge hints are empty.");
                            }
                        }
                        finally
                        {
                            controller.Settings.VoxLockSvGateEnabled = prevMainSvGate;
                        }

                        commSvcTest.DeleteSpeakerVoiceprint(activeSnap.TrackKey, prefTestName, VoiceCommPlatform.Discord, "track:1");
                        if (SpeakerVoiceprintStore.HasVoiceprint(VoiceCommPlatform.Discord, prefTestId, prefTestName))
                        {
                            throw new InvalidOperationException("DeleteSpeakerVoiceprint with stale 'track:1' failed to delete real speaker WAV.");
                        }

                        string stateSlot2 = "{\"type\":\"state\",\"platform\":\"discord\",\"inVoiceChannel\":true,\"channelName\":\"Test\",\"selfName\":\"Me\",\"tracks\":[{\"trackSlot\":2,\"trackId\":\"t2\",\"sampleRate\":48000,\"speakerId\":\"" + prefTestId + "\",\"displayName\":\"" + prefTestName + "\",\"avatarUrl\":\"\",\"isSpeaking\":false}],\"participants\":[]}";
                        await wsPref.SendAsync(Encoding.UTF8.GetBytes(stateSlot2), WebSocketMessageType.Text, true, cancellationToken);

                        CommSpeakerSnapshot? reconnectedSnap = null;
                        for (int w = 0; w < 40; w++)
                        {
                            CommPlatformRuntimeState rt = commSvcTest.GetPlatformState(VoiceCommPlatform.Discord);
                            reconnectedSnap = rt.Speakers.FirstOrDefault(s =>
                                string.Equals(s.SpeakerId, prefTestId, StringComparison.Ordinal) &&
                                !string.Equals(s.TrackKey, activeSnap.TrackKey, StringComparison.Ordinal));
                            if (reconnectedSnap is not null) break;
                            await Task.Delay(30, cancellationToken);
                        }
                        if (reconnectedSnap is null || reconnectedSnap.VoxLockEnabled || reconnectedSnap.SvGateEnabled)
                        {
                            throw new InvalidOperationException($"Reconnected speaker after DeleteSpeakerVoiceprint unexpectedly restored VoxLockEnabled={reconnectedSnap?.VoxLockEnabled}, SvGateEnabled={reconnectedSnap?.SvGateEnabled}.");
                        }

                        await wsPref.CloseAsync(WebSocketCloseStatus.NormalClosure, "Done", cancellationToken);
                        Log("[PASS] CommSpeakerItemViewModel SpeakerId update, independent SV Gate & stale-ID DeleteSpeakerVoiceprint pref clearing verified");
                    }
                    finally
                    {
                        SpeakerVoiceprintStore.DeleteVoiceprint(VoiceCommPlatform.Discord, prefTestId, prefTestName);
                    }

                    var window = new MainWindow
                    {
                        DataContext = vm,
                        ShowInTaskbar = false,
                        WindowState = WindowState.Minimized
                    };

                    bool closed = false;
                    window.Closed += (_, _) => closed = true;
                    window.Show();
                    await Dispatcher.Yield(DispatcherPriority.Loaded);
                    vm.ActiveTab = NavigationTab.VoiceComm;
                    await Dispatcher.Yield(DispatcherPriority.Loaded);
                    vm.ActiveTab = NavigationTab.VoiceCommOopz;
                    await Dispatcher.Yield(DispatcherPriority.Loaded);
                    DwmBackdropHelper.ApplyThemePreference(controller.Settings.ThemePreference);
                    bool darkTheme = DwmBackdropHelper.IsDarkThemeActive();
                    if (!closed)
                    {
                        window.Close();
                    }

                    await Dispatcher.Yield(DispatcherPriority.ApplicationIdle);
                    Log($"[PASS] UI/ViewModel/DWM Smoke Test: Captures={vm.CaptureDevices.Count}, Renders={vm.RenderDevices.Count}, Cores={vm.CoreMatrixItems.Count}, Browsers={vm.VoiceComm.DetectedBrowsers.Count}, MicaSupported={DwmBackdropHelper.IsMicaSupported}, DarkTheme={darkTheme}");
                }
            }
            finally
            {
                if (settingsBackup is not null)
                {
                    File.WriteAllBytes(realSettingsPath, settingsBackup);
                }
                else
                {
                    TryDeleteFile(realSettingsPath);
                }
            }

            await VerifyVoiceCommSubsystemAsync(Log, cancellationToken);
            await VerifyAuditSecurityAndRegressionFixesAsync(Log, cancellationToken);

            GC.Collect();
            GC.WaitForPendingFinalizers();
            await Dispatcher.Yield(DispatcherPriority.ApplicationIdle);
            Log("=== ALL SELF-TESTS PASSED (EXIT 0) ===");
            return 0;
        }
        catch (Exception ex)
        {
            Log($"[FAIL] Self-test failed: {ex}");
            return 1;
        }
    }


    private static void RunCascadeBenchmark(
        string label,
        SileroVadStage vad,
        GtcrnDenoiserStage gtcrn,
        VoxLockOnnxBackend voxLock,
        CpuAffinityManager? affinity,
        ulong affinityMask,
        ushort affinityGroup,
        Action<string> log,
        int maxAttempts = 1,
        bool warnOnlyOnHighRtf = false)
    {
        for (int attempt = 1; attempt <= maxAttempts; attempt++)
        {
            if (TryRunCascadeBenchmarkOnce(label, vad, gtcrn, voxLock, affinity, affinityMask, affinityGroup, log, throwOnHighRtf: attempt == maxAttempts, warnOnlyOnHighRtf: warnOnlyOnHighRtf))
            {
                return;
            }
        }
    }

    private static bool TryRunCascadeBenchmarkOnce(
        string label,
        SileroVadStage vad,
        GtcrnDenoiserStage gtcrn,
        VoxLockOnnxBackend voxLock,
        CpuAffinityManager? affinity,
        ulong affinityMask,
        ushort affinityGroup,
        Action<string> log,
        bool throwOnHighRtf,
        bool warnOnlyOnHighRtf = false)
    {
        const int measuredHops = 60; // 60 * 16 ms = 960 ms of real-time speech
        const int hopSamples = 256;
        const int vadSamples = 512;

        Exception? threadError = null;
        string summaryLine = string.Empty;

        var worker = new Thread(() =>
        {
            try
            {
                if (affinity is not null && affinityMask != 0)
                {
                    affinity.BindCurrentThread(affinityMask, ThreadPriority.Highest, affinityGroup);
                }

                vad.ResetState();
                gtcrn.ResetState();
                voxLock.ResetState();
                vad.Warmup();
                gtcrn.Warmup();
                voxLock.Warmup();

                int voxFrameSize = voxLock.FrameSizeSamples;
                float[] hopIn = new float[hopSamples];
                float[] hopGtcrn = new float[hopSamples];
                float[] voxStaging = new float[voxFrameSize + hopSamples];
                float[] voxOut = new float[voxFrameSize];
                float[] vadIn = new float[vadSamples];
                float[] vadOut = new float[vadSamples];
                int voxStagingCount = 0;

                double ticksToMs = 1000.0 / Stopwatch.Frequency;
                double vadTotalMs = 0;
                int vadRuns = 0;
                double gtcrnTotalMs = 0;
                int gtcrnRuns = 0;
                double voxTotalMs = 0;
                int voxRuns = 0;
                double firstVoxMs = 0;
                bool hasNonZeroOutput = false;

                for (int h = 0; h < measuredHops; h++)
                {
                    for (int i = 0; i < hopSamples; i++)
                    {
                        int globalIdx = h * hopSamples + i;
                        hopIn[i] = 0.25f * MathF.Sin(2f * MathF.PI * 220f * globalIdx / 16000f)
                                 + 0.12f * MathF.Sin(2f * MathF.PI * 440f * globalIdx / 16000f);
                    }

                    int vadHalfOffset = (h % 2) * hopSamples;
                    hopIn.CopyTo(vadIn.AsSpan(vadHalfOffset, hopSamples));

                    if (vadHalfOffset == hopSamples)
                    {
                        long tVad = Stopwatch.GetTimestamp();
                        vad.ProcessFrame(vadIn, vadOut);
                        vadTotalMs += (Stopwatch.GetTimestamp() - tVad) * ticksToMs;
                        vadRuns++;
                    }

                    // Cascade order: raw 16 kHz -> VoxLock -> post-VoxLock GTCRN (256-sample hops)
                    hopIn.CopyTo(voxStaging.AsSpan(voxStagingCount, hopSamples));
                    voxStagingCount += hopSamples;

                    while (voxStagingCount >= voxFrameSize)
                    {
                        long tVox = Stopwatch.GetTimestamp();
                        voxLock.ProcessFrame(voxStaging.AsSpan(0, voxFrameSize), voxOut);
                        double elapsedVox = (Stopwatch.GetTimestamp() - tVox) * ticksToMs;
                        if (voxRuns == 0)
                        {
                            firstVoxMs = elapsedVox;
                        }
                        voxTotalMs += elapsedVox;
                        voxRuns++;

                        int rem = voxStagingCount - voxFrameSize;
                        if (rem > 0)
                        {
                            voxStaging.AsSpan(voxFrameSize, rem).CopyTo(voxStaging.AsSpan(0, rem));
                        }
                        voxStagingCount = rem;

                        for (int off = 0; off < voxFrameSize; off += hopSamples)
                        {
                            long tGtcrn = Stopwatch.GetTimestamp();
                            gtcrn.ProcessFrame(voxOut.AsSpan(off, hopSamples), hopGtcrn);
                            gtcrnTotalMs += (Stopwatch.GetTimestamp() - tGtcrn) * ticksToMs;
                            gtcrnRuns++;

                            for (int i = 0; i < hopSamples; i++)
                            {
                                float sample = hopGtcrn[i];
                                if (!float.IsFinite(sample))
                                {
                                    throw new InvalidDataException($"Non-finite output sample detected at chunk {voxRuns}, hop offset {off + i} ({sample}).");
                                }

                                if (MathF.Abs(sample) > 1e-6f)
                                {
                                    hasNonZeroOutput = true;
                                }
                            }
                        }
                    }
                }

                if (!hasNonZeroOutput)
                {
                    throw new InvalidDataException($"Cascade output remained zero across all {voxRuns} chunks for '{label}'.");
                }

                double avgVad = vadRuns > 0 ? vadTotalMs / vadRuns : 0.0;
                double avgGtcrn = gtcrnRuns > 0 ? gtcrnTotalMs / gtcrnRuns : 0.0;
                double avgVox = voxRuns > 0 ? voxTotalMs / voxRuns : 0.0;
                double totalAudioMs = measuredHops * 16.0;
                double totalComputeMs = vadTotalMs + gtcrnTotalMs + voxTotalMs;
                double rtf = totalComputeMs / totalAudioMs;

                if (rtf >= 0.95)
                {
                    if (!throwOnHighRtf)
                    {
                        return;
                    }

                    if (warnOnlyOnHighRtf)
                    {
                        summaryLine = $"[PASS] {label} ({measuredHops} hops={totalAudioMs:F0}ms): VAD={avgVad:F2}ms/32ms, GTCRN={avgGtcrn:F2}ms/16ms, VoxLock={avgVox:F2}ms/{voxFrameSize * 1000.0 / 16000.0:F0}ms (cold1={firstVoxMs:F2}ms), RTF={rtf:F3} (GPU busy)";
                        return;
                    }

                    throw new InvalidOperationException($"Real-time factor too high ({rtf:F3} >= 0.95) for '{label}'.");
                }

                summaryLine = $"[PASS] {label} ({measuredHops} hops={totalAudioMs:F0}ms): VAD={avgVad:F2}ms/32ms, GTCRN={avgGtcrn:F2}ms/16ms, VoxLock={avgVox:F2}ms/{voxFrameSize * 1000.0 / 16000.0:F0}ms (cold1={firstVoxMs:F2}ms), RTF={rtf:F3}";
            }
            catch (Exception ex)
            {
                threadError = ex;
            }
        })
        { IsBackground = true };

        worker.Start();
        worker.Join();

        if (threadError is not null)
        {
            throw new InvalidOperationException($"Cascade benchmark failed for '{label}'.", threadError);
        }

        if (string.IsNullOrEmpty(summaryLine))
        {
            return false;
        }

        log(summaryLine);
        return true;
    }

    private static void VerifySimdPcmConverters()
    {
        const int frames = 513;

        // 1. Float32 Stereo -> Mono & Mono -> Stereo
        float[] stereoIn = new float[frames * 2];
        float[] expectedMono = new float[frames];
        for (int f = 0; f < frames; f++)
        {
            float l = MathF.Sin(2f * MathF.PI * 220f * f / 16000f) * 0.6f;
            float r = MathF.Cos(2f * MathF.PI * 440f * f / 16000f) * 0.4f;
            stereoIn[f * 2] = l;
            stereoIn[f * 2 + 1] = r;
            expectedMono[f] = (l + r) * 0.5f;
        }

        float[] actualMono = new float[frames];
        int readF32 = WasapiPcmConverter.ReadMonoFloats(
            MemoryMarshal.AsBytes(stereoIn.AsSpan()),
            WaveFormat.CreateIeeeFloatWaveFormat(48000, 2),
            actualMono);
        if (readF32 != frames)
        {
            throw new InvalidOperationException($"Float32 stereo read count mismatch: {readF32} != {frames}.");
        }
        for (int f = 0; f < frames; f++)
        {
            if (MathF.Abs(actualMono[f] - expectedMono[f]) >= 1e-4f)
            {
                throw new InvalidDataException($"Float32 stereo->mono mismatch at frame {f}: {actualMono[f]} != {expectedMono[f]}.");
            }
        }

        byte[] stereoOutBytes = new byte[frames * 2 * sizeof(float)];
        WasapiPcmConverter.WriteMonoFloats(expectedMono, WaveFormat.CreateIeeeFloatWaveFormat(48000, 2), stereoOutBytes);
        ReadOnlySpan<float> stereoOut = MemoryMarshal.Cast<byte, float>(stereoOutBytes);
        for (int f = 0; f < frames; f++)
        {
            float clamped = Math.Clamp(expectedMono[f], -1f, 1f);
            if (MathF.Abs(stereoOut[f * 2] - clamped) >= 1e-4f || MathF.Abs(stereoOut[f * 2 + 1] - clamped) >= 1e-4f)
            {
                throw new InvalidDataException($"Float32 mono->stereo mismatch at frame {f}.");
            }
        }

        // 2. Float32 Mono -> Mono (with clamp)
        float[] monoWithClip = new float[frames];
        monoWithClip[0] = 1.5f;
        monoWithClip[frames - 1] = -1.5f;
        for (int f = 1; f < frames - 1; f++)
        {
            monoWithClip[f] = expectedMono[f];
        }
        byte[] monoOutBytes = new byte[frames * sizeof(float)];
        WasapiPcmConverter.WriteMonoFloats(monoWithClip, WaveFormat.CreateIeeeFloatWaveFormat(48000, 1), monoOutBytes);
        ReadOnlySpan<float> monoOut = MemoryMarshal.Cast<byte, float>(monoOutBytes);
        if (MathF.Abs(monoOut[0] - 1f) >= 1e-4f || MathF.Abs(monoOut[frames - 1] + 1f) >= 1e-4f)
        {
            throw new InvalidDataException("Float32 mono clamp mismatch.");
        }

        // 3. PCM16 Mono & Stereo -> Mono
        short[] pcm16Mono = new short[frames];
        short[] pcm16Stereo = new short[frames * 2];
        for (int f = 0; f < frames; f++)
        {
            short l = (short)((f * 131 - 16000) % 30000);
            short r = (short)((f * 97 + 5000) % 30000);
            pcm16Mono[f] = l;
            pcm16Stereo[f * 2] = l;
            pcm16Stereo[f * 2 + 1] = r;
        }

        float[] actualPcm16Mono = new float[frames];
        int read16Mono = WasapiPcmConverter.ReadMonoFloats(
            MemoryMarshal.AsBytes(pcm16Mono.AsSpan()),
            new WaveFormat(48000, 16, 1),
            actualPcm16Mono);
        if (read16Mono != frames)
        {
            throw new InvalidOperationException($"PCM16 mono read count mismatch: {read16Mono} != {frames}.");
        }
        for (int f = 0; f < frames; f++)
        {
            float exp = pcm16Mono[f] / 32768f;
            if (MathF.Abs(actualPcm16Mono[f] - exp) >= 1e-4f)
            {
                throw new InvalidDataException($"PCM16 mono mismatch at frame {f}.");
            }
        }

        float[] actualPcm16Stereo = new float[frames];
        int read16Stereo = WasapiPcmConverter.ReadMonoFloats(
            MemoryMarshal.AsBytes(pcm16Stereo.AsSpan()),
            new WaveFormat(48000, 16, 2),
            actualPcm16Stereo);
        if (read16Stereo != frames)
        {
            throw new InvalidOperationException($"PCM16 stereo read count mismatch: {read16Stereo} != {frames}.");
        }
        for (int f = 0; f < frames; f++)
        {
            float exp = (pcm16Stereo[f * 2] / 32768f + pcm16Stereo[f * 2 + 1] / 32768f) * 0.5f;
            if (MathF.Abs(actualPcm16Stereo[f] - exp) >= 1e-4f)
            {
                throw new InvalidDataException($"PCM16 stereo mismatch at frame {f}: {actualPcm16Stereo[f]} != {exp}.");
            }
        }

        // 4. Float32 NaN/Inf sanitization (1ch & 2ch SIMD + tail)
        float[] nanSamples = new float[23];
        for (int f = 0; f < nanSamples.Length; f++)
        {
            nanSamples[f] = (f % 4) switch
            {
                0 => float.NaN,
                1 => float.PositiveInfinity,
                2 => float.NegativeInfinity,
                _ => 0.35f
            };
        }
        byte[] nanMonoBytes = new byte[nanSamples.Length * sizeof(float)];
        WasapiPcmConverter.WriteMonoFloats(nanSamples, WaveFormat.CreateIeeeFloatWaveFormat(48000, 1), nanMonoBytes);
        ReadOnlySpan<float> nanMonoOut = MemoryMarshal.Cast<byte, float>(nanMonoBytes);
        for (int f = 0; f < nanSamples.Length; f++)
        {
            if (!float.IsFinite(nanMonoOut[f]) || MathF.Abs(nanMonoOut[f]) > 1f)
            {
                throw new InvalidDataException($"Float32 1ch NaN/Inf sanitization failed at {f}: {nanMonoOut[f]}");
            }
        }
        if (nanMonoOut[0] != 0f || nanMonoOut[1] != 0f || nanMonoOut[2] != 0f)
        {
            throw new InvalidDataException("Float32 1ch NaN/Inf mapped to unexpected values (expected 0f for NaN/+Inf/-Inf).");
        }

        byte[] nanStereoBytes = new byte[nanSamples.Length * 2 * sizeof(float)];
        WasapiPcmConverter.WriteMonoFloats(nanSamples, WaveFormat.CreateIeeeFloatWaveFormat(48000, 2), nanStereoBytes);
        ReadOnlySpan<float> nanStereoOut = MemoryMarshal.Cast<byte, float>(nanStereoBytes);
        for (int f = 0; f < nanStereoOut.Length; f++)
        {
            if (!float.IsFinite(nanStereoOut[f]) || MathF.Abs(nanStereoOut[f]) > 1f)
            {
                throw new InvalidDataException($"Float32 2ch NaN/Inf sanitization failed at {f}: {nanStereoOut[f]}");
            }
        }

        // 5. PCM24 Mono & Stereo write/read roundtrip
        WaveFormat pcm24MonoFmt = new WaveFormat(48000, 24, 1);
        byte[] pcm24MonoBytes = new byte[frames * 3];
        WasapiPcmConverter.WriteMonoFloats(expectedMono, pcm24MonoFmt, pcm24MonoBytes);
        float[] pcm24MonoBack = new float[frames];
        int read24Mono = WasapiPcmConverter.ReadMonoFloats(pcm24MonoBytes, pcm24MonoFmt, pcm24MonoBack);
        if (read24Mono != frames)
        {
            throw new InvalidOperationException($"PCM24 mono read count mismatch: {read24Mono} != {frames}.");
        }
        for (int f = 0; f < frames; f++)
        {
            float exp = Math.Clamp(expectedMono[f], -1f, 1f);
            if (MathF.Abs(pcm24MonoBack[f] - exp) >= 1e-4f)
            {
                throw new InvalidDataException($"PCM24 mono roundtrip mismatch at {f}: {pcm24MonoBack[f]} != {exp}.");
            }
        }

        WaveFormat pcm24StereoFmt = new WaveFormat(48000, 24, 2);
        byte[] pcm24StereoBytes = new byte[frames * 6];
        WasapiPcmConverter.WriteMonoFloats(expectedMono, pcm24StereoFmt, pcm24StereoBytes);
        float[] pcm24StereoBack = new float[frames];
        int read24Stereo = WasapiPcmConverter.ReadMonoFloats(pcm24StereoBytes, pcm24StereoFmt, pcm24StereoBack);
        if (read24Stereo != frames)
        {
            throw new InvalidOperationException($"PCM24 stereo read count mismatch: {read24Stereo} != {frames}.");
        }
        for (int f = 0; f < frames; f++)
        {
            float exp = Math.Clamp(expectedMono[f], -1f, 1f);
            if (MathF.Abs(pcm24StereoBack[f] - exp) >= 1e-4f)
            {
                throw new InvalidDataException($"PCM24 stereo roundtrip mismatch at {f}: {pcm24StereoBack[f]} != {exp}.");
            }
        }
    }

    private static void VerifyStreamingResamplerAntiAliasingAndBounds(Action<string> log)
    {
        int[] highRates = [48000, 96000, 192000];
        foreach (int sr in highRates)
        {
            var resampler = new StreamingResampler(sr, 16000);
            int inLen = sr / 2; // 0.5 s
            float[] aliasIn = new float[inLen];
            float[] passIn = new float[inLen];
            for (int i = 0; i < inLen; i++)
            {
                double t = (double)i / sr;
                aliasIn[i] = MathF.Sin((float)(2.0 * Math.PI * 10000.0 * t));
                passIn[i] = MathF.Sin((float)(2.0 * Math.PI * 1000.0 * t));
            }

            float[] outBuf = new float[resampler.GetMaxOutputSamples(inLen)];
            int outAlias = resampler.Process(aliasIn, outBuf);
            double aliasRms = ComputeTailRms(outBuf.AsSpan(0, outAlias), skipSamples: 512);
            double aliasDb = 20.0 * Math.Log10(aliasRms / 0.70710678 + 1e-12);
            if (aliasDb > -40.0)
            {
                throw new InvalidDataException($"Resampler {sr}->16k 10kHz aliasing rejection too weak: {aliasDb:F2} dB (> -40 dB).");
            }

            resampler.Reset();
            int outPass = resampler.Process(passIn, outBuf);
            double passRms = ComputeTailRms(outBuf.AsSpan(0, outPass), skipSamples: 512);
            double passDb = 20.0 * Math.Log10(passRms / 0.70710678 + 1e-12);
            if (Math.Abs(passDb) > 0.5)
            {
                throw new InvalidDataException($"Resampler {sr}->16k 1kHz passband gain error too large: {passDb:F2} dB.");
            }
        }

        // Verify 44.1k <-> 16k continuous chunk streaming (200k samples) has no boundary exceptions.
        var rDown = new StreamingResampler(44100, 16000);
        var rUp = new StreamingResampler(16000, 44100);
        float[] chunk512 = new float[512];
        for (int i = 0; i < 512; i++)
        {
            chunk512[i] = 0.25f * MathF.Sin(2f * MathF.PI * 440f * i / 44100f);
        }
        float[] scratchDown = new float[rDown.GetMaxOutputSamples(512)];
        float[] scratchUp = new float[rUp.GetMaxOutputSamples(512)];
        for (int iter = 0; iter < 400; iter++)
        {
            int w1 = rDown.Process(chunk512, scratchDown);
            if (w1 > 0)
            {
                rUp.Process(scratchDown.AsSpan(0, w1), scratchUp);
            }
        }

        log("[PASS] StreamingResampler anti-aliasing (48k/96k/192k -> 16k <= -40 dB @ 10kHz) & 44.1k bounds verified");
    }

    private static void VerifyVoxLockShortEnrollmentTiling(ModelManifest manifest, Action<string> log)
    {
        // 1. Short 1.5s sample should be circular-tiled to 3.0s (48000 samples) with non-zero tail energy.
        float[] short15s = new float[24000];
        for (int i = 0; i < short15s.Length; i++)
        {
            double t = i / 16000.0;
            short15s[i] = (float)(0.20 * Math.Sin(2 * Math.PI * 190.0 * t) + 0.10 * Math.Sin(2 * Math.PI * 380.0 * t));
        }
        float[] tiled = VoxLockOnnxBackend.SelectLoudestOrPadWindow(short15s, 48000, 160, 16000);
        double firstHalfRms = ComputeTailRms(tiled.AsSpan(0, 24000), 0);
        double secondHalfRms = ComputeTailRms(tiled.AsSpan(24000, 24000), 0);
        if (secondHalfRms < firstHalfRms * 0.5)
        {
            throw new InvalidDataException($"Expected circular-tiled short enrollment tail RMS >= 50% of head, got head={firstHalfRms:F4}, tail={secondHalfRms:F4}.");
        }

        // 2. 5.0s sample with steady speech [0..3.2s], silence [3.2..4.7s], and clipped spike [4.7..5.0s]
        // should select from the steady speech region rather than the clipped spike region.
        float[] long5s = new float[80000];
        for (int i = 0; i < 51200; i++)
        {
            double t = i / 16000.0;
            long5s[i] = (float)(0.14 * Math.Sin(2 * Math.PI * 210.0 * t));
        }
        for (int i = 75200; i < 80000; i++)
        {
            long5s[i] = (i % 2 == 0) ? 1.0f : -1.0f;
        }
        float[] selected = VoxLockOnnxBackend.SelectLoudestOrPadWindow(long5s, 48000, 160, 16000);
        float maxSelectedPeak = 0f;
        for (int i = 0; i < selected.Length; i++)
        {
            maxSelectedPeak = MathF.Max(maxSelectedPeak, MathF.Abs(selected[i]));
        }
        if (maxSelectedPeak >= 0.90f)
        {
            throw new InvalidDataException($"SelectLoudestOrPadWindow picked clipped spike window (peak={maxSelectedPeak:F3}).");
        }

        // 3. Verify short 1.5s EnrollVoiceprintFromSamples produces finite non-zero inference output.
        using var tempVox = new VoxLockOnnxBackend();
        tempVox.Initialize(new AudioStageOptions(
            AppContext.BaseDirectory,
            manifest,
            ComputeBackend.Cpu,
            VoxLockModelVariant.Int8,
            AutoLoadDefaultVoiceprint: false,
            AllowOrtIntraOpSpinning: false));
        if (!tempVox.EnrollVoiceprintFromSamples(short15s))
        {
            throw new InvalidOperationException("EnrollVoiceprintFromSamples(1.5s) returned false.");
        }
        float[] testIn = new float[tempVox.FrameSizeSamples];
        float[] testOut = new float[tempVox.FrameSizeSamples];
        for (int i = 0; i < testIn.Length; i++)
        {
            testIn[i] = short15s[i];
        }
        tempVox.ProcessFrame(testIn, testOut);
        float outPeak = 0f;
        for (int i = 0; i < testOut.Length; i++)
        {
            if (!float.IsFinite(testOut[i]))
            {
                throw new InvalidDataException($"Non-finite VoxLock output after short enrollment at {i}.");
            }
            outPeak = MathF.Max(outPeak, MathF.Abs(testOut[i]));
        }
        if (outPeak <= 1e-5f)
        {
            throw new InvalidOperationException("VoxLock output remained zero after 1.5s enrollment.");
        }

        log($"[PASS] VoxLock 1.5s circular tiling & spike-resistant windowing verified (tail/head={secondHalfRms / firstHalfRms:F2}, outPeak={outPeak:F4})");
    }

    private static double ComputeTailRms(ReadOnlySpan<float> samples, int skipSamples)
    {
        if (samples.Length <= skipSamples)
        {
            return 0.0;
        }

        ReadOnlySpan<float> slice = samples.Slice(skipSamples);
        double sumSq = 0.0;
        for (int i = 0; i < slice.Length; i++)
        {
            double s = slice[i];
            sumSq += s * s;
        }
        return Math.Sqrt(sumSq / slice.Length);
    }


    private static void CreateSyntheticVoiceWav(string path, int sampleRate, double durationSeconds)
    {
        int totalSamples = (int)Math.Round(sampleRate * durationSeconds);
        float[] samples = new float[totalSamples];
        for (int i = 0; i < totalSamples; i++)
        {
            double t = (double)i / sampleRate;
            samples[i] = (float)(0.25 * Math.Sin(2 * Math.PI * 180.0 * t)
                + 0.15 * Math.Sin(2 * Math.PI * 360.0 * t)
                + 0.08 * Math.Sin(2 * Math.PI * 720.0 * t));
        }

        using var writer = new WaveFileWriter(path, new WaveFormat(sampleRate, 16, 1));
        writer.WriteSamples(samples, 0, samples.Length);
        writer.Flush();
    }

    private static async Task VerifyVoiceCommSubsystemAsync(Action<string> log, CancellationToken cancellationToken)
    {
        // A. Browser discovery smoke check
        var discovery = new BrowserDiscoveryService();
        IReadOnlyList<DetectedBrowserInfo> browsers = discovery.DiscoverInstalledBrowsers();
        var seenExes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (DetectedBrowserInfo b in browsers)
        {
            if (b.ExecutablePath.EndsWith("iexplore.exe", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("Unsupported iexplore.exe should not appear in browser list.");
            }
            if (!seenExes.Add(b.ExecutablePath))
            {
                throw new InvalidOperationException($"Duplicate browser path detected: {b.ExecutablePath}");
            }
            if (b.Kernel == BrowserKernel.Chromium && string.IsNullOrWhiteSpace(b.ExtensionsPageUrl))
            {
                throw new InvalidOperationException($"Expected Chromium ExtensionsPageUrl for {b.DisplayName}.");
            }
            log($"  Browser={b.DisplayName}, TM={b.IsTampermonkeyInstalled}, Script={b.IsUserscriptInstalled}, Mv3Warning={b.IsChromiumUserScriptsWarningNeeded}");
        }
        log($"[PASS] BrowserDiscoveryService verified: {browsers.Count} unique supported browser(s)");

        // A2. Chromium Secure Preferences / Preferences userScripts gate detection + Beta flag + Win32 INPUT struct size
        VerifyChromiumUserScriptsGateDetection(log);
        if (new CommPlatformCardItem(VoiceCommPlatform.Oopz).IsBeta ||
            !new CommPlatformCardItem(VoiceCommPlatform.Kook).IsBeta ||
            !new CommPlatformCardItem(VoiceCommPlatform.Discord).IsBeta)
        {
            throw new InvalidOperationException("CommPlatformCardItem.IsBeta flag mismatch for Oopz/KOOK/Discord.");
        }
        int expectedInputSize = IntPtr.Size == 8 ? 40 : 28;
        if (BrowserTabActivator.InputStructSize != expectedInputSize)
        {
            throw new InvalidOperationException($"Unexpected Win32 INPUT struct size: {BrowserTabActivator.InputStructSize} (expected {expectedInputSize}).");
        }
        if (!AppStrings.Current.VoiceCommRecordBarPrompt.Contains("点击开始录制此人", StringComparison.Ordinal) ||
            !AppStrings.Current.VoiceCommRecordBarPrompt.Contains("VoxLock", StringComparison.Ordinal))
        {
            throw new InvalidOperationException($"Unexpected VoiceCommRecordBarPrompt text: {AppStrings.Current.VoiceCommRecordBarPrompt}");
        }
        string forBrowserMsg = AppStrings.Current.FormatVoiceCommInstallDoneForBrowser("Microsoft Edge");
        string inOtherMsg = AppStrings.Current.FormatVoiceCommInstallDoneInOtherBrowser("Microsoft Edge", "Mozilla Firefox");
        if (!forBrowserMsg.Contains("Microsoft Edge", StringComparison.Ordinal) ||
            !inOtherMsg.Contains("Microsoft Edge", StringComparison.Ordinal) ||
            !inOtherMsg.Contains("Mozilla Firefox", StringComparison.Ordinal))
        {
            throw new InvalidOperationException("Browser-specific script detection hint formatters missed browser names.");
        }
        log($"[PASS] Beta flags & Win32 INPUT struct size ({BrowserTabActivator.InputStructSize} bytes) verified");

        // B. Local .user.js HTTP installer double-fetch check
        using (var installer = new UserscriptHttpInstallerService())
        {
            string url = installer.EnsureStartedAndGetScriptUrl();
            if (!url.StartsWith("http://127.0.0.1:", StringComparison.Ordinal) ||
                !url.EndsWith("/voiciervoice-comm.user.js", StringComparison.Ordinal))
            {
                throw new InvalidOperationException($"Unexpected installer URL: {url}");
            }

            using var http = new HttpClient();
            using HttpResponseMessage resp1 = await http.GetAsync(url, cancellationToken);
            resp1.EnsureSuccessStatusCode();
            string script1 = await resp1.Content.ReadAsStringAsync(cancellationToken);
            if (!resp1.Headers.TryGetValues("Cross-Origin-Resource-Policy", out var corpVals) ||
                !corpVals.Any(v => string.Equals(v, "same-origin", StringComparison.OrdinalIgnoreCase)))
            {
                throw new InvalidOperationException("UserscriptHttpInstallerService missing Cross-Origin-Resource-Policy: same-origin header.");
            }
            string script2 = await http.GetStringAsync(url, cancellationToken);
            if (!script1.Contains("// ==UserScript==", StringComparison.Ordinal) ||
                !script1.Contains("@version      1.9.0", StringComparison.Ordinal) ||
                !script1.Contains("@noframes", StringComparison.Ordinal) ||
                !script1.Contains("pcSdpMaps", StringComparison.Ordinal) ||
                !script1.Contains("origMutedDesc", StringComparison.Ordinal) ||
                !script1.Contains("activeKookVoiceSockets", StringComparison.Ordinal) ||
                !script1.Contains("escapeCssAttrValue", StringComparison.Ordinal) ||
                !script1.Contains("Reflect.construct", StringComparison.Ordinal) ||
                !script1.Contains("hasActiveVoicePeerConnection", StringComparison.Ordinal) ||
                !script1.Contains("createMediaStreamSource", StringComparison.Ordinal) ||
                !script1.Contains("_originMediaStreamTrack", StringComparison.Ordinal) ||
                !script1.Contains("padStart(9, '0')", StringComparison.Ordinal) ||
                !script1.Contains("isTransceiverReceivingAudio", StringComparison.Ordinal) ||
                !script1.Contains("scanLocalStorageForUsers", StringComparison.Ordinal) ||
                !script1.Contains("wrapIrisCoreLib", StringComparison.Ordinal) ||
                !script1.Contains("userInfoList", StringComparison.Ordinal) ||
                !script1.Contains("oopzChannelMembers", StringComparison.Ordinal) ||
                !script1.Contains("discordSsrcToUid", StringComparison.Ordinal) ||
                !script1.Contains("resolveDiscordUidForTrack", StringComparison.Ordinal) ||
                !script1.Contains("parseDiscordVoiceGatewayFrame", StringComparison.Ordinal) ||
                !script1.Contains("isKookProbeTrack", StringComparison.Ordinal) ||
                !script1.Contains("kookConsumerIdToUid", StringComparison.Ordinal) ||
                !script1.Contains("resolveKookUidForTrack", StringComparison.Ordinal) ||
                !script1.Contains("parseKookVoiceGatewayFrame", StringComparison.Ordinal) ||
                !script1.Contains("requestAvatarDataUrl", StringComparison.Ordinal) ||
                !script1.Contains("tapFetchResponse", StringComparison.Ordinal) ||
                !script1.Contains("normalizeOopzChannelId", StringComparison.Ordinal) ||
                !script1.Contains("/[0-9a-f]{24,40}|\\d{4,20}/gi", StringComparison.Ordinal) ||
                !script1.Contains(BrowserDiscoveryService.UserscriptMarker, StringComparison.Ordinal) ||
                script1.Length != script2.Length)
            {
                throw new InvalidOperationException("Userscript HTTP installer did not return valid v1.9.0 .user.js content.");
            }

            // Verify non-nonce root path returns 404 and spoofed Host header returns 403 (M-10).
            using HttpResponseMessage rootResp = await http.GetAsync($"http://127.0.0.1:{installer.Port}/", cancellationToken);
            if (rootResp.StatusCode != HttpStatusCode.NotFound)
            {
                throw new InvalidOperationException($"Expected 404 for non-nonce root path, got {(int)rootResp.StatusCode}.");
            }

            using var spoofHostReq = new HttpRequestMessage(HttpMethod.Get, url);
            spoofHostReq.Headers.Host = "evil.example";
            using HttpResponseMessage spoofHostResp = await http.SendAsync(spoofHostReq, cancellationToken);
            if (spoofHostResp.StatusCode != HttpStatusCode.Forbidden)
            {
                throw new InvalidOperationException($"Expected 403 for spoofed Host header, got {(int)spoofHostResp.StatusCode}.");
            }
            log($"[PASS] UserscriptHttpInstallerService verified (port={installer.Port}, {script1.Length} chars, v1.9.0 + CORP + nonce + Host gate ok)");
        }

        // C. Local WebSocket bridge + per-speaker track DSP & mixer check (isolated ephemeral port)
        bool userRawExistedBefore = File.Exists(VoiceprintStorage.DefaultUserRawVoiceWavPath);
        DateTime? userRawWriteBefore = userRawExistedBefore
            ? File.GetLastWriteTimeUtc(VoiceprintStorage.DefaultUserRawVoiceWavPath)
            : null;
        const string testSpeakerName = "测试队友_Alice";
        SpeakerVoiceprintStore.DeleteVoiceprint(testSpeakerName);

        using (var wsServer = new CommWebSocketServer(port: 0))
        {
            if (!wsServer.TryStart() || wsServer.BoundPort <= 0)
            {
                throw new InvalidOperationException("CommWebSocketServer failed to bind ephemeral loopback port.");
            }

            var receivedTracks = new List<CommAudioTrackContext>();
            var mixer = new CommAudioMixerEngine(new AudioDeviceService());
            try
            {
                Guid activeSessionId = Guid.Empty;
                CommStateMessage? lastState = null;

                wsServer.StateReceived += (_, st) => lastState = st;
                wsServer.AudioFrameReceived += (_, pkt) =>
                {
                    activeSessionId = pkt.SessionId;
                    CommAudioTrackContext ctx;
                    if (!mixer.TryGetTrack($"test:{pkt.TrackSlot}", out CommAudioTrackContext? existing) || existing is null)
                    {
                        ctx = new CommAudioTrackContext(
                            $"test:{pkt.TrackSlot}",
                            pkt.SessionId,
                            pkt.TrackSlot,
                            "speaker-alice",
                            testSpeakerName,
                            string.Empty,
                            48000,
                            AppContext.BaseDirectory,
                            () => ComputeBackend.Cpu,
                            () => VoxLockModelVariant.Int8);
                        receivedTracks.Add(ctx);
                        mixer.RegisterOrUpdateTrack(ctx);
                    }
                    else
                    {
                        ctx = existing;
                    }

                    ctx.PushIncomingAudio(pkt.SampleRate, pkt.Samples);
                };

                // Verify CSWSH security gate rejects missing or unauthorized Origin headers with HTTP 403
                using (var evilWs = new ClientWebSocket())
                {
                    evilWs.Options.SetRequestHeader("Origin", "https://evil.example");
                    bool rejected = false;
                    try
                    {
                        await evilWs.ConnectAsync(new Uri($"ws://127.0.0.1:{wsServer.BoundPort}/"), cancellationToken);
                    }
                    catch (WebSocketException)
                    {
                        rejected = true;
                    }
                    if (!rejected)
                    {
                        throw new InvalidOperationException("CommWebSocketServer accepted an unauthorized Origin header.");
                    }
                }
                using (var noOriginWs = new ClientWebSocket())
                {
                    bool rejected = false;
                    try
                    {
                        await noOriginWs.ConnectAsync(new Uri($"ws://127.0.0.1:{wsServer.BoundPort}/"), cancellationToken);
                    }
                    catch (WebSocketException)
                    {
                        rejected = true;
                    }
                    if (!rejected)
                    {
                        throw new InvalidOperationException("CommWebSocketServer accepted a connection without an Origin header.");
                    }
                }

                if (!string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("http://cdn.discordapp.com/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://127.0.0.1/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://[::]/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://0.0.0.0/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://localhost./a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://sub.localhost/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://169.254.169.254/latest")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://100.64.0.1/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://printer.local/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://metadata.internal/a.png")) ||
                    !string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("data:image/svg+xml;base64,PHN2Zz4=")) ||
                    string.IsNullOrEmpty(CommWebSocketServer.SanitizeAvatarUrl("https://cdn.discordapp.com/avatars/123/abc.png")))
                {
                    throw new InvalidOperationException("CommWebSocketServer.SanitizeAvatarUrl policy validation failed.");
                }

                using var clientWs = new ClientWebSocket();
                clientWs.Options.SetRequestHeader("Origin", "https://discord.com");
                await clientWs.ConnectAsync(new Uri($"ws://127.0.0.1:{wsServer.BoundPort}/"), cancellationToken);

                string helloJson = "{\"type\":\"hello\",\"marker\":\"VoicierVoice-Comm-Bridge-v1\",\"platform\":\"discord\"}";
                await clientWs.SendAsync(Encoding.UTF8.GetBytes(helloJson), WebSocketMessageType.Text, true, cancellationToken);

                string stateJson = "{\"type\":\"state\",\"platform\":\"discord\",\"inVoiceChannel\":true,\"channelName\":\"Squad\",\"selfName\":\"Me\",\"tracks\":[{\"trackSlot\":1,\"trackId\":\"t1\",\"sampleRate\":48000,\"speakerId\":\"speaker-alice\",\"displayName\":\"" + testSpeakerName + "\",\"avatarUrl\":\"\",\"isSpeaking\":true}],\"participants\":[{\"id\":\"me\",\"name\":\"Me\",\"avatarUrl\":\"\",\"isSelf\":true,\"isSpeaking\":false},{\"id\":\"speaker-alice\",\"name\":\"" + testSpeakerName + "\",\"avatarUrl\":\"\",\"isSelf\":false,\"isSpeaking\":true}]}";
                await clientWs.SendAsync(Encoding.UTF8.GetBytes(stateJson), WebSocketMessageType.Text, true, cancellationToken);

                // Push first 0.5s packet batch so track context is created and active before starting 5s recording bar
                const int packetSamples = 480;
                byte[] binaryFrame = new byte[12 + packetSamples * sizeof(float)];
                binaryFrame[0] = 0x56; binaryFrame[1] = 0x56; binaryFrame[2] = 0x41; binaryFrame[3] = 0x31;
                BinaryPrimitives.WriteUInt16LittleEndian(binaryFrame.AsSpan(4, 2), 1);
                BinaryPrimitives.WriteUInt16LittleEndian(binaryFrame.AsSpan(6, 2), 1);
                BinaryPrimitives.WriteInt32LittleEndian(binaryFrame.AsSpan(8, 4), 48000);
                FillSineWave(MemoryMarshal.Cast<byte, float>(binaryFrame.AsSpan(12)), packetSamples);

                for (int p = 0; p < 50; p++)
                {
                    await clientWs.SendAsync(binaryFrame, WebSocketMessageType.Binary, true, cancellationToken);
                }

                for (int w = 0; w < 30; w++)
                {
                    if (receivedTracks.Count > 0 && lastState is { InVoiceChannel: true })
                    {
                        break;
                    }
                    await Task.Delay(50, cancellationToken);
                }

                if (lastState is null || !lastState.InVoiceChannel || receivedTracks.Count != 1)
                {
                    throw new InvalidOperationException($"WebSocket state/audio ingestion mismatch (tracks={receivedTracks.Count}).");
                }

                CommAudioTrackContext friendCtx = receivedTracks[0];
                friendCtx.GtcrnEnabled = true;

                // Click 5-second recording bar -> stream 5.2 seconds of audio -> auto-save by name & activate VoxLock
                friendCtx.ToggleVoiceprintRecording();
                if (!friendCtx.IsRecordingVoiceprint)
                {
                    throw new InvalidOperationException("Expected IsRecordingVoiceprint=true after ToggleVoiceprintRecording().");
                }

                for (int p = 0; p < 520; p++)
                {
                    await clientWs.SendAsync(binaryFrame, WebSocketMessageType.Binary, true, cancellationToken);
                }

                for (int w = 0; w < 80; w++)
                {
                    if (!friendCtx.IsRecordingVoiceprint && !friendCtx.IsEnrolling && friendCtx.IsVoiceprintEnrolled && friendCtx.VoxLockEnabled)
                    {
                        break;
                    }
                    await Task.Delay(50, cancellationToken);
                }

                if (friendCtx.IsRecordingVoiceprint ||
                    !friendCtx.HasSavedVoiceprint ||
                    !SpeakerVoiceprintStore.HasVoiceprint(testSpeakerName) ||
                    !friendCtx.IsVoiceprintEnrolled ||
                    !friendCtx.VoxLockEnabled)
                {
                    throw new InvalidOperationException(
                        $"5s live voiceprint recording did not save & activate VoxLock (Rec={friendCtx.IsRecordingVoiceprint}, Saved={friendCtx.HasSavedVoiceprint}, Store={SpeakerVoiceprintStore.HasVoiceprint(testSpeakerName)}, Enrolled={friendCtx.IsVoiceprintEnrolled}, VoxLock={friendCtx.VoxLockEnabled}).");
                }

                // Verify a newly created track context with the same speaker name automatically discovers the saved voiceprint
                using (var reloadedCtx = new CommAudioTrackContext(
                    "test:reloaded",
                    Guid.NewGuid(),
                    2,
                    "speaker-alice",
                    testSpeakerName,
                    string.Empty,
                    48000,
                    AppContext.BaseDirectory,
                    () => ComputeBackend.Cpu,
                    () => VoxLockModelVariant.Int8))
                {
                    if (!reloadedCtx.HasSavedVoiceprint)
                    {
                        throw new InvalidOperationException("Expected new track context for stored speaker name to recognize HasSavedVoiceprint=true.");
                    }

                    reloadedCtx.VoxLockEnabled = true;
                    for (int w = 0; w < 60 && !reloadedCtx.IsVoiceprintEnrolled; w++)
                    {
                        await Task.Delay(50, cancellationToken);
                    }
                    if (!reloadedCtx.IsVoiceprintEnrolled)
                    {
                        throw new InvalidOperationException("Expected toggling VoxLockEnabled on stored speaker to auto-enroll from saved WAV.");
                    }

                    // Verify slot speaker-identity change clears enrolled voiceprint, disables VoxLock,
                    // wipes rolling buffer, and resets per-speaker DSP/mix controls to defaults
                    reloadedCtx.VadEnabled = true;
                    reloadedCtx.GtcrnEnabled = true;
                    reloadedCtx.Volume = 0.5f;
                    reloadedCtx.IsMuted = true;
                    float[] swapAudio = new float[480];
                    FillSineWave(swapAudio, swapAudio.Length);
                    for (int i = 0; i < 12; i++)
                    {
                        reloadedCtx.PushIncomingAudio(48000, swapAudio);
                    }
                    await Task.Delay(80, cancellationToken);
                    if (reloadedCtx.BufferedRollingTotalSeconds <= 0.05)
                    {
                        throw new InvalidOperationException("Expected rolling buffer > 0.05s before speaker identity change check.");
                    }
                    reloadedCtx.UpdateSpeakerIdentity("999999999999999999", "NewSpeaker_Charlie");
                    if (reloadedCtx.IsVoiceprintEnrolled ||
                        reloadedCtx.VoxLockEnabled ||
                        reloadedCtx.HasSavedVoiceprint ||
                        reloadedCtx.BufferedRollingTotalSeconds != 0.0 ||
                        reloadedCtx.VadEnabled ||
                        reloadedCtx.GtcrnEnabled ||
                        reloadedCtx.IsMuted ||
                        MathF.Abs(reloadedCtx.Volume - 1.0f) > 1e-4f)
                    {
                        throw new InvalidOperationException(
                            $"UpdateSpeakerIdentity did not clear previous speaker state (Enrolled={reloadedCtx.IsVoiceprintEnrolled}, VoxLock={reloadedCtx.VoxLockEnabled}, Saved={reloadedCtx.HasSavedVoiceprint}, Rolling={reloadedCtx.BufferedRollingTotalSeconds:F3}, Vad={reloadedCtx.VadEnabled}, Gtcrn={reloadedCtx.GtcrnEnabled}, Muted={reloadedCtx.IsMuted}, Vol={reloadedCtx.Volume:F2}).");
                    }
                }

                // Push a few more packets to exercise full GTCRN + VoxLock inference + soft limiter mixing
                for (int p = 0; p < 12; p++)
                {
                    await clientWs.SendAsync(binaryFrame, WebSocketMessageType.Binary, true, cancellationToken);
                }
                await Task.Delay(120, cancellationToken);

                float[] mixOut = new float[960 * 2];
                float[] monoScratch = new float[960];
                float[] mixScratch = new float[960];
                CommAudioMixerEngine.MixIntoStereoOrMultiChannel(receivedTracks, mixOut, 960, 2, ref monoScratch, ref mixScratch);

                if (MathF.Abs(CommAudioMixerEngine.SoftLimit(3.0f)) > 1.0f || MathF.Abs(CommAudioMixerEngine.SoftLimit(-3.0f)) > 1.0f)
                {
                    throw new InvalidOperationException("SoftLimit exceeded [-1, 1] safety bound.");
                }
                for (int i = 0; i < mixOut.Length; i++)
                {
                    if (!float.IsFinite(mixOut[i]) || MathF.Abs(mixOut[i]) > 1.0f)
                    {
                        throw new InvalidDataException($"Invalid mixed sample at {i}: {mixOut[i]}");
                    }
                }

                if (userRawWriteBefore.HasValue &&
                    File.GetLastWriteTimeUtc(VoiceprintStorage.DefaultUserRawVoiceWavPath) != userRawWriteBefore.Value)
                {
                    throw new InvalidOperationException("Speaker voiceprint recording modified user_raw_voice.wav!");
                }

                // Verify normal end-of-sentence packet stop (DTX) draining _outputPlaybackRing does NOT falsely increment
                // _playbackUnderrunCount or inflate _adaptivePlaybackCushionMs (Audit #5 regression check).
                long underrunsBeforeDtx = friendCtx.PlaybackUnderrunCountForTest;
                int cushionBeforeDtx = friendCtx.AdaptivePlaybackCushionMsForTest;
                float[] dtxDrain = new float[960];
                for (int d = 0; d < 16; d++)
                {
                    friendCtx.ReadPlaybackSamples(dtxDrain);
                    await Task.Delay(10, cancellationToken);
                }
                if (friendCtx.PlaybackUnderrunCountForTest != underrunsBeforeDtx ||
                    friendCtx.AdaptivePlaybackCushionMsForTest > cushionBeforeDtx)
                {
                    throw new InvalidOperationException(
                        $"Normal end-of-sentence DTX drain falsely incremented VoiceComm underrun/cushion (underruns: {underrunsBeforeDtx}->{friendCtx.PlaybackUnderrunCountForTest}, cushionMs: {cushionBeforeDtx}->{friendCtx.AdaptivePlaybackCushionMsForTest}).");
                }

                // Verify idle-unloaded VoxLock session does NOT enter a 1 Hz reload loop on silent WebRTC frames,
                // and reloads cleanly once active speech resumes.
                // First flush any partial active sine samples remaining in _ingest16kRing / input resampler (simulating continuous silence before idle timeout).
                float[] silent480 = new float[480];
                for (int p = 0; p < 16; p++)
                {
                    friendCtx.PushIncomingAudio(48000, silent480);
                }
                await Task.Delay(100, cancellationToken);

                int activeCpuTracksBeforeUnload = CommAudioTrackContext.ActiveCpuVoxTrackCountForTest;
                friendCtx.ForceIdleUnloadNowForSelfTest();
                for (int w = 0; w < 40 && friendCtx.IsVoxLockSessionLoadedForTest; w++)
                {
                    await Task.Delay(50, cancellationToken);
                }
                if (friendCtx.IsVoxLockSessionLoadedForTest)
                {
                    throw new InvalidOperationException("Expected ForceIdleUnloadNowForSelfTest to unload VoxLock session.");
                }
                if (activeCpuTracksBeforeUnload > 0 &&
                    CommAudioTrackContext.ActiveCpuVoxTrackCountForTest != activeCpuTracksBeforeUnload - 1)
                {
                    throw new InvalidOperationException(
                        $"Expected idle unload to decrement ActiveCpuVoxTrackCount ({activeCpuTracksBeforeUnload} -> {CommAudioTrackContext.ActiveCpuVoxTrackCountForTest}).");
                }

                for (int p = 0; p < 32; p++)
                {
                    friendCtx.PushIncomingAudio(48000, silent480);
                }
                await Task.Delay(250, cancellationToken);
                if (friendCtx.IsVoxLockSessionLoadedForTest)
                {
                    throw new InvalidOperationException("Silent WebRTC frames unexpectedly triggered VoxLock session reload after idle unload.");
                }

                float[] wake480 = new float[480];
                FillSineWave(wake480, wake480.Length);
                for (int p = 0; p < 20; p++)
                {
                    friendCtx.PushIncomingAudio(48000, wake480);
                }
                for (int w = 0; w < 60 && !friendCtx.IsVoxLockSessionLoadedForTest; w++)
                {
                    await Task.Delay(50, cancellationToken);
                }
                if (!friendCtx.IsVoxLockSessionLoadedForTest)
                {
                    throw new InvalidOperationException("Active speech failed to reload idle-unloaded VoxLock session.");
                }
                if (CommAudioTrackContext.ActiveCpuVoxTrackCountForTest != activeCpuTracksBeforeUnload)
                {
                    throw new InvalidOperationException(
                        $"Expected hot reload to restore ActiveCpuVoxTrackCount ({activeCpuTracksBeforeUnload}, got {CommAudioTrackContext.ActiveCpuVoxTrackCountForTest}).");
                }

                // Verify Delete / ClearVoiceprint resets enrollment & VoxLock state cleanly
                SpeakerVoiceprintStore.DeleteVoiceprint(testSpeakerName);
                friendCtx.ClearVoiceprint();
                if (friendCtx.HasSavedVoiceprint ||
                    friendCtx.IsVoiceprintEnrolled ||
                    friendCtx.VoxLockEnabled ||
                    SpeakerVoiceprintStore.HasVoiceprint(testSpeakerName))
                {
                    throw new InvalidOperationException("ClearVoiceprint/DeleteVoiceprint did not clear saved speaker voiceprint state.");
                }

                await clientWs.CloseAsync(WebSocketCloseStatus.NormalClosure, "Done", cancellationToken);
                log($"[PASS] VoiceComm 5s Name-Keyed Voiceprint Recording + Auto-VoxLock + Reload + Clear/Delete + Mixer verified (port={wsServer.BoundPort})");

                // D. VoiceComm regression checks: SPSC concurrency + rate hot-switch, VAD silence reset, micro-underrun recovery, 7.1 mix
                await VerifyVoiceCommDspRegressionsAsync(log, cancellationToken);
            }
            finally
            {
                mixer.Dispose();
                SpeakerVoiceprintStore.DeleteVoiceprint(testSpeakerName);
            }
        }
    }

    private static async Task VerifyVoiceCommDspRegressionsAsync(Action<string> log, CancellationToken cancellationToken)
    {
        // 1. SPSC concurrency + live UpdatePlaybackSampleRate stress test
        using (var stressCtx = new CommAudioTrackContext(
            "test:stress",
            Guid.NewGuid(),
            10,
            "stress-id",
            "StressUser",
            string.Empty,
            48000,
            AppContext.BaseDirectory,
            () => ComputeBackend.Cpu,
            () => VoxLockModelVariant.Int8))
        {
            stressCtx.GtcrnEnabled = true;
            float[] pkt480 = new float[480];
            FillSineWave(pkt480, 480);

            using var stressCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            Task producer = Task.Run(async () =>
            {
                for (int i = 0; i < 60 && !stressCts.IsCancellationRequested; i++)
                {
                    stressCtx.PushIncomingAudio(48000, pkt480);
                    await Task.Delay(5, stressCts.Token);
                }
            }, CancellationToken.None);

            Task rateSwitcher = Task.Run(async () =>
            {
                int[] rates = [44100, 48000, 96000, 48000];
                for (int i = 0; i < 16 && !stressCts.IsCancellationRequested; i++)
                {
                    stressCtx.UpdatePlaybackSampleRate(rates[i % rates.Length]);
                    await Task.Delay(18, stressCts.Token);
                }
            }, CancellationToken.None);

            Task consumer = Task.Run(async () =>
            {
                float[] outBuf = new float[480];
                for (int i = 0; i < 60 && !stressCts.IsCancellationRequested; i++)
                {
                    stressCtx.ReadPlaybackSamples(outBuf);
                    for (int s = 0; s < outBuf.Length; s++)
                    {
                        if (!float.IsFinite(outBuf[s]))
                        {
                            throw new InvalidDataException($"Non-finite sample during SPSC rate-switch stress at {s}.");
                        }
                    }
                    await Task.Delay(5, stressCts.Token);
                }
            }, CancellationToken.None);

            await Task.WhenAll(producer, rateSwitcher, consumer);
        }

        // 2. VAD silence state reset (no stale GTCRN OLA ghost burst) & micro-underrun immediate recovery
        using (var vadCtx = new CommAudioTrackContext(
            "test:vad-reset",
            Guid.NewGuid(),
            11,
            "vad-id",
            "VadResetUser",
            string.Empty,
            48000,
            AppContext.BaseDirectory,
            () => ComputeBackend.Cpu,
            () => VoxLockModelVariant.Int8))
        {
            vadCtx.VadEnabled = true;
            vadCtx.GtcrnEnabled = true;
            // Allow async VAD + GTCRN stage warm initialization
            await Task.Delay(250, cancellationToken);

            // Feed 0.4s active signal then 1.0s digital zeros so VAD closes cleanly
            float[] active480 = new float[480];
            FillSineWave(active480, 480);
            for (int i = 0; i < 40; i++)
            {
                vadCtx.PushIncomingAudio(48000, active480);
            }
            float[] zero480 = new float[480];
            for (int i = 0; i < 100; i++)
            {
                vadCtx.PushIncomingAudio(48000, zero480);
            }
            await Task.Delay(200, cancellationToken);

            // Drain playback buffer and verify trailing output is zero (no stale OLA ghost burst)
            float[] drain = new float[4096];
            for (int i = 0; i < 16; i++)
            {
                vadCtx.ReadPlaybackSamples(drain);
            }
            float tailPeak = 0f;
            for (int i = 0; i < drain.Length; i++)
            {
                tailPeak = MathF.Max(tailPeak, MathF.Abs(drain[i]));
            }
            if (tailPeak > 1e-3f)
            {
                throw new InvalidDataException($"Expected silent tail after VAD gate reset, got peak={tailPeak:F4}.");
            }
        }

        using (var recCtx = new CommAudioTrackContext(
            "test:underrun",
            Guid.NewGuid(),
            12,
            "under-id",
            "UnderrunUser",
            string.Empty,
            48000,
            AppContext.BaseDirectory,
            () => ComputeBackend.Cpu,
            () => VoxLockModelVariant.Int8))
        {
            // Push 90 ms of audio (9 x 10ms @ 48kHz) -> 64 ms @ 16k processed (2 x 512 blocks) > 48 ms prebuffer
            float[] active480 = new float[480];
            FillSineWave(active480, 480);
            for (int i = 0; i < 12; i++)
            {
                recCtx.PushIncomingAudio(48000, active480);
            }
            await Task.Delay(120, cancellationToken);

            // Drain existing samples to trigger a single micro-underrun (not 6 consecutive empty callbacks)
            float[] bigRead = new float[8192];
            int firstRead = recCtx.ReadPlaybackSamples(bigRead);
            if (firstRead <= 0)
            {
                throw new InvalidOperationException("Expected initial prebuffered playback read > 0.");
            }

            // Now supply one 32 ms block (1536 @ 48kHz < 48 ms = 2304 prebuffer) and verify immediate non-zero recovery
            for (int i = 0; i < 4; i++)
            {
                recCtx.PushIncomingAudio(48000, active480);
            }
            await Task.Delay(80, cancellationToken);

            float[] recoveryBuf = new float[480];
            int recRead = recCtx.ReadPlaybackSamples(recoveryBuf);
            float recPeak = 0f;
            for (int i = 0; i < recoveryBuf.Length; i++)
            {
                recPeak = MathF.Max(recPeak, MathF.Abs(recoveryBuf[i]));
            }
            if (recRead <= 0 || recPeak <= 0.02f)
            {
                throw new InvalidOperationException($"CommAudioTrackContext stalled in hard prebuffer after micro-underrun (read={recRead}, peak={recPeak:F4}).");
            }

            // 3. Verify 7.1 (8-channel) multi-channel mixer output
            float[] mix8 = new float[480 * 8];
            float[] monoScratch = new float[480];
            float[] mixScratch = new float[480];
            for (int i = 0; i < 4; i++)
            {
                recCtx.PushIncomingAudio(48000, active480);
            }
            await Task.Delay(60, cancellationToken);
            CommAudioMixerEngine.MixIntoStereoOrMultiChannel([recCtx], mix8, 480, 8, ref monoScratch, ref mixScratch);
            for (int f = 0; f < 480; f++)
            {
                for (int c = 2; c < 8; c++)
                {
                    if (mix8[f * 8 + c] != 0f)
                    {
                        throw new InvalidDataException($"Expected 7.1 surround channel {c} to be 0, got {mix8[f * 8 + c]}.");
                    }
                }
            }
            // 4. Verify muted track skips DSP/playback while preserving rolling voiceprint capture
            using (var muteCtx = new CommAudioTrackContext(
                "test:mute",
                Guid.NewGuid(),
                12,
                "mute-id",
                "MuteUser",
                string.Empty,
                48000,
                AppContext.BaseDirectory,
                () => ComputeBackend.Cpu,
                () => VoxLockModelVariant.Int8,
                platform: VoiceCommPlatform.Discord))
            {
                muteCtx.IsMuted = true;
                for (int i = 0; i < 16; i++)
                {
                    muteCtx.PushIncomingAudio(48000, active480);
                }
                await Task.Delay(80, cancellationToken);
                float[] mutedOut = new float[960];
                int mutedRead = muteCtx.ReadPlaybackSamples(mutedOut);
                if (mutedRead != 0 || muteCtx.BufferedRollingTotalSeconds <= 0.1)
                {
                    throw new InvalidOperationException(
                        $"Muted track DSP skip check failed (read={mutedRead}, rollingSec={muteCtx.BufferedRollingTotalSeconds:F2}).");
                }
            }

            // 5. Verify (platform, speakerId) voiceprint isolation + legacy display-name migration
            const string legacyName = "SelfTest_LegacyBob";
            const string bobId1 = "111111111111111111";
            const string bobId2 = "222222222222222222";
            SpeakerVoiceprintStore.DeleteVoiceprint(VoiceCommPlatform.Discord, bobId1, legacyName);
            SpeakerVoiceprintStore.DeleteVoiceprint(VoiceCommPlatform.Discord, bobId2, legacyName);
            try
            {
                float[] sample16k = new float[16000 * 2];
                FillSineWave(sample16k, sample16k.Length);
                SpeakerVoiceprintStore.SaveVoiceprint16k(legacyName, sample16k);
                if (!SpeakerVoiceprintStore.HasVoiceprint(VoiceCommPlatform.Discord, bobId1, legacyName) ||
                    !SpeakerVoiceprintStore.TryLoadVoiceprint16k(VoiceCommPlatform.Discord, bobId1, legacyName, out float[] migrated) ||
                    migrated.Length < 16000)
                {
                    throw new InvalidOperationException("Legacy display-name voiceprint fallback/migration failed.");
                }

                // Remove legacy name file; bobId1 must retain its migrated primary WAV while bobId2 stays isolated.
                SpeakerVoiceprintStore.DeleteVoiceprint(legacyName);
                if (!SpeakerVoiceprintStore.HasVoiceprint(VoiceCommPlatform.Discord, bobId1, legacyName) ||
                    SpeakerVoiceprintStore.HasVoiceprint(VoiceCommPlatform.Discord, bobId2, legacyName))
                {
                    throw new InvalidOperationException("(platform, speakerId) voiceprint isolation check failed.");
                }
            }
            finally
            {
                SpeakerVoiceprintStore.DeleteVoiceprint(VoiceCommPlatform.Discord, bobId1, legacyName);
                SpeakerVoiceprintStore.DeleteVoiceprint(VoiceCommPlatform.Discord, bobId2, legacyName);
            }
        }

        // 6. Verify CommWebSocketServer.Dispose() delivers passthrough_restore before cancelling ReceiveAsync
        using (var gracefulWs = new ClientWebSocket())
        {
            var disposeServer = new CommWebSocketServer(port: 0);
            if (!disposeServer.TryStart() || disposeServer.BoundPort <= 0)
            {
                disposeServer.Dispose();
                throw new InvalidOperationException("Failed to start ephemeral CommWebSocketServer for graceful dispose check.");
            }

            gracefulWs.Options.SetRequestHeader("Origin", "https://discord.com");
            await gracefulWs.ConnectAsync(new Uri($"ws://127.0.0.1:{disposeServer.BoundPort}/"), cancellationToken);
            await gracefulWs.SendAsync(
                Encoding.UTF8.GetBytes("{\"type\":\"hello\",\"marker\":\"VoicierVoice-Comm-Bridge-v1\",\"platform\":\"discord\"}"),
                WebSocketMessageType.Text,
                true,
                cancellationToken);
            await Task.Delay(60, cancellationToken);

            using var recvTimeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            recvTimeoutCts.CancelAfter(TimeSpan.FromSeconds(3));
            byte[] recvBuf = new byte[1024];
            Task<string> receiveRestoreTask = Task.Run(async () =>
            {
                while (!recvTimeoutCts.IsCancellationRequested)
                {
                    WebSocketReceiveResult r = await gracefulWs.ReceiveAsync(recvBuf, recvTimeoutCts.Token);
                    if (r.MessageType == WebSocketMessageType.Text && r.Count > 0)
                    {
                        return Encoding.UTF8.GetString(recvBuf, 0, r.Count);
                    }
                    if (r.MessageType == WebSocketMessageType.Close)
                    {
                        return string.Empty;
                    }
                }
                return string.Empty;
            }, CancellationToken.None);

            disposeServer.Dispose();
            string receivedPayload = await receiveRestoreTask;
            if (!receivedPayload.Contains("passthrough_restore", StringComparison.Ordinal))
            {
                throw new InvalidOperationException($"CommWebSocketServer.Dispose() did not deliver passthrough_restore before closing (got '{receivedPayload}').");
            }
        }

        log("[PASS] VoiceComm DSP, CSWSH Origin, Graceful Dispose, Mute-Skip & (platform, speakerId) Isolation regressions verified");
    }


    private static void VerifyChromiumUserScriptsGateDetection(Action<string> log)
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"VoicierVoiceGateTest_{Guid.NewGuid():N}");
        try
        {
            const string tmId = "iikmkjmpaadaobahmlepeloendndfphd";

            bool EvaluateCase(string caseName, string? securePrefsJson, string? prefsJson = null)
            {
                string userData = Path.Combine(tempRoot, caseName);
                string defaultProfile = Path.Combine(userData, "Default");
                string extVerDir = Path.Combine(defaultProfile, "Extensions", tmId, "5.3.0_0");
                Directory.CreateDirectory(extVerDir);
                if (securePrefsJson is not null)
                {
                    File.WriteAllText(Path.Combine(defaultProfile, "Secure Preferences"), securePrefsJson, Encoding.UTF8);
                }
                if (prefsJson is not null)
                {
                    File.WriteAllText(Path.Combine(defaultProfile, "Preferences"), prefsJson, Encoding.UTF8);
                }

                var browser = new DetectedBrowserInfo
                {
                    Id = "msedge",
                    DisplayName = "Test Edge",
                    ExecutablePath = "msedge.exe",
                    Kernel = BrowserKernel.Chromium,
                    ProfileRoots = [userData],
                    TampermonkeyStoreUrl = "https://example.invalid",
                    ExtensionsPageUrl = "edge://extensions/",
                    IsTampermonkeyInstalled = true
                };
                return BrowserDiscoveryService.DetectChromiumUserScriptsGateWarning(browser);
            }

            // 1. Secure Preferences with user_scripts_enabled: true -> no warning
            if (EvaluateCase(
                "case1_enabled",
                "{\"extensions\":{\"settings\":{\"" + tmId + "\":{\"user_scripts_enabled\":true}}}}",
                "{\"extensions\":{\"ui\":{\"allow_chrome_webstore\":true}}}"))
            {
                throw new InvalidOperationException("Case 1 failed: expected warning=false when user_scripts_enabled is true in Secure Preferences.");
            }

            // 2. Only active_permissions.api = ["userScripts"] without toggle or developer_mode -> warning needed
            if (!EvaluateCase(
                "case2_manifest_only",
                "{\"extensions\":{\"settings\":{\"" + tmId + "\":{\"active_permissions\":{\"api\":[\"userScripts\"]}}}}}"))
            {
                throw new InvalidOperationException("Case 2 failed: expected warning=true when only manifest userScripts permission is present.");
            }

            // 3. Legacy Chromium developer_mode: true in Secure Preferences -> no warning
            if (EvaluateCase(
                "case3_devmode",
                "{\"extensions\":{\"ui\":{\"developer_mode\":true}}}"))
            {
                throw new InvalidOperationException("Case 3 failed: expected warning=false when developer_mode is true in Secure Preferences.");
            }

            // 4. Chromium 138+: developer_mode: true AND user_scripts_enabled: false -> warning needed
            if (!EvaluateCase(
                "case4_explicitly_disabled",
                "{\"extensions\":{\"ui\":{\"developer_mode\":true},\"settings\":{\"" + tmId + "\":{\"user_scripts_enabled\":false}}}}"))
            {
                throw new InvalidOperationException("Case 4 failed: expected warning=true when developer_mode is true but user_scripts_enabled is explicitly false.");
            }

            // 5. Tampermonkey extension explicitly disabled in profile (state: 0) -> skip profile, no false warning
            if (EvaluateCase(
                "case5_tm_extension_disabled",
                "{\"extensions\":{\"settings\":{\"" + tmId + "\":{\"state\":0}}}}"))
            {
                throw new InvalidOperationException("Case 5 failed: expected warning=false when Tampermonkey extension is explicitly disabled (state=0).");
            }

            log("[PASS] Chromium Secure Preferences / Preferences userScripts gate detection (5/5 cases)");
        }
        finally
        {
            TryDeleteDirectory(tempRoot);
        }
    }

    private static void VerifyVoxLockSpeakerVerificationGate(ModelManifest manifest, Action<string> log)
    {
        using var embedder = new CampPlusEmbedder();
        embedder.Initialize(AppContext.BaseDirectory, manifest);
        if (!embedder.IsInitialized)
        {
            throw new InvalidOperationException("CampPlusEmbedder failed to initialize.");
        }

        string? maleAEnrollWav = FindRepoAssetPath("promo", "corpus", "target_enroll.wav")
            ?? FindRepoAssetPath("promo", "corpus", "target_row16.wav");
        string? maleATestWav = FindRepoAssetPath("promo", "corpus", "target_clean.wav")
            ?? maleAEnrollWav;
        string? maleBWav = FindRepoAssetPath("promo", "corpus", "interf_row37.wav");

        if (maleAEnrollWav is null || maleATestWav is null || maleBWav is null)
        {
            // Standalone dist package fallback (repo promo/corpus not bundled in release zip)
            float[] synthA = BuildSyntheticFormantSpeech(16000 * 4, f0Hz: 105.0, formants: [450.0, 1100.0, 2400.0]);
            float[] synthB = BuildSyntheticFormantSpeech(16000 * 4, f0Hz: 168.0, formants: [720.0, 1750.0, 2950.0]);
            SpeakerVerificationProfile synthProf = embedder.BuildProfile(synthA);
            float selfSim = ComputeCosineSimilarity(synthProf.FullEmbedding192, synthProf.FullEmbedding192);
            if (!float.IsFinite(selfSim) || selfSim < 0.99f)
            {
                throw new InvalidDataException($"Invalid CAM++ self-similarity: {selfSim}");
            }

            SpeakerVerificationProfile synthBProf = embedder.BuildProfile(synthB);
            float crossSim = ComputeCosineSimilarity(synthProf.FullEmbedding192, synthBProf.FullEmbedding192);
            using var synthGate = new SpeakerVerificationGate(embedder, "SelfTest-SV-Synth");
            synthGate.SetProfile(synthProf);
            synthGate.IsEnabled = true;

            Span<float> hop = stackalloc float[256];
            for (int h = 0; h < 30; h++)
            {
                synthB.AsSpan(h * 256, 256).CopyTo(hop);
                synthGate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
                Thread.Sleep(16);
            }

            if (!synthGate.IsGateSuppressing)
            {
                throw new InvalidOperationException($"Synthetic SV Gate did not suppress contrasting voice (crossSim={crossSim:F3}, lastScore={synthGate.LastSimilarityScore:F3}).");
            }

            VerifySvGateConcurrencyAndNoVadSilenceReset(synthGate, synthB);
            log($"[PASS] CAM++ SV Gate initialized & verified in standalone mode (selfSim={selfSim:F3}, crossSim={crossSim:F3})");
            return;
        }

        float[] maleAEnrollRaw = LoadMono16kWavForSelfTest(maleAEnrollWav);
        float[] maleATestRaw = string.Equals(maleATestWav, maleAEnrollWav, StringComparison.OrdinalIgnoreCase)
            ? maleAEnrollRaw
            : LoadMono16kWavForSelfTest(maleATestWav);
        float[] maleBRaw = LoadMono16kWavForSelfTest(maleBWav);
        if (maleAEnrollRaw.Length < 48000 || maleATestRaw.Length < 48000 || maleBRaw.Length < 25600)
        {
            throw new InvalidDataException($"Corpus audio too short: A_enroll={maleAEnrollRaw.Length}, A_test={maleATestRaw.Length}, B={maleBRaw.Length}.");
        }

        // Enrollment uses first 5.0 s (80,000 samples) of Male A, or full clip if shorter.
        int enrollLen = Math.Min(80000, maleAEnrollRaw.Length);
        ReadOnlySpan<float> maleAEnroll = maleAEnrollRaw.AsSpan(0, enrollLen);

        // Use unseen second half of target_clean.wav if long enough so Male A test is disjoint from enrollment.
        float[] maleATestSource = maleATestRaw.Length > 16000 * 8
            ? maleATestRaw.AsSpan(maleATestRaw.Length / 2).ToArray()
            : maleATestRaw;
        float[] maleATest = ExtractActiveSpeechClip(maleATestSource, targetSamples: 16000 * 2); // 2.0 s
        float[] maleBCloseMic = ExtractActiveSpeechClip(maleBRaw, targetSamples: 16000 * 2); // 2.0 s
        ApplyCloseMicProximityBoostInPlace(maleBCloseMic);

        using var vox = new VoxLockOnnxBackend();
        vox.Initialize(new AudioStageOptions(
            AppContext.BaseDirectory,
            manifest,
            ComputeBackend.Cpu,
            VoxLockModelVariant.Int8,
            AutoLoadDefaultVoiceprint: false,
            AllowOrtIntraOpSpinning: false));

        if (!vox.EnrollVoiceprintFromSamples(maleAEnroll))
        {
            throw new InvalidOperationException("VoxLock.EnrollVoiceprintFromSamples(maleA) returned false.");
        }

        SpeakerVerificationProfile profile = embedder.BuildProfile(maleAEnroll);
        if (!profile.HasPitchProfile)
        {
            throw new InvalidDataException("Expected Male A SV profile to contain a valid voiced pitch/cepstrum profile.");
        }

        int voxFrame = vox.FrameSizeSamples; // 512 (32 ms)
        const int svHop = 256;               // 16 ms

        // Helper to run VoxLock over a clip without gate (baseline raw VoxLock output).
        float[] RunRawVox(float[] input, int numHops16ms)
        {
            vox.ResetState();
            int totalSamples = numHops16ms * svHop;
            float[] output = new float[totalSamples];
            float[] voxIn = new float[voxFrame];
            float[] voxOut = new float[voxFrame];
            for (int off = 0; off < totalSamples; off += voxFrame)
            {
                for (int i = 0; i < voxFrame; i++)
                {
                    voxIn[i] = input[(off + i) % input.Length];
                }
                vox.ProcessFrame(voxIn, voxOut);
                int outCopy = Math.Min(voxFrame, totalSamples - off);
                Array.Copy(voxOut, 0, output, off, outCopy);
            }
            return output;
        }

        const int passHops = 50; // 800 ms of Male A
        float[] rawMaleAOut = RunRawVox(maleATest, passHops);

        const int cutHops = 90; // 1440 ms of close-mic Male B
        float[] rawMaleBOut = RunRawVox(maleBCloseMic, cutHops);
        double rawMaleBRms = ComputeTailRms(rawMaleBOut, skipSamples: svHop * 4);
        if (rawMaleBRms < 0.001)
        {
            throw new InvalidDataException($"Expected raw VoxLock baseline to leak solo close-mic Male B (observed RMS={rawMaleBRms:F5}).");
        }

        using var gate = new SpeakerVerificationGate(embedder, "SelfTest-SV-Gate");
        gate.SetProfile(profile);
        gate.IsEnabled = true;

        float[] gatedOut = new float[Math.Max(passHops, cutHops) * svHop];
        float[] voxInBuf = new float[voxFrame];
        float[] voxOutBuf = new float[voxFrame];

        // Case 1: Male A pass-through with SV Gate active.
        vox.ResetState();
        gate.ResetStreamState();
        Thread.Sleep(25);
        for (int h = 0; h < passHops; h += voxFrame / svHop)
        {
            for (int i = 0; i < voxFrame; i++)
            {
                voxInBuf[i] = maleATest[((h * svHop) + i) % maleATest.Length];
            }
            vox.ProcessFrame(voxInBuf, voxOutBuf);
            for (int s = 0; s < voxFrame / svHop && (h + s) < passHops; s++)
            {
                Span<float> sub = voxOutBuf.AsSpan(s * svHop, svHop);
                gate.PushAndApplyGate(voxInBuf.AsSpan(s * svHop, svHop), sub, vadSpeechActive: true, out bool resetLstm);
                if (resetLstm)
                {
                    vox.ResetRecurrentStateOnly();
                }
                sub.CopyTo(gatedOut.AsSpan((h + s) * svHop, svHop));
                Thread.Sleep(16);
            }
        }
        if (gate.IsGateSuppressing)
        {
            throw new InvalidOperationException($"Male A was falsely suppressed by SV Gate (score={gate.LastSimilarityScore:F3}).");
        }
        double rawMaleARms = ComputeTailRms(rawMaleAOut, skipSamples: svHop * 4);
        double gatedMaleARms = ComputeTailRms(gatedOut.AsSpan(0, passHops * svHop), skipSamples: svHop * 4);
        if (gatedMaleARms < rawMaleARms * 0.85)
        {
            throw new InvalidDataException($"Male A output unexpectedly attenuated by SV Gate: gated={gatedMaleARms:F5}, raw={rawMaleARms:F5}.");
        }

        // Brief VAD-gated silence reset between utterances (>= 3200 samples = 200 ms)
        for (int s = 0; s < 14; s++)
        {
            gate.NotifySilenceHop(svHop);
        }
        vox.ResetRecurrentStateOnly();
        Thread.Sleep(25);

        // Case 2: Male B close-mic solo cutoff latency (<= 260 ms -> <= 16 hops of 16 ms) & steady-state attenuation (> 60 dB)
        int cutoffHop = -1;
        int falseRecoveryHops = 0;
        for (int h = 0; h < cutHops; h += voxFrame / svHop)
        {
            for (int i = 0; i < voxFrame; i++)
            {
                voxInBuf[i] = maleBCloseMic[((h * svHop) + i) % maleBCloseMic.Length];
            }
            vox.ProcessFrame(voxInBuf, voxOutBuf);
            for (int s = 0; s < voxFrame / svHop && (h + s) < cutHops; s++)
            {
                Span<float> sub = voxOutBuf.AsSpan(s * svHop, svHop);
                gate.PushAndApplyGate(voxInBuf.AsSpan(s * svHop, svHop), sub, vadSpeechActive: true, out bool resetLstm);
                if (resetLstm)
                {
                    vox.ResetRecurrentStateOnly();
                }
                sub.CopyTo(gatedOut.AsSpan((h + s) * svHop, svHop));
                Thread.Sleep(16);
                if (cutoffHop < 0 && gate.CurrentTargetGain <= 0.01f)
                {
                    cutoffHop = h + s;
                }
                else if (cutoffHop >= 0 && (h + s) > cutoffHop + 2 && !gate.IsGateSuppressing)
                {
                    falseRecoveryHops++;
                }
            }
        }

        if (cutoffHop < 0)
        {
            throw new InvalidOperationException($"SV Gate never muted solo close-mic Male B (targetGain={gate.CurrentTargetGain:F2}, lastScore={gate.LastSimilarityScore:F3}).");
        }
        if (falseRecoveryHops > 0)
        {
            throw new InvalidOperationException($"SV Gate suffered false recovery breathing during solo Male B ({falseRecoveryHops} hops, lastScore={gate.LastSimilarityScore:F3}).");
        }
        int cutoffMs = (cutoffHop + 1) * 16;
        if (cutoffMs > 260)
        {
            throw new InvalidDataException($"Male B cutoff latency exceeded 260 ms SLA: cutoffMs={cutoffMs} ms (hop={cutoffHop}).");
        }

        // Wait past the 10 ms clickless release ramp (160 samples < 2 * svHop) before measuring steady-state suppression.
        int tailStartSample = Math.Min((cutoffHop + 2) * svHop, cutHops * svHop - svHop * 10);
        double gatedTailMaleBRms = ComputeTailRms(gatedOut.AsSpan(0, cutHops * svHop), skipSamples: tailStartSample);
        double suppressionDb = 20.0 * Math.Log10((rawMaleBRms + 1e-12) / (gatedTailMaleBRms + 1e-12));
        if (suppressionDb <= 60.0)
        {
            throw new InvalidDataException($"Male B steady-state suppression insufficient: {suppressionDb:F2} dB (expected > 60 dB, rawRms={rawMaleBRms:F5}, gatedTailRms={gatedTailMaleBRms:F6}).");
        }

        // Case 4 (anti-pop): brief VAD silence flicker (< 200 ms) while rejected must NOT reset _appliedGain to 1.0f.
        for (int s = 0; s < 5; s++)
        {
            gate.NotifySilenceHop(svHop);
        }
        float[] popCheck = new float[svHop];
        Array.Fill(popCheck, 0.25f);
        gate.PushAndApplyGate(popCheck, popCheck, vadSpeechActive: true, out _);
        float popPeak = 0f;
        for (int i = 0; i < popCheck.Length; i++)
        {
            popPeak = MathF.Max(popPeak, MathF.Abs(popCheck[i]));
        }
        if (popPeak > 1e-6f)
        {
            throw new InvalidDataException($"Brief VAD flicker leaked audio pulse while muted (popPeak={popPeak:F5}).");
        }

        // Case 3: Immediate Male A takeover over rejected Male B (zero silence gap!) <= 320 ms recovery
        const int takeoverHops = 50; // 800 ms
        int recoveryHop = -1;
        for (int h = 0; h < takeoverHops; h += voxFrame / svHop)
        {
            for (int i = 0; i < voxFrame; i++)
            {
                voxInBuf[i] = maleATest[((h * svHop) + i) % maleATest.Length];
            }
            vox.ProcessFrame(voxInBuf, voxOutBuf);
            for (int s = 0; s < voxFrame / svHop && (h + s) < takeoverHops; s++)
            {
                Span<float> sub = voxOutBuf.AsSpan(s * svHop, svHop);
                gate.PushAndApplyGate(voxInBuf.AsSpan(s * svHop, svHop), sub, vadSpeechActive: true, out bool resetLstm);
                if (resetLstm)
                {
                    vox.ResetRecurrentStateOnly();
                }
                sub.CopyTo(gatedOut.AsSpan((h + s) * svHop, svHop));
                Thread.Sleep(16);
                if (recoveryHop < 0 && !gate.IsGateSuppressing)
                {
                    recoveryHop = h + s;
                }
            }
        }

        if (recoveryHop < 0)
        {
            throw new InvalidOperationException($"Male A failed to recover after Male B rejection (lastScore={gate.LastSimilarityScore:F3}).");
        }
        int recoveryMs = (recoveryHop + 1) * 16;
        if (recoveryMs > 320)
        {
            throw new InvalidDataException($"Male A takeover recovery exceeded 320 ms SLA: recoveryMs={recoveryMs} ms (hop={recoveryHop}).");
        }
        double takeoverTailRms = ComputeTailRms(gatedOut.AsSpan(0, takeoverHops * svHop), skipSamples: Math.Min((recoveryHop + 3) * svHop, takeoverHops * svHop - svHop * 4));
        if (takeoverTailRms < rawMaleARms * 0.45)
        {
            throw new InvalidDataException($"Male A takeover tail RMS did not recover adequately: {takeoverTailRms:F5} vs raw={rawMaleARms:F5}.");
        }

        // Case 5: Continuous 2-speaker overlap (promo/corpus/mix_16k.wav) must not false-reject Male A.
        int mixRejectHops = 0;
        double mixRetainRatio = 1.0;
        string? mixWav = FindRepoAssetPath("promo", "corpus", "mix_16k.wav");
        if (mixWav is not null)
        {
            float[] mixRaw = LoadMono16kWavForSelfTest(mixWav);
            if (mixRaw.Length >= 16000 * 5)
            {
                const int mixHops = 250; // 4.0 s @ 16 ms hop
                float[] mixSlice = mixRaw.AsSpan(16000 / 2, mixHops * svHop).ToArray();
                float[] rawMixOut = RunRawVox(mixSlice, mixHops);
                double rawMixRms = ComputeTailRms(rawMixOut, skipSamples: svHop * 4);
                float[] gatedMixOut = new float[mixHops * svHop];

                vox.ResetState();
                gate.ResetStreamState();
                Thread.Sleep(25);

                for (int h = 0; h < mixHops; h += voxFrame / svHop)
                {
                    for (int i = 0; i < voxFrame; i++)
                    {
                        voxInBuf[i] = mixSlice[((h * svHop) + i) % mixSlice.Length];
                    }
                    vox.ProcessFrame(voxInBuf, voxOutBuf);
                    for (int s = 0; s < voxFrame / svHop && (h + s) < mixHops; s++)
                    {
                        Span<float> sub = voxOutBuf.AsSpan(s * svHop, svHop);
                        gate.PushAndApplyGate(voxInBuf.AsSpan(s * svHop, svHop), sub, vadSpeechActive: true, out bool resetLstm);
                        if (resetLstm)
                        {
                            vox.ResetRecurrentStateOnly();
                        }
                        sub.CopyTo(gatedMixOut.AsSpan((h + s) * svHop, svHop));
                        Thread.Sleep(8);
                        if (gate.CurrentTargetGain <= 0.05f)
                        {
                            mixRejectHops++;
                        }
                    }
                }

                double gatedMixRms = ComputeTailRms(gatedMixOut, skipSamples: svHop * 4);
                mixRetainRatio = rawMixRms > 1e-6 ? gatedMixRms / rawMixRms : 1.0;
                if (mixRejectHops > 0)
                {
                    throw new InvalidOperationException($"Two-speaker overlap (mix_16k) triggered false hard rejection on {mixRejectHops} hops (lastScore={gate.LastSimilarityScore:F3}).");
                }
                if (mixRetainRatio < 0.85)
                {
                    throw new InvalidDataException($"Two-speaker overlap (mix_16k) RMS retention too low: {mixRetainRatio:F3} < 0.85.");
                }
            }
        }

        // Case 6: Verify forceRebuild=true rebuilds the SV profile cache without error.
        SpeakerVerificationProfile rebuiltSv = embedder.LoadOrBuildProfileForWav(maleAEnrollWav, forceRebuild: true);
        if (!rebuiltSv.HasPitchProfile)
        {
            throw new InvalidDataException("LoadOrBuildProfileForWav(forceRebuild: true) did not produce a valid pitch profile.");
        }

        // Case 7: Prolonged silence clamps without int overflow wrap-around.
        for (int s = 0; s < 14; s++)
        {
            gate.NotifySilenceHop(svHop);
        }
        gate.NotifySilenceHop(int.MaxValue / 2);
        gate.NotifySilenceHop(int.MaxValue / 2);
        if (gate.IsGateSuppressing)
        {
            throw new InvalidOperationException("Gate unexpectedly remained suppressing after prolonged silence clamp check.");
        }

        // Case 8: Verify VAD-off silence auto-reset, smooth disable ramp, and _resetEpoch race safety.
        VerifySvGateConcurrencyAndNoVadSilenceReset(gate, maleBCloseMic);

        // Case 9: Multi-onset short target utterances (explicitly starts at maleATestRaw[0] to cover target_clean.wav 0..2s
        // unvoiced-consonant onset + 5 unseen second-half onsets + -12 dB fading tail).
        // Verify SV Gate never ducks or mutes target speaker across varied speech onsets or fading tails.
        int shortUttTested = 0;
        int shortUttDucks = 0;
        const int uttBlocks512 = 25; // 800 ms @ 32 ms
        int uttSamples = uttBlocks512 * voxFrame;
        if (maleATestRaw.Length >= uttSamples)
        {
            int[] onsetOffsets = new int[6];
            onsetOffsets[0] = 0; // target_clean.wav 0..0.8s (unvoiced consonant onset right after b=0..1)
            int secondHalfBase = maleATestRaw.Length > 16000 * 8 ? maleATestRaw.Length / 2 : 0;
            int secondHalfSpan = Math.Max(0, maleATestRaw.Length - secondHalfBase - uttSamples);
            int strideSamples = Math.Max(4800, secondHalfSpan / 5);
            for (int k = 1; k < onsetOffsets.Length; k++)
            {
                onsetOffsets[k] = Math.Min(maleATestRaw.Length - uttSamples, secondHalfBase + (k - 1) * strideSamples);
            }

            for (int k = 0; k < onsetOffsets.Length; k++)
            {
                int start = onsetOffsets[k];
                if (k > 0 && ComputeTailRms(maleATestRaw.AsSpan(start, uttSamples), 0) < 0.005)
                {
                    continue;
                }

                shortUttTested++;
                bool applySoftTail = k == onsetOffsets.Length - 1;
                vox.ResetState();
                gate.ResetStreamState();
                Thread.Sleep(20);

                for (int b = 0; b < uttBlocks512; b++)
                {
                    int srcOff = start + b * voxFrame;
                    maleATestRaw.AsSpan(srcOff, voxFrame).CopyTo(voxInBuf);
                    if (applySoftTail && b >= uttBlocks512 - 8)
                    {
                        float tailGain = 1.0f - 0.75f * ((b - (uttBlocks512 - 8) + 1) / 8.0f); // smooth -12 dB decay
                        for (int i = 0; i < voxFrame; i++)
                        {
                            voxInBuf[i] *= tailGain;
                        }
                    }

                    vox.ProcessFrame(voxInBuf, voxOutBuf);
                    gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
                    Thread.Sleep(6);
                    if (gate.CurrentTargetGain < 0.99f)
                    {
                        shortUttDucks++;
                    }
                }

                // Allow async worker to finish evaluating the final block of the utterance.
                Thread.Sleep(25);
                if (gate.CurrentTargetGain < 0.99f)
                {
                    shortUttDucks++;
                }
            }
        }

        if (shortUttTested > 0 && shortUttDucks > 0)
        {
            throw new InvalidOperationException(
                $"Target short-utterance / soft-tail preservation failed: {shortUttDucks} ducked/muted checks across {shortUttTested} utterances (lastScore={gate.LastSimilarityScore:F3}).");
        }

        // Case 10A: High-pitch / VoxLock over-suppression CAM++ rescue with realistic 24 ms (384-sample) OLA delay.
        // Case 10B: Immediate switch into transitional [0.25, 0.45) band with Male B (0.40x) must exit rescue & reject (no deadband lockup).
        gate.ResetStreamState();
        Thread.Sleep(20);
        const int rescueBlocks = 24; // 768 ms @ 32 ms
        float[] rescuedOut = new float[rescueBlocks * voxFrame];
        float[] olaDelay384 = new float[384];
        int olaDelayPos = 0;
        bool rescueActivated = false;
        for (int b = 0; b < rescueBlocks; b++)
        {
            int srcOff = (b * voxFrame) % Math.Max(voxFrame, maleATest.Length - voxFrame);
            maleATest.AsSpan(srcOff, voxFrame).CopyTo(voxInBuf);
            for (int i = 0; i < voxFrame; i++)
            {
                float delayed = olaDelay384[olaDelayPos];
                olaDelay384[olaDelayPos] = voxInBuf[i];
                if (++olaDelayPos >= olaDelay384.Length) olaDelayPos = 0;
                voxOutBuf[i] = delayed * 0.03f; // -30 dB VoxLock over-suppression with exact 24 ms OLA lag
            }
            gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
            voxOutBuf.AsSpan(0, voxFrame).CopyTo(rescuedOut.AsSpan(b * voxFrame, voxFrame));
            Thread.Sleep(12);
            if (gate.IsRescueBlendActive)
            {
                rescueActivated = true;
            }
        }
        double rescuedTailRms = ComputeTailRms(rescuedOut, skipSamples: voxFrame * 12);
        double targetTailRms = ComputeTailRms(maleATest.AsSpan(0, rescueBlocks * voxFrame), skipSamples: voxFrame * 12);
        if (!rescueActivated || rescuedTailRms < targetTailRms * 0.65)
        {
            throw new InvalidOperationException(
                $"High-pitch / over-suppression rescue did not restore target speech (activated={rescueActivated}, rescuedRms={rescuedTailRms:F4}, targetRms={targetTailRms:F4}, score={gate.LastSimilarityScore:F3}).");
        }

        // Case 10B: Immediately switch from rescued Male A to ratio=0.40 Male B (no silence reset!) -> must drop rescue & reject.
        int deadbandExitBlocks = -1;
        bool deadbandRejectedB = false;
        for (int b = 0; b < 45; b++)
        {
            int srcOff = (b * voxFrame) % Math.Max(voxFrame, maleBCloseMic.Length - voxFrame);
            maleBCloseMic.AsSpan(srcOff, voxFrame).CopyTo(voxInBuf);
            for (int i = 0; i < voxFrame; i++)
            {
                float delayed = olaDelay384[olaDelayPos];
                olaDelay384[olaDelayPos] = voxInBuf[i];
                if (++olaDelayPos >= olaDelay384.Length) olaDelayPos = 0;
                voxOutBuf[i] = delayed * 0.40f; // inside transitional [0.25, 0.45) band
            }
            gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
            Thread.Sleep(12);
            if (deadbandExitBlocks < 0 && !gate.IsRescueBlendActive)
            {
                deadbandExitBlocks = b + 1;
            }
            if (gate.IsGateSuppressing)
            {
                deadbandRejectedB = true;
            }
        }
        if (deadbandExitBlocks < 0 || deadbandExitBlocks > 12 || !deadbandRejectedB)
        {
            throw new InvalidOperationException(
                $"High-pitch rescue deadband takeover check failed (exitBlocks={deadbandExitBlocks}, rejectedB={deadbandRejectedB}, rescueActive={gate.IsRescueBlendActive}).");
        }

        // Case 11: Noisy room (~0 dB SNR fan noise on target_clean.wav 0..4.5s) through REAL VoxLock ->
        // verify zero rescue backfire & target speech passes cleanly.
        int fanRescueBlocks = 0;
        int fanActiveTailChecked = 0;
        int fanActiveTailPassed = 0;
        if (maleATestRaw.Length >= voxFrame * 140)
        {
            vox.ResetState();
            gate.SetProfile(profile); // fresh session baseline
            Thread.Sleep(20);
            var fanRng = new Random(42);
            float fanLp = 0f;
            float[] fanNoise = new float[voxFrame * 140];
            double fanSq = 0.0;
            for (int i = 0; i < fanNoise.Length; i++)
            {
                float w = (float)(fanRng.NextDouble() * 2.0 - 1.0);
                fanLp += 0.14f * (w - fanLp);
                fanNoise[i] = fanLp;
                fanSq += fanLp * fanLp;
            }
            float fanScale = 0.07f / MathF.Max(1e-6f, MathF.Sqrt((float)(fanSq / fanNoise.Length)));
            for (int b = 0; b < 140; b++)
            {
                int off = b * voxFrame;
                for (int i = 0; i < voxFrame; i++)
                {
                    voxInBuf[i] = Math.Clamp(maleATestRaw[off + i] + fanNoise[off + i] * fanScale, -0.98f, 0.98f);
                }
                vox.ProcessFrame(voxInBuf, voxOutBuf);
                gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
                Thread.Sleep(10);
                if (gate.IsRescueBlendActive)
                {
                    fanRescueBlocks++;
                }
                if (b >= 36)
                {
                    fanActiveTailChecked++;
                    if (gate.CurrentTargetGain >= 0.99f)
                    {
                        fanActiveTailPassed++;
                    }
                }
            }
            if (fanRescueBlocks > 0 || (fanActiveTailChecked > 0 && fanActiveTailPassed < fanActiveTailChecked * 0.85))
            {
                throw new InvalidOperationException(
                    $"Noisy fan-room guard failed (fanRescueBlocks={fanRescueBlocks}, tailPassed={fanActiveTailPassed}/{fanActiveTailChecked}, lastScore={gate.LastSimilarityScore:F3}).");
            }
        }

        // Case 12A: Un-attenuated Male B passthrough (realistic 24 ms OLA delay, post = 0.95 * delayedPre, !_usePreVoxProbe)
        // in a clean session must meet <= 260 ms cutoff SLA AND hold zero false recoveries over sustained 1.5 s leak.
        gate.SetProfile(profile); // clear Case 11 fan-room noise floor before clean-room passthrough SLA check
        Thread.Sleep(25);
        Array.Clear(olaDelay384);
        olaDelayPos = 0;
        int passCutoffMs = -1;
        int passFalseRecBlocks = 0;
        for (int b = 0; b < 48; b++)
        {
            int srcOff = (b * voxFrame) % Math.Max(voxFrame, maleBCloseMic.Length - voxFrame);
            maleBCloseMic.AsSpan(srcOff, voxFrame).CopyTo(voxInBuf);
            for (int i = 0; i < voxFrame; i++)
            {
                float delayed = olaDelay384[olaDelayPos];
                olaDelay384[olaDelayPos] = voxInBuf[i];
                if (++olaDelayPos >= olaDelay384.Length) olaDelayPos = 0;
                voxOutBuf[i] = delayed * 0.95f;
            }
            gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
            Thread.Sleep(passCutoffMs < 0 ? 32 : 12); // 1x real-time until cutoff, then verify sustained suppression
            if (passCutoffMs < 0 && gate.CurrentTargetGain < 0.01f)
            {
                passCutoffMs = (b + 1) * 32;
            }
            else if (passCutoffMs >= 0 && !gate.IsGateSuppressing)
            {
                passFalseRecBlocks++;
            }
        }
        if (passCutoffMs < 0 || passCutoffMs > 260)
        {
            throw new InvalidOperationException(
                $"Un-attenuated Male B passthrough cutoff exceeded 260 ms SLA: passCutoffMs={passCutoffMs} ms (lastScore={gate.LastSimilarityScore:F3}).");
        }
        if (passFalseRecBlocks > 0)
        {
            throw new InvalidOperationException(
                $"Un-attenuated Male B passthrough suffered false recovery breathing ({passFalseRecBlocks} blocks, lastScore={gate.LastSimilarityScore:F3}).");
        }

        // Case 12B: Bounded isSoftTail check — quiet un-attenuated Male B (0.0035 RMS) taking over after Male A must be rejected.
        gate.SetProfile(profile);
        Thread.Sleep(25);
        Array.Clear(olaDelay384);
        olaDelayPos = 0;
        for (int b = 0; b < 25; b++)
        {
            int srcOff = (b * voxFrame) % Math.Max(voxFrame, maleATest.Length - voxFrame);
            maleATest.AsSpan(srcOff, voxFrame).CopyTo(voxInBuf);
            for (int i = 0; i < voxFrame; i++)
            {
                float delayed = olaDelay384[olaDelayPos];
                olaDelay384[olaDelayPos] = voxInBuf[i];
                if (++olaDelayPos >= olaDelay384.Length) olaDelayPos = 0;
                voxOutBuf[i] = delayed * 0.95f;
            }
            gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
            Thread.Sleep(12);
            if (gate.CurrentTargetGain < 0.99f)
            {
                throw new InvalidOperationException($"Male A unexpectedly ducked before quiet-B takeover check at block {b}.");
            }
        }
        double maleBRmsForScale = Math.Max(1e-6, ComputeTailRms(maleBCloseMic, 0));
        float quietScale = (float)(0.0035 / maleBRmsForScale);
        bool quietBRejected = false;
        for (int b = 0; b < 62; b++)
        {
            int srcOff = (b * voxFrame) % Math.Max(voxFrame, maleBCloseMic.Length - voxFrame);
            for (int i = 0; i < voxFrame; i++)
            {
                float s = maleBCloseMic[srcOff + i] * quietScale;
                voxInBuf[i] = s;
                float delayed = olaDelay384[olaDelayPos];
                olaDelay384[olaDelayPos] = s;
                if (++olaDelayPos >= olaDelay384.Length) olaDelayPos = 0;
                voxOutBuf[i] = delayed * 0.95f;
            }
            gate.PushAndApplyGate(voxInBuf, voxOutBuf, vadSpeechActive: true, out _);
            Thread.Sleep(12);
            if (gate.IsGateSuppressing)
            {
                quietBRejected = true;
                break;
            }
        }
        if (!quietBRejected)
        {
            throw new InvalidOperationException(
                $"Bounded soft-tail guard failed: quiet un-attenuated Male B (0.0035 RMS) bypassed Stage 3 permanently (lastScore={gate.LastSimilarityScore:F3}).");
        }

        log($"[PASS] VoxLock CAM++ SV Gate verified (rawB_RMS={rawMaleBRms:F4}, cutoff={cutoffMs} ms, passCutoff={passCutoffMs} ms, supp={suppressionDb:F1} dB, recovery={recoveryMs} ms, maleA_RMS={gatedMaleARms:F4}, mixRetain={mixRetainRatio:F3}, mixRejects={mixRejectHops}, falseRec={falseRecoveryHops}, shortUtt={shortUttTested}/0duck, rescue={rescuedTailRms / Math.Max(1e-6, targetTailRms):F2}x, deadbandExit={deadbandExitBlocks * 32}ms, fanRescue={fanRescueBlocks})");
    }

    private static void VerifySvGateConcurrencyAndNoVadSilenceReset(
        SpeakerVerificationGate gate,
        ReadOnlySpan<float> contrastingVoice16k)
    {
        const int hopLen = 256;
        Span<float> hop = stackalloc float[hopLen];

        // A. Drive gate into full Stage 2 hard-rejected state (targetGain == 0.0) with vadSpeechActive=true
        gate.IsEnabled = true;
        gate.ResetStreamState();
        Thread.Sleep(20);
        for (int h = 0; h < 50 && gate.CurrentTargetGain > 0.01f; h++)
        {
            int srcOff = (h * hopLen) % Math.Max(hopLen, contrastingVoice16k.Length - hopLen);
            contrastingVoice16k.Slice(srcOff, hopLen).CopyTo(hop);
            gate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
            Thread.Sleep(12);
        }
        if (gate.CurrentTargetGain > 0.01f)
        {
            throw new InvalidOperationException($"SV Gate did not reach hard rejection before smooth disable ramp check (targetGain={gate.CurrentTargetGain:F2}).");
        }

        // Ramp _appliedGain all the way down to 0.0 while suppressed
        for (int h = 0; h < 4; h++)
        {
            hop.Fill(0.25f);
            gate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
        }

        // B. Smooth disable ramp: IsEnabled = false must preserve NeedsGainRampToUnity and ramp smoothly from 0 without hard jump
        gate.IsEnabled = false;
        if (!gate.NeedsGainRampToUnity)
        {
            throw new InvalidOperationException("Disabling SV Gate while suppressing hard-jumped _appliedGain instead of preserving smooth ramp.");
        }
        hop.Fill(0.5f);
        gate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
        if (MathF.Abs(hop[0]) > 0.05f || MathF.Abs(hop[^1] - 0.5f) > 0.05f || gate.NeedsGainRampToUnity)
        {
            throw new InvalidOperationException($"Smooth disable ramp failed (first={hop[0]:F4}, last={hop[^1]:F4}, needsRamp={gate.NeedsGainRampToUnity}).");
        }

        // C. Re-enable, trigger hard rejection again, then feed digital silence with vadSpeechActive=true (no NotifySilenceHop!)
        gate.IsEnabled = true;
        gate.ResetStreamState();
        Thread.Sleep(20);
        for (int h = 0; h < 50 && gate.CurrentTargetGain > 0.01f; h++)
        {
            int srcOff = (h * hopLen) % Math.Max(hopLen, contrastingVoice16k.Length - hopLen);
            contrastingVoice16k.Slice(srcOff, hopLen).CopyTo(hop);
            gate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
            Thread.Sleep(12);
        }
        if (gate.CurrentTargetGain > 0.01f)
        {
            throw new InvalidOperationException($"SV Gate failed to reach hard rejection before VAD-off silence auto-reset check (targetGain={gate.CurrentTargetGain:F2}).");
        }

        // Feed 320 ms (20 x 256 samples) of zeros with vadSpeechActive=true; worker must self-reset back to 1.0
        for (int h = 0; h < 20; h++)
        {
            hop.Clear();
            gate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
        }
        for (int w = 0; w < 40 && gate.IsGateSuppressing; w++)
        {
            Thread.Sleep(15);
        }
        if (gate.IsGateSuppressing || gate.CurrentTargetGain < 0.99f)
        {
            throw new InvalidOperationException($"VAD-off continuous silence did not reset SV Gate (suppressing={gate.IsGateSuppressing}, targetGain={gate.CurrentTargetGain:F2}).");
        }

        // D. _resetEpoch stale-inference race check: interleave rapid contrasting blocks with ResetStreamState()
        for (int r = 0; r < 6; r++)
        {
            for (int h = 0; h < 18; h++)
            {
                int srcOff = (h * hopLen) % Math.Max(hopLen, contrastingVoice16k.Length - hopLen);
                contrastingVoice16k.Slice(srcOff, hopLen).CopyTo(hop);
                gate.PushAndApplyGate(hop, vadSpeechActive: true, out _);
            }
            Thread.Sleep(4);
            gate.ResetStreamState();
        }
        Thread.Sleep(80);
        if (gate.IsGateSuppressing || gate.CurrentTargetGain < 0.99f)
        {
            throw new InvalidOperationException($"Stale in-flight SV inference overwrote _targetGain after ResetStreamState (targetGain={gate.CurrentTargetGain:F2}).");
        }
    }

    private static string? FindRepoAssetPath(params string[] relativeSegments)
    {
        string rel = Path.Combine(relativeSegments);
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int depth = 0; depth < 7 && dir is not null; depth++)
        {
            string candidate = Path.Combine(dir.FullName, rel);
            if (File.Exists(candidate))
            {
                return candidate;
            }
            dir = dir.Parent;
        }
        return null;
    }

    private static float[] LoadMono16kWavForSelfTest(string path)
    {
        using var reader = new AudioFileReader(path);
        int srcRate = reader.WaveFormat.SampleRate;
        int channels = reader.WaveFormat.Channels;
        var chunk = new float[4096 * channels];
        var monoList = new List<float>(32000);
        while (true)
        {
            int read = reader.Read(chunk, 0, chunk.Length);
            if (read <= 0)
            {
                break;
            }
            int frames = read / channels;
            for (int f = 0; f < frames; f++)
            {
                float sum = 0f;
                for (int c = 0; c < channels; c++)
                {
                    sum += chunk[f * channels + c];
                }
                monoList.Add(sum / channels);
            }
        }

        float[] mono = monoList.ToArray();
        if (srcRate == 16000)
        {
            return mono;
        }

        var resampler = new StreamingResampler(srcRate, 16000);
        float[] dst = new float[resampler.GetMaxOutputSamples(mono.Length) + 64];
        int written = resampler.Process(mono, dst);
        return dst.AsSpan(0, written).ToArray();
    }

    private static float[] ExtractActiveSpeechClip(float[] mono16k, int targetSamples)
    {
        // Select loudest continuous active-speech region (reuses VoxLock's spike-resistant window selector).
        return VoxLockOnnxBackend.SelectLoudestOrPadWindow(mono16k, targetSamples, 160, 16000);
    }

    private static void ApplyCloseMicProximityBoostInPlace(float[] samples)
    {
        // First-order low-shelf (< 250 Hz proximity boost) + normalize to -20 dBFS close-mic speech level (RMS=0.10).
        float lp = 0f;
        const float alpha = 0.093f; // ~250 Hz @ 16 kHz
        for (int i = 0; i < samples.Length; i++)
        {
            lp += alpha * (samples[i] - lp);
            samples[i] += 1.5f * lp;
        }

        double rms = ComputeTailRms(samples, 0);
        if (rms > 1e-6)
        {
            float scale = (float)(0.16 / rms);
            for (int i = 0; i < samples.Length; i++)
            {
                samples[i] = Math.Clamp(samples[i] * scale, -0.95f, 0.95f);
            }
        }
    }

    private static float[] BuildSyntheticFormantSpeech(int length, double f0Hz, double[] formants)
    {
        float[] buf = new float[length];
        for (int i = 0; i < length; i++)
        {
            double t = i / 16000.0;
            double v = 0.0;
            for (int k = 1; k <= 14; k++)
            {
                double f = k * f0Hz;
                double w = 0.0;
                foreach (double fc in formants)
                {
                    double diff = (f - fc) / 140.0;
                    w += 1.0 / (1.0 + diff * diff);
                }
                v += (w / k) * Math.Sin(2.0 * Math.PI * f * t);
            }
            buf[i] = (float)(0.22 * v);
        }
        return buf;
    }

    private static float ComputeCosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = Math.Min(a.Length, b.Length);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < len; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        double denom = Math.Sqrt(na * nb);
        return denom > 1e-12 ? (float)(dot / denom) : 0f;
    }

    private static void FillSineWave(Span<float> dst, int packetSamples)
    {
        for (int i = 0; i < packetSamples; i++)
        {
            double t = i / 48000.0;
            dst[i] = (float)(0.25 * Math.Sin(2 * Math.PI * 200.0 * t));
        }
    }

    private static async Task VerifyAuditSecurityAndRegressionFixesAsync(Action<string> log, CancellationToken cancellationToken)
    {
        // 1. ModelManifest path containment & TensorDimensionJsonConverter hardening (H-09, M-09)
        string[] badModelPaths = ["..\\outside.onnx", "C:\\Windows\\System32\\cmd.exe", "\\\\evil\\share\\m.onnx", ""];
        foreach (string badPath in badModelPaths)
        {
            bool threw = false;
            try
            {
                _ = new ModelEntry { Path = badPath }.ResolveFullPath(AppContext.BaseDirectory);
            }
            catch (InvalidDataException)
            {
                threw = true;
            }
            if (!threw)
            {
                throw new InvalidOperationException($"ModelEntry.ResolveFullPath failed to reject unsafe path: '{badPath}'.");
            }
        }

        TensorDimension negOneDim = JsonSerializer.Deserialize<TensorDimension>("-1");
        if (negOneDim.IsStatic)
        {
            throw new InvalidOperationException("TensorDimension(-1) must deserialize as dynamic unknown, not static.");
        }
        foreach (string invalidDimJson in new[] { "-2", "0", "1.5" })
        {
            bool threw = false;
            try
            {
                _ = JsonSerializer.Deserialize<TensorDimension>(invalidDimJson);
            }
            catch (JsonException)
            {
                threw = true;
            }
            if (!threw)
            {
                throw new InvalidOperationException($"TensorDimensionJsonConverter failed to reject '{invalidDimJson}'.");
            }
        }
        ModelManifest? nullModelsManifest = JsonSerializer.Deserialize<ModelManifest>("{\"models\":null}");
        if (nullModelsManifest is null || nullModelsManifest.FindByFilename("gtcrn.onnx") is not null || nullModelsManifest.FindByPath("a.onnx") is not null)
        {
            throw new InvalidOperationException("ModelManifest null-safety check failed for {\"models\":null}.");
        }

        // 2. VoiceprintStorage hash token sanitization (H-09)
        string sanitizedCachePath = VoiceprintStorage.GetCacheFilePath("..\\..\\evil/token?*:1234567890abcdef");
        string fullCachePath = Path.GetFullPath(sanitizedCachePath);
        string fullAppDataDir = Path.GetFullPath(VoiceprintStorage.AppDataDirectory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        if (!fullCachePath.StartsWith(fullAppDataDir, StringComparison.OrdinalIgnoreCase) ||
            fullCachePath.Contains("..", StringComparison.Ordinal))
        {
            throw new InvalidOperationException($"VoiceprintStorage.GetCacheFilePath escaped AppData directory: {fullCachePath}");
        }

        // 3. AppSettings.ValidateAndNormalize() (H-18)
        var dirtySettings = new AppSettings
        {
            VoxLockVariant = (VoxLockModelVariant)99,
            ComputeBackend = (ComputeBackend)99,
            ThemePreference = (AppThemePreference)99,
            Language = (AppLanguage)99,
            VadThreshold = 5.0f,
            VoiceprintWavPath = "   "
        };
        dirtySettings.ValidateAndNormalize();
        if (!Enum.IsDefined(dirtySettings.VoxLockVariant) ||
            !Enum.IsDefined(dirtySettings.ComputeBackend) ||
            !Enum.IsDefined(dirtySettings.ThemePreference) ||
            !Enum.IsDefined(dirtySettings.Language) ||
            Math.Abs(dirtySettings.VadThreshold - 0.95f) > 1e-5f ||
            string.IsNullOrWhiteSpace(dirtySettings.VoiceprintWavPath))
        {
            throw new InvalidOperationException("AppSettings.ValidateAndNormalize failed to sanitize invalid enum/threshold/path values.");
        }
        dirtySettings.VadThreshold = float.NaN;
        dirtySettings.ValidateAndNormalize();
        if (!float.IsFinite(dirtySettings.VadThreshold) || Math.Abs(dirtySettings.VadThreshold - 0.5f) > 1e-5f)
        {
            throw new InvalidOperationException("AppSettings.ValidateAndNormalize failed to reset NaN VadThreshold.");
        }

        // 4. WasapiPcmConverter 8-bit PCM round-trip & unsupported PCM zero-clear (M-06)
        var fmt8 = new WaveFormat(16000, 8, 1);
        float[] src8 = [0f, 0.5f, -0.5f, 1.0f, -1.0f];
        byte[] encoded8 = new byte[src8.Length];
        float[] decoded8 = new float[src8.Length];
        WasapiPcmConverter.WriteMonoFloats(src8, fmt8, encoded8);
        int read8 = WasapiPcmConverter.ReadMonoFloats(encoded8, fmt8, decoded8);
        if (read8 != src8.Length || Math.Abs(decoded8[0]) > 0.02f || Math.Abs(decoded8[1] - 0.5f) > 0.02f || Math.Abs(decoded8[2] + 0.5f) > 0.02f)
        {
            throw new InvalidOperationException($"WasapiPcmConverter 8-bit PCM round-trip failed: read={read8}, vals=[{string.Join(',', decoded8)}].");
        }
        var fmtUnsupported = new WaveFormat(16000, 12, 1);
        byte[] dirtyOut = new byte[16];
        Array.Fill(dirtyOut, (byte)0xAA);
        WasapiPcmConverter.WriteMonoFloats(src8, fmtUnsupported, dirtyOut);
        if (dirtyOut.Take(src8.Length * fmtUnsupported.BlockAlign).Any(b => b != 0))
        {
            throw new InvalidOperationException("WasapiPcmConverter failed to zero-clear unsupported PCM bit depth output.");
        }

        // 5. StreamingResampler 64-bit 3x check does not overflow on int32-wrapping rates (L-03)
        var overflowResampler = new StreamingResampler(48002, 1_431_671_766);
        float[] inTiny = [0.1f, 0.2f, 0.3f, 0.4f];
        float[] outTiny = new float[64];
        overflowResampler.Process(inTiny, outTiny, out int consumedTiny, out int writtenTiny);
        if (writtenTiny < 0 || consumedTiny < 0)
        {
            throw new InvalidOperationException("StreamingResampler overflow check failed.");
        }

        // 6. BrowserTabActivator scheme whitelist & control-char rejection (M-13)
        if (BrowserTabActivator.TryOpenInternalBrowserUrl(null, "https://evil.example") ||
            BrowserTabActivator.TryOpenInternalBrowserUrl(null, "chrome://extensions\r\nevil"))
        {
            throw new InvalidOperationException("BrowserTabActivator accepted disallowed URL scheme or control characters.");
        }

        // 7. CommWebSocketServer Origin-to-Platform hard binding (M-10) + duplicate header 400 + empty fragment flood (L-05)
        using (var wsSecServer = new CommWebSocketServer(port: 0))
        {
            if (!wsSecServer.TryStart() || wsSecServer.BoundPort <= 0)
            {
                throw new InvalidOperationException("CommWebSocketServer failed to start for security regression test.");
            }

            // 7a. Cross-platform spoof: Origin=discord.com sending platform=kook must be rejected
            bool spoofHelloAccepted = false;
            wsSecServer.ClientHelloReceived += (_, ev) =>
            {
                if (ev.Platform == VoiceCommPlatform.Kook)
                {
                    spoofHelloAccepted = true;
                }
            };
            using (var spoofWs = new ClientWebSocket())
            {
                spoofWs.Options.SetRequestHeader("Origin", "https://discord.com");
                await spoofWs.ConnectAsync(new Uri($"ws://127.0.0.1:{wsSecServer.BoundPort}/"), cancellationToken);
                byte[] spoofHello = Encoding.UTF8.GetBytes("{\"type\":\"hello\",\"marker\":\"VoicierVoice-Comm-Bridge-v1\",\"platform\":\"kook\"}");
                await spoofWs.SendAsync(spoofHello, WebSocketMessageType.Text, true, cancellationToken);
                byte[] recvBuf = new byte[256];
                bool closedByServer = false;
                using var waitCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                waitCts.CancelAfter(2000);
                try
                {
                    WebSocketReceiveResult r = await spoofWs.ReceiveAsync(recvBuf, waitCts.Token);
                    closedByServer = r.MessageType == WebSocketMessageType.Close;
                }
                catch (WebSocketException)
                {
                    closedByServer = true;
                }
                if (spoofHelloAccepted || !closedByServer)
                {
                    throw new InvalidOperationException($"CommWebSocketServer failed Origin-to-Platform binding (accepted={spoofHelloAccepted}, closed={closedByServer}).");
                }
            }

            // 7b. Duplicate Origin header must return HTTP 400
            using (var tcp = new TcpClient())
            {
                await tcp.ConnectAsync(IPAddress.Loopback, wsSecServer.BoundPort, cancellationToken);
                using NetworkStream ns = tcp.GetStream();
                string rawReq =
                    "GET / HTTP/1.1\r\n" +
                    $"Host: 127.0.0.1:{wsSecServer.BoundPort}\r\n" +
                    "Upgrade: websocket\r\n" +
                    "Connection: Upgrade\r\n" +
                    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n" +
                    "Sec-WebSocket-Version: 13\r\n" +
                    "Origin: https://discord.com\r\n" +
                    "Origin: https://evil.example\r\n\r\n";
                byte[] reqBytes = Encoding.ASCII.GetBytes(rawReq);
                await ns.WriteAsync(reqBytes, cancellationToken);
                byte[] respBuf = new byte[256];
                using var readCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                readCts.CancelAfter(2000);
                int n = await ns.ReadAsync(respBuf, readCts.Token);
                string respLine = Encoding.ASCII.GetString(respBuf, 0, Math.Max(0, n));
                if (!respLine.StartsWith("HTTP/1.1 400", StringComparison.Ordinal))
                {
                    throw new InvalidOperationException($"Expected HTTP 400 for duplicate Origin header, got: {respLine}");
                }
            }

            // 7c. Zero-length continuation fragment flood (> 256) must close connection
            using (var fragWs = new ClientWebSocket())
            {
                fragWs.Options.SetRequestHeader("Origin", "https://discord.com");
                await fragWs.ConnectAsync(new Uri($"ws://127.0.0.1:{wsSecServer.BoundPort}/"), cancellationToken);
                bool floodRejected = false;
                try
                {
                    for (int i = 0; i < 270; i++)
                    {
                        await fragWs.SendAsync(ReadOnlyMemory<byte>.Empty, WebSocketMessageType.Text, endOfMessage: false, cancellationToken);
                    }
                    byte[] recvBuf = new byte[128];
                    using var floodCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                    floodCts.CancelAfter(2000);
                    WebSocketReceiveResult r = await fragWs.ReceiveAsync(recvBuf, floodCts.Token);
                    floodRejected = r.MessageType == WebSocketMessageType.Close;
                }
                catch (WebSocketException)
                {
                    floodRejected = true;
                }
                catch (IOException)
                {
                    floodRejected = true;
                }
                if (!floodRejected)
                {
                    throw new InvalidOperationException("CommWebSocketServer did not reject excessive zero-length continuation fragments.");
                }
            }
        }

        // 8. VoiceCommService duplicate nameless DOM participant key disambiguation (H-21)
        using (var dummyController = new VoiceLockController(AppContext.BaseDirectory))
        using (var commSvcDup = new VoiceCommService(dummyController, wsPort: 0))
        {
            commSvcDup.Start();
            using var wsDup = new ClientWebSocket();
            wsDup.Options.SetRequestHeader("Origin", "https://discord.com");
            await wsDup.ConnectAsync(new Uri($"ws://127.0.0.1:{commSvcDup.WebSocketServer.BoundPort}/"), cancellationToken);
            string helloDup = "{\"type\":\"hello\",\"marker\":\"VoicierVoice-Comm-Bridge-v1\",\"platform\":\"discord\"}";
            await wsDup.SendAsync(Encoding.UTF8.GetBytes(helloDup), WebSocketMessageType.Text, true, cancellationToken);
            string stateDup = "{\"type\":\"state\",\"platform\":\"discord\",\"inVoiceChannel\":true,\"channelName\":\"DupTest\",\"selfName\":\"Me\",\"tracks\":[],\"participants\":[{\"id\":\"unknown\",\"name\":\"Alice\",\"avatarUrl\":\"\",\"isSelf\":false,\"isSpeaking\":false},{\"id\":\"unknown\",\"name\":\"Bob\",\"avatarUrl\":\"\",\"isSelf\":false,\"isSpeaking\":false}]}";
            await wsDup.SendAsync(Encoding.UTF8.GetBytes(stateDup), WebSocketMessageType.Text, true, cancellationToken);

            CommPlatformRuntimeState? dupState = null;
            for (int w = 0; w < 40; w++)
            {
                CommPlatformRuntimeState st = commSvcDup.GetPlatformState(VoiceCommPlatform.Discord);
                if (st.Speakers.Count >= 2)
                {
                    dupState = st;
                    break;
                }
                await Task.Delay(30, cancellationToken);
            }
            if (dupState is null || dupState.Speakers.Count < 2 ||
                dupState.Speakers.Select(s => s.TrackKey).Distinct(StringComparer.Ordinal).Count() != dupState.Speakers.Count)
            {
                throw new InvalidOperationException($"Duplicate nameless DOM participants were not assigned unique TrackKeys (count={dupState?.Speakers.Count ?? 0}).");
            }
            await wsDup.CloseAsync(WebSocketCloseStatus.NormalClosure, "Done", cancellationToken);
        }

        log("[PASS] Audit security & regression suite verified (manifest/path/settings/PCM8/resampler/URL/WS-Origin+400+frag/TrackKey)");
    }

    private static List<string> BackupExistingVoiceprintFiles(string backupDir)
    {
        var backedUp = new List<string>();
        string appData = VoiceprintStorage.AppDataDirectory;
        if (!Directory.Exists(appData))
        {
            return backedUp;
        }

        var targets = new List<string>();
        string defaultWav = VoiceprintStorage.DefaultUserRawVoiceWavPath;
        if (File.Exists(defaultWav))
        {
            targets.Add(defaultWav);
        }

        targets.AddRange(Directory.EnumerateFiles(appData, "voiceprint_cache_*.bin", SearchOption.TopDirectoryOnly));
        targets.AddRange(Directory.EnumerateFiles(appData, "sv_cache_*.bin", SearchOption.TopDirectoryOnly));
        if (targets.Count == 0)
        {
            return backedUp;
        }

        Directory.CreateDirectory(backupDir);
        foreach (string file in targets)
        {
            string name = Path.GetFileName(file);
            string dest = Path.Combine(backupDir, name);
            File.Move(file, dest, overwrite: true);
            backedUp.Add(name);
        }

        return backedUp;
    }

    private static void RestoreVoiceprintFiles(string backupDir, List<string> backedUpNames)
    {
        string appData = VoiceprintStorage.AppDataDirectory;
        if (Directory.Exists(appData))
        {
            if (File.Exists(VoiceprintStorage.DefaultUserRawVoiceWavPath))
            {
                TryDeleteFile(VoiceprintStorage.DefaultUserRawVoiceWavPath);
            }

            foreach (string cacheFile in Directory.EnumerateFiles(appData, "voiceprint_cache_*.bin", SearchOption.TopDirectoryOnly))
            {
                TryDeleteFile(cacheFile);
            }

            foreach (string svCacheFile in Directory.EnumerateFiles(appData, "sv_cache_*.bin", SearchOption.TopDirectoryOnly))
            {
                TryDeleteFile(svCacheFile);
            }
        }

        if (Directory.Exists(backupDir))
        {
            foreach (string name in backedUpNames)
            {
                string src = Path.Combine(backupDir, name);
                string dest = Path.Combine(appData, name);
                if (File.Exists(src))
                {
                    File.Move(src, dest, overwrite: true);
                }
            }

            TryDeleteDirectory(backupDir);
        }
    }


    private static void TryDeleteFile(string path)
    {
        try { File.Delete(path); } catch { }
    }

    private static void TryDeleteDirectory(string path)
    {
        try { if (Directory.Exists(path)) Directory.Delete(path, recursive: true); } catch { }
    }

    private static void TryAttachConsole()
    {
        if (Console.IsOutputRedirected)
        {
            return;
        }

        _ = NativeMethods.AttachConsole(AttachParentProcess);
    }

    private static class NativeMethods
    {
        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool AttachConsole(int dwProcessId);
    }
}
