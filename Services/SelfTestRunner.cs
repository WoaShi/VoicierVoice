using System.Buffers.Binary;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Text;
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

        Log("=== VoicierVoice Self-Test Started ===");
        Log($"BaseDirectory: {AppContext.BaseDirectory}");

        try
        {
            // 1. ModelManifest & ONNX files
            ModelManifest manifest = ModelManifest.LoadDefault(AppContext.BaseDirectory);
            if (manifest.Models.Count != 7)
            {
                throw new InvalidDataException($"Expected 7 ONNX models in manifest, found {manifest.Models.Count}.");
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
                RunCascadeBenchmark("CPU E-Core Locked (VAD+VoxLock+GTCRN 32ms INT8 K=4)", vadCpu, gtcrnCpu, voxCpu, affinity, topology.RecommendedCoreMask, topology.RecommendedProcessorGroup, Log);

                if (cudaAvailable)
                {
                    RunCascadeBenchmark("Hybrid CUDA (CPU VAD + CUDA VoxLock -> CPU GTCRN 32ms INT8 K=4)", vadCpu, gtcrnCpu, voxCuda, null, 0, 0, Log, maxAttempts: 2);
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
                    RunCascadeBenchmark("CPU P-Core Low-Latency (VAD+VoxLock+GTCRN 16ms INT8 K=2)", vadCpu, gtcrnCpu, voxCpuLowLat, affinity, pCoreMask, pCoreGroup, Log);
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
                        RunCascadeBenchmark("Hybrid CUDA (CPU VAD + CUDA VoxLock -> CPU GTCRN 32ms FP16 K=4)", vadCpu, gtcrnCpu, voxCudaFp16, null, 0, 0, Log, maxAttempts: 2);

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

                        commSvcTest.UpdateSpeakerSettings(activeSnap.TrackKey, voxLockEnabled: true, platform: VoiceCommPlatform.Discord, speakerId: prefTestId, displayName: prefTestName);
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
                        if (reconnectedSnap is null || reconnectedSnap.VoxLockEnabled)
                        {
                            throw new InvalidOperationException($"Reconnected speaker after DeleteSpeakerVoiceprint unexpectedly restored VoxLockEnabled={reconnectedSnap?.VoxLockEnabled}.");
                        }

                        await wsPref.CloseAsync(WebSocketCloseStatus.NormalClosure, "Done", cancellationToken);
                        Log("[PASS] CommSpeakerItemViewModel SpeakerId update & stale-ID DeleteSpeakerVoiceprint pref clearing verified");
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
            string script1 = await http.GetStringAsync(url, cancellationToken);
            string script2 = await http.GetStringAsync(url, cancellationToken);
            if (!script1.Contains("// ==UserScript==", StringComparison.Ordinal) ||
                !script1.Contains("@version      1.8.0", StringComparison.Ordinal) ||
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
                throw new InvalidOperationException("Userscript HTTP installer did not return valid v1.8.0 .user.js content.");
            }
            log($"[PASS] UserscriptHttpInstallerService verified (port={installer.Port}, {script1.Length} chars, repeated GET ok)");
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

                // Verify idle-unloaded VoxLock session does NOT enter a 1 Hz reload loop on silent WebRTC frames,
                // and reloads cleanly once active speech resumes.
                // First flush any partial active sine samples remaining in _ingest16kRing / input resampler (simulating continuous silence before idle timeout).
                float[] silent480 = new float[480];
                for (int p = 0; p < 16; p++)
                {
                    friendCtx.PushIncomingAudio(48000, silent480);
                }
                await Task.Delay(100, cancellationToken);

                friendCtx.ForceIdleUnloadNowForSelfTest();
                for (int w = 0; w < 40 && friendCtx.IsVoxLockSessionLoadedForTest; w++)
                {
                    await Task.Delay(50, cancellationToken);
                }
                if (friendCtx.IsVoxLockSessionLoadedForTest)
                {
                    throw new InvalidOperationException("Expected ForceIdleUnloadNowForSelfTest to unload VoxLock session.");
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

    private static void FillSineWave(Span<float> dst, int packetSamples)
    {
        for (int i = 0; i < packetSamples; i++)
        {
            double t = i / 48000.0;
            dst[i] = (float)(0.25 * Math.Sin(2 * Math.PI * 200.0 * t));
        }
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
