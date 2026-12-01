<div align="center">
  <img src="Assets/Icons/VoicierVoice.png" alt="VoicierVoice Logo" width="112" height="112" />
  <h1>VoicierVoice</h1>
  <p>
    <strong>Real-Time Voiceprint Isolation and Denoising Desktop Application for Windows</strong><br />
    <a href="README.md">简体中文</a> | English
  </p>
</div>

> **Prerequisites**:
> - **Microphone Denoising**: To route processed microphone output into third-party voice, meeting, or streaming applications (such as Discord, Teams, Zoom, or OBS), install a virtual audio driver such as [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) or [VoiceMeeter](https://vb-audio.com/Voicemeeter/).
> - **Voice Comm Denoise**: To denoise individual remote speakers in web voice channels, install [Tampermonkey](https://www.tampermonkey.net/) in your browser and enable the companion bridge userscript. Processed audio outputs directly to your physical headphones or speakers without requiring a virtual audio cable.

---

## Overview

**VoicierVoice** is a Windows 10 / 11 desktop application built on **[VoxLock](https://github.com/arbazsiddiqui/voxlock)** for real-time voice denoising and target-speaker isolation. By chaining Silero VAD, VoxLock, and GTCRN using a 5-second local voice sample, it isolates the enrolled speaker's voice while suppressing background noise and nearby speech. It also supports per-speaker remote voice denoising for supported web voice platforms via a browser userscript bridge.

### Features
- **Microphone Denoising Pipeline**: Processes 16 kHz mono audio frames sequentially through three ONNX stages:
  1. **Silero VAD**: Real-time voice activity detection (32 ms / 512 samples). Enters idle sleep and bypasses downstream inference when speech probability drops below threshold.
  2. **VoxLock**: Target-speaker extraction conditioned on a local 5-second voiceprint embedding directly from raw spectrum, supporting `INT8`, `INT8 Full`, and `FP16` variants as well as standard 32 ms and low-latency 16 ms chunk modes (`FP16` is used in CUDA GPU mode), with an optional asynchronous **CAM++ Speaker Verification Gate (SV Gate)** (0 ms added audio latency) to suppress close-mic solo non-target speech in quiet environments.
  3. **GTCRN**: Streaming speech enhancement model (16 ms / 256 samples) running after voiceprint extraction to further suppress residual stationary background noise.
- **Voice Comm Denoise**: Captures per-speaker remote audio tracks from web voice channels via a Tampermonkey userscript and local WebSocket bridge. Supports independent Silero VAD / GTCRN / VoxLock toggles, volume/mute controls, local 5-second voiceprint recording/playback/deletion isolated by platform and speaker ID, and stereo or 5.1 / 7.1 multi-channel mixing to physical headphones or speakers. Supports Oopz, with KOOK and Discord web channels currently in Beta.
- **WASAPI Audio Stream**: Uses event-driven WASAPI Capture (120 ms, with 30 ms polling fallback) and WASAPI Render (32 ms / 38 ms pre-buffer in standard mode; 24 ms / 26 ms pre-buffer in low-latency mode), an adaptive anti-aliasing streaming resampler (44.1 / 48 / 96 / 192 kHz input and up to 384 kHz output), smooth crossfade transitions, automatic virtual audio endpoint detection, and fault recovery on device changes.
- **Compute Backend & Core Affinity**: Supports CPU single-thread affinity locking and NVIDIA CUDA GPU acceleration (offloading VoxLock to GPU while keeping lightweight VAD and GTCRN on CPU). Automatically detects hybrid CPU topologies (binding compute E-Cores while avoiding LP-E cores in standard mode, P-Cores in CPU 16 ms low-latency mode, or tail physical cores on uniform CPUs), with optional manual core selection.
- **Fluent 2 UI**: Supports System / Light / Dark themes synced with Windows 11 DWM Mica and caption bars, runtime Simplified Chinese / English switching, launch on Windows startup, and minimize-to-tray background operation.

---

## Dependencies & Acknowledgements

### 1. Virtual Audio Driver, Browser Extension & Neural Models
- **Virtual Audio Driver (Required for microphone routing into other apps)**: [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) or [VoiceMeeter](https://vb-audio.com/Voicemeeter/)
- **Browser Userscript Manager (Optional, required for Voice Comm Denoise)**: [Tampermonkey](https://www.tampermonkey.net/) (supports Edge, Chrome, Brave, Vivaldi, Opera, Firefox, Zen, and other common desktop browsers)
- **[VoxLock](https://github.com/arbazsiddiqui/voxlock)**: Core target-speaker extraction and voiceprint enrollment model (model weights from [`arbazsiddiqui/voxlock`](https://huggingface.co/arbazsiddiqui/voxlock): `enroll.onnx`, `enroll_fp16.onnx`, `chunk_int8.onnx`, `chunk_int8_full.onnx`, `chunk_fp16.onnx`). Reference: Siddiqui, A. (2026). *VoxLock: Target-Speaker Extraction for Voice Agents Without an Enrollment Step*. arXiv preprint. <https://arxiv.org/abs/2610.40727> (see [CITATION.cff](CITATION.cff)).
- **[Silero VAD](https://github.com/snakers4/silero-vad)**: Voice activity detection model (`silero_vad.onnx`).
- **[GTCRN](https://github.com/Xiaobin-Rong/gtcrn)** / **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)**: Streaming speech enhancement model (`gtcrn_simple.onnx`).
- **[3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker)**: Asynchronous speaker verification gate model (`campplus_zh_en.onnx`).

### 2. Runtime & Open-Source Libraries
| Component / NuGet Package | Version | Purpose | Repository |
| :--- | :--- | :--- | :--- |
| **.NET Desktop / WPF** | `.NET 10.0` (`net10.0-windows`) | Windows desktop UI and shell integration | [dotnet/wpf](https://github.com/dotnet/wpf) |
| **Microsoft.ML.OnnxRuntime.Gpu** | `1.17.1` | x64 CPU & CUDA ONNX inference runtime | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |
| **Microsoft.ML.OnnxRuntime** | `1.20.1` | ARM64 CPU ONNX inference runtime | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |
| **NAudio** | `2.3.0` | WASAPI audio capture, resampling, and render | [naudio/NAudio](https://github.com/naudio/NAudio) |
| **CommunityToolkit.Mvvm** | `8.4.2` | MVVM observable properties and commands | [CommunityToolkit/dotnet](https://github.com/CommunityToolkit/dotnet) |

### 3. System Requirements
- **OS**: Windows 10 / Windows 11 (64-bit `x64` / `ARM64`)
- **Self-Contained Releases**: Pre-built GitHub Release archives bundle the .NET 10 Desktop Runtime and required managed/native libraries with no external runtime install needed. GPU acceleration requires a CUDA-capable NVIDIA GPU and compatible CUDA / cuDNN environment (falls back to CPU mode if unavailable).

---

## Usage Guide

### Step 1: Install a Virtual Audio Cable and Configure Devices (Microphone Denoising)
1. Install a virtual audio driver such as **VB-Cable** or **VoiceMeeter**.
2. Open the **Home** tab in VoicierVoice and scroll to **Audio Routing & Cascade Pipeline**:
   - **Input Microphone**: Select your physical microphone.
   - **Output Device**: Select the virtual audio input endpoint (e.g., `CABLE Input (VB-Audio Virtual Cable)` or `VoiceMeeter Input`).
3. In your communication or recording software (e.g., Discord, Teams, OBS), select the corresponding virtual output endpoint as the microphone (e.g., `CABLE Output` or `VoiceMeeter Out`).

> Note: Keep "Monitor Own Voice" disabled when outputting to a virtual audio device to avoid hearing loopback echo.

![Configure physical microphone input and virtual audio cable output](docs/images/en-home-routing.png)

### Step 2: Enroll a 5-Second Personal Voiceprint
1. Switch to the **Voiceprint** tab in the left navigation rail.
2. In a quiet room, click **Record Voiceprint** and read the prompt text aloud for 5 seconds.
3. A local voiceprint embedding cache is generated automatically under `%LocalAppData%\VoicierVoice` (accessible via the folder button in the top right of the card).

![Record 5-second personal voiceprint sample](docs/images/en-voiceprint.png)

### Step 3: Enable Microphone Noise Reduction
Toggle **Mic Noise Reduction** in the top-right header to start real-time processing. The status kaomoji reflects the current pipeline state:
- `( • vv • )`: Stopped / Standby
- `d( • vv • )b`: Running, currently in VAD silent sleep
- `d( ^ ∀ ^ )b`: Running, actively isolating target speech

![Home overview and master switch](docs/images/en-home-hero.png)

### Step 4: Usage Preference & System Settings
- **Usage Preference**: **CPU** single-thread affinity locking with automatic efficiency-core binding avoids GPU contention during 3D games; switch to **CUDA GPU** for GPU-accelerated `FP16` inference. To lower processing latency further, enable **16 ms Low-Latency Chunk** on the VoxLock card in **Home**.
- **Other Settings**: Configure theme preference (System / Light / Dark), interface language (Simplified Chinese / English), **Launch on Windows Startup** (starts minimized on logon), and **Minimize to System Tray on Close**.

![Compute backend and core affinity configuration](docs/images/en-compute.png)

### Step 5: Voice Comm Denoise (Optional)
1. Open **Voice Comm Denoise** in the left navigation rail, choose the browser used for voice chat, and follow the setup steps to install **Tampermonkey** and the **VoicierVoice bridge script**.
   - For Chromium-based browsers (Edge, Chrome, etc.), enable **Allow User Scripts** (or **Developer Mode**) for Tampermonkey on the Extensions page.
2. Refresh your Oopz / KOOK (Beta) / Discord (Beta) tab and join a voice channel; select your physical headphones or speakers as the output device at the top of the page.
3. Adjust volume, mute, and Silero VAD / GTCRN / VoxLock toggles per speaker, or record a 5-second voiceprint while they speak (stored under `%LocalAppData%\VoicierVoice\SpeakerVoiceprints`) to enable target-speaker isolation.

---

## Build and Release Packaging

### 1. Local Build & Self-Test

```powershell
# 1. Clone the repository
git clone https://github.com/WoaShi/VoicierVoice.git
cd VoicierVoice

# 2. (Optional) Re-download and verify ONNX models and model_manifest.json
python scripts/prepare_models.py

# 3. Build Release
dotnet build VoicierVoice.csproj -c Release

# 4. Run built-in headless self-test (manifest, topology, inference, ring buffer, VoiceComm, and UI smoke tests)
.\bin\Release\net10.0-windows\VoicierVoice.exe --self-test

# 5. Launch the application
dotnet run --project VoicierVoice.csproj -c Release
```

### 2. Self-Contained Multi-Architecture Release Packages

```powershell
# Generate self-contained single-file release zips (win-x64 and win-arm64) and SHA256SUMS.txt under dist/
powershell -ExecutionPolicy Bypass -File scripts/build_releases.ps1 -Version 1.1.1
```

- `win-x64`: Bundles .NET 10 Desktop Runtime and `Microsoft.ML.OnnxRuntime.Gpu` (supports both CPU and NVIDIA CUDA GPU acceleration).
- `win-arm64`: Bundles .NET 10 Desktop Runtime and `Microsoft.ML.OnnxRuntime` (CPU execution provider for Windows on ARM64).
- Note: 32-bit `win-x86` is excluded from default release distribution because 32-bit x86 inference for VoxLock INT8 measured `RTF=1.400`, which exceeds real-time (`< 1.0`).

---

## License

This project is licensed under the [Apache License 2.0](LICENSE). See the [LICENSE](LICENSE) file in the repository root for details.
