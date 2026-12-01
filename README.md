<div align="center">
  <img src="Assets/Icons/VoicierVoice.png" alt="VoicierVoice Logo" width="112" height="112" />
  <h1>VoicierVoice</h1>
  <p>
    <strong>面向 Windows 的实时声纹降噪与目标人声提取桌面应用</strong><br />
    简体中文 | <a href="README_EN.md">English</a>
  </p>
</div>

> **使用前提**：
> - **麦克风降噪**：将处理后的麦克风音频接入 Discord、腾讯会议、OBS 或游戏语音等第三方软件时，需要安装虚拟声卡（如 [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) 或 [VoiceMeeter](https://vb-audio.com/Voicemeeter/)）作为中间路由设备。
> - **语音通讯降噪**：对网页语音频道中远端成员进行逐人降噪时，需要浏览器安装 [Tampermonkey](https://www.tampermonkey.net/) 并启用配套桥接脚本；音频直接输出至物理耳机或扬声器，不依赖虚拟声卡。

---

## 简介

**VoicierVoice** 是一款基于 **[VoxLock](https://github.com/arbazsiddiqui/voxlock)** 的 Windows 10 / 11 实时语音降噪与目标人声提取桌面应用。软件串联 Silero VAD、VoxLock 与 GTCRN 处理管线，在本地通过 5 秒参考人声样本提取目标声纹特征，在实时语音场景中保留目标人声并抑制背景噪声与旁人语音；同时提供面向网页语音平台的远端成员独立音轨降噪功能。

### 特性
- **麦克风降噪管线**：按 16 kHz 单声道处理音频流，串联以下三个阶段：
  1. **Silero VAD**：实时语音活动检测（32 ms / 512 采样点），低于阈值时进入静音休眠并旁路下游推理。
  2. **VoxLock**：依据本地 5 秒参考声纹直接从原始频谱提取目标人声，支持 `INT8`、`INT8 Full`、`FP16` 三种模型变体，并提供标准 32 ms 与低延迟 16 ms 分块模式（CUDA GPU 模式固定使用 `FP16`）；可选启用异步 **CAM++ 说话人声纹门禁 (SV Gate)**（0 ms 额外音频延迟），用于抑制安静环境非目标贴麦独白。
  3. **GTCRN**：流式语音增强模型（16 ms / 256 采样点），在声纹提取后进一步抑制残余稳态背景噪声。
- **语音通讯降噪（VoiceComm）**：通过浏览器 Tampermonkey 桥接脚本与本地 WebSocket 独立捕获网页语音频道中远端成员的音轨，支持逐人开关 Silero VAD / GTCRN / VoxLock、调节音量与静音，以及按平台与成员 ID 本地隔离录制、试听和删除 5 秒声纹，并支持立体声及 5.1 / 7.1 多声道混音输出至物理耳机或扬声器。当前已适配 Oopz，KOOK 与 Discord 网页版处于 Beta 状态。
- **WASAPI 音频流**：采用事件驱动（120 ms，不可用时回退至 30 ms 轮询）WASAPI Capture 与 WASAPI Render（标准模式 32 ms / 38 ms 预缓冲，低延迟模式 24 ms / 26 ms 预缓冲），内置自适应抗混叠流式重采样器（支持 44.1 / 48 / 96 / 192 kHz 输入与最高 384 kHz 输出）、平滑淡入淡出过渡，并自动识别虚拟声卡端点与处理设备异常恢复。
- **算力后端与核心调度**：支持 CPU 单线程锁核与 NVIDIA CUDA GPU 加速（CUDA 模式将 VoxLock 卸载至 GPU，轻量的 VAD 与 GTCRN 保留在 CPU）。自动识别多档异构 CPU 拓扑（常规模式绑定计算型 E-Core 并避开 LP-E 核，CPU 16 ms 低延迟模式调度至 P-Core，均质 CPU 绑定尾部物理核），也支持手动配置核心亲和性掩码。
- **Fluent 2 界面**：支持跟随系统 / 浅色 / 深色主题（同步 Win11 DWM Mica 与标题栏外观）、简体中文 / English 实时切换、开机自动启动以及关闭窗口时最小化至系统托盘运行。

---

## 依赖与致谢

### 1. 音频驱动、浏览器扩展与核心模型
- **虚拟声卡驱动（麦克风降噪跨软件路由需要）**：[VB-Audio Virtual Cable](https://vb-audio.com/Cable/) 或 [VoiceMeeter](https://vb-audio.com/Voicemeeter/)
- **浏览器脚本管理器（可选，语音通讯降噪需要）**：[Tampermonkey](https://www.tampermonkey.net/)（支持 Edge、Chrome、Brave、Vivaldi、Opera、Firefox、Zen 等常见桌面浏览器）
- **[VoxLock](https://github.com/arbazsiddiqui/voxlock)**：目标人声提取与声纹嵌入模型核心（模型文件来源：[`arbazsiddiqui/voxlock`](https://huggingface.co/arbazsiddiqui/voxlock)，包含 `enroll.onnx`、`enroll_fp16.onnx`、`chunk_int8.onnx`、`chunk_int8_full.onnx`、`chunk_fp16.onnx`）。引用论文：Siddiqui, A. (2026). *VoxLock: Target-Speaker Extraction for Voice Agents Without an Enrollment Step*. arXiv preprint. <https://arxiv.org/abs/2610.40727>（详见 [CITATION.cff](CITATION.cff)）。
- **[Silero VAD](https://github.com/snakers4/silero-vad)**：语音活动检测模型（`silero_vad.onnx`）。
- **[GTCRN](https://github.com/Xiaobin-Rong/gtcrn)** / **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)**：流式语音增强模型（`gtcrn_simple.onnx`）。
- **[3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker)**：异步说话人声纹核验门禁模型（`campplus_zh_en.onnx`）。

### 2. 运行时与开源库
| 组件 / NuGet 包 | 版本 | 用途 | 仓库地址 |
| :--- | :--- | :--- | :--- |
| **.NET Desktop / WPF** | `.NET 10.0` (`net10.0-windows`) | Windows 桌面界面与系统集成 | [dotnet/wpf](https://github.com/dotnet/wpf) |
| **Microsoft.ML.OnnxRuntime.Gpu** | `1.17.1` | x64 CPU 与 CUDA ONNX 推理运行时 | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |
| **Microsoft.ML.OnnxRuntime** | `1.20.1` | ARM64 CPU ONNX 推理运行时 | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |
| **NAudio** | `2.3.0` | WASAPI 音频采集、重采样与渲染 | [naudio/NAudio](https://github.com/naudio/NAudio) |
| **CommunityToolkit.Mvvm** | `8.4.2` | MVVM 数据绑定与命令支持 | [CommunityToolkit/dotnet](https://github.com/CommunityToolkit/dotnet) |

### 3. 系统环境要求
- **操作系统**：Windows 10 / Windows 11（64 位 `x64` / `ARM64`）
- **自包含分发说明**：GitHub Releases 提供的压缩包已内含 .NET 10 运行时与依赖库，解压即可运行；仅在使用 CUDA GPU 加速时需要本机具备支持 CUDA 的 NVIDIA 显卡及 CUDA / cuDNN 运行环境（不可用时自动回退 CPU 模式）。

---

## 使用说明

### 第一步：安装并配置虚拟声卡与输入输出设备（麦克风降噪）
1. 安装虚拟声卡驱动（推荐 **VB-Cable** 或 **VoiceMeeter**）。
2. 打开 VoicierVoice **主页**，向下滚动至「音频路由与级联降噪管线」：
   - **输入麦克风**：选择你的物理麦克风设备。
   - **输出设备**：选择虚拟声卡输入端（如 `CABLE Input (VB-Audio Virtual Cable)` 或 `VoiceMeeter Input`）。
3. 在通话或录制软件（如 Discord、腾讯会议、OBS）中，将麦克风设备设置为对应的虚拟声卡输出端（如 `CABLE Output` 或 `VoiceMeeter Out`）。

> 注：向虚拟声卡输出时，建议关闭「实时监听自己声音」以避免音频回声。

![选择物理输入麦克风与虚拟声卡输出设备](docs/images/zh-home-routing.png)

### 第二步：录制 5 秒个人声纹
1. 切换至左侧导航栏的 **声纹** 页面。
2. 在相对安静的环境中点击 **录制我的声纹**，按上方引导文本自然朗读 5 秒。
3. 录制完成后会自动生成本地声纹特征缓存（存储于 `%LocalAppData%\VoicierVoice`，可通过右上角文件夹图标打开）。

![录制 5 秒个人声纹样本](docs/images/zh-voiceprint.png)

### 第三步：开启麦克风降噪
点击右上角 **麦克风降噪开关** 即可开始处理。顶部状态颜文字会随管线运行状态动态变化：
- `( • vv • )`：已停止 / 待机
- `d( • vv • )b`：管线运行中，当前处于静音休眠状态
- `d( ^ ∀ ^ )b`：管线运行中，当前正在处理人声输入

![主页概览与实时声纹提取开关](docs/images/zh-home-hero.png)

### 第四步：占用偏好与系统设置
- **占用偏好**：游戏等高 GPU 负载场景推荐使用 **CPU** 单线程锁核并开启自动绑定能效核；需启用 `FP16` GPU 推理时可切换至 **CUDA GPU**。如需进一步降低处理延迟，可在主页 VoxLock 卡片中开启 **16 ms 超低延迟分块**。
- **其他设置**：支持切换 **跟随系统 / 浅色 / 深色** 主题、**简体中文 / English** 双语界面、**开机自动启动**（登录 Windows 后后台静默启动）以及 **关闭窗口时最小化到系统托盘**。

![其他设置与开机自启动选项](docs/images/zh-other-settings.png)

### 第五步：语音通讯降噪（可选）
1. 切换至左侧导航栏的 **语音通讯降噪** 页面，选择用于语音通话的浏览器，按页面引导安装 **Tampermonkey** 与 **VoicierVoice 桥接脚本**。
   - 使用 Edge / Chrome 等 Chromium 系浏览器时，请在扩展管理页为 Tampermonkey 开启「允许用户脚本」（或开启「开发人员模式」）。
2. 刷新 Oopz / KOOK（Beta）/ Discord（Beta）网页并加入语音频道，软件会自动接管远端成员音轨；在页面顶部选择物理耳机或扬声器作为输出设备。
3. 可针对每位成员独立调节音量、静音、VAD / GTCRN / VoxLock 开关，或在其发言时录制 5 秒声纹（存储于 `%LocalAppData%\VoicierVoice\SpeakerVoiceprints`）以启用目标人声提取。

---

## 从源码构建与打包分发

### 1. 日常构建与测试

```powershell
# 1. 克隆仓库
git clone https://github.com/WoaShi/VoicierVoice.git
cd VoicierVoice

# 2. （可选）重新下载并校验 ONNX 模型与 model_manifest.json
python scripts/prepare_models.py

# 3. 编译 Release 版本
dotnet build VoicierVoice.csproj -c Release

# 4. 运行内置自检（模型清单、CPU 拓扑、推理、环形缓冲区、VoiceComm 与 UI 冒烟测试）
.\bin\Release\net10.0-windows\VoicierVoice.exe --self-test

# 5. 启动应用
dotnet run --project VoicierVoice.csproj -c Release
```

### 2. 自包含多架构 Release 打包

```powershell
# 在 dist/ 下生成自包含单文件 Release 压缩包（默认 win-x64 与 win-arm64）及 SHA256SUMS.txt
powershell -ExecutionPolicy Bypass -File scripts/build_releases.ps1 -Version 1.1.1
```

- `win-x64`：内置 .NET 10 桌面运行时与 `Microsoft.ML.OnnxRuntime.Gpu`，支持 CPU 与 NVIDIA CUDA GPU 加速。
- `win-arm64`：内置 .NET 10 桌面运行时与 `Microsoft.ML.OnnxRuntime`（CPU 执行后端），适用于 Windows on ARM64 设备。
- 注：已跳过 32 位 `win-x86` 作为正式分发目标，实测 32 位架构运行 VoxLock INT8 推理的 RTF 约为 1.40（无法维持低于 1.0 的实时率）。

---

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 协议开源。详情请参阅根目录下的 [LICENSE](LICENSE) 文件。
