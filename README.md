# 不用显卡跑中文语音转文字：4 款开源模型纯 CPU 实测与一键脚本

公众号「**开源AI玩家**」2026-12-28 实测配套仓库。不用独立显卡、不装 PyTorch，一条 `pip install sherpa-onnx` 即可在普通 Mac / Windows / Linux CPU 上离线转写中文、粤语和中英混杂录音。

## 一、Apple M4 纯 CPU（4 线程）实测硬账

| 模型（正统官方原版） | 磁盘体积 | 4 线程速度 | 峰值内存(RSS) | 普通话 6 段错字 (475字) | 全 7 段含粤语 (541字) | 开源与商用协议 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Paraformer-zh** (`2023-09-14`) | 232.2 MB | 83.5–86.6× | 1,026 MiB | **4 (0.84%)** | 粤语不可用（仅吐「嗯」） | MIT / FunASR 署名 |
| **Qwen3-ASR 0.6B** (`2026-03-25`) | 941.3 MB | 8.0–9.4× | 3,447 MiB | 7 (1.47%) | **7 (1.29%)** | **Apache-2.0** |
| **SenseVoice-Small** (`2024-07-17`) | 228.5 MB | 83.9–87.4× | 916 MiB | 12 (2.53%) | 14 (2.59%) | MIT / FunASR 署名 |
| **TinyASR** (`zh.tzf` + `yue.tzf`) | **35.5 MB** | **68.0–95.8×** | **202 MiB** | 24 (5.05%) | 28 (5.18%) | GPL-3.0 强传染 |

## 二、5 分钟离线跑通（国内直连加速）

```bash
# 1. 安装运行时（约 15MB，无 PyTorch/CUDA 依赖）
pip install -r requirements.txt

# 2. 按需下载正统官方 INT8 权重 + Silero VAD（默认走 hf-mirror.com 加速）
python3 download_models.py sensevoice   # 或 paraformer / qwen3asr / all
python3 download_models.py vad

# 3. 短录音直接转写
python3 run_cpu_asr.py sensevoice ./models/sensevoice demo_16k.wav

# 4. 长录音（>25秒）强烈建议开启 Silero VAD 自动切分 + 时间戳
python3 run_cpu_asr.py qwen3asr ./models/qwen3asr meeting_16k.wav --vad ./models/silero_vad.onnx
```

## 三、上生产前必避开的 3 个真坑

1. **千万别按日期无脑挑最新包**：`sherpa-onnx` Release 里 `sense-voice-zh-en-ja-ko-yue-int8-2025-09-09` 实际是粤语微调版（`WSYue-ASR`），`paraformer-zh-int8-2025-10-07` 实际是四川话微调版（`WSChuan-ASR`）。`download_models.py` 已默认锁死官方普通话原版（`2024-07-17` 与 `2023-09-14`）。
2. **超过 25 秒的长录音务必挂 `--vad`**：实测 66.9 秒长录音直推时，`Qwen3-ASR` 会在 44 秒处直接腰斩，`SenseVoice` 会把「35000」吞成「3000」；挂上 Silero VAD 自动切片后完整救回，耗时仅 1.41 秒（47.5× 实时）。
3. **非 16kHz 音频先转码**：`ffmpeg -i input.mp3 -ar 16000 -ac 1 out_16k.wav`。

## 四、选型速查

- **纯中文会议 / 医疗金融专词**：`Paraformer-zh` + Silero VAD + 离线标点（有粤语直接绕开）。
- **中英粤全混杂 / 闭源商用**：`Qwen3-ASR 0.6B`（Apache-2.0，需 16GB+ 内存，必挂 VAD）。
- **单模型开箱带标点 + 粤语 + 极速**：`SenseVoice-Small`（2024-07-17，必挂 VAD）。
- **浏览器 WASM 断网 / 200MB 内存极限**：Telegram [TinyASR](https://github.com/dkaraush/tinyasr)（注意 GPL-3.0 协议）。
