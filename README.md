# Colab AI Studio（口播语音 · RVC 音色 · 字幕 · MinerU PDF · 云端生图）

> 新电脑 / Windows PC (WSL2) / Linux 一键复刻环境请直接查看 👉 **[PC 环境复刻配置手册（SETUP_PC.md）](./SETUP_PC.md)**

一套基于 **Google Colab Ultra GPU（按需开机、跑完即停）+ Google Drive（持久化模型与数据）+ GitHub 私有仓库（代码与脚本）** 的个人全栈 AI 创作工作室。

## 核心架构

- **平时关机 `0.00/hr`**：不浪费任何 Compute Units。
- **Google Drive 持久化**（`/content/drive/MyDrive/colab-ai-studio/`）：
  - `hf_cache/`：所有 Hugging Face 大模型权重统一缓存，换机免重复下载
  - `uv_cache/`：Python wheel 缓存，新开 Colab 机器装依赖只需几十秒
  - `repos/`：预拉取的 `Applio`（RVC v2）与 `ComfyUI`
  - `datasets/tts_refs/`：放置 3–10 秒不同情绪的个人口播原声参考（供 Qwen3-TTS 零样本克隆）
  - `datasets/rvc_raw/`：放置 10–25 分钟个人干声录音（供 Applio RVC 训练专属音色）
  - `models/rvc/trained/`：训练好的 RVC `.pth` + `.index` 模型归档
  - `outputs/`：所有生成的音频、字幕、PDF Markdown、生图成品

## 已选型并验证的 2026 主流模型栈

| 场景 | 选型模型 / 工具 | 核心优势 |
| :--- | :--- | :--- |
| **情绪丰富口播 TTS** | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` + `1.7B-Base` | 自然口语韵律 + 中文指令控情绪 + 3 秒零样本音色克隆 |
| **RVC 音色克隆与训练** | `Applio` (RVC v2, `48kHz` + `RMVPE` + `ContentVEC`) | 行业事实标准，支持全无头 CLI 训练与高精度音色转换 |
| **高精度中文字幕** | `faster-whisper` (`large-v3` + `large-v3-turbo`) | VAD 防幻觉 + 词级时间戳 + 16字智能断行 + 输出 SRT/ASS/TXT |
| **复杂 PDF 解析** | `MinerU 4.x` (`mineru[torch]>=4.0`, `mineru-kit parse`) | VLM 视觉解析，精准还原多栏排版、表格、LaTeX 公式与插图 |
| **比肩 Midjourney 生图** | `Tongyi-MAI/Z-Image-Turbo` (6B S3-DiT) + `ComfyUI` | 9 步极速出图，电影级写实光影，原生中英文理解，Apache 2.0 无需审批 |
| **开源云端音乐生成 (Flow 6)** | `ACE-Step/acestep-v15-xl-turbo-diffusers` / `facebook/musicgen-medium` | 8 步 48kHz 立体声人声/纯音乐生成，原生吃 Colab GPU 额度，自动 `-14 LUFS` 响度规范 |

## 口播“个人音色 + 感情丰富”双轨路线

1. **路线 1（最快见效：3~10秒零样本 + 情绪预设库）**：
   往 Drive `datasets/tts_refs/` 放入 3–4 段不同情绪的本人干声（`neutral.wav` / `excited.wav` / `warm.wav` + 同名 `.txt`），直接跑 `run_tts.py --mode clone`。
2. **路线 2（最高上限：Qwen3-TTS 情绪演绎 + RVC 专属音色锁定）**：
   往 Drive `datasets/rvc_raw/` 放入 10–20 分钟本人干声，跑 `run_rvc.py prepare` → `run_rvc.py train` 训练专属 `.pth/.index`；之后用 `run_dubbing_pipeline.py` 让 `Qwen3-TTS-CustomVoice` 用指令演好情绪，再经 RVC 转为 100% 本人音色并自动生成 SRT/ASS 字幕！

## 常用命令（在 Colab GPU 会话中执行）

```bash
# 1. 一键口播（文字 -> 情绪配音 -> 可选 RVC 变声 -> -16 LUFS 响度规范 -> SRT/ASS 字幕）
python scripts/run_dubbing_pipeline.py \
  --text "今天带你用一套低成本云端工作流，把口播配音和字幕效率提升十倍！" \
  --name demo_ep01 \
  --tts-mode custom --speaker Dylan --preset oral_excited

# 2. 训练专属 RVC 音色（放好干声到 Drive datasets/rvc_raw/ 后执行）
python scripts/run_rvc.py prepare
python scripts/run_rvc.py train --model-name my_voice --epochs 200 --batch-size 8

# 3. 单独生成高精度中文字幕
python scripts/run_whisper.py --input /path/to/video.mp4 --output-dir /content/drive/MyDrive/colab-ai-studio/outputs/subtitles

# 4. 复杂 PDF 转 Markdown (MinerU 4.x VLM)
python scripts/run_mineru.py --input /path/to/paper.pdf --output-dir /content/drive/MyDrive/colab-ai-studio/outputs/pdfs --tier standard

# 5. 比肩 Midjourney 的云端生图 (Z-Image-Turbo 9步出图)
python scripts/run_image.py \
  --prompt "电影级特写，深夜东京雨后街头霓虹倒影，胶片质感，35mm镜头，柔和体积光" \
  --aspect 16:9 \
  --output /content/drive/MyDrive/colab-ai-studio/outputs/images/sample.png

# 6. 临时打开 ComfyUI 可视化界面（Cloudflare Tunnel HTTPS，用完记得 colab stop）
python scripts/run_comfyui.py

# 7. 云端音乐生成 (Flow 6: ACE-Step 1.5 XL Turbo 或 MusicGen)
python scripts/run_music.py \
  --prompt "warm lo-fi acoustic piano beat, calm chill" \
  --instrumental --duration 30 \
  --output /content/drive/MyDrive/colab-ai-studio/outputs/music/demo.mp3
```

## 原生 Windows PowerShell 调度（无需 WSL2）

```powershell
# 查看余额与会话 / 一键全停
.\local\studio.ps1 usage
.\local\studio.ps1 sessions
.\local\studio.ps1 stop

# 零 Drive 挂载极速跑单次任务（自动上传脚本 -> T4 执行 -> 下载产物 -> 自动停机）
.\local\studio.ps1 run-local T4 scripts/run_music.py --out-remote /content/demo.wav --out-local .\demo.wav -- --model musicgen --prompt "warm lo-fi piano" --duration 15 --output /content/demo.wav

# 通过 rclone 直接 CRUD Google Drive (首次先执行 drive auth 完成一次浏览器 OAuth)
.\local\studio.ps1 drive auth
.\local\studio.ps1 drive ls

# 自动注入系统代理与 .env API Key 调用 gemini-api
.\local\studio.ps1 gemini tts "你好世界" --out .\hello.wav
```
