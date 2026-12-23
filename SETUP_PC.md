# PC 环境一键复刻与配置指南（Colab AI Studio）

这份文档汇总了我们在 Mac 上已经跑通并真机验证过的**全部工具链、CLI、Skill、云端存储、五大 AI 工作流（Flow）以及避坑配置**，方便你在新 PC 上 10 分钟内完整复刻同一套环境。

> [!IMPORTANT]
> **Windows PC 必看（非常重要）**：Google 官方 `google-colab-cli` 目前**仅支持 Linux 和 macOS，不支持原生 Windows CMD / PowerShell**。
> - 如果你的 PC 是 **Windows**：请先启用 **WSL2（Ubuntu 22.04 / 24.04）**，以下全部命令都在 WSL2 Ubuntu 终端中执行。
> - 如果你的 PC 是 **Linux / macOS**：直接在终端执行即可。
> - **云端大模型不用重下**：50+ GB 模型权重与代码已经缓存在你账号的 Google Drive（`MyDrive/colab-ai-studio/`）和 GitHub 私有仓库（`mumong/colab-ai-studio`）里，PC 登录同一个账号即可直接共享！

---

## 一、总览：你需要配置哪 5 样东西？

| 模块 | 工具 / 服务 | 作用 | PC 端是否需要重新配置 |
| :--- | :--- | :--- | :--- |
| **1. 基础运行环境** | `uv`、`git`、`gh`、`ffmpeg`、`Python 3.12+` | 包管理、代码同步、音视频处理 | ✅ 需要安装（约 2 分钟） |
| **2. Colab 云端算力 CLI** | `google-colab-cli` (`colab`) | 命令行开关 Colab Ultra GPU、传文件、查额度 | ✅ 需要安装 + 首次 OAuth 登录 |
| **3. Agent 技能 Skill** | `colab-operator` (`SKILL.md`) | 让 PC 上的 AI Agent / Antigravity 自动安全操作 Colab | ✅ 一条命令导出 |
| **4. 代码与工作流仓库** | GitHub 私有仓库 `mumong/colab-ai-studio` | 全部 Python 脚本、情绪预设、一键流水线 | ✅ `gh auth login` 后一键克隆 |
| **5. 云端模型与数据盘** | Google Drive `MyDrive/colab-ai-studio/` | 存 50+ GB 权重、RVC 底座、个人声音素材与成品 | ⚡ **已建好，无需重下，直接共用** |

---

## 二、分步配置手册（复制即可执行）

### 第 0 步：如果是 Windows PC，先装 WSL2 Ubuntu
以管理员身份打开 Windows PowerShell：
```powershell
wsl --install -d Ubuntu-24.04
```
重启电脑后，打开 **Ubuntu** 终端，后续所有步骤都在 Ubuntu 终端中执行。

---

### 第 1 步：安装基础工具链（`uv`、`git`、`gh`、`ffmpeg`）

**Ubuntu / WSL2：**
```bash
sudo apt update && sudo apt install -y git curl ffmpeg gh

# 安装 uv（极速 Python & 工具管理器）
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc   # 若用 zsh 则 source ~/.zshrc
```

**macOS：**
```bash
brew install uv git gh ffmpeg
```

验证基础环境：
```bash
uv --version && git --version && gh --version && ffmpeg -version | head -n 1
```

---

### 第 2 步：安装并授权 Google Colab CLI（`google-colab-cli`）

> [!TIP]
> 在 **Linux / WSL2** 无桌面环境下，安装时**务必加上 `--with keyrings.alt`**，否则 OAuth Token 写入系统密钥环会报错。

```bash
# 1. 安装官方 Colab CLI（自动管理 Python 3.12+）
uv tool install google-colab-cli --with keyrings.alt

# 2. 确保 ~/.local/bin 在 PATH 中
export PATH="$HOME/.local/bin:$PATH"
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc   # zsh 用户改为 ~/.zshrc

# 3. 验证安装
colab version
```

**首次绑定你的 Google AI Ultra 账号（OAuth2）：**
```bash
colab whoami
```
执行后终端会打印一段 `https://accounts.google.com/o/oauth2/auth?...` 链接：
1. 复制链接到 PC 浏览器打开，用拥有 Ultra GPU 额度的账号（`mumongwang@gmail.com`）登录并同意；
2. 把网页返回的 **authorization code（授权码）** 粘贴回终端按回车；
3. 核验额度与当前活跃实例：
```bash
colab usage && colab sessions
```
看到你的 `compute units` 余额且 `Active assignments: 0` 即绑定成功。

---

### 第 3 步：安装 `colab-operator` Agent Skill（让 AI 自动操作 Colab）

如果你的 PC 上也装了 **Antigravity / 支持 `~/.agents/skills` 的 Agent**：
```bash
mkdir -p ~/.agents/skills/colab-operator
colab skill > ~/.agents/skills/colab-operator/SKILL.md
ls -lh ~/.agents/skills/colab-operator/SKILL.md
```
这样 PC 上的 Agent 每次对话都会自动知道如何安全开卡、传文件、防挂起、用完即关机（`colab stop`）。

---

### 第 4 步：登录 GitHub 并拉取工作室私有仓库

```bash
# 1. 登录你的 GitHub 账号 (mumong)
gh auth login
# 依次选择：GitHub.com -> HTTPS -> Yes (Authenticate Git) -> Login with a web browser

# 2. 克隆已经调通的全部脚本与配置
mkdir -p ~/projects && cd ~/projects
gh repo clone mumong/colab-ai-studio
cd colab-ai-studio
```

仓库核心目录说明：
- `configs/studio.json`：Drive 路径与 2026 主流模型 ID 总表
- `configs/emotion_presets.json`：中文口播情绪指令预设（自然/激动/温柔/深度分析/幽默/紧迫）
- `scripts/bootstrap_colab.py`：Colab 依赖安装器（支持 `--isolated` 独立虚拟环境防依赖冲突）
- `scripts/run_tts.py`：Qwen3-TTS 情绪口播合成 + 3 秒零样本音色克隆 + `-16 LUFS` 响度规范
- `scripts/run_rvc.py`：Applio RVC v2 预处理 / 训练 / 推理 CLI
- `scripts/run_whisper.py`：faster-whisper 高精度中文字幕（SRT / ASS / TXT）
- `scripts/run_mineru.py`：MinerU 4.x 复杂 PDF 转 Markdown
- `scripts/run_image.py` & `scripts/run_comfyui.py`：Z-Image-Turbo 生图与 ComfyUI 隧道启动器
- `scripts/run_dubbing_pipeline.py`：**一键口播总流水线**（文案 → TTS → 可选 RVC → Loudnorm → Whisper 字幕）
- `local/studio.sh`：本地自动开卡 → 跑任务 → 退出自动停机的调度包装脚本

---

### 第 5 步：Google Drive 持久化空间说明（PC 直接复用）

我们在你的 Google Drive 下已经建好了完整目录并缓存了 **50+ GB 权重**：
`/content/drive/MyDrive/colab-ai-studio/`
```text
colab-ai-studio/
├── hf_cache/           # 已缓存：Qwen3-TTS(Base+CustomVoice)、faster-whisper(large-v3+turbo)、Z-Image-Turbo
├── uv_cache/           # 共享 Python wheel 缓存
├── repos/
│   ├── Applio/         # 已预下载 1.91 GiB RVC v2 底座 (RMVPE / ContentVEC / HiFi-GAN 48kHz)
│   └── ComfyUI/        # 已克隆 ComfyUI 源码
├── datasets/
│   ├── tts_refs/       # 上传 3~10 秒个人不同情绪干声（Qwen3-TTS 零样本克隆用）
│   └── rvc_raw/        # 上传 10~25 分钟个人干声（Applio RVC 训练专属音色用）
├── models/
│   ├── rvc/trained/    # 训练好的专属 .pth + .index 归档
│   └── comfyui/        # ComfyUI 模型目录
├── inputs/             # 待解析的 PDF / 待加字幕的音视频
└── outputs/            # 生成的音频、字幕、Markdown、生图成品
```

> [!NOTE]
> **关于 `colab drivemount` 的机制**：Colab 的 `colab drivemount -s <name>` 采用单机临时授权（`dfs_ephemeral`），每次新开一台 VM 挂载 Drive 时会给一个授权链接让你在浏览器点一次确认；如果只需要临时跑单次生图/推理并用 `colab download` 拉回本地，甚至可以不挂载 Drive，直接在临时盘秒跑完关机。

---

## 三、五大核心工作流（Flow）与实测避坑总结

以下全是我们在真机 Colab GPU 上踩过并**已写进脚本解决掉的关键工程经验**，在 PC 上直接沿用即可：

### Flow 1：极速 2K 云端生图（`Z-Image-Turbo` — 强烈推荐走极速单文件模式）
- **实测对比结论**：
  - ❌ 旧 `diffusers` 原库（32.9 GB 分片 + sequential offload）：T4 上单张 **481 秒（8 分钟）**
  - ✅ **无头 ComfyUI 引擎 + `Comfy-Org/z_image_turbo` 单文件（12.3 GB `z_image_turbo_bf16.safetensors` + `qwen_3_4b.safetensors` + `ae.safetensors`）**：同款 T4 High-RAM 上单张仅 **58～64 秒（快 7.5 倍，画质零损失）**，支持真 2K（`1344×2016` 竖版 / `2048×1152` 横版）！
- **GPU 选卡建议**：日常直接用 `colab new -s img --gpu T4 --high-mem`（51GB 大内存 + 16GB 显存，秒分配且费率低约 `2.17 CU/hr`）；高峰期 `L4 / A100` 偶尔排队 503，不用死等。
- **需要可视化节点玩图时**：运行 `python scripts/run_comfyui.py`，会自动通过 `cloudflared` 吐出一个临时 `https://xxxx.trycloudflare.com` 链接，浏览器打开就能拖节点；玩完必须 `colab stop`。

### Flow 2：情绪口播语音合成 & 3 秒音色克隆（`Qwen3-TTS`）
- **模型**：`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`（自然语言控情绪）+ `Qwen/Qwen3-TTS-12Hz-1.7B-Base`（3–10 秒零样本音色克隆）。
- **核心避坑（已修复）**：MinerU / ComfyUI 会把 `transformers` 升级到 5.x，导致 `qwen-tts` 报错（`check_model_inputs()` 签名变更）。在 Colab 上务必用隔离环境安装：
  ```bash
  python scripts/bootstrap_colab.py --isolated tts
  /content/venvs/tts/bin/python scripts/run_tts.py --mode custom --speaker Dylan --preset oral_excited --text "你的文案" --output out.wav
  ```

### Flow 3：RVC 专属音色训练与变声（`Applio` RVC v2）
- **标准参数**：`48000 Hz` + `rmvpe` 音高提取 + `contentvec` 特征 + `HiFi-GAN` 声码器。
- **流程**：把 10–20 分钟个人干声放进 Drive `datasets/rvc_raw/` → `python scripts/run_rvc.py prepare` 自动清洗切分 → `python scripts/run_rvc.py train --model-name my_voice --epochs 200` 训练并自动导出 `.pth` + `.index` 到 Drive。
- **最佳口播组合**：`Qwen3-TTS CustomVoice` 演好情绪 → 经你的 RVC 模型锁死本人音色 → 自动 `-16 LUFS` 响度规范 + Whisper 字幕（直接一条 `run_dubbing_pipeline.py` 跑完）。

### Flow 4：高精度中文字幕生成（`faster-whisper`）
- **模型**：`large-v3`（最高中文精度） / `large-v3-turbo`（极速草稿）。
- **核心避坑（均已在 `run_whisper.py` 修复）**：
  1. Colab 2026 已升级 CUDA 13，而 `ctranslate2` 需要 CUDA 12 动态库：`bootstrap_colab.py whisper` 已自动补装 `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`，`run_whisper.py` 启动前自动预加载；
  2. PyAV 16+ 移除 `metadata_errors` 导致报错：`run_whisper.py` 已改用 `ffmpeg` 管道解码，彻底免疫 PyAV 崩溃；
  3. 自动开启 Silero VAD + `condition_on_previous_text=False` 杜绝中文复读幻觉 + 标点优先 16 字断行，同时产出 `.srt` / `.ass` / `.txt`。

### Flow 5：复杂 PDF 解析（`MinerU 4.x`）
- **最新架构**：v4.x 包名为 `mineru[torch]>=4.0,<5`，命令为 `mineru-kit parse <pdf> -o <out> --tier standard`（不要再用旧版 `magic-pdf` 命令）。
- **调用**：`python scripts/bootstrap_colab.py mineru && python scripts/run_mineru.py --input paper.pdf --output-dir ./out --tier standard`。

---

## 四、铁律：防止烧光算力额度的日常习惯

```bash
# 每次开卡前/用完后，养成看一眼的习惯：
colab sessions && colab usage

# 看到任何不再使用的机器，立刻关停：
colab stop -s <会话名或endpoint>
# 或一键全停：
colab stop --all
```
确保平时始终保持 **`Active assignments: 0`** 与 **`Usage rate: 0.00/hr`**。

---

## 五、PC 端配置完成后的 30 秒一键验收清单

在你的 PC（WSL2 / Linux / macOS）终端里依次运行下面 5 条命令，全部通过即说明 PC 环境已 100% 复刻完成：

```bash
# 1. 基础工具齐全
uv --version && ffmpeg -version | head -n 1

# 2. GitHub 私有仓库已同步且有写权限
gh auth status && ls ~/projects/colab-ai-studio/scripts/

# 3. Colab CLI 登录正常且能读到 Ultra 算力余额
colab whoami && colab usage

# 4. Agent Skill 已安装就位
head -n 5 ~/.agents/skills/colab-operator/SKILL.md

# 5. 确认无闲置计费实例
colab sessions
```
