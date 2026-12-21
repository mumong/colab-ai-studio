"""Shared environment, Google Drive paths, and audio/FFmpeg utilities for Colab AI Studio."""

import json
import os
import subprocess
import sys
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("STUDIO_DRIVE_ROOT", "/content/drive/MyDrive/colab-ai-studio"))
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    cfg_path = REPO_ROOT / "configs" / "studio.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_emotion_presets() -> dict:
    p = REPO_ROOT / "configs" / "emotion_presets.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_env(require_drive: bool = True) -> Path:
    """Configure persistent caches (HF_HOME, UV_CACHE_DIR, TORCH_HOME) on Google Drive."""
    if require_drive and not DRIVE_ROOT.exists():
        raise RuntimeError(
            f"Google Drive studio directory not found at {DRIVE_ROOT}. "
            "Run `colab drivemount -s <session>` first."
        )

    base = DRIVE_ROOT if DRIVE_ROOT.exists() else Path("/content/colab-ai-studio-local")
    hf_cache = base / "hf_cache"
    uv_cache = base / "uv_cache"
    torch_cache = base / "torch_cache"
    for d in (hf_cache, hf_cache / "hub", uv_cache, torch_cache):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache / "hub")
    os.environ["UV_CACHE_DIR"] = str(uv_cache)
    os.environ["TORCH_HOME"] = str(torch_cache)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    return base


def ensure_ffmpeg() -> None:
    res = subprocess.run(["which", "ffmpeg"], capture_output=True, text=True)
    if res.returncode != 0:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)


def loudnorm_audio(input_wav: Path, output_wav: Path, target_lufs: float = -16.0) -> Path:
    """Normalize broadcast loudness to -16 LUFS (standard for Bilibili/YouTube/Douyin)."""
    ensure_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(input_wav),
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        "-ar", "48000", "-ac", "1",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True)
    return output_wav


def print_gpu_info() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"[Studio] GPU: {name} ({vram:.1f} GB VRAM)", flush=True)
        else:
            print("[Studio] WARNING: CUDA not available, running on CPU.", flush=True)
    except Exception as e:
        print(f"[Studio] GPU check skipped: {e}", flush=True)
