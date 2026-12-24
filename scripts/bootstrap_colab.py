"""Fast modular dependency installer for fresh Colab VMs using persistent Drive uv_cache."""

import argparse
import os
import subprocess
import sys

from common import setup_env

GROUPS = {
    "tts": [
        "qwen-tts>=0.1.1",
        "transformers==4.57.3",
        "soundfile",
        "pydub",
        "scipy",
    ],
    "whisper": [
        "faster-whisper>=1.2.0",
        "opencc-python-reimplemented",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
    ],
    "mineru": [
        "mineru[torch]>=4.0,<5",
    ],
    "image": [
        "transformers>=4.49.0",
        "accelerate>=1.2.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "git+https://github.com/huggingface/diffusers.git",
    ],
    "music": [
        "transformers>=4.49.0",
        "accelerate>=1.2.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "soundfile",
        "scipy",
        "git+https://github.com/huggingface/diffusers.git",
    ],
    "rvc": [
        "faiss-cpu",
        "librosa",
        "praat-parselmouth",
        "pyworld",
        "torchcrepe",
        "torchfcpe",
        "einops",
        "omegaconf",
        "hydra-core",
        "soundfile",
        "soxr",
        "pedalboard",
        "noisereduce",
        "edge-tts",
        "ffmpeg-python",
        "tensorboard",
        "click",
        "beautifulsoup4",
        "requests",
        "tqdm",
    ],
}


def ensure_uv() -> str:
    res = subprocess.run(["which", "uv"], capture_output=True, text=True)
    if res.returncode == 0:
        return res.stdout.strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return "uv"


def install_group(group: str, isolated: bool = False) -> None:
    uv = ensure_uv()
    pkgs = GROUPS[group]
    if isolated:
        venv_dir = f"/content/venvs/{group}"
        print(f"[Bootstrap] Creating isolated venv {venv_dir} (inheriting Torch/CUDA)...", flush=True)
        subprocess.run([uv, "venv", venv_dir, "--system-site-packages", "--quiet"], check=True)
        py = f"{venv_dir}/bin/python"
        cmd = [uv, "pip", "install", "--python", py, "-q", *pkgs]
    else:
        print(f"[Bootstrap] Installing '{group}' dependencies via uv (cached on Drive)...", flush=True)
        cmd = [uv, "pip", "install", "--system", "-q", *pkgs]
    subprocess.run(cmd, check=True)
    print(f"[Bootstrap] '{group}' ready.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Install Colab AI Studio runtime dependencies.")
    parser.add_argument(
        "groups",
        nargs="+",
        choices=list(GROUPS.keys()) + ["all"],
        help="Dependency groups to install.",
    )
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Install each group into an isolated /content/venvs/<group> inheriting system Torch/CUDA.",
    )
    args = parser.parse_args()
    setup_env(require_drive=False)

    targets = list(GROUPS.keys()) if "all" in args.groups else args.groups
    for g in targets:
        install_group(g, isolated=args.isolated)


if __name__ == "__main__":
    main()
