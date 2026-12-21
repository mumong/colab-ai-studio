"""ComfyUI cloud launcher with persistent Google Drive model directories & temporary Cloudflare Tunnel."""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from common import print_gpu_info, setup_env


def ensure_cloudflared() -> Path:
    bin_path = Path("/usr/local/bin/cloudflared")
    if not bin_path.exists():
        print("[ComfyUI] Downloading cloudflared binary...", flush=True)
        subprocess.run([
            "curl", "-sL",
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            "-o", str(bin_path),
        ], check=True)
        bin_path.chmod(0o755)
    return bin_path


def write_extra_model_paths(comfy_dir: Path, drive_models_dir: Path) -> Path:
    yaml_path = comfy_dir / "extra_model_paths.yaml"
    content = f"""colab_drive:
    base_path: {drive_models_dir}
    checkpoints: checkpoints/
    diffusion_models: diffusion_models/
    text_encoders: text_encoders/
    vae: vae/
    loras: loras/
"""
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch ComfyUI on Colab with Drive models + Cloudflare Tunnel.")
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--install-only", action="store_true", help="Install ComfyUI requirements & config without starting server.")
    args = parser.parse_args()

    base = setup_env(require_drive=False)
    print_gpu_info()

    comfy_dir = base / "repos" / "ComfyUI"
    if not comfy_dir.exists():
        comfy_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(comfy_dir)], check=True)

    drive_models = base / "models" / "comfyui"
    for sub in ("checkpoints", "diffusion_models", "text_encoders", "vae", "loras"):
        (drive_models / sub).mkdir(parents=True, exist_ok=True)

    write_extra_model_paths(comfy_dir, drive_models)

    uv_res = subprocess.run(["which", "uv"], capture_output=True, text=True)
    if uv_res.returncode == 0:
        subprocess.run(["uv", "pip", "install", "--system", "-q", "-r", str(comfy_dir / "requirements.txt")], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(comfy_dir / "requirements.txt")], check=True)

    ensure_cloudflared()
    print(f"[ComfyUI] Ready at {comfy_dir}, linked to {drive_models}", flush=True)

    if args.install_only:
        return

    server = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(args.port)],
        cwd=str(comfy_dir),
    )
    time.sleep(5)
    tunnel = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{args.port}"],
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for line in tunnel.stderr:
        m = url_pattern.search(line)
        if m:
            print(f"\n[ComfyUI] LIVE PUBLIC URL: {m.group(0)}\n", flush=True)
            break
    server.wait()


if __name__ == "__main__":
    main()
