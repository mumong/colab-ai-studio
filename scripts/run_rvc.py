"""Applio (RVC v2) headless dataset preparation, training, and voice conversion pipeline.

Subcommands:
  - setup   : Download Applio pretrained base models (RMVPE, ContentVEC, HiFi-GAN 48kHz) into Drive
  - prepare : Convert & slice raw recordings (.mp3/.m4a/.mp4/.wav) into clean 48kHz mono WAVs
  - train   : End-to-end preprocess -> extract -> train -> index -> archive .pth/.index to Drive
  - infer   : Convert input audio into target voice using trained .pth + .index
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import DRIVE_ROOT, ensure_ffmpeg, print_gpu_info, setup_env


def get_applio_dir(base: Path) -> Path:
    applio = base / "repos" / "Applio"
    if not applio.exists():
        applio.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/IAHispano/Applio.git", str(applio)], check=True)
    return applio


def run_core(applio_dir: Path, args: list) -> None:
    cmd = [sys.executable, str(applio_dir / "core.py"), *args]
    print(f"[RVC] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(applio_dir), check=True)


def cmd_setup(base: Path) -> None:
    applio = get_applio_dir(base)
    run_core(applio, ["prerequisites", "--pretraineds-hifigan", "--models", "--no-exe"])
    print("[RVC] Applio prerequisites & pretrained 48kHz weights ready on Drive.", flush=True)


def cmd_prepare(input_dir: Path, output_dir: Path, sample_rate: int = 48000) -> None:
    """Convert any raw audio/video files in input_dir to clean 48kHz mono WAVs with high-pass & silence trim."""
    ensure_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".mov", ".mkv"}
    files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not files:
        raise RuntimeError(f"No audio/video files found in {input_dir}")

    print(f"[RVC] Preparing {len(files)} file(s) -> {output_dir} ({sample_rate}Hz mono)...", flush=True)
    for idx, src in enumerate(files, 1):
        dst = output_dir / f"clip_{idx:03d}_{src.stem}.wav"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src),
            "-vn",
            "-af", "highpass=f=60,silenceremove=start_periods=1:start_silence=0.25:start_threshold=-45dB,loudnorm=I=-18:TP=-2:LRA=11",
            "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le",
            str(dst),
        ]
        subprocess.run(cmd, check=True)
        print(f"  [{idx}/{len(files)}] {src.name} -> {dst.name}", flush=True)
    print("[RVC] Dataset preparation complete.", flush=True)


def cmd_train(
    base: Path,
    model_name: str,
    dataset_dir: Path,
    epochs: int = 200,
    save_every: int = 25,
    batch_size: int = 8,
    sample_rate: int = 48000,
    f0_method: str = "rmvpe",
    embedder: str = "contentvec",
) -> None:
    print_gpu_info()
    applio = get_applio_dir(base)

    # 1. Preprocess
    run_core(applio, [
        "preprocess",
        "--model-name", model_name,
        "--dataset-path", str(dataset_dir),
        "--sample-rate", str(sample_rate),
        "--cpu-cores", str(min(os.cpu_count() or 4, 8)),
        "--cut-preprocess", "Automatic",
        "--normalization-mode", "post",
    ])

    # 2. Extract F0 + Embedder features
    run_core(applio, [
        "extract",
        "--model-name", model_name,
        "--f0-method", f0_method,
        "--sample-rate", str(sample_rate),
        "--embedder-model", embedder,
        "--gpu", "0",
    ])

    # 3. Train
    run_core(applio, [
        "train",
        "--model-name", model_name,
        "--sample-rate", str(sample_rate),
        "--total-epoch", str(epochs),
        "--save-every-epoch", str(save_every),
        "--save-only-latest",
        "--save-every-weights",
        "--batch-size", str(batch_size),
        "--gpu", "0",
        "--pretrained",
        "--vocoder", "HiFi-GAN",
    ])

    # 4. Build FAISS retrieval index
    run_core(applio, [
        "index",
        "--model-name", model_name,
        "--index-algorithm", "Auto",
    ])

    # 5. Copy final .pth and .index into clean Drive trained/ directory
    out_dir = base / "models" / "rvc" / "trained" / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = applio / "logs" / model_name
    copied = []
    for pattern in ("*.pth", "*.index"):
        for f in log_dir.glob(pattern):
            if f.name.startswith(("G_", "D_")):
                continue
            dst = out_dir / f.name
            shutil.copy2(f, dst)
            copied.append(str(dst))
    print(f"[RVC] Training complete! Exported models to {out_dir}:", flush=True)
    for c in copied:
        print("  -", c, flush=True)


def cmd_infer(
    base: Path,
    input_wav: Path,
    output_wav: Path,
    pth_path: Path,
    index_path: str = "",
    pitch: int = 0,
    index_rate: float = 0.5,
    protect: float = 0.33,
    f0_method: str = "rmvpe",
) -> None:
    print_gpu_info()
    applio = get_applio_dir(base)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "infer",
        "--input-path", str(input_wav),
        "--output-path", str(output_wav),
        "--pth-path", str(pth_path),
        "--index-path", str(index_path),
        "--pitch", str(pitch),
        "--index-rate", str(index_rate),
        "--protect", str(protect),
        "--f0-method", f0_method,
        "--export-format", "WAV",
    ]
    run_core(applio, args)
    print(f"[RVC] Converted audio saved to {output_wav}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Applio RVC v2 pipeline for Colab AI Studio.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="Download Applio pretrained base models to Drive.")

    p_prep = sub.add_parser("prepare", help="Clean & convert raw voice recordings to 48kHz mono WAV.")
    p_prep.add_argument("--input-dir", type=str, default=str(DRIVE_ROOT / "datasets" / "rvc_raw"))
    p_prep.add_argument("--output-dir", type=str, default=str(DRIVE_ROOT / "datasets" / "rvc_clean"))
    p_prep.add_argument("--sample-rate", type=int, default=48000)

    p_train = sub.add_parser("train", help="Train an RVC v2 voice model and save to Drive.")
    p_train.add_argument("--model-name", type=str, required=True)
    p_train.add_argument("--dataset-dir", type=str, default=str(DRIVE_ROOT / "datasets" / "rvc_clean"))
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.add_argument("--save-every", type=int, default=25)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--sample-rate", type=int, default=48000)
    p_train.add_argument("--f0-method", type=str, default="rmvpe")
    p_train.add_argument("--embedder", type=str, default="contentvec")

    p_infer = sub.add_parser("infer", help="Run voice conversion on an audio file.")
    p_infer.add_argument("--input", type=str, required=True)
    p_infer.add_argument("--output", type=str, required=True)
    p_infer.add_argument("--pth", type=str, required=True)
    p_infer.add_argument("--index", type=str, default="")
    p_infer.add_argument("--pitch", type=int, default=0)
    p_infer.add_argument("--index-rate", type=float, default=0.5)
    p_infer.add_argument("--protect", type=float, default=0.33)
    p_infer.add_argument("--f0-method", type=str, default="rmvpe")

    args = parser.parse_args()
    base = setup_env(require_drive=False)

    if args.cmd == "setup":
        cmd_setup(base)
    elif args.cmd == "prepare":
        cmd_prepare(Path(args.input_dir), Path(args.output_dir), args.sample_rate)
    elif args.cmd == "train":
        cmd_train(
            base=base,
            model_name=args.model_name,
            dataset_dir=Path(args.dataset_dir),
            epochs=args.epochs,
            save_every=args.save_every,
            batch_size=args.batch_size,
            sample_rate=args.sample_rate,
            f0_method=args.f0_method,
            embedder=args.embedder,
        )
    elif args.cmd == "infer":
        cmd_infer(
            base=base,
            input_wav=Path(args.input),
            output_wav=Path(args.output),
            pth_path=Path(args.pth),
            index_path=args.index,
            pitch=args.pitch,
            index_rate=args.index_rate,
            protect=args.protect,
            f0_method=args.f0_method,
        )


if __name__ == "__main__":
    main()
