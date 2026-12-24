"""Open-weight cloud music generation (Flow 6: ACE-Step 1.5 XL Turbo & MusicGen).

Supports:
  - acestep  : ACE-Step/acestep-v15-xl-turbo-diffusers (48 kHz stereo, vocals/lyrics or instrumental, 8-step turbo)
  - musicgen : facebook/musicgen-medium (fast lightweight instrumental fallback)

Automatically adapts VRAM strategy for T4 (16 GB), L4 (24 GB), and A100/H100 (40–80 GB),
and optionally normalizes loudness (-14 LUFS) or encodes to MP3 via ffmpeg.
"""

import argparse
import inspect
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from common import ensure_ffmpeg, load_config, print_gpu_info, setup_env


def _postprocess_audio(raw_wav: Path, output_path: Path, normalize: bool = True, target_lufs: float = -14.0) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()
    if not normalize and ext == ".wav":
        raw_wav.replace(output_path)
        return output_path

    ensure_ffmpeg()
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_wav)]
    if normalize:
        cmd += ["-af", f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11"]
    if ext == ".mp3":
        cmd += ["-ar", "48000", "-c:a", "libmp3lame", "-b:a", "320k", str(output_path)]
    else:
        cmd += ["-ar", "48000", str(output_path)]
    subprocess.run(cmd, check=True)
    raw_wav.unlink(missing_ok=True)
    return output_path


def generate_music(
    prompt: str,
    output_path: Path,
    model_choice: str = "acestep",
    lyrics: Optional[str] = None,
    instrumental: bool = False,
    duration: float = 30.0,
    steps: int = 0,
    seed: int = 42,
    normalize: bool = True,
) -> Path:
    cfg = load_config()
    setup_env(require_drive=False)
    print_gpu_info()

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1e9
        if torch.cuda.is_available()
        else 0.0
    )
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_wav = output_path.with_suffix(".raw.wav")

    t0 = time.time()
    if model_choice == "acestep":
        from diffusers import AceStepPipeline

        repo_id = cfg["models"].get("music_primary", "ACE-Step/acestep-v15-xl-turbo-diffusers")
        steps = steps if steps > 0 else int(cfg["defaults"].get("music_steps", 8))
        print(f"[Music] Loading {repo_id} ({dtype}, VRAM={vram_gb:.1f}GB)...", flush=True)
        pipe = AceStepPipeline.from_pretrained(repo_id, torch_dtype=dtype)

        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

        if vram_gb >= 36.0:
            pipe.to("cuda")
        elif vram_gb >= 14.0:
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_sequential_cpu_offload()

        print(f"[Music] Loaded in {time.time() - t0:.1f}s. Generating {duration:.1f}s ({steps} steps)...", flush=True)
        gen_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(seed)

        effective_lyrics = "[Instrumental]" if instrumental else (lyrics or "[Instrumental]")

        call_kwargs = {
            "prompt": prompt,
            "lyrics": effective_lyrics,
            "audio_duration": float(duration),
            "num_inference_steps": int(steps),
            "generator": generator,
        }
        sig = inspect.signature(pipe.__call__)
        filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}

        t1 = time.time()
        out = pipe(**filtered_kwargs)
        audio = out.audios[0]
        if hasattr(audio, "detach"):
            arr = audio.detach().cpu().float().numpy()
        else:
            arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        sr = int(getattr(pipe, "sample_rate", 48000))
        sf.write(str(raw_wav), arr, sr)
        print(f"[Music] Synthesized raw audio in {time.time() - t1:.1f}s ({sr}Hz)", flush=True)

    elif model_choice == "musicgen":
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        repo_id = cfg["models"].get("music_fallback", "facebook/musicgen-medium")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Music] Loading {repo_id} on {device}...", flush=True)
        processor = AutoProcessor.from_pretrained(repo_id)
        model = MusicgenForConditionalGeneration.from_pretrained(repo_id)
        model.to(device)

        torch.manual_seed(seed)
        inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
        # MusicGen generates ~50 tokens per second of audio
        max_new_tokens = max(64, int(duration * 50))
        t1 = time.time()
        audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)
        sr = int(model.config.audio_encoder.sampling_rate)
        arr = audio_values[0, 0].detach().cpu().float().numpy()
        sf.write(str(raw_wav), arr, sr)
        print(f"[Music] Synthesized raw audio in {time.time() - t1:.1f}s ({sr}Hz)", flush=True)
    else:
        raise ValueError(f"Unknown music model choice: {model_choice}")

    final_path = _postprocess_audio(raw_wav, output_path, normalize=normalize)
    print(f"[Music] Saved {final_path}", flush=True)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-weight cloud music generator (Flow 6).")
    parser.add_argument("--prompt", type=str, required=True, help="Music style/genre/mood description.")
    parser.add_argument("--output", type=str, required=True, help="Output .wav or .mp3 path.")
    parser.add_argument("--model", choices=["acestep", "musicgen"], default="acestep")
    parser.add_argument("--lyrics", type=str, default=None, help="Optional song lyrics (ACE-Step).")
    parser.add_argument("--lyrics-file", type=str, default=None, help="UTF-8 file containing song lyrics.")
    parser.add_argument("--instrumental", action="store_true", help="Force instrumental track without vocals.")
    parser.add_argument("--duration", type=float, default=30.0, help="Target duration in seconds.")
    parser.add_argument("--steps", type=int, default=0, help="Denoising steps (default: 8 for ACE-Step Turbo).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-norm", action="store_true", help="Skip -14 LUFS loudness normalization.")
    args = parser.parse_args()

    lyrics = args.lyrics
    if args.lyrics_file:
        lyrics = Path(args.lyrics_file).read_text(encoding="utf-8")

    generate_music(
        prompt=args.prompt,
        output_path=Path(args.output),
        model_choice=args.model,
        lyrics=lyrics,
        instrumental=args.instrumental,
        duration=args.duration,
        steps=args.steps,
        seed=args.seed,
        normalize=not args.no_norm,
    )


if __name__ == "__main__":
    main()
