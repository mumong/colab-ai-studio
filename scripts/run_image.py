"""Midjourney-grade open-weight cloud image generation (Z-Image-Turbo & FLUX.2-klein-4B).

Automatically adapts VRAM strategy:
  - >= 36 GB VRAM (A100 40G/80G, H100): full GPU bf16 for blistering speed
  - <  36 GB VRAM (L4 24G, T4 16G): enable_model_cpu_offload() so 6B S3-DiT + text encoder never OOM
"""

import argparse
import time
from pathlib import Path

import torch

from common import load_config, print_gpu_info, setup_env

ASPECT_PRESETS = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "21:9": (1536, 640),
}


def generate_image(
    prompt: str,
    output_path: Path,
    model_choice: str = "z-image-turbo",
    aspect: str = "16:9",
    width: int = 0,
    height: int = 0,
    steps: int = 0,
    guidance: float = -1.0,
    seed: int = 42,
) -> Path:
    cfg = load_config()
    setup_env(require_drive=False)
    print_gpu_info()

    if width <= 0 or height <= 0:
        width, height = ASPECT_PRESETS.get(aspect, (1024, 1024))

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1e9
        if torch.cuda.is_available()
        else 0.0
    )
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    t0 = time.time()
    if model_choice == "z-image-turbo":
        from diffusers import ZImagePipeline

        repo_id = cfg["models"]["image_primary"]
        steps = steps if steps > 0 else 9
        guidance = guidance if guidance >= 0 else 0.0
        print(f"[Image] Loading {repo_id} ({dtype}, VRAM={vram_gb:.1f}GB)...", flush=True)
        pipe = ZImagePipeline.from_pretrained(repo_id, torch_dtype=dtype)
    elif model_choice == "flux2-klein":
        from diffusers import Flux2KleinPipeline

        repo_id = cfg["models"]["image_secondary"]
        steps = steps if steps > 0 else 4
        guidance = guidance if guidance >= 0 else 1.0
        print(f"[Image] Loading {repo_id} ({dtype}, VRAM={vram_gb:.1f}GB)...", flush=True)
        pipe = Flux2KleinPipeline.from_pretrained(repo_id, torch_dtype=dtype)
    else:
        raise ValueError(f"Unknown model choice: {model_choice}")

    if vram_gb >= 36.0:
        pipe.to("cuda")
    elif vram_gb >= 20.0:
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()

    print(f"[Image] Loaded in {time.time() - t0:.1f}s. Generating {width}x{height} ({steps} steps)...", flush=True)
    gen_device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(seed)

    t1 = time.time()
    image = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
    ).images[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(output_path))
    print(f"[Image] Saved {output_path} in {time.time() - t1:.1f}s", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Midjourney-grade open-weight image generator.")
    parser.add_argument("--prompt", type=str, required=True, help="Chinese or English visual prompt.")
    parser.add_argument("--output", type=str, required=True, help="Output PNG path.")
    parser.add_argument("--model", choices=["z-image-turbo", "flux2-klein"], default="z-image-turbo")
    parser.add_argument("--aspect", choices=list(ASPECT_PRESETS.keys()), default="16:9")
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--guidance", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_image(
        prompt=args.prompt,
        output_path=Path(args.output),
        model_choice=args.model,
        aspect=args.aspect,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
