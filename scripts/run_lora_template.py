"""Reusable LoRA / ML experiment runner template for Colab GPU + Google Drive persistence.

Supports quick verification of PyTorch + CUDA + PEFT/Transformers and serves as a clean
starting point for LLM LoRA (Unsloth/TRL) or Diffusion LoRA fine-tuning experiments.
"""

import argparse
from pathlib import Path

from common import DRIVE_ROOT, print_gpu_info, setup_env


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA / ML Experiment Template on Colab GPU.")
    parser.add_argument("--check", action="store_true", help="Verify CUDA, bf16, and Drive checkpoint directory.")
    parser.add_argument("--exp-name", type=str, default="lora_exp_01")
    args = parser.parse_args()

    base = setup_env(require_drive=False)
    print_gpu_info()

    exp_dir = base / "models" / "lora_experiments" / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    import torch
    print(f"[LoRA] PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}, BF16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}")
    print(f"[LoRA] Persistent checkpoint dir ready: {exp_dir}")


if __name__ == "__main__":
    main()
