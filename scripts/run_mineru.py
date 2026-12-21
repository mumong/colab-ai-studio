"""MinerU 4.x complex PDF parsing pipeline (tables, LaTeX math, multi-column, OCR -> Markdown/JSON)."""

import argparse
import subprocess
import time
from pathlib import Path

from common import print_gpu_info, setup_env


def parse_pdf(
    input_path: Path,
    output_dir: Path,
    tier: str = "standard",
    pages: str = "",
) -> Path:
    setup_env(require_drive=False)
    print_gpu_info()
    output_dir.mkdir(parents=True, exist_ok=True)

    # MinerU v4+ uses `mineru-kit parse` (fallback to `mineru` if older CLI is present)
    cli_bin = "mineru-kit"
    if subprocess.run(["which", "mineru-kit"], capture_output=True).returncode != 0:
        cli_bin = "mineru"

    if cli_bin == "mineru-kit":
        cmd = ["mineru-kit", "parse", str(input_path), "-o", str(output_dir), "--tier", tier]
        if pages:
            cmd.extend(["--pages", pages])
    else:
        cmd = ["mineru", "-p", str(input_path), "-o", str(output_dir)]

    t0 = time.time()
    print(f"[MinerU] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[MinerU] Finished in {time.time() - t0:.1f}s -> {output_dir}", flush=True)

    md_files = list(output_dir.rglob("*.md"))
    for md in md_files:
        print(f"  Markdown output: {md} ({md.stat().st_size} bytes)", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse complex PDFs to Markdown/JSON with MinerU 4.x.")
    parser.add_argument("--input", type=str, required=True, help="Input PDF file or directory.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--tier", choices=["flash", "basic", "standard", "advanced"], default="standard")
    parser.add_argument("--pages", type=str, default="", help="Optional page range, e.g. '1-10'.")
    args = parser.parse_args()

    parse_pdf(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        tier=args.tier,
        pages=args.pages,
    )


if __name__ == "__main__":
    main()
