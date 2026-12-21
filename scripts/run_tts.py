"""Qwen3-TTS expressive talking-head synthesis & zero-shot voice cloning pipeline.

Supports two modes:
  1. custom : Qwen3-TTS-12Hz-1.7B-CustomVoice (built-in expressive speakers + natural-language emotion instruct)
  2. clone  : Qwen3-TTS-12Hz-1.7B-Base (3-10s zero-shot ICL voice cloning from user's own recordings)

Automatically chunks long oral-broadcast scripts at sentence boundaries, concatenates with natural pauses,
and normalizes broadcast loudness (-16 LUFS).
"""

import argparse
import re
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch

from common import load_config, load_emotion_presets, loudnorm_audio, print_gpu_info, setup_env


def split_script_into_chunks(text: str, max_chars: int = 120) -> List[str]:
    """Split long Chinese/English oral-broadcast scripts cleanly on sentence/paragraph boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    chunks: List[str] = []
    for para in paragraphs:
        sentences = re.split(r"(?<=[。！？!?；;])", para)
        buf = ""
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if len(buf) + len(s) <= max_chars:
                buf += s
            else:
                if buf:
                    chunks.append(buf)
                buf = s
        if buf:
            chunks.append(buf)
    return chunks


def pick_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def synthesize(
    text: str,
    mode: str,
    output_path: Path,
    language: str = "Chinese",
    speaker: str = "Dylan",
    instruct: Optional[str] = None,
    preset: Optional[str] = None,
    ref_audio: Optional[str] = None,
    ref_text: Optional[str] = None,
    pause_ms: int = 260,
    normalize: bool = True,
    max_chars: int = 120,
) -> Path:
    from qwen_tts import Qwen3TTSModel

    cfg = load_config()
    presets = load_emotion_presets()
    setup_env(require_drive=False)
    print_gpu_info()

    if preset and not instruct:
        instruct = presets.get(preset, preset)

    model_id = cfg["models"]["tts_base"] if mode == "clone" else cfg["models"]["tts_custom"]
    attn_impl = pick_attn_impl()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    t0 = time.time()
    print(f"[TTS] Loading {model_id} (attn={attn_impl}, dtype={dtype})...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map=device,
        dtype=dtype,
        attn_implementation=attn_impl,
    )
    print(f"[TTS] Model loaded in {time.time() - t0:.1f}s", flush=True)

    chunks = split_script_into_chunks(text, max_chars=max_chars)
    print(f"[TTS] Synthesizing {len(chunks)} chunk(s) in '{mode}' mode...", flush=True)

    wav_segments = []
    sample_rate = None

    for idx, chunk in enumerate(chunks, 1):
        print(f"  [{idx}/{len(chunks)}] {chunk[:45]}{'...' if len(chunk) > 45 else ''}", flush=True)
        if mode == "clone":
            if not ref_audio:
                raise ValueError("--ref-audio is required for clone mode.")
            kwargs = {
                "text": chunk,
                "language": language,
                "ref_audio": ref_audio,
            }
            if ref_text:
                kwargs["ref_text"] = ref_text
            else:
                kwargs["x_vector_only_mode"] = True
            wavs, sr = model.generate_voice_clone(**kwargs)
        else:
            kwargs = {
                "text": chunk,
                "language": language,
                "speaker": speaker,
            }
            if instruct:
                kwargs["instruct"] = instruct
            wavs, sr = model.generate_custom_voice(**kwargs)

        sample_rate = sr
        wav_segments.append(np.asarray(wavs[0], dtype=np.float32))
        if idx < len(chunks) and pause_ms > 0:
            wav_segments.append(np.zeros(int(sr * pause_ms / 1000), dtype=np.float32))

    merged = np.concatenate(wav_segments) if len(wav_segments) > 1 else wav_segments[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if normalize:
        raw_tmp = output_path.with_suffix(".raw.wav")
        sf.write(str(raw_tmp), merged, sample_rate)
        loudnorm_audio(raw_tmp, output_path)
        raw_tmp.unlink(missing_ok=True)
    else:
        sf.write(str(output_path), merged, sample_rate)

    dur = len(merged) / float(sample_rate)
    print(f"[TTS] Saved {output_path} ({dur:.2f}s, {sample_rate}Hz)", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS expressive synthesis & voice cloning.")
    parser.add_argument("--mode", choices=["custom", "clone"], default="custom")
    parser.add_argument("--text", type=str, help="Direct input text.")
    parser.add_argument("--text-file", type=str, help="Path to UTF-8 text/script file.")
    parser.add_argument("--output", type=str, required=True, help="Output WAV path.")
    parser.add_argument("--language", type=str, default="Chinese")
    parser.add_argument("--speaker", type=str, default="Dylan", help="Vivian|Serena|Uncle_Fu|Dylan|Eric|Ryan|Aiden")
    parser.add_argument("--preset", type=str, default="oral_natural", help="Emotion preset key from emotion_presets.json")
    parser.add_argument("--instruct", type=str, default=None, help="Custom natural-language emotion instruction.")
    parser.add_argument("--ref-audio", type=str, default=None, help="Reference WAV path (3-10s) for clone mode.")
    parser.add_argument("--ref-text", type=str, default=None, help="Exact transcript of ref-audio.")
    parser.add_argument("--ref-text-file", type=str, default=None, help="File containing exact transcript of ref-audio.")
    parser.add_argument("--pause-ms", type=int, default=260, help="Pause between chunks in milliseconds.")
    parser.add_argument("--no-norm", action="store_true", help="Skip -16 LUFS broadcast loudnorm.")
    args = parser.parse_args()

    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text or not text.strip():
        raise SystemExit("Provide either --text or --text-file.")

    ref_text = args.ref_text
    if not ref_text and args.ref_text_file:
        ref_text = Path(args.ref_text_file).read_text(encoding="utf-8").strip()
    if not ref_text and args.ref_audio:
        sidecar = Path(args.ref_audio).with_suffix(".txt")
        if sidecar.exists():
            ref_text = sidecar.read_text(encoding="utf-8").strip()

    synthesize(
        text=text,
        mode=args.mode,
        output_path=Path(args.output),
        language=args.language,
        speaker=args.speaker,
        instruct=args.instruct,
        preset=args.preset if args.mode == "custom" else None,
        ref_audio=args.ref_audio,
        ref_text=ref_text,
        pause_ms=args.pause_ms,
        normalize=not args.no_norm,
    )


if __name__ == "__main__":
    main()
