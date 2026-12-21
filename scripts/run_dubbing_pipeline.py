"""Master 1-command Oral-Broadcast (口播) Pipeline:
Text Script -> Qwen3-TTS (Emotion / Voice Clone) -> Optional RVC (Timbre Lock) -> Loudnorm (-16 LUFS) -> Whisper SRT/ASS!
"""

import argparse
from pathlib import Path

from common import DRIVE_ROOT, loudnorm_audio, setup_env
from run_rvc import cmd_infer as rvc_infer
from run_tts import synthesize as tts_synthesize
from run_whisper import transcribe as whisper_transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end 口播 dubbing + subtitle pipeline.")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--name", type=str, required=True, help="Output base name (e.g. ep01_intro).")
    parser.add_argument("--output-dir", type=str, default=str(DRIVE_ROOT / "outputs" / "dubbing"))

    # TTS options
    parser.add_argument("--tts-mode", choices=["custom", "clone"], default="custom")
    parser.add_argument("--speaker", type=str, default="Dylan")
    parser.add_argument("--preset", type=str, default="oral_natural")
    parser.add_argument("--instruct", type=str, default=None)
    parser.add_argument("--ref-audio", type=str, default=None)
    parser.add_argument("--ref-text", type=str, default=None)

    # Optional RVC voice-conversion stage
    parser.add_argument("--rvc-pth", type=str, default=None, help="Optional trained RVC .pth model path.")
    parser.add_argument("--rvc-index", type=str, default="")
    parser.add_argument("--rvc-pitch", type=int, default=0)
    parser.add_argument("--rvc-index-rate", type=float, default=0.5)

    # Subtitle options
    parser.add_argument("--whisper-quality", choices=["accurate", "fast"], default="accurate")
    parser.add_argument("--max-chars", type=int, default=16)
    args = parser.parse_args()

    base = setup_env(require_drive=False)
    out_dir = Path(args.output_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text or not text.strip():
        raise SystemExit("Provide --text or --text-file.")

    # Step 1: Qwen3-TTS
    tts_wav = out_dir / f"{args.name}_tts.wav"
    tts_synthesize(
        text=text,
        mode=args.tts_mode,
        output_path=tts_wav,
        speaker=args.speaker,
        preset=args.preset if args.tts_mode == "custom" else None,
        instruct=args.instruct,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        normalize=(args.rvc_pth is None),
    )

    final_wav = tts_wav

    # Step 2: Optional RVC timbre conversion + final broadcast loudnorm
    if args.rvc_pth:
        rvc_raw = out_dir / f"{args.name}_rvc_raw.wav"
        rvc_infer(
            base=base,
            input_wav=tts_wav,
            output_wav=rvc_raw,
            pth_path=Path(args.rvc_pth),
            index_path=args.rvc_index,
            pitch=args.rvc_pitch,
            index_rate=args.rvc_index_rate,
        )
        final_wav = out_dir / f"{args.name}_final.wav"
        loudnorm_audio(rvc_raw, final_wav)
        rvc_raw.unlink(missing_ok=True)

    # Step 3: Whisper subtitles (SRT + ASS + TXT)
    sub_res = whisper_transcribe(
        media_path=final_wav,
        output_dir=out_dir,
        quality=args.whisper_quality,
        language="zh",
        max_chars=args.max_chars,
    )

    print("\n=== DUBBING PIPELINE COMPLETE ===", flush=True)
    print(f"  Final Audio : {final_wav}", flush=True)
    print(f"  SRT Subtitle: {sub_res['srt']}", flush=True)
    print(f"  ASS Subtitle: {sub_res['ass']}", flush=True)
    print(f"  Transcript  : {sub_res['txt']}", flush=True)


if __name__ == "__main__":
    main()
