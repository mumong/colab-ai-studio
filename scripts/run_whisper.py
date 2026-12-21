"""High-precision Chinese/Bilingual subtitle generator powered by faster-whisper.

Features:
  - Uses Systran/faster-whisper-large-v3 (max Chinese accuracy) or large-v3-turbo (5x speed)
  - Built-in Silero VAD filtering + condition_on_previous_text=False to prevent Chinese hallucination loops
  - Word-level timestamps with creator-friendly line wrapping (default <=16 CJK chars per subtitle line)
  - Optional Simplified Chinese conversion (OpenCC) & optional trailing punctuation cleanup for video captions
  - Outputs .srt, .ass (styled for CapCut/DaVinci/FFmpeg burn-in), and clean .txt transcript
"""

import argparse
import ctypes
import glob
import os
import re
import site
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from common import ensure_ffmpeg, load_config, print_gpu_info, setup_env


def preload_cuda12_libs() -> None:
    """Preload pip-installed CUDA 12 cuBLAS/cuDNN libs so CTranslate2 works on CUDA 13 Colab VMs."""
    search_roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    lib_patterns = [
        "nvidia/cublas/lib/libcublasLt.so.12*",
        "nvidia/cublas/lib/libcublas.so.12*",
        "nvidia/cudnn/lib/libcudnn_ops.so.9*",
        "nvidia/cudnn/lib/libcudnn_cnn.so.9*",
        "nvidia/cudnn/lib/libcudnn.so.9*",
    ]
    loaded = set()
    for root in search_roots:
        for pat in lib_patterns:
            for match in sorted(glob.glob(os.path.join(root, pat))):
                real = os.path.realpath(match)
                if real not in loaded:
                    try:
                        ctypes.CDLL(real, mode=ctypes.RTLD_GLOBAL)
                        loaded.add(real)
                    except OSError:
                        pass


def decode_media_to_16k_mono(media_path: Path) -> np.ndarray:
    """Decode any audio/video via FFmpeg to 16kHz float32 mono numpy array (immune to PyAV version breakage)."""
    ensure_ffmpeg()
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0", "-loglevel", "error",
        "-i", str(media_path),
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", "16000",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0


@dataclass
class SubEntry:
    start: float
    end: float
    text: str


def fmt_srt_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs == 100:
        s += 1
        cs = 0
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def visual_len(s: str) -> float:
    """Count CJK chars as 1.0 and ASCII chars as 0.5 for balanced subtitle width."""
    total = 0.0
    for ch in s:
        total += 1.0 if ord(ch) > 127 else 0.5
    return total


def clean_caption_text(text: str, strip_punct: bool = True) -> str:
    text = text.strip()
    if strip_punct:
        text = re.sub(r"[，。、；：！？,\.;:!]+$", "", text)
        text = re.sub(r"^[，。、；：,\.;:]+", "", text)
    return text.strip()


def split_segment_words(words, max_chars: int = 16, max_dur: float = 4.2, strip_punct: bool = True) -> List[SubEntry]:
    entries: List[SubEntry] = []
    buf_text = ""
    buf_start: Optional[float] = None
    buf_end: float = 0.0

    for w in words:
        token = w.word
        if buf_start is None:
            buf_start = w.start
        candidate = buf_text + token
        dur = w.end - buf_start
        hit_hard_punct = bool(re.search(r"[。！？!?；;，,]$", token.strip()))

        if buf_text and (visual_len(candidate) > max_chars or dur > max_dur):
            # Prefer splitting on the last punctuation boundary inside buf_text to avoid cutting Chinese words in half
            m_punct = list(re.finditer(r"[，。、；：！？,\.;:!]", buf_text))
            if m_punct and m_punct[-1].end() >= len(buf_text) * 0.4 and m_punct[-1].end() < len(buf_text):
                split_idx = m_punct[-1].end()
                head = clean_caption_text(buf_text[:split_idx], strip_punct=strip_punct)
                tail = buf_text[split_idx:].lstrip()
                ratio = split_idx / max(len(buf_text), 1)
                mid_t = buf_start + (buf_end - buf_start) * ratio
                if head:
                    entries.append(SubEntry(buf_start, mid_t, head))
                buf_text = tail + token
                buf_start = mid_t
                buf_end = w.end
            else:
                cleaned = clean_caption_text(buf_text, strip_punct=strip_punct)
                if cleaned:
                    entries.append(SubEntry(buf_start, buf_end, cleaned))
                buf_text = token.lstrip()
                buf_start = w.start
                buf_end = w.end
        else:
            buf_text = candidate
            buf_end = w.end
            if hit_hard_punct and visual_len(buf_text) >= max_chars * 0.45:
                cleaned = clean_caption_text(buf_text, strip_punct=strip_punct)
                if cleaned:
                    entries.append(SubEntry(buf_start, buf_end, cleaned))
                buf_text = ""
                buf_start = None

    if buf_text and buf_start is not None:
        cleaned = clean_caption_text(buf_text, strip_punct=strip_punct)
        if cleaned:
            entries.append(SubEntry(buf_start, buf_end, cleaned))
    return entries


def write_srt(entries: List[SubEntry], path: Path) -> None:
    lines = []
    for idx, e in enumerate(entries, 1):
        lines.append(f"{idx}\n{fmt_srt_time(e.start)} --> {fmt_srt_time(e.end)}\n{e.text}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_ass(entries: List[SubEntry], path: Path, font_name: str = "Noto Sans CJK SC", font_size: int = 54) -> None:
    header = f"""[Script Info]
Title: Colab AI Studio Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00181818,&H64000000,-1,0,0,0,100,100,1,0,1,3,1,2,60,60,65,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    body = []
    for e in entries:
        text = e.text.replace("\n", "\\N")
        body.append(f"Dialogue: 0,{fmt_ass_time(e.start)},{fmt_ass_time(e.end)},Default,,0,0,0,,{text}")
    path.write_text(header + "\n".join(body) + "\n", encoding="utf-8")


def transcribe(
    media_path: Path,
    output_dir: Path,
    quality: str = "accurate",
    language: str = "zh",
    max_chars: int = 16,
    strip_punct: bool = True,
    to_simplified: bool = True,
    initial_prompt: str = "以下是普通话口播内容，请使用规范简体中文和准确标点。",
) -> dict:
    preload_cuda12_libs()
    from faster_whisper import WhisperModel

    cfg = load_config()
    setup_env(require_drive=False)
    print_gpu_info()

    model_id = cfg["models"]["whisper_accurate"] if quality == "accurate" else cfg["models"]["whisper_fast"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    t0 = time.time()
    print(f"[Whisper] Loading {model_id} ({device}/{compute_type})...", flush=True)
    model = WhisperModel(model_id, device=device, compute_type=compute_type)
    print(f"[Whisper] Loaded in {time.time() - t0:.1f}s", flush=True)

    audio_np = decode_media_to_16k_mono(media_path)
    segments_gen, info = model.transcribe(
        audio_np,
        language=None if language == "auto" else language,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=False,
        word_timestamps=True,
        initial_prompt=initial_prompt if language == "zh" else None,
    )

    converter = None
    if to_simplified:
        try:
            from opencc import OpenCC
            converter = OpenCC("t2s")
        except Exception:
            converter = None

    entries: List[SubEntry] = []
    full_lines: List[str] = []

    for seg in segments_gen:
        raw_text = seg.text.strip()
        if converter:
            raw_text = converter.convert(raw_text)
        if raw_text:
            full_lines.append(raw_text)

        if seg.words:
            if converter:
                for w in seg.words:
                    w.word = converter.convert(w.word)
            entries.extend(split_segment_words(seg.words, max_chars=max_chars, strip_punct=strip_punct))
        elif raw_text:
            entries.append(SubEntry(seg.start, seg.end, clean_caption_text(raw_text, strip_punct=strip_punct)))

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = media_path.stem
    srt_path = output_dir / f"{stem}.srt"
    ass_path = output_dir / f"{stem}.ass"
    txt_path = output_dir / f"{stem}.txt"

    write_srt(entries, srt_path)
    write_ass(entries, ass_path)
    txt_path.write_text("\n".join(full_lines) + "\n", encoding="utf-8")

    print(
        f"[Whisper] Done ({info.language}, p={info.language_probability:.2f}, {len(entries)} lines) -> {srt_path}",
        flush=True,
    )
    return {"srt": srt_path, "ass": ass_path, "txt": txt_path, "count": len(entries)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SRT/ASS subtitles via faster-whisper.")
    parser.add_argument("--input", type=str, required=True, help="Audio or video file path.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--quality", choices=["accurate", "fast"], default="accurate")
    parser.add_argument("--language", type=str, default="zh", help="Language code (zh/en/auto).")
    parser.add_argument("--max-chars", type=int, default=16, help="Max visual CJK chars per subtitle line.")
    parser.add_argument("--keep-punct", action="store_true", help="Keep trailing punctuation in SRT/ASS.")
    args = parser.parse_args()

    transcribe(
        media_path=Path(args.input),
        output_dir=Path(args.output_dir),
        quality=args.quality,
        language=args.language,
        max_chars=args.max_chars,
        strip_punct=not args.keep_punct,
    )


if __name__ == "__main__":
    main()
