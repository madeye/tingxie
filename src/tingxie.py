#!/usr/bin/env python3
"""tingxie - generate an English dictation (听写) WAV file from a txt script or an image.

Input:
  - .txt file: one word/phrase/sentence per line; blank lines separate groups.
  - image file (.png/.jpg/.jpeg/.heic/.tiff/.bmp): text is extracted with the
    macOS Vision OCR framework (see ocr.swift), then treated like a txt script.

Output (written to the project's output/ folder unless -o is given):
  - A single WAV file with dictation pacing: each item is announced by number,
    spoken N times (default 2) with a short pause between repeats, then a
    writing-time silence proportional to the item length.
  - When the input is an image, a companion .txt with the extracted script.

Speech is synthesized locally with the Kokoro-82M MLX model (natural-sounding,
downloaded from Hugging Face on first use); pass --tts say to fall back to the
dependency-free built-in macOS `say` voice. With --llm-correct, a local MLX
vision-language model re-reads the image to fix OCR errors — useful for
handwritten pages where Vision OCR alone is unreliable.
"""

import argparse
import math
import re
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".heic", ".heif", ".tiff", ".tif", ".bmp", ".gif", ".webp"}

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"

NUMBER_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
]


def number_phrase(n: int) -> str:
    if n < len(NUMBER_WORDS):
        return NUMBER_WORDS[n]
    return str(n)


def ocr_image(image_path: Path) -> str:
    """Extract text lines from an image using the Vision framework helper."""
    helper = Path(__file__).resolve().parent / "ocr.swift"
    if not helper.exists():
        sys.exit(f"error: OCR helper not found at {helper}")
    try:
        result = subprocess.run(
            ["swift", str(helper), str(image_path)],
            capture_output=True, text=True, timeout=120,
        )
    except FileNotFoundError:
        sys.exit("error: `swift` not found; OCR from images needs Xcode command line tools")
    if result.returncode != 0:
        sys.exit(f"error: OCR failed: {result.stderr.strip()}")
    return result.stdout


def llm_correct(image_path: Path, raw_ocr: str, model_id: str) -> str:
    """Re-read the image with a local MLX VLM, using the raw OCR as a hint."""
    try:
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config
    except ImportError:
        sys.exit("error: mlx-vlm not installed; run with `uv run tingxie.py ...` "
                 "or `uv add mlx-vlm`")

    print(f"Loading {model_id} (downloads from Hugging Face on first use)...")
    model, processor = load(model_id)
    config = load_config(model_id)

    prompt = (
        "This image is a page with an English dictation (听写) word/phrase/sentence "
        "list, possibly handwritten by a child. A raw OCR transcript is provided "
        "below, but it may contain recognition errors, junk lines (page headers, "
        "dates, stray marks), and items in the wrong order.\n\n"
        "Read the page yourself and output the dictation items exactly as written, "
        "one item per line, in natural reading order (left to right within a row, "
        "top to bottom). Fix OCR errors using what is actually written on the page. "
        "Keep the original capitalization and punctuation. Skip headers, dates, "
        "check marks, and anything that is not a dictation item. "
        "Output ONLY the list, no numbering, no commentary.\n\n"
        f"Raw OCR transcript:\n{raw_ocr}"
    )
    formatted = apply_chat_template(processor, config, prompt, num_images=1)
    result = generate(model, processor, formatted, image=[str(image_path)],
                      max_tokens=2048, verbose=False)
    text = result.text if hasattr(result, "text") else result
    # strip a markdown code fence if the model added one
    text = re.sub(r"^```[a-z]*\n|\n```$", "", text.strip())
    return text


def parse_script(text: str) -> list[str]:
    """Return dictation items: non-blank lines, with junk filtered out."""
    items = []
    for raw in text.splitlines():
        line = raw.strip().strip("﻿")
        # drop list numbering like "1." / "3)" that OCR or scripts may carry
        line = re.sub(r"^\s*\d+\s*[.)、]\s*", "", line)
        if not line:
            continue
        # skip lines with no latin letters (page numbers, CJK headers, etc.)
        if not re.search(r"[A-Za-z]", line):
            continue
        items.append(line)
    return items


class SayTTS:
    """Built-in macOS `say` voice — no dependencies, robotic but reliable."""

    rate = 22050

    def __init__(self, voice: str | None, wpm: int):
        self.voice = voice or "Samantha"
        self.wpm = wpm
        self.tmpdir = tempfile.TemporaryDirectory()

    def speak(self, text: str) -> bytes:
        tmp = Path(self.tmpdir.name) / "clip.wav"
        cmd = [
            "say", "-v", self.voice, "-r", str(self.wpm),
            "-o", str(tmp), f"--data-format=LEI16@{self.rate}",
            "--", text,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            sys.exit(f"error: `say` failed for {text!r}: {result.stderr.strip()}")
        with wave.open(str(tmp), "rb") as w:
            return w.readframes(w.getnframes())


class KokoroTTS:
    """Kokoro-82M via mlx-audio — natural neural speech, runs locally."""

    rate = 24000
    MODEL_ID = "mlx-community/Kokoro-82M-bf16"
    # At/above this speed Kokoro is clean; below it prepends a phantom vowel to word-initial
    # consonant clusters, so slower targets are reached by stretching a clean clip instead.
    SAFE_SPEED = 0.95

    def __init__(self, voice: str | None, speed: float):
        try:
            import numpy  # noqa: F401
            from mlx_audio.tts.utils import load_model
        except ImportError:
            sys.exit("error: mlx-audio not installed; run with `uv run tingxie.py ...` "
                     "or fall back to --tts say")
        self.np = numpy
        self.voice = voice or "af_heart"
        self.speed = speed
        self._patch_sinegen()
        print(f"Loading {self.MODEL_ID} (downloads from Hugging Face on first use)...")
        self.model = load_model(self.MODEL_ID)

    @staticmethod
    def _patch_sinegen():
        # mlx-audio 0.4.4: SineGen._f02sine down/up-samples by 1/300 then 300,
        # and for some input lengths returns 300 samples more than f0, which
        # crashes the vocoder with a broadcast error. Clamp to the f0 length.
        import mlx.core as mx
        from mlx_audio.tts.models.kokoro import istftnet

        orig = istftnet.SineGen._f02sine

        def fixed(self, f0_values):
            sines = orig(self, f0_values)
            want = f0_values.shape[1]
            if sines.shape[1] > want:
                sines = sines[:, :want, :]
            elif sines.shape[1] < want:
                pad = mx.zeros((sines.shape[0], want - sines.shape[1], sines.shape[2]))
                sines = mx.concatenate([sines, pad], axis=1)
            return sines

        istftnet.SineGen._f02sine = fixed

    def speak(self, text: str) -> bytes:
        np = self.np
        # Slowing Kokoro directly below SAFE_SPEED makes it prepend a phantom vowel before
        # word-initial consonant clusters ("snake" -> "a snake"). For those slow targets,
        # generate at a clean 1.0 and time-stretch down (pitch-preserving) instead. At/above
        # SAFE_SPEED the model is clean, so generate directly for crisper audio.
        stretch = self.speed < self.SAFE_SPEED
        gen_speed = 1.0 if stretch else self.speed
        chunks = [
            np.asarray(seg.audio)
            for seg in self.model.generate(text=text, voice=self.voice,
                                           speed=gen_speed, verbose=False)
        ]
        if not chunks:
            sys.exit(f"error: Kokoro produced no audio for {text!r}")
        audio = np.concatenate(chunks)
        if stretch:
            audio = time_stretch(np, audio, self.speed)
        return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def time_stretch(np, y, rate: float, n_fft: int = 1024, hop: int = 256):
    """Pitch-preserving time-stretch (phase vocoder). rate < 1 slows down / lengthens.

    Used to slow Kokoro speech in post: the model is generated at a clean speed and
    stretched here, avoiding the phantom leading vowel it produces when slowed directly.
    """
    if rate == 1.0:
        return y
    win = np.hanning(n_fft).astype(np.float64)

    # analysis STFT: framewise rfft over hann-windowed, reflect-padded signal
    pad = n_fft // 2
    yp = np.pad(y.astype(np.float64), pad, mode="reflect")
    n_frames = 1 + (len(yp) - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(yp, n_fft)[::hop][:n_frames]
    D = np.fft.rfft(frames * win, axis=1).T  # (freq, time)

    # phase vocoder: resample the time axis by `rate`, accumulating phase coherently
    freq = D.shape[0]
    steps = np.arange(0, D.shape[1], rate)
    omega = 2 * np.pi * hop * np.arange(freq) / n_fft
    phase = np.angle(D[:, 0])
    Dp = np.pad(D, [(0, 0), (0, 2)], mode="constant")
    out = np.zeros((freq, len(steps)), dtype=complex)
    for i, step in enumerate(steps):
        lo = int(np.floor(step))
        frac = step - lo
        mag = (1 - frac) * np.abs(Dp[:, lo]) + frac * np.abs(Dp[:, lo + 1])
        out[:, i] = mag * np.exp(1j * phase)
        dphi = np.angle(Dp[:, lo + 1]) - np.angle(Dp[:, lo]) - omega
        dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
        phase += omega + dphi

    # synthesis iSTFT: overlap-add with window normalization
    isig = np.fft.irfft(out.T, n=n_fft, axis=1) * win
    out_len = int(round(len(y) / rate))
    buf = np.zeros((len(isig) - 1) * hop + n_fft)
    wsum = np.zeros_like(buf)
    w2 = win ** 2
    for i, f in enumerate(isig):
        buf[i * hop:i * hop + n_fft] += f
        wsum[i * hop:i * hop + n_fft] += w2
    wsum[wsum < 1e-8] = 1e-8
    buf /= wsum
    return buf[pad:pad + out_len].astype(np.float32)


def silence(seconds: float, rate: int) -> bytes:
    return b"\x00\x00" * int(seconds * rate)


def beep(rate: int, freq: float = 880.0, seconds: float = 0.3, volume: float = 0.35) -> bytes:
    n = int(seconds * rate)
    amp = volume * 32767
    out = bytearray()
    for i in range(n):
        # short fade in/out to avoid clicks
        env = min(1.0, i / 200, (n - i) / 200)
        out += struct.pack("<h", int(amp * env * math.sin(2 * math.pi * freq * i / rate)))
    return bytes(out)


def is_sentence(item: str) -> bool:
    return bool(re.search(r"[.!?]", item))


def writing_gap(item: str, word_gap: float, sentence_gap: float) -> float:
    """Silence after an item: words/phrases get word_gap, sentences sentence_gap."""
    return sentence_gap if is_sentence(item) else word_gap


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate an English dictation (听写) WAV from a txt script or image.")
    ap.add_argument("input", type=Path, help="txt script or image file")
    ap.add_argument("-o", "--output", type=Path,
                    help="output WAV path (default: output/<input>_dictation.wav in the project folder)")
    ap.add_argument("--tts", choices=["kokoro", "say"], default="kokoro",
                    help="TTS engine: kokoro = natural MLX neural voice (default); say = built-in macOS voice")
    ap.add_argument("-v", "--voice", default=None,
                    help="voice name (kokoro default: af_heart; say default: Samantha)")
    ap.add_argument("--speed", type=float, default=0.95,
                    help="speech speed multiplier (default: 0.95, crisp). For kokoro, speeds below "
                         "0.95 are produced by generating at normal speed and time-stretching, since "
                         "slowing the model directly makes it prepend a phantom vowel before "
                         "word-initial consonant clusters (e.g. 'snake' -> 'a snake')")
    ap.add_argument("-r", "--rate", type=int, default=140,
                    help="say speech rate in words/min (default: 140)")
    ap.add_argument("-n", "--repeats", type=int, default=2, help="times each item is spoken (default: 2)")
    ap.add_argument("--gap", type=float, default=2.0,
                    help="writing-time silence after word/phrase items in seconds (default: 2)")
    ap.add_argument("--sentence-gap", type=float, default=5.0,
                    help="writing-time silence after sentence items in seconds (default: 5)")
    ap.add_argument("--repeat-gap", type=float, default=1.5, help="pause between repeats in seconds (default: 1.5)")
    ap.add_argument("--no-numbers", action="store_true", help="don't announce item numbers")
    ap.add_argument("--no-intro", action="store_true", help="skip the spoken intro/outro")
    ap.add_argument("--llm-correct", action="store_true",
                    help="for image input: re-read the page with a local MLX VLM to fix OCR errors")
    ap.add_argument("--llm-model", default="mlx-community/Qwen3-VL-4B-Instruct-4bit",
                    help="MLX VLM model id on Hugging Face (default: %(default)s)")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"error: input not found: {args.input}")

    OUTPUT_DIR.mkdir(exist_ok=True)

    if args.input.suffix.lower() in IMAGE_EXTS:
        text = ocr_image(args.input)
        if args.llm_correct:
            text = llm_correct(args.input, text, args.llm_model)
        script_path = OUTPUT_DIR / (args.input.stem + "_script.txt")
        script_path.write_text(text, encoding="utf-8")
        print(f"Script saved to {script_path}")
    else:
        if args.llm_correct:
            print("note: --llm-correct only applies to image input; ignoring")
        text = args.input.read_text(encoding="utf-8")

    items = parse_script(text)
    if not items:
        sys.exit("error: no dictation items found in input")

    out_path = args.output or OUTPUT_DIR / (args.input.stem + "_dictation.wav")

    tts = KokoroTTS(args.voice, args.speed) if args.tts == "kokoro" else SayTTS(args.voice, args.rate)
    rate = tts.rate

    audio = bytearray()
    if not args.no_intro:
        audio += tts.speak(f"English dictation. {len(items)} items. "
                           f"Each item will be read {number_phrase(args.repeats)} times. Get ready.")
        audio += silence(3.0, rate)

    for idx, item in enumerate(items, 1):
        print(f"[{idx}/{len(items)}] {item}")
        audio += beep(rate)
        audio += silence(0.5, rate)
        if not args.no_numbers:
            audio += tts.speak(f"Number {number_phrase(idx)}.")
            audio += silence(0.8, rate)
        clip = tts.speak(item)
        for r in range(args.repeats):
            if r:
                audio += silence(args.repeat_gap, rate)
            audio += clip
        audio += silence(writing_gap(item, args.gap, args.sentence_gap), rate)

    if not args.no_intro:
        audio += beep(rate, 660.0)
        audio += silence(0.4, rate)
        audio += tts.speak("This is the end of the dictation. Please check your work.")
        audio += silence(1.0, rate)

    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(audio))

    dur = len(audio) / 2 / rate
    print(f"\nWrote {out_path} ({dur/60:.1f} min, {len(items)} items, "
          f"tts={args.tts}, voice={tts.voice})")


if __name__ == "__main__":
    main()
