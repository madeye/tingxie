# tingxie — English 听写 (dictation) audio generator

Generates a dictation-paced WAV file from a text script or a photo of a word
list. Speech is synthesized locally with the Kokoro-82M MLX model (natural
neural voice, ~330 MB, fetched from Hugging Face on first run); images are
OCR'd with Apple Vision, optionally corrected by a local MLX vision model.
Everything runs on-device.

## Usage

```bash
# From a txt script (one word/phrase/sentence per line; blank lines ignored)
uv run tingxie.py example_script.txt

# From an image (photo/screenshot of the word list) — OCR'd via Apple Vision,
# extracted script saved alongside as <name>_script.txt for review
uv run tingxie.py wordlist.png

# Handwritten pages: add --llm-correct to re-read the page with a local MLX
# vision model (Qwen3-VL-4B 4-bit, ~2.9 GB, downloaded from Hugging Face on
# first use). Needs the uv environment:
uv run tingxie.py wordlist.jpg --llm-correct
# smaller/faster model (~1.7 GB, slightly less accurate):
uv run tingxie.py wordlist.jpg --llm-correct --llm-model mlx-community/Qwen3-VL-2B-Instruct-4bit

# Options
uv run tingxie.py script.txt \
  -o out.wav \          # output path (default: <input>_dictation.wav)
  --tts kokoro \        # kokoro = natural MLX voice (default) | say = built-in macOS TTS
  -v af_heart \         # kokoro voice (af_bella, am_michael, bf_emma, ...); say: Samantha etc.
  --speed 0.9 \         # kokoro speed multiplier (0.9 = slightly slow for dictation)
  -r 140 \              # say engine only: speech rate, words/min
  -n 2 \                # repeats per item
  --gap 4 \             # base writing-time silence per item (s), scales with item length
  --repeat-gap 1.5 \    # pause between repeats (s)
  --no-numbers \        # don't announce "Number one." etc.
  --no-intro \          # skip spoken intro/outro
  --llm-correct \       # image input: fix OCR errors with a local MLX VLM
  --llm-model ID        # Hugging Face model id (default: mlx-community/Qwen3-VL-4B-Instruct-4bit)
```

Note: dependencies are managed with uv (`uv sync`). With `--tts say` the
txt/OCR path needs no dependencies at all and runs with plain `python3`. If
`HF_ENDPOINT` points at hf-mirror.com and model downloads fail, run with
`HF_ENDPOINT=https://huggingface.co`.

Known quirk: mlx-audio 0.4.4's Kokoro vocoder crashes on certain text lengths
(300-sample off-by-one in `SineGen._f02sine`); `tingxie.py` monkeypatches this
at load time (`KokoroTTS._patch_sinegen`).

## Dictation format

For each item: short beep → "Number N." → item spoken twice → silence for
writing (4 s base + 1.2 s per extra word, capped at 18 s). An intro announces
the item count; an outro marks the end.

## Files

- `tingxie.py` — main CLI
- `ocr.swift` — Vision framework OCR helper (invoked via `swift ocr.swift <image>`)
- `example_script.txt` — sample dictation script
