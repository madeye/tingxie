# tingxie — 英语听写音频生成器

从文本脚本或单词表照片生成听写节奏的 WAV 音频。语音由本地 Kokoro-82M MLX
模型合成（自然的神经网络音色，约 330 MB，首次运行时从 Hugging Face 下载）；
图片输入通过 Apple Vision 进行 OCR 识别，并可选用本地 MLX 视觉模型校正。
全程在本机运行，无需联网调用任何服务。

## 使用方法

```bash
# 从 txt 脚本生成（每行一个单词/短语/句子，空行忽略）
uv run src/tingxie.py examples/example_script.txt

# 从图片生成（单词表的照片/截图）— 通过 Apple Vision OCR 识别，
# 识别出的脚本会保存为 output/<文件名>_script.txt 以便人工检查
uv run src/tingxie.py wordlist.png

# 手写页面：加 --llm-correct 用本地 MLX 视觉模型重新识别页面
# （Qwen3-VL-4B 4-bit，约 2.9 GB，首次使用时从 Hugging Face 下载）：
uv run src/tingxie.py wordlist.jpg --llm-correct
# 更小更快的模型（约 1.7 GB，准确率略低）：
uv run src/tingxie.py wordlist.jpg --llm-correct --llm-model mlx-community/Qwen3-VL-2B-Instruct-4bit

# 完整参数
uv run src/tingxie.py script.txt \
  -o out.wav \          # 输出路径（默认：output/<输入名>_dictation.wav）
  --tts kokoro \        # kokoro = 自然的 MLX 神经音色（默认）| say = macOS 内置 TTS
  -v af_heart \         # kokoro 音色（af_bella、am_michael、bf_emma 等）；say 引擎用 Samantha 等
  --speed 0.8 \         # kokoro 语速倍率（0.8 = 慢速，适合听写）
  -r 140 \              # 仅 say 引擎：语速，单词/分钟
  -n 2 \                # 每个条目朗读次数
  --gap 2 \             # 单词/词组条目后的书写时间（秒）
  --sentence-gap 5 \    # 句子条目（含 . ! ?）后的书写时间（秒）
  --repeat-gap 1.5 \    # 两次朗读之间的停顿（秒）
  --no-numbers \        # 不播报 "Number one." 等编号
  --no-intro \          # 跳过开头/结尾的语音提示
  --llm-correct \       # 图片输入：用本地 MLX 视觉模型校正 OCR 错误
  --llm-model ID        # Hugging Face 模型 id（默认：mlx-community/Qwen3-VL-4B-Instruct-4bit）
```

说明：依赖由 uv 管理（`uv sync`）。生成的音频和 OCR 脚本默认写入项目的
`output/` 目录（不纳入版本管理）。使用 `--tts say` 时，txt/OCR 路径完全
不需要第三方依赖，直接用 `python3` 即可运行。如果 `HF_ENDPOINT` 指向
hf-mirror.com 导致模型下载失败，请改用
`HF_ENDPOINT=https://huggingface.co` 运行。

已知问题：mlx-audio 0.4.4 的 Kokoro 声码器在某些文本长度下会崩溃
（`SineGen._f02sine` 存在 300 个采样点的长度偏差）；`tingxie.py` 在加载时
通过运行时补丁修复（`KokoroTTS._patch_sinegen`）。

## 听写格式

每个条目的播放顺序：短提示音 → "Number N."（第 N 题）→ 条目朗读两遍 →
书写静音时间（单词/词组 2 秒，句子 5 秒，可用 --gap / --sentence-gap 调整）。
开头会播报条目总数，结尾有结束提示。

## 目录结构

- `src/tingxie.py` — 主命令行程序
- `src/ocr.swift` — Vision 框架 OCR 辅助脚本（通过 `swift src/ocr.swift <图片>` 调用）
- `examples/example_script.txt` — 示例听写脚本
- `output/` — 生成的 WAV 音频与 OCR 脚本（默认输出位置，不纳入版本管理）
