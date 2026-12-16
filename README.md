# GenSlator

**GenSlator** is a modular **English-to-Khmer AI Video Dubbing Pipeline** written in Python, designed for educational YouTube videos and long-form courses across IT/Programming, Networking, AI, English Learning, Cryptocurrency, and Forex Trading.

## Features

- **Hardware-Accelerated Speech-to-Text (`core/transcriber.py`)**
  - Uses `mlx-whisper` (`mlx-community/whisper-medium-mlx`) on Apple Silicon (Metal GPU) with automatic fallback to `faster-whisper` on NVIDIA CUDA (`float16`) or CPU (`int8`).
  - Automatically skips transcription if a matching `.srt` file already exists.
- **Conversational Khmer Translation (`core/translator.py`)**
  - Translates English SRT subtitles into natural spoken Cambodian mentor-to-student Khmer using Google Gemini.
  - Micro-batched (`25` blocks/batch with `3` blocks of read-only context), crash-safe progress checkpoints in `temp/`, automatic API key rotation, and model fallback chain.
- **Khmer TTS & Pronunciation Pipeline (`core/tts_engine.py`)**
  - Uses Microsoft Edge TTS (`km-KH-PisethNeural` by default) with retry/backoff, silence trimming, and pitch-safe FFmpeg `atempo` speedup (`MAX_SPEEDUP = 1.25`).
  - Hybrid pronunciation fixer: applies phonetic mappings from `config/glossary.json`, spells uppercase acronyms letter-by-letter in Khmer, and converts numbers, decimals, `$` amounts, and `%` percentages into spoken Khmer.
- **Zero-Drift Video Merger (`core/video_merger.py`)**
  - Dynamically stretches spoken video segments via FFmpeg `setpts` when Khmer audio exceeds the original subtitle slot, keeping audio-visual sync frame-accurate.
  - Parallel encoding using Apple VideoToolbox (`h264_videotoolbox`), NVIDIA NVENC (`h264_nvenc`), or CPU fallback (`libx264`).
- **Long-Video Splitter & Lossless Merger (`core/video_splitter.py`)**
  - Splits multi-hour videos into ~30-minute clips (`part_01.mp4`, `part_02.mp4`, ...) at natural speech pauses and keyframes using lossless `-c copy`.
  - Merges dubbed clips (`part_XX_khmer.mp4`) back into `output/merged_final_video.mp4` without re-encoding.

---

## Requirements & Setup

- **Python:** 3.10+ (Python 3.13 is supported via `audioop-lts`).
- **FFmpeg:** Bundled automatically through `imageio-ffmpeg` (no system PATH installation required).

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your Gemini API key(s):

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
# Comma-separated Gemini API keys (rotated automatically)
GEMINI_API_KEYS=your_api_key_1,your_api_key_2

# Optional ElevenLabs integration
ELEVENLABS_API_KEY=
ELEVENLABS_VOICE_ID=
```

---

## Usage

Place source videos (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`) or English `.srt` files in the `input/` folder. Outputs are written to `output/`.

### Interactive CLI

```bash
python main.py
```

### Non-Interactive CLI

```bash
python main.py --mode 1 --file lesson.mp4
python main.py --mode 1 --url "https://www.youtube.com/watch?v=..."
python main.py --mode 2 --file lesson.srt
python main.py --mode 3 --file lesson_kh.srt
python main.py --mode 4 --file lesson_kh.srt
python main.py --mode 5 --file long_course.mp4
python main.py --mode 6
python main.py --mode 7
python main.py --mode 8 --url "https://www.youtube.com/watch?v=..."
```

### Available Modes

| Mode | Description |
| --- | --- |
| `1` | Full Pipeline (`MP4 -> SRT -> Khmer SRT -> Synced Khmer Dubbed MP4`) |
| `2` | Translate Only (`English SRT -> Khmer SRT`) |
| `3` | Podcast Audio Only (`Khmer SRT -> Continuous MP3`) |
| `4` | Dubbed Audio Only (`Khmer SRT -> Synced MP3`) |
| `5` | Smart Split Long Video (~30-min clips at speech pauses) |
| `6` | Merge Dubbed Clips into One Video |
| `7` | List Available Gemini Models |
| `8` | Download Video from YouTube URL (`yt-dlp` -> `input/`) |

---

## Project Structure

```text
GenSlator/
├── config/
│   ├── __init__.py
│   ├── settings.py          # Central configuration (models, Whisper, TTS, sync, encoding, splitter)
│   └── glossary.json        # Phonetic Khmer mappings for IT, English, Crypto, and Forex terms
├── core/
│   ├── __init__.py
│   ├── utils.py             # SRT parser/writer, FFmpeg runner, video probing, atempo chain builder
│   ├── transcriber.py       # Step 1: Video -> English SRT (mlx-whisper / faster-whisper)
│   ├── translator.py        # Step 2: English SRT -> conversational Khmer SRT (Google Gemini)
│   ├── tts_engine.py        # Step 3: Khmer SRT -> synced WAV clips + manifest / dubbed MP3 / podcast MP3
│   ├── video_merger.py      # Step 4: Zero-drift audio-visual sync & hardware-accelerated encoding
│   ├── video_splitter.py    # Utility: Silence-aware lossless splitter & dubbed clip merger
│   └── downloader.py        # Utility: YouTube video downloader (yt-dlp + bundled FFmpeg)
├── input/                   # Source .mp4 / .srt files and split part_XX.mp4 clips
├── output/                  # Translated _kh.srt, dubbed/podcast MP3s, and final dubbed MP4s
├── temp/                    # Auto-cleaned temporary clips, segments, and translation checkpoints
├── .env.example             # Environment variable template
├── main.py                  # Interactive and non-interactive CLI entry point
├── requirements.txt         # Python dependencies
├── PROJECT_SUMMARY.md       # Detailed architecture & handover notes
└── README.md                # Project overview and usage guide
```

---

## Configuration

All pipeline parameters can be tuned in `config/settings.py`:

- **Gemini Translation:** `MODELS` fallback chain (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.7-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash` -> `gemini-3.5-flash-lite`), `TRANSLATION_BATCH_SIZE`, `TRANSLATION_CONTEXT_BLOCKS`, `TRANSLATION_TEMPERATURE`.
- **Whisper:** `WHISPER_BACKEND` (`auto`, `mlx`, `faster-whisper`), `WHISPER_MODEL`, `WHISPER_MLX_MODEL`, `WHISPER_LANGUAGE`.
- **TTS & Voice Cloning:** Set `TTS_BACKEND` in `config/settings.py` to:
  - `"edge"` (default, free) — uses Microsoft Edge TTS (`km-KH-PisethNeural` or `km-KH-SreymomNeural`).
  - `"elevenlabs"` (human voice cloning) — set `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` in `.env`. You can clone a voice from a 10–30s clean audio sample via ElevenLabs Instant Voice Cloning (or `core.tts_engine.clone_voice_elevenlabs()`).
  - `"fish"` (Fish Audio voice cloning) — set `FISH_AUDIO_API_KEY` and `FISH_AUDIO_VOICE_ID` in `.env`.
  - If a cloud cloning call fails, `TTS_FALLBACK_TO_EDGE = True` automatically falls back to Edge TTS.
- **Video Sync & Encoding:** `KEEP_ORIGINAL_BG_VOLUME`, `VIDEO_CODEC_GPU`, `VIDEOTOOLBOX_QUALITY`, `NVENC_PRESET`, `X264_CRF`, `VIDEO_ENCODE_WORKERS`, `AUDIO_LOUDNORM_ENABLED`, `MUX_KHMER_SUBTITLES`.
- **Splitter:** `SPLIT_TARGET_MINUTES`, `SPLIT_SEARCH_WINDOW_MINUTES`, `SPLIT_MIN_TAIL_MINUTES`.
- **Pronunciation Glossary:** Add or update domain-specific English-to-Khmer phonetic mappings in `config/glossary.json`.
