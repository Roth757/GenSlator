"""
Central configuration for the GenSlator video dubbing pipeline.

All modules import their settings from here so that behaviour can be tuned
in a single place without touching pipeline code.
"""

import os
import sys
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from a local .env file into os.environ."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")
CONFIG_DIR = BASE_DIR / "config"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
TEMP_DIR = BASE_DIR / "temp"
GLOSSARY_PATH = CONFIG_DIR / "glossary.json"

# Default output file names (written into OUTPUT_DIR)
FINAL_VIDEO_NAME = "final_khmer_video.mp4"
MERGED_VIDEO_NAME = "merged_final_video.mp4"
DUBBED_AUDIO_NAME = "dubbed_khmer.mp3"
PODCAST_AUDIO_NAME = "podcast.mp3"
KHMER_SRT_SUFFIX = "_kh.srt"
MANIFEST_SUFFIX = "_manifest.json"

# Remove temporary clips/segments after a successful export
AUTO_CLEAN_TEMP = True

# ==========================================
# 2. GEMINI TRANSLATION
# ==========================================
# Keys are loaded from GEMINI_API_KEYS in .env (comma-separated) and rotated on each request/failure.
API_KEYS = [
    k.strip()
    for k in os.environ.get("GEMINI_API_KEYS", "").split(",")
    if k.strip()
]

# Fallback model chain: the next model is used when every key fails on the current one.
# Note: Paid-tier keys can also prepend "gemini-4-neon" or "gemini-4-carbon".
MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

# Models that support the `thinking_level` option (matched by substring)
THINKING_MODELS = ["gemini-4-", "3.8"]
THINKING_LEVEL = "LOW"


TRANSLATION_BATCH_SIZE = 20      # Coalesced sentence blocks per request (~60-80 raw fragments)
TRANSLATION_CONTEXT_BLOCKS = 3   # Previous blocks sent as read-only context
TRANSLATION_TEMPERATURE = 0.2
TRANSLATION_MAX_OUTPUT_TOKENS = 65536
TRANSLATION_TIMEOUT_MS = 75_000  # Per-request HTTP timeout (milliseconds)
TRANSLATION_RETRY_DELAY_SEC = 3  # Base pause after a failed key/model attempt
TRANSLATION_MAX_RETRY_DELAY_SEC = 20  # Cap for exponential backoff on retries

# ==========================================
# 3. SPEECH RECOGNITION (mlx-whisper / faster-whisper)
# ==========================================
WHISPER_BACKEND = "auto"          # "auto" (MLX GPU on Apple Silicon, faster-whisper elsewhere), "mlx", or "faster-whisper"
WHISPER_MODEL = "medium"
WHISPER_MLX_MODEL = "mlx-community/whisper-medium-mlx"
WHISPER_DEVICE = "auto"           # "auto" (CPU on macOS, CUDA on NVIDIA), "cuda", or "cpu"
WHISPER_COMPUTE_TYPE = "float16"  # Used on NVIDIA CUDA
WHISPER_CPU_COMPUTE_TYPE = "int8"
WHISPER_CPU_THREADS = 0           # 0 = auto-select optimal threads for CPU fallback
WHISPER_LANGUAGE = None           # None = auto-detect (supports English, Chinese, etc.), or set e.g. "en" / "zh"
WHISPER_BEAM_SIZE = 5
WHISPER_VAD_FILTER = True
WHISPER_CONDITION_ON_PREVIOUS_TEXT = False  # Prevents hallucination loops on silence/music

# Merge tiny Whisper fragments into natural sentence blocks (cuts downstream work ~2.5-3x)
SRT_COALESCE_ENABLED = True
SRT_COALESCE_MAX_GAP_MS = 600
SRT_COALESCE_MAX_DURATION_MS = 7500
SRT_COALESCE_MAX_CHARS = 220

# ==========================================
# 4. TEXT-TO-SPEECH & VOICE CLONING
# ==========================================
# Active TTS backend: "edge" (free default), "elevenlabs" (instant voice cloning), or "fish" (Fish Audio cloning)
TTS_BACKEND = "edge"
TTS_FALLBACK_TO_EDGE = True  # Automatically fall back to Edge TTS if a cloud cloning call fails

# Available Edge TTS Khmer voices:
#   "km-KH-PisethNeural"  (Male - clear, suitable for tech tutorials)
#   "km-KH-SreymomNeural" (Female - smooth, natural tone)
VOICE = "km-KH-PisethNeural"
VOICE_RATE = "+10%"          # Rate used for synced dubbing clips
VOICE_PITCH = "+0Hz"
PODCAST_RATE = "+0%"         # Rate used for continuous podcast mode

TTS_MAX_RETRIES = 5
TTS_BACKOFF_DELAYS_SEC = [1, 2, 4, 8, 10]
TTS_RAW_TEXT_FALLBACK_ATTEMPTS = 2  # Last N attempts use the raw (un-phoneticised) text
TTS_CONCURRENCY = 2                 # Paced concurrency prevents Edge TTS WebSocket 1006 drops
TTS_REQUEST_JITTER_SEC = 0.15       # Light delay between Edge TTS requests

# Trim the silence TTS adds before/after each clip (gives more room inside each slot)
TTS_TRIM_SILENCE = True
TTS_SILENCE_THRESHOLD_DBFS = -50.0
TTS_SILENCE_KEEP_MS = 40

# Podcast mode: text is synthesized in chunks and joined with a short pause
PODCAST_CHUNK_CHARS = 2500
PODCAST_CHUNK_PAUSE_MS = 300

# ElevenLabs voice cloning (set TTS_BACKEND = "elevenlabs" and fill keys in .env)
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "")
ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"  # Supports Khmer & cross-lingual cloning (or "eleven_v3")
ELEVENLABS_STABILITY = 0.45
ELEVENLABS_SIMILARITY_BOOST = 0.80

# Fish Audio / Fish Speech voice cloning (set TTS_BACKEND = "fish" and fill keys in .env)
FISH_AUDIO_API_KEY = os.environ.get("FISH_AUDIO_API_KEY", "")
FISH_AUDIO_VOICE_ID = os.environ.get("FISH_AUDIO_VOICE_ID", "")

# ==========================================
# 5. AUDIO / VIDEO SYNC LIMITS
# ==========================================
MAX_SPEEDUP = 1.25               # Max pitch-safe atempo speedup for Khmer clips
MIN_CLIP_GAP_MS = 150            # Gap between clips in standalone dubbed MP3 mode
DUBBED_TAIL_PADDING_MS = 1000    # Silence kept after the last clip in dubbed MP3

# Background level of the original video audio (0.0 = fully muted English track)
KEEP_ORIGINAL_BG_VOLUME = 0.0

# Video segments shorter than this are merged into neighbours (avoids zero-length cuts)
MIN_SEGMENT_MS = 40

# ==========================================
# 6. VIDEO ENCODING
# ==========================================
VIDEO_CODEC_GPU = "h264_videotoolbox" if sys.platform == "darwin" else "h264_nvenc"
VIDEO_CODEC_CPU = "libx264"
VIDEOTOOLBOX_QUALITY = 65       # Apple Silicon VideoToolbox constant quality (1-100, higher = better)
NVENC_PRESET = "p5"
NVENC_CQ = 23
X264_PRESET = "medium"
X264_CRF = 20
VIDEO_ENCODE_WORKERS = 6        # Parallel segment encodes (tuned for Apple M4 Media Engine / 10-core CPU)
AUDIO_CODEC = "aac"
AUDIO_BITRATE = "192k"
AUDIO_SAMPLE_RATE = 48000
AUDIO_CHANNELS = 2

# Broadcast / YouTube loudness normalization during final MP4 muxing
AUDIO_LOUDNORM_ENABLED = True
AUDIO_LOUDNORM_TARGET_I = -16.0
AUDIO_LOUDNORM_TARGET_TP = -1.5
AUDIO_LOUDNORM_TARGET_LRA = 11.0

# Embed translated Khmer SRT as a toggleable soft subtitle track (mov_text)
MUX_KHMER_SUBTITLES = True

# ==========================================
# 7. LONG-VIDEO SPLITTER & MERGER
# ==========================================
SPLIT_TARGET_MINUTES = 30.0         # Target duration per split clip (~30 minutes)
SPLIT_SEARCH_WINDOW_MINUTES = 3.0   # Search ±3 minutes around target mark for a speech pause
SPLIT_MIN_TAIL_MINUTES = 5.0        # Keep short remaining tails attached to the final clip
SPLIT_SILENCE_NOISE_DB = -35.0      # Default FFmpeg silencedetect noise floor (dB)
SPLIT_SILENCE_MIN_DURATION_SEC = 0.35
SPLIT_PART_PREFIX = "part"          # Produces part_01.mp4, part_02.mp4, ...

# ==========================================
# 8. VIDEO DOWNLOADER (yt-dlp)
# ==========================================
# Browser to read guest/session cookies from for sites like Douyin (e.g. "chrome", "safari", "brave", "firefox", or "")
YTDLP_COOKIES_FROM_BROWSER = ""
