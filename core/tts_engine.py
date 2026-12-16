"""
Step 3: Khmer Text-to-Speech engine (Edge TTS).

Modes:
    - generate_clips()        -> individual synced clips + JSON manifest (used by the video merger)
    - build_dubbed_audio()    -> standalone timeline-synced `dubbed_khmer.mp3`
    - generate_podcast()      -> continuous `podcast.mp3` without timing constraints

Pronunciation is hybrid:
    1. `config/glossary.json` phonetic mappings are applied first.
    2. Remaining uppercase English acronyms (2-6 letters) are spelled letter-by-letter in Khmer.
    3. Standalone numbers, comma-separated numbers, decimals, and percentages are converted into
       natural spoken Khmer words so Edge TTS never reads numbers digit-by-digit.
"""

import asyncio
import hashlib
import json
import mimetypes
import re
import shutil
import urllib.request
import uuid
import wave
from pathlib import Path

import edge_tts
from pydub import AudioSegment
from pydub.silence import detect_leading_silence

from config import settings
from core.utils import FFMPEG_EXE, SubtitleBlock, atempo_chain, parse_srt_blocks, run_ffmpeg

AudioSegment.converter = FFMPEG_EXE

SAMPLE_WIDTH = 2  # 16-bit PCM

# ==========================================
# 1. HYBRID PRONUNCIATION
# ==========================================
KHMER_LETTERS = {
    "A": "អេ", "B": "ប៊ី", "C": "ស៊ី", "D": "ឌី", "E": "អ៊ី", "F": "អេហ្វ", "G": "ជី",
    "H": "អេច", "I": "អាយ", "J": "ជេ", "K": "ខេ", "L": "អិល", "M": "អិម", "N": "អិន",
    "O": "អូ", "P": "ភី", "Q": "ឃ្យូ", "R": "អា", "S": "អេស", "T": "ធី", "U": "យូ",
    "V": "វី", "W": "ដាប់បលយូ", "X": "អិច", "Y": "វ៉ាយ", "Z": "ហ្សេដ",
}

# Latin-only boundaries: Khmer characters directly touching an English word still count as a boundary
_LEFT = r"(?<![A-Za-z0-9])"
_RIGHT = r"(?![A-Za-z0-9])"
_ACRONYM_RE = re.compile(_LEFT + r"([A-Z]{2,6})(s?)" + _RIGHT)

# Khmer spoken number tables
_KHMER_DIGIT_TRANS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_KHMER_DIGITS = ["សូន្យ", "មួយ", "ពីរ", "បី", "បួន", "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"]
_KHMER_TENS = ["", "ដប់", "ម្ភៃ", "សាមសិប", "សែសិប", "ហាសិប", "ហុកសិប", "ចិតសិប", "ប៉ែតសិប", "កៅសិប"]

# Matches standalone integers, negative numbers (-5, -$10), comma-grouped numbers (45,000),
# decimals (1.5), optional $ prefix, optional K/M/B magnitude suffix ($100K, 2.5M, 1.2B),
# and optional % suffix, while ignoring numbers glued to Latin identifiers (Web3, ERC20, MP4)
# or multi-dot version/IP strings (192.168.1.1, 20.11.0).
_MAGNITUDE_SUFFIXES = {
    "K": "ពាន់",
    "M": "លាន",
    "B": "ពាន់លាន",
}
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_០-៩])(?<![0-9០-៩]\.)"
    r"(?:(-)(?=\$?[0-9០-៩]))?"
    r"(\$)?([0-9០-៩]{1,3}(?:,[0-9០-៩]{3})+|[0-9០-៩]+)(\.[0-9០-៩]+)?"
    r"([KMB])?(?:\s*(%))?"
    r"(?![A-Za-z0-9_០-៩]|\.[0-9០-៩])"
)


def int_to_khmer(n: int) -> str:
    """Converts a non-negative integer into natural spoken Khmer words (រយ, ពាន់, ម៉ឺន, សែន, លាន)."""
    if n < 0:
        return "ដក" + int_to_khmer(-n)
    if n < 10:
        return _KHMER_DIGITS[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _KHMER_TENS[tens] + (_KHMER_DIGITS[rem] if rem else "")
    if n < 1_000:
        hundreds, rem = divmod(n, 100)
        return _KHMER_DIGITS[hundreds] + "រយ" + (int_to_khmer(rem) if rem else "")
    if n < 10_000:
        thousands, rem = divmod(n, 1_000)
        return _KHMER_DIGITS[thousands] + "ពាន់" + (int_to_khmer(rem) if rem else "")
    if n < 100_000:
        ten_thousands, rem = divmod(n, 10_000)
        return _KHMER_DIGITS[ten_thousands] + "ម៉ឺន" + (int_to_khmer(rem) if rem else "")
    if n < 1_000_000:
        hundred_thousands, rem = divmod(n, 100_000)
        return _KHMER_DIGITS[hundred_thousands] + "សែន" + (int_to_khmer(rem) if rem else "")

    millions, rem = divmod(n, 1_000_000)
    return int_to_khmer(millions) + "លាន" + (int_to_khmer(rem) if rem else "")


def _replace_number_match(match: re.Match) -> str:
    neg, dollar, raw_int, raw_dec, magnitude, percent = match.groups()
    clean_int = raw_int.translate(_KHMER_DIGIT_TRANS).replace(",", "")

    # Very long digit sequences (>15 digits, such as IDs) are read digit-by-digit
    if len(clean_int) > 15:
        spoken = " ".join(_KHMER_DIGITS[int(ch)] for ch in clean_int)
    else:
        spoken = int_to_khmer(int(clean_int))

    if raw_dec:
        dec_digits = raw_dec[1:].translate(_KHMER_DIGIT_TRANS)
        spoken += "ក្បៀស" + "".join(_KHMER_DIGITS[int(ch)] for ch in dec_digits)

    if magnitude:
        spoken += _MAGNITUDE_SUFFIXES[magnitude]

    if neg:
        spoken = "ដក" + spoken

    if percent:
        spoken += "ភាគរយ"
    elif dollar:
        spoken += "ដុល្លារ"

    return f" {spoken} "


def convert_numbers_to_khmer(text: str) -> str:
    """Replaces standalone numbers, decimals, and percentages in `text` with Khmer words."""
    return _NUMBER_RE.sub(_replace_number_match, text)


class PronunciationFixer:
    """Applies the phonetic glossary, uppercase acronym spelling, and Khmer number conversion."""

    def __init__(self, glossary_path: Path = settings.GLOSSARY_PATH):
        self.rules: list[tuple[re.Pattern, str]] = []
        entries: dict[str, str] = {}
        if glossary_path.exists():
            data = json.loads(glossary_path.read_text(encoding="utf-8"))
            for category, mapping in data.items():
                if category.startswith("_") or not isinstance(mapping, dict):
                    continue
                entries.update(mapping)
        else:
            print(f"   [WARN] Glossary not found at '{glossary_path}'. Using acronym spelling only.")

        # Longer terms first so "APIs" wins over "API" and "Candlestick" over "Candle"
        for term in sorted(entries, key=len, reverse=True):
            flags = 0 if term.isupper() else re.IGNORECASE
            pattern = re.compile(_LEFT + re.escape(term).replace(r"\ ", r"\s+") + _RIGHT, flags)
            self.rules.append((pattern, entries[term]))

    @staticmethod
    def spell_acronym(match: re.Match) -> str:
        letters, plural = match.group(1), match.group(2)
        spoken = " ".join(KHMER_LETTERS[ch] for ch in letters)
        if plural:
            spoken += " " + KHMER_LETTERS["S"]
        return f" {spoken} "

    def fix(self, text: str) -> str:
        fixed = text
        for pattern, replacement in self.rules:
            fixed = pattern.sub(f" {replacement} ", fixed)
        fixed = _ACRONYM_RE.sub(self.spell_acronym, fixed)
        fixed = convert_numbers_to_khmer(fixed)
        fixed = re.sub(r"[ \t]+([,.!?;:។៕])", r"\1", fixed)
        return re.sub(r"[ \t]{2,}", " ", fixed).strip()


_DEFAULT_FIXER: PronunciationFixer | None = None


def fix_pronunciation(text: str) -> str:
    """Convenience wrapper applying glossary phonetics, acronym spelling, and Khmer numbers."""
    global _DEFAULT_FIXER  # noqa: PLW0603
    if _DEFAULT_FIXER is None:
        _DEFAULT_FIXER = PronunciationFixer()
    return _DEFAULT_FIXER.fix(text)


# ==========================================
# 2. TTS BACKENDS (EDGE / ELEVENLABS / FISH)
# ==========================================
def _active_backend() -> str:
    return getattr(settings, "TTS_BACKEND", "edge").strip().lower() or "edge"


def _active_voice_id(backend: str | None = None) -> str:
    b = (backend or _active_backend()).lower()
    if b == "elevenlabs":
        return getattr(settings, "ELEVENLABS_VOICE_ID", "").strip()
    if b == "fish":
        return getattr(settings, "FISH_AUDIO_VOICE_ID", "").strip()
    return settings.VOICE


def _synthesize_elevenlabs(text: str, out_path: Path) -> None:
    api_key = getattr(settings, "ELEVENLABS_API_KEY", "").strip()
    voice_id = getattr(settings, "ELEVENLABS_VOICE_ID", "").strip()
    if not api_key or not voice_id:
        raise ValueError("Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env to use ElevenLabs TTS.")

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    payload = json.dumps({
        "text": text,
        "model_id": getattr(settings, "ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"),
        "voice_settings": {
            "stability": getattr(settings, "ELEVENLABS_STABILITY", 0.45),
            "similarity_boost": getattr(settings, "ELEVENLABS_SIMILARITY_BOOST", 0.80),
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "xi-api-key": api_key,
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        out_path.write_bytes(resp.read())


def _synthesize_fish(text: str, out_path: Path) -> None:
    api_key = getattr(settings, "FISH_AUDIO_API_KEY", "").strip()
    voice_id = getattr(settings, "FISH_AUDIO_VOICE_ID", "").strip()
    if not api_key or not voice_id:
        raise ValueError("Set FISH_AUDIO_API_KEY and FISH_AUDIO_VOICE_ID in .env to use Fish Audio TTS.")

    payload = json.dumps({
        "text": text,
        "reference_id": voice_id,
        "format": "mp3",
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.fish.audio/v1/tts",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        out_path.write_bytes(resp.read())


def clone_voice_elevenlabs(
    name: str,
    sample_paths: list[Path],
    description: str = "GenSlator cloned voice",
) -> str:
    """
    Uploads 1+ local voice sample files (10-30s clean audio) to ElevenLabs Instant Voice Cloning
    and returns the newly created `voice_id`.
    """
    api_key = getattr(settings, "ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set ELEVENLABS_API_KEY in .env before cloning a voice.")
    if not sample_paths:
        raise ValueError("Provide at least one voice sample audio file.")

    boundary = f"----GenSlatorBoundary{uuid.uuid4().hex}"
    body = bytearray()

    def add_field(field: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{field}"\r\n\r\n'.encode())
        body.extend(value.encode("utf-8"))
        body.extend(b"\r\n")

    add_field("name", name)
    add_field("description", description)

    for path in sample_paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Voice sample '{p}' not found.")
        mime = mimetypes.guess_type(p.name)[0] or "audio/mpeg"
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="files"; filename="{p.name}"\r\n'.encode())
        body.extend(f"Content-Type: {mime}\r\n\r\n".encode())
        body.extend(p.read_bytes())
        body.extend(b"\r\n")

    body.extend(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        "https://api.elevenlabs.io/v1/voices/add",
        data=bytes(body),
        headers={
            "xi-api-key": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    voice_id = data.get("voice_id", "")
    if not voice_id:
        raise RuntimeError(f"ElevenLabs did not return a voice_id: {data}")
    return voice_id


async def _synthesize_edge(text: str, out_path: Path, rate: str) -> None:
    communicate = edge_tts.Communicate(text, settings.VOICE, rate=rate, pitch=settings.VOICE_PITCH)
    await communicate.save(str(out_path))
    jitter = getattr(settings, "TTS_REQUEST_JITTER_SEC", 0.15)
    if jitter > 0:
        await asyncio.sleep(jitter)


async def _synthesize_with_backend(backend: str, text: str, out_path: Path, rate: str) -> None:
    if backend == "elevenlabs":
        await asyncio.to_thread(_synthesize_elevenlabs, text, out_path)
    elif backend == "fish":
        await asyncio.to_thread(_synthesize_fish, text, out_path)
    else:
        await _synthesize_edge(text, out_path, rate)


async def synthesize_with_retry(fixed_text: str, raw_text: str, out_path: Path, rate: str) -> bool:
    """
    Synthesizes speech using the configured `TTS_BACKEND` with exponential backoff.

    The final `TTS_RAW_TEXT_FALLBACK_ATTEMPTS` attempts use raw text in case phonetic text is rejected.
    If a cloud voice-cloning backend fails and `TTS_FALLBACK_TO_EDGE` is enabled, falls back to Edge TTS.
    """
    backend = _active_backend()
    max_retries = settings.TTS_MAX_RETRIES
    delays = settings.TTS_BACKOFF_DELAYS_SEC
    raw_from = max_retries - settings.TTS_RAW_TEXT_FALLBACK_ATTEMPTS

    for attempt in range(max_retries):
        text = fixed_text if attempt < raw_from else raw_text
        try:
            await _synthesize_with_backend(backend, text, out_path, rate)
            if out_path.exists() and out_path.stat().st_size > 0:
                return True
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] [{backend}] TTS attempt {attempt + 1}/{max_retries} failed: {str(e)[:90]}")

        if attempt < max_retries - 1:
            await asyncio.sleep(delays[min(attempt, len(delays) - 1)])

    if backend != "edge" and getattr(settings, "TTS_FALLBACK_TO_EDGE", True):
        print(f"    [WARN] [{backend}] failed after {max_retries} attempts; falling back to Edge TTS.")
        try:
            await _synthesize_edge(fixed_text, out_path, rate)
            if out_path.exists() and out_path.stat().st_size > 0:
                return True
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] [edge fallback] failed: {str(e)[:90]}")
    return False


# ==========================================
# 3. AUDIO HELPERS
# ==========================================
def _normalise(seg: AudioSegment) -> AudioSegment:
    return (seg.set_frame_rate(settings.AUDIO_SAMPLE_RATE)
               .set_channels(settings.AUDIO_CHANNELS)
               .set_sample_width(SAMPLE_WIDTH))


def trim_silence(seg: AudioSegment) -> AudioSegment:
    """Removes leading/trailing silence that Edge TTS adds around each utterance."""
    if not settings.TTS_TRIM_SILENCE or len(seg) == 0:
        return seg
    thresh = settings.TTS_SILENCE_THRESHOLD_DBFS
    keep = settings.TTS_SILENCE_KEEP_MS
    start = max(0, detect_leading_silence(seg, silence_threshold=thresh) - keep)
    end = max(0, detect_leading_silence(seg.reverse(), silence_threshold=thresh) - keep)
    trimmed = seg[start:len(seg) - end]
    return trimmed if len(trimmed) > 50 else seg


def silence_bytes(ms: float) -> bytes:
    frames = max(0, int(round(ms * settings.AUDIO_SAMPLE_RATE / 1000)))
    return b"\x00" * (frames * settings.AUDIO_CHANNELS * SAMPLE_WIDTH)


def segment_from_pcm(data: bytes) -> AudioSegment:
    return AudioSegment(data=data, sample_width=SAMPLE_WIDTH,
                        frame_rate=settings.AUDIO_SAMPLE_RATE, channels=settings.AUDIO_CHANNELS)


def load_clip(path: str | Path) -> AudioSegment:
    """Loads any audio file normalised to the pipeline's PCM format using bundled FFmpeg (no ffprobe)."""
    result = run_ffmpeg([
        "-i", str(path),
        "-vn",
        "-ar", str(settings.AUDIO_SAMPLE_RATE),
        "-ac", str(settings.AUDIO_CHANNELS),
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-",
    ], capture_stdout=True)
    return segment_from_pcm(result.stdout)


def _wav_duration_ms(path: Path) -> int:
    """Reads WAV duration in milliseconds directly via stdlib `wave` (no FFmpeg/pydub overhead)."""
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            return int(round(wf.getnframes() * 1000 / rate)) if rate > 0 else 0
    except (OSError, wave.Error):
        return 0


def _clip_fingerprint(fixed_text: str, slot_ms: int) -> str:
    backend = _active_backend()
    voice_id = _active_voice_id(backend)
    key = (
        f"{backend}|{voice_id}|{settings.VOICE_RATE}|{settings.VOICE_PITCH}|"
        f"{settings.MAX_SPEEDUP}|{slot_ms}|{fixed_text}"
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def _process_clip(raw_path: Path, final_path: Path, slot_ms: int) -> tuple[int, float]:
    """Trims, speeds up (pitch-safe, capped by MAX_SPEEDUP) and exports a clip as WAV."""
    clip = trim_silence(load_clip(raw_path))
    natural_ms = len(clip)
    speed = 1.0
    if slot_ms > 0 and natural_ms > slot_ms:
        speed = min(natural_ms / slot_ms, settings.MAX_SPEEDUP)

    if speed > 1.005:
        trimmed_path = final_path.with_name(final_path.stem + "_trim.wav")
        clip.export(str(trimmed_path), format="wav")
        run_ffmpeg(["-i", str(trimmed_path), "-filter:a", atempo_chain(speed),
                    "-ar", str(settings.AUDIO_SAMPLE_RATE), "-ac", str(settings.AUDIO_CHANNELS),
                    "-c:a", "pcm_s16le", "-vn", str(final_path)])
        trimmed_path.unlink(missing_ok=True)
        return _wav_duration_ms(final_path), speed
    else:
        speed = 1.0
        clip.export(str(final_path), format="wav")
        return len(clip), speed


# ==========================================
# 4. SYNCED CLIPS + MANIFEST
# ==========================================
async def generate_clips(khmer_srt: Path, work_dir: Path) -> Path:
    """
    Synthesizes one clip per subtitle block and writes a manifest JSON.

    Manifest block fields: index, orig_start_ms, orig_end_ms, actual_audio_ms, clip_path.
    Failed blocks keep `actual_audio_ms = 0` and `clip_path = null` (rendered as silence).
    """
    khmer_srt = Path(khmer_srt)
    if not khmer_srt.exists():
        raise FileNotFoundError(f"'{khmer_srt}' not found.")

    blocks = parse_srt_blocks(khmer_srt)
    if not blocks:
        raise ValueError(f"No subtitle blocks found in '{khmer_srt.name}'.")

    clips_dir = Path(work_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    fixer = PronunciationFixer()
    total = len(blocks)
    semaphore = asyncio.Semaphore(settings.TTS_CONCURRENCY)
    backend = _active_backend()
    voice_label = _active_voice_id(backend) or settings.VOICE
    print(f"[STEP 3] Generating {total} Khmer voice clips via '{backend}' ({voice_label}, "
          f"max speedup {settings.MAX_SPEEDUP}x)...")

    reused_count = 0

    async def worker(pos: int, block: SubtitleBlock) -> dict:
        nonlocal reused_count
        entry = {
            "index": block.index,
            "orig_start_ms": block.start_ms,
            "orig_end_ms": block.end_ms,
            "actual_audio_ms": 0,
            "clip_path": None,
        }
        raw_path = clips_dir / f"clip_{pos:05d}_raw.mp3"
        final_path = clips_dir / f"clip_{pos:05d}.wav"
        hash_path = clips_dir / f"clip_{pos:05d}.wav.hash"

        fixed_text = fixer.fix(block.text)
        fingerprint = _clip_fingerprint(fixed_text, block.duration_ms)
        if final_path.exists() and hash_path.exists():
            try:
                if hash_path.read_text(encoding="utf-8").strip() == fingerprint:
                    cached_ms = _wav_duration_ms(final_path)
                    if cached_ms > 0:
                        reused_count += 1
                        entry["actual_audio_ms"] = cached_ms
                        entry["clip_path"] = str(final_path)
                        return entry
            except OSError:
                pass

        async with semaphore:
            ok = await synthesize_with_retry(fixed_text, block.text, raw_path, settings.VOICE_RATE)
        if not ok:
            print(f"   [ERROR] Block #{block.index} failed after {settings.TTS_MAX_RETRIES} attempts (left silent).")
            return entry

        actual_ms, speed = await asyncio.to_thread(_process_clip, raw_path, final_path, block.duration_ms)
        raw_path.unlink(missing_ok=True)
        hash_path.write_text(fingerprint, encoding="utf-8")
        entry["actual_audio_ms"] = actual_ms
        entry["clip_path"] = str(final_path)

        note = f" | speedup {speed:.2f}x" if speed > 1.0 else ""
        overflow = actual_ms - block.duration_ms
        if overflow > 0:
            note += f" | +{overflow / 1000:.2f}s over slot"
        print(f"   [{pos + 1}/{total}] Block #{block.index}: slot {block.duration_ms / 1000:.2f}s, "
              f"audio {actual_ms / 1000:.2f}s{note}")
        return entry

    entries = await asyncio.gather(*(worker(i, b) for i, b in enumerate(blocks)))
    if reused_count:
        print(f"   [INFO] Reused {reused_count}/{total} cached clips from previous interrupted run.")

    manifest = {
        "source_srt": str(khmer_srt),
        "voice": settings.VOICE,
        "sample_rate": settings.AUDIO_SAMPLE_RATE,
        "channels": settings.AUDIO_CHANNELS,
        "max_speedup": settings.MAX_SPEEDUP,
        "blocks": entries,
    }
    manifest_path = Path(work_dir) / f"{khmer_srt.stem}{settings.MANIFEST_SUFFIX}"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    failed = [str(e["index"]) for e in entries if not e["clip_path"]]
    if failed:
        print(f"   [WARN] Blocks left silent: {', '.join(failed)}")
    print(f"[SUCCESS] {total - len(failed)}/{total} clips generated. Manifest: '{manifest_path.name}'.")
    return manifest_path


def load_manifest(manifest_path: Path) -> dict:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    data["blocks"].sort(key=lambda b: (b["orig_start_ms"], b["orig_end_ms"]))
    return data


# ==========================================
# 5. STANDALONE DUBBED MP3
# ==========================================
def build_dubbed_audio(manifest_path: Path, output_path: Path) -> Path:
    """Places every clip on the original timeline, shifting clips only to prevent overlap."""
    manifest = load_manifest(manifest_path)
    pcm = bytearray()
    cursor_ms = 0.0
    shifted = 0

    for entry in manifest["blocks"]:
        if not entry["clip_path"]:
            continue
        clip = load_clip(entry["clip_path"])
        start_ms = float(entry["orig_start_ms"])
        if cursor_ms > 0:
            start_ms = max(start_ms, cursor_ms + settings.MIN_CLIP_GAP_MS)
        if start_ms > entry["orig_start_ms"]:
            shifted += 1
        pcm += silence_bytes(start_ms - cursor_ms)
        pcm += clip.raw_data
        cursor_ms = start_ms + len(clip)

    pcm += silence_bytes(settings.DUBBED_TAIL_PADDING_MS)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[PROCESSING] Exporting synced dubbed audio to '{output_path.name}'...")
    segment_from_pcm(bytes(pcm)).export(str(output_path), format="mp3", bitrate=settings.AUDIO_BITRATE)
    if shifted:
        print(f"   [INFO] {shifted} clips were shifted later to prevent overlap.")
    print(f"[SUCCESS] Dubbed audio saved to '{output_path}'.")
    return output_path


async def generate_dubbed_mp3(khmer_srt: Path, output_path: Path, work_dir: Path) -> Path:
    """Khmer SRT -> synced dubbed MP3 (clips are generated in `work_dir`)."""
    manifest_path = await generate_clips(khmer_srt, work_dir)
    return await asyncio.to_thread(build_dubbed_audio, manifest_path, output_path)


# ==========================================
# 6. CONTINUOUS PODCAST MP3
# ==========================================
def _chunk_sentences(sentences: list[str], max_chars: int) -> list[str]:
    chunks, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current}\n{sentence}" if current else sentence
    if current:
        chunks.append(current)
    return chunks


async def generate_podcast(khmer_srt: Path, output_path: Path, work_dir: Path) -> Path:
    """Reads all subtitle text continuously (no timing constraints) into a single MP3."""
    khmer_srt = Path(khmer_srt)
    if not khmer_srt.exists():
        raise FileNotFoundError(f"'{khmer_srt}' not found.")

    sentences = [b.text for b in parse_srt_blocks(khmer_srt)]
    if not sentences:
        raise ValueError(f"No subtitle text found in '{khmer_srt.name}'.")

    fixer = PronunciationFixer()
    chunks = _chunk_sentences(sentences, settings.PODCAST_CHUNK_CHARS)
    work_dir = Path(work_dir) / "podcast"
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"[STEP 3] Generating podcast audio ({sum(map(len, sentences))} characters, "
          f"{len(chunks)} chunks) with {settings.VOICE}...")

    pcm = bytearray()
    pause = silence_bytes(settings.PODCAST_CHUNK_PAUSE_MS)
    for i, chunk in enumerate(chunks):
        part_path = work_dir / f"part_{i:04d}.mp3"
        print(f"   [{i + 1}/{len(chunks)}] Synthesizing chunk ({len(chunk)} chars)...")
        ok = await synthesize_with_retry(fixer.fix(chunk), chunk, part_path, settings.PODCAST_RATE)
        if not ok:
            print(f"   [ERROR] Chunk {i + 1} failed after retries and was skipped.")
            continue
        if pcm:
            pcm += pause
        pcm += load_clip(part_path).raw_data

    if not pcm:
        raise RuntimeError("Podcast generation failed: no audio was synthesized.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    segment_from_pcm(bytes(pcm)).export(str(output_path), format="mp3", bitrate=settings.AUDIO_BITRATE)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[SUCCESS] Podcast audio saved to '{output_path}'.")
    return output_path
