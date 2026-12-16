"""
Step 2: Translate an English SRT into natural spoken Khmer using Google Gemini.

Features:
    - Micro-batching (settings.TRANSLATION_BATCH_SIZE blocks per request)
    - Read-only context from the previous blocks for consistent terminology
    - API key rotation + model fallback chain
    - Incremental saving after every batch, with automatic resume after interruption
"""

import hashlib
import json
import re
import time
from pathlib import Path

from google import genai
from google.genai import types

from config import settings
from core.utils import read_text, split_srt_raw_blocks

# ==========================================
# SYSTEM PROMPT
# ==========================================
SYSTEM_PROMPT = """
You are a native Cambodian mentor and storyteller translating video subtitles (SRT format, from English,
Chinese, or other source languages) into natural spoken Khmer for the "GenSlator" project. Your Khmer output
will be spoken aloud by a Text-to-Speech voice and dubbed directly over the video.

YOUR VOICE & TONE:
Speak like a real Cambodian mentor sitting next to a friend or junior student, explaining things casually in
everyday spoken Phnom Penh Khmer — warm, engaging, clear, and effortless to listen to.

STRICT RULES YOU MUST FOLLOW:
1. AUTHENTIC DAILY SPOKEN KHMER (NO MACHINE-TRANSLATION STIFFNESS):
   - Translate the speaker's intent and vibe, NEVER word-for-word English sentence structure.
   - Use natural spoken phrasing, casual spoken connectors, and light conversational particles where they fit
     naturally in daily speech (such as casual transitions for "so", "actually", "basically", "right?",
     "let's look at...", or soft sentence-ending particles used by friendly Cambodian instructors).
   - Use the inclusive spoken "we" perspective naturally when walking through steps with the viewer, and omit
     repetitive pronouns ("I", "you", "it") whenever spoken Khmer drops them naturally.
   - STRICTLY AVOID stiff literary, news-anchor, or machine-translated Khmer:
     * Never pad verbs with formal "do-the-action-of" constructions — use direct, punchy spoken verbs instead.
     * Avoid bookish connectors and literary markers (formal "therefore", "however", literary possessive/object
       particles, stiff passive voice, or overly formal honorifics).
   - Connect thoughts smoothly across consecutive subtitle blocks using the provided previous context so sentences
     spanning multiple timestamps flow like one natural human conversation.

2. CONCISE & PUNCHY FOR VIDEO DUBBING:
   - Spoken Khmer takes more syllables than English, so keep every block tight, crisp, and economical.
   - Use casual spoken contractions/phrasing rather than long explanations so the audio fits comfortably inside
     each original timestamp without rushing.

3. STRICTLY PRESERVE ALL ENGLISH TECHNICAL & TRADING KEYWORDS:
   - NEVER translate or transliterate technical terms into Khmer script. Keep them in English (Latin letters)
     with standard casing:
     * IT: API, REST, JSON, HTTP, URL, Server, Client, Database, Function, Variable, Array, Loop, Class, Object,
       String, Framework, Frontend, Backend, Docker, Nginx, MySQL, PostgreSQL, Git, Deploy, Bug, Async, Await,
       Endpoint, Token.
     * Crypto: Crypto, Bitcoin, Ethereum, Solana, Blockchain, Wallet, Altcoin, Stablecoin, DeFi, NFT, Staking,
       Mining, Halving, Airdrop, Exchange, Binance, USDT, Gas Fee, Smart Contract, Bullish, Bearish.
     * Forex / Trading: Forex, Leverage, Liquidity, Candlestick, Candle, Pip, Lot, Spread, Margin, Stop Loss,
       Take Profit, Support, Resistance, Trend, Breakout, Pullback, Fibonacci, RSI, MACD, EMA, Moving Average,
       Order Block, Supply, Demand, Price Action, Timeframe, Chart, Broker, Scalping, Swing, FOMC, XAUUSD, EURUSD.
     * English lessons: keep the English target words, idioms, or example sentences in English and translate only
       the mentor's explanation around them into casual spoken Khmer.

4. NUMBERS, PRICES & SYMBOLS:
   - Keep numbers, comma-separated values, decimals, and percentages written as standard digits (e.g., 45,000,
     1,250, 1.5, 50%) — the downstream TTS engine converts digits into spoken Khmer words automatically.
   - Spell out operators like "=" or "+" into natural spoken Khmer words only when read as part of a sentence.

5. CLEAN TTS-READY FORMATTING:
   - Put a clean single space around English words embedded inside Khmer text so the TTS engine switches cleanly.
   - No emojis, no markdown, no translator notes in brackets, and no speaker tags.

6. STRICT SRT STRUCTURE:
   - Output the EXACT same number of SRT blocks in the EXACT same order.
   - Keep every block index number and timestamp line (00:00:00,000 --> 00:00:00,000) 100% unchanged.
   - Never merge, split, skip, or reorder blocks.
   - Output ONLY raw translated SRT blocks — no greetings, no commentary, and no ```srt code fences.
   - Never output or translate the `[Context from previous lines]` section.
"""

_TIMESTAMP_LINE_RE = re.compile(r"\d+:\d{1,2}:\d{1,2}[,.]\d{1,3}\s*-->\s*\d+:\d{1,2}:\d{1,2}[,.]\d{1,3}")


# ==========================================
# HELPERS
# ==========================================
def clean_output_text(text: str) -> str:
    """Removes accidental markdown fences from the model output."""
    text = re.sub(r"```[a-zA-Z]*", "", text or "")
    return text.replace("\r\n", "\n").strip()


def count_timestamps(text: str) -> int:
    return len(_TIMESTAMP_LINE_RE.findall(text))


def _extract_block_parts(raw_block: str) -> tuple[str, str, str] | None:
    """Extracts `(index_line, timestamp_line, body_text)` from a raw SRT block."""
    lines = [line.strip() for line in raw_block.splitlines()]
    ts_idx = next((i for i, line in enumerate(lines) if _TIMESTAMP_LINE_RE.search(line)), None)
    if ts_idx is None:
        return None
    index_line = lines[ts_idx - 1] if ts_idx > 0 and lines[ts_idx - 1].isdigit() else ""
    timestamp_line = lines[ts_idx]
    body_text = "\n".join(line for line in lines[ts_idx + 1:] if line).strip()
    return index_line, timestamp_line, body_text


def _align_translated_batch(source_blocks: list[str], translated_raw: str) -> str:
    """
    Validates the translated batch and re-attaches exact source indices and timestamps.

    Prevents the LLM from subtly drifting or corrupting SRT timestamps while keeping
    the translated Khmer text intact.
    """
    source_parts = [_extract_block_parts(b) for b in source_blocks]
    valid_sources = [p for p in source_parts if p is not None]

    translated_blocks = split_srt_raw_blocks(translated_raw)
    translated_parts = [p for p in (_extract_block_parts(b) for b in translated_blocks) if p is not None]

    if len(translated_parts) != len(valid_sources):
        raise ValueError(
            f"Block count mismatch (expected {len(valid_sources)}, got {len(translated_parts)})."
        )

    aligned: list[str] = []
    for idx, (src, dst) in enumerate(zip(valid_sources, translated_parts), 1):
        src_index, src_ts, src_body = src
        _, _, dst_body = dst
        body = dst_body or src_body
        block_num = src_index or str(idx)
        aligned.append(f"{block_num}\n{src_ts}\n{body}")
    return "\n\n".join(aligned)


def _is_model_unavailable_error(err: Exception) -> bool:
    """Returns True when an error indicates the model itself does not exist or is unsupported."""
    msg = str(err).lower()
    return any(tok in msg for tok in ("404", "not_found", "is not found", "not supported for generatecontent"))


class KeyRotator:
    """Round-robin rotation across multiple Gemini API keys."""

    def __init__(self, keys: list[str]):
        self.keys = [k.strip() for k in keys if k and k.strip() and not k.strip().startswith("YOUR_")]
        if not self.keys:
            raise ValueError("Please provide at least one valid API key in .env (GEMINI_API_KEYS).")
        self.index = 0
        self._clients: dict[str, genai.Client] = {}

    @property
    def label(self) -> str:
        return f"Key #{self.index + 1}"

    def client(self) -> genai.Client:
        key = self.keys[self.index]
        if key not in self._clients:
            timeout_ms = getattr(settings, "TRANSLATION_TIMEOUT_MS", 45_000)
            self._clients[key] = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._clients[key]

    def rotate(self) -> None:
        self.index = (self.index + 1) % len(self.keys)


def _build_config(model_name: str) -> types.GenerateContentConfig:
    if any(tag in model_name for tag in settings.THINKING_MODELS):
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            thinking_config=types.ThinkingConfig(thinking_level=settings.THINKING_LEVEL),
            max_output_tokens=settings.TRANSLATION_MAX_OUTPUT_TOKENS,
        )
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=settings.TRANSLATION_TEMPERATURE,
        max_output_tokens=settings.TRANSLATION_MAX_OUTPUT_TOKENS,
    )


_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_OVERLOAD_COOLDOWN_SEC = 300.0


def _is_overloaded_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(tok in msg for tok in (
        "503", "504", "429", "unavailable", "high demand", "overloaded",
        "deadline", "resource_exhausted", "timed out", "timeout",
    ))


def translate_batch(batch_blocks: list[str], rotator: KeyRotator, previous_context: str = "") -> str:
    """Translates one batch of raw SRT blocks with key rotation and model fallback."""
    batch_text = "\n\n".join(batch_blocks)
    prompt = batch_text
    if previous_context:
        prompt = (
            "[Context from previous lines - DO NOT translate or output this part, use for understanding only]:\n"
            f"{previous_context}\n\n"
            f"[Translate the following {len(batch_blocks)} SRT blocks]:\n{batch_text}"
        )

    max_delay = getattr(settings, "TRANSLATION_MAX_RETRY_DELAY_SEC", 20)
    now = time.monotonic()
    active_models = [m for m in settings.MODELS if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now]
    # If every model is in cooldown, try the full list anyway
    candidate_models = active_models or list(settings.MODELS)

    for model_name in candidate_models:
        config = _build_config(model_name)
        for attempt_idx in range(len(rotator.keys)):
            key_label = rotator.label
            try:
                response = rotator.client().models.generate_content(
                    model=model_name, contents=prompt, config=config
                )
                result = clean_output_text(response.text)
                if not result:
                    raise ValueError("Empty response from model.")

                aligned = _align_translated_batch(batch_blocks, result)

                print(f"   [OK] Translated using {model_name} ({key_label})")
                rotator.rotate()
                return aligned
            except Exception as e:  # noqa: BLE001
                print(f"   [WARN] [{model_name}] {key_label} failed: {str(e)[:100]}")
                rotator.rotate()
                if _is_model_unavailable_error(e):
                    _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + _OVERLOAD_COOLDOWN_SEC
                    break
                if _is_overloaded_error(e):
                    _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + _OVERLOAD_COOLDOWN_SEC
                    break
                delay = min(settings.TRANSLATION_RETRY_DELAY_SEC * (2 ** attempt_idx), max_delay)
                time.sleep(delay)

        print(f"   [INFO] Model {model_name} is unavailable or overloaded. Falling back to next model...")

    raise RuntimeError("All models and API keys failed or hit rate limits. Please wait a minute and try again.")


def _progress_path(output_srt: Path) -> Path:
    return settings.TEMP_DIR / f"{output_srt.stem}_translation_progress.json"


def _load_progress(path: Path, source_hash: str) -> list[str]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("source_hash") == source_hash and data.get("batch_size") == settings.TRANSLATION_BATCH_SIZE:
            return list(data.get("batches", []))
    except (OSError, json.JSONDecodeError):
        pass
    return []


def _save_progress(path: Path, source_hash: str, batches: list[str], output_srt: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"source_hash": source_hash, "batch_size": settings.TRANSLATION_BATCH_SIZE,
                    "batches": batches}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    output_srt.write_text("\n\n".join(batches) + "\n", encoding="utf-8")


# ==========================================
# PUBLIC API
# ==========================================
def translate_srt(input_srt: Path, output_srt: Path | None = None) -> Path:
    """Translates `input_srt` (English) into a Khmer SRT and returns the output path."""
    input_srt = Path(input_srt)
    if not input_srt.exists():
        raise FileNotFoundError(f"File '{input_srt}' not found.")
    output_srt = Path(output_srt) if output_srt else settings.OUTPUT_DIR / f"{input_srt.stem}{settings.KHMER_SRT_SUFFIX}"

    print(f"[STEP 2] Translating '{input_srt.name}' -> '{output_srt.name}'...")
    content = read_text(input_srt)
    blocks = split_srt_raw_blocks(content)
    total_blocks = len(blocks)
    if not total_blocks:
        raise ValueError(f"No subtitle blocks found in '{input_srt.name}'.")

    batch_size = settings.TRANSLATION_BATCH_SIZE
    total_batches = (total_blocks + batch_size - 1) // batch_size
    print(f"   [INFO] Found {total_blocks} subtitle blocks ({total_batches} batches of up to {batch_size}).")

    source_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    progress_file = _progress_path(output_srt)
    translated = _load_progress(progress_file, source_hash)
    if translated:
        print(f"   [INFO] Resuming from saved progress: {len(translated)}/{total_batches} batches already done.")

    rotator = KeyRotator(settings.API_KEYS)
    ctx_n = settings.TRANSLATION_CONTEXT_BLOCKS

    for batch_idx in range(len(translated), total_batches):
        start = batch_idx * batch_size
        batch = blocks[start:start + batch_size]
        previous_context = "\n\n".join(blocks[max(0, start - ctx_n):start]) if start > 0 else ""

        print(f"[PROCESSING] Batch {batch_idx + 1}/{total_batches} "
              f"(Blocks {start + 1} to {min(start + batch_size, total_blocks)})...")
        translated.append(translate_batch(batch, rotator, previous_context))
        _save_progress(progress_file, source_hash, translated, output_srt)

    progress_file.unlink(missing_ok=True)
    print(f"[SUCCESS] Translation complete! Saved to '{output_srt}'.")
    return output_srt


def list_available_models() -> list[str]:
    """Lists Gemini text models available for the first configured API key."""
    rotator = KeyRotator(settings.API_KEYS)
    names = []
    for m in rotator.client().models.list():
        name = m.name.replace("models/", "")
        if "gemini" in name.lower() and "tts" not in name.lower():
            names.append(name)
    return names
