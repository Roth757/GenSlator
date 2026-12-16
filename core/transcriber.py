"""
Step 1: Transcribe an input video into an English SRT file.

On Apple Silicon macOS, Apple MLX (`mlx-whisper`) is used by default to run Whisper
on the Metal GPU, falling back automatically to `faster-whisper` on CPU (`int8`).
On Windows/Linux with NVIDIA GPUs, `faster-whisper` uses CUDA (`float16`) with CPU fallback.
"""

import ctypes
import os
import platform
import sys
from pathlib import Path

import numpy as np

from config import settings
from core.utils import SubtitleBlock, run_ffmpeg, write_srt

WHISPER_SAMPLE_RATE = 16000


def load_audio(video_path: Path) -> np.ndarray:
    """
    Decodes the video's audio track to 16 kHz mono float32 using the bundled FFmpeg.

    This avoids faster-whisper's PyAV decoder, which is incompatible with some PyAV releases.
    """
    result = run_ffmpeg([
        "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(WHISPER_SAMPLE_RATE),
        "-f", "s16le", "-acodec", "pcm_s16le", "-",
    ], capture_stdout=True)
    audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        raise RuntimeError(f"No audio track found in '{video_path.name}'.")
    return audio


def _register_nvidia_dll_dirs() -> None:
    """Adds pip-installed NVIDIA runtime DLL folders (cuBLAS/cuDNN) to the Windows search path."""
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        nvidia_root = base / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in nvidia_root.glob("*/bin"):
            try:
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            except OSError:
                pass


def _cuda_runtime_available() -> bool:
    """Checks that a CUDA device and the cuBLAS/cuDNN runtime libraries can be loaded."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() < 1:
            print("   [INFO] No CUDA device detected.")
            return False
    except Exception as e:  # noqa: BLE001
        print(f"   [WARN] Could not query CUDA devices: {e}")
        return False

    if sys.platform == "win32":
        _register_nvidia_dll_dirs()
        for dll in ("cublas64_12.dll", "cudnn_ops64_9.dll"):
            try:
                ctypes.WinDLL(dll)
            except OSError:
                print(f"   [WARN] CUDA library '{dll}' not found "
                      "(install with: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12).")
                return False
    return True


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _should_try_mlx() -> bool:
    backend = getattr(settings, "WHISPER_BACKEND", "auto").lower()
    if backend == "mlx":
        return True
    return backend == "auto" and _is_apple_silicon()


def _run_mlx_transcription(audio: np.ndarray) -> list[SubtitleBlock]:
    import mlx_whisper

    repo = getattr(settings, "WHISPER_MLX_MODEL", "") or f"mlx-community/whisper-{settings.WHISPER_MODEL}-mlx"
    print(f"   [INFO] Loading MLX Whisper '{repo}' on Apple Silicon GPU (Metal)...")
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=repo,
        language=settings.WHISPER_LANGUAGE,
        condition_on_previous_text=getattr(settings, "WHISPER_CONDITION_ON_PREVIOUS_TEXT", False),
        verbose=False,
    )
    blocks: list[SubtitleBlock] = []
    for seg in result.get("segments", []):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start_ms = max(0, int(round(float(seg["start"]) * 1000)))
        end_ms = max(start_ms + 50, int(round(float(seg["end"]) * 1000)))
        blocks.append(SubtitleBlock(
            index=len(blocks) + 1,
            start_ms=start_ms,
            end_ms=end_ms,
            text=text,
        ))
    return blocks


def _load_model(device: str, compute_type: str):
    from faster_whisper import WhisperModel
    print(f"   [INFO] Loading faster-whisper '{settings.WHISPER_MODEL}' on {device.upper()} ({compute_type})...")
    kwargs: dict = {"device": device, "compute_type": compute_type}
    if device == "cpu":
        cpu_threads = getattr(settings, "WHISPER_CPU_THREADS", 0)
        if cpu_threads > 0:
            kwargs["cpu_threads"] = cpu_threads
    return WhisperModel(settings.WHISPER_MODEL, **kwargs)


def _run_transcription(model, audio: np.ndarray) -> list[SubtitleBlock]:
    segments, info = model.transcribe(
        audio,
        language=settings.WHISPER_LANGUAGE,
        beam_size=settings.WHISPER_BEAM_SIZE,
        vad_filter=settings.WHISPER_VAD_FILTER,
        condition_on_previous_text=getattr(settings, "WHISPER_CONDITION_ON_PREVIOUS_TEXT", False),
    )
    total_sec = getattr(info, "duration", 0) or 0
    blocks: list[SubtitleBlock] = []
    for seg in segments:  # Generator: decoding happens while iterating
        text = seg.text.strip()
        if not text:
            continue
        start_ms = max(0, int(round(seg.start * 1000)))
        end_ms = max(start_ms + 50, int(round(seg.end * 1000)))
        blocks.append(SubtitleBlock(
            index=len(blocks) + 1,
            start_ms=start_ms,
            end_ms=end_ms,
            text=text,
        ))
        if total_sec:
            pct = min(100.0, seg.end / total_sec * 100)
            print(f"\r   [PROCESSING] Transcribed {seg.end:7.1f}s / {total_sec:.1f}s ({pct:5.1f}%)",
                  end="", flush=True)
    print()
    return blocks


def coalesce_subtitle_blocks(
    blocks: list[SubtitleBlock],
    max_gap_ms: int | None = None,
    max_duration_ms: int | None = None,
    max_chars: int | None = None,
) -> list[SubtitleBlock]:
    """
    Merges adjacent short Whisper segments into natural sentence-length blocks.

    Cuts downstream translation batches, TTS requests, and FFmpeg video segments by ~2.5-3x
    while producing smoother, less choppy dubbed speech.
    """
    if len(blocks) < 2:
        return blocks

    gap_limit = max_gap_ms if max_gap_ms is not None else getattr(settings, "SRT_COALESCE_MAX_GAP_MS", 600)
    dur_limit = max_duration_ms if max_duration_ms is not None else getattr(settings, "SRT_COALESCE_MAX_DURATION_MS", 7500)
    char_limit = max_chars if max_chars is not None else getattr(settings, "SRT_COALESCE_MAX_CHARS", 220)

    merged: list[SubtitleBlock] = []
    cur = SubtitleBlock(1, blocks[0].start_ms, blocks[0].end_ms, blocks[0].text.strip())

    for nxt in blocks[1:]:
        nxt_text = nxt.text.strip()
        if not nxt_text:
            continue
        gap = nxt.start_ms - cur.end_ms
        combined_dur = nxt.end_ms - cur.start_ms
        combined_text = f"{cur.text} {nxt_text}"
        ends_sentence = cur.text.rstrip().endswith((".", "?", "!", "…", "。", "？", "！"))

        if (
            not ends_sentence
            and gap <= gap_limit
            and combined_dur <= dur_limit
            and len(combined_text) <= char_limit
        ):
            cur.end_ms = max(cur.end_ms, nxt.end_ms)
            cur.text = combined_text
        else:
            merged.append(cur)
            cur = SubtitleBlock(len(merged) + 1, nxt.start_ms, nxt.end_ms, nxt_text)

    merged.append(cur)
    return merged


def transcribe(video_path: Path, srt_path: Path | None = None, force: bool = False) -> Path:
    """
    Converts `video_path` into an English SRT.

    The SRT is written next to the video (same stem) unless `srt_path` is given.
    Transcription is skipped when the target SRT already exists (unless `force`).
    """
    video_path = Path(video_path)
    srt_path = Path(srt_path) if srt_path else video_path.with_suffix(".srt")

    if srt_path.exists() and not force:
        print(f"[STEP 1] Found existing '{srt_path.name}'. Skipping transcription.")
        return srt_path

    print(f"[STEP 1] Transcribing '{video_path.name}'...")

    audio = load_audio(video_path)
    print(f"   [INFO] Decoded {audio.size / WHISPER_SAMPLE_RATE:.1f}s of audio.")

    blocks: list[SubtitleBlock] | None = None
    last_error: Exception | None = None

    if _should_try_mlx():
        try:
            blocks = _run_mlx_transcription(audio)
        except ImportError:
            print("   [INFO] mlx-whisper not installed; falling back to faster-whisper on CPU.")
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(f"   [WARN] MLX Whisper failed: {str(e)[:150]}")
            print("   [INFO] Falling back to faster-whisper on CPU...")

    if blocks is None:
        attempts: list[tuple[str, str]] = []
        want_cuda = settings.WHISPER_DEVICE == "cuda" or (
            settings.WHISPER_DEVICE == "auto" and sys.platform != "darwin"
        )
        if want_cuda and _cuda_runtime_available():
            attempts.append(("cuda", settings.WHISPER_COMPUTE_TYPE))
        attempts.append(("cpu", settings.WHISPER_CPU_COMPUTE_TYPE))

        for device, compute_type in attempts:
            try:
                model = _load_model(device, compute_type)
                blocks = _run_transcription(model, audio)
                break
            except Exception as e:  # noqa: BLE001
                last_error = e
                print(f"\n   [WARN] Transcription on {device.upper()} failed: {str(e)[:150]}")
                if device != "cpu":
                    print("   [INFO] Falling back to CPU...")
        else:
            raise RuntimeError(f"Transcription failed on all devices: {last_error}")

    if not blocks:
        raise RuntimeError("No speech was detected in the video.")

    raw_count = len(blocks)
    if getattr(settings, "SRT_COALESCE_ENABLED", True):
        blocks = coalesce_subtitle_blocks(blocks)
        if len(blocks) < raw_count:
            print(f"   [INFO] Coalesced {raw_count} Whisper fragments into {len(blocks)} natural sentence blocks.")

    write_srt(blocks, srt_path)
    print(f"[SUCCESS] English SRT saved to '{srt_path}' ({len(blocks)} blocks).")
    return srt_path
