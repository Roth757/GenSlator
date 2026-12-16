"""
Shared helpers: SRT parsing/formatting, FFmpeg discovery and media probing.
"""

import re
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import imageio_ffmpeg

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

_TIMESTAMP_RE = re.compile(r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")


# ==========================================
# SRT HELPERS
# ==========================================
@dataclass
class SubtitleBlock:
    """A single parsed SRT block."""
    index: int
    start_ms: int
    end_ms: int
    text: str

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


def timestamp_to_ms(ts: str) -> int:
    """Converts an SRT timestamp (00:01:23,450) to milliseconds."""
    match = _TIMESTAMP_RE.search(ts)
    if not match:
        raise ValueError(f"Invalid SRT timestamp: '{ts}'")
    hours, minutes, seconds, millis = match.groups()
    millis = millis.ljust(3, "0")
    return int(hours) * 3_600_000 + int(minutes) * 60_000 + int(seconds) * 1000 + int(millis)


def ms_to_timestamp(ms: float) -> str:
    """Converts milliseconds to an SRT timestamp (00:01:23,450)."""
    ms = max(0, int(round(ms)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def read_text(path: Path) -> str:
    """Reads a UTF-8 text file (BOM tolerant) and normalises line endings."""
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read().replace("\r\n", "\n").replace("\r", "\n")


def split_srt_raw_blocks(content: str) -> list[str]:
    """Splits raw SRT content into stripped text blocks."""
    blocks = re.split(r"\n\s*\n", content.strip())
    return [b.strip() for b in blocks if b.strip()]


def parse_srt_raw(path: Path) -> list[str]:
    """Reads an SRT file and returns its raw text blocks."""
    return split_srt_raw_blocks(read_text(path))


def parse_srt_blocks(path: Path) -> list[SubtitleBlock]:
    """Parses an SRT file into SubtitleBlock objects (malformed blocks are skipped)."""
    parsed: list[SubtitleBlock] = []
    for raw in parse_srt_raw(path):
        lines = [line.strip() for line in raw.splitlines()]
        time_line_idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_line_idx is None:
            continue
        try:
            start_str, end_str = lines[time_line_idx].split("-->")
            start_ms = timestamp_to_ms(start_str)
            end_ms = timestamp_to_ms(end_str)
        except ValueError:
            continue

        text = " ".join(line for line in lines[time_line_idx + 1:] if line).strip()
        if not text:
            continue

        index_str = lines[time_line_idx - 1] if time_line_idx > 0 else ""
        index = int(index_str) if index_str.isdigit() else len(parsed) + 1
        parsed.append(SubtitleBlock(index=index, start_ms=start_ms, end_ms=end_ms, text=text))
    return parsed


def write_srt(blocks: list[SubtitleBlock], path: Path) -> None:
    """Writes SubtitleBlock objects to an SRT file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = [
        f"{b.index}\n{ms_to_timestamp(b.start_ms)} --> {ms_to_timestamp(b.end_ms)}\n{b.text}"
        for b in blocks
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks) + "\n")


# ==========================================
# FFMPEG HELPERS
# ==========================================
def run_ffmpeg(args: list[str], capture_stdout: bool = False) -> subprocess.CompletedProcess:
    """Runs FFmpeg with the bundled binary and raises RuntimeError with stderr on failure."""
    cmd = [FFMPEG_EXE, "-hide_banner", "-loglevel", "error", "-y", *args]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed ({result.returncode}): {stderr[-600:]}")
    return result


@dataclass
class VideoInfo:
    """Basic properties of a video file."""
    duration_ms: int
    fps: Fraction
    width: int
    height: int
    has_audio: bool


def _normalise_fps(value: float) -> Fraction:
    """Maps NTSC-style rates (29.97, 23.976, 59.94) to exact x/1001 fractions."""
    ntsc = value * 1001 / 1000
    if abs(ntsc - round(ntsc)) < 0.01 and abs(value - round(value)) > 0.001:
        return Fraction(int(round(ntsc)) * 1000, 1001)
    return Fraction(value).limit_denominator(1000)


def probe_video(path: Path) -> VideoInfo:
    """Reads duration, frame rate, resolution and audio presence from FFmpeg's stream info."""
    result = subprocess.run(
        [FFMPEG_EXE, "-hide_banner", "-i", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    info = result.stderr.decode("utf-8", errors="replace")

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if not dur_match:
        raise RuntimeError(f"Could not read duration of '{path.name}'. Is it a valid video file?")
    h, m, s = dur_match.groups()
    duration_ms = int(round((int(h) * 3600 + int(m) * 60 + float(s)) * 1000))

    video_line = next((line for line in info.splitlines() if "Video:" in line), "")
    if not video_line:
        raise RuntimeError(f"No video stream found in '{path.name}'.")

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", video_line) or re.search(
        r"(\d+(?:\.\d+)?)\s*tbr", video_line
    )
    fps = _normalise_fps(float(fps_match.group(1))) if fps_match else Fraction(30)

    res_match = re.search(r"\b(\d{2,5})x(\d{2,5})\b", video_line)
    width, height = (int(res_match.group(1)), int(res_match.group(2))) if res_match else (0, 0)

    has_audio = any("Audio:" in line for line in info.splitlines())
    return VideoInfo(duration_ms=duration_ms, fps=fps, width=width, height=height, has_audio=has_audio)


def atempo_chain(tempo: float) -> str:
    """Builds an FFmpeg atempo filter chain (each stage limited to the 0.5-2.0 range)."""
    stages: list[str] = []
    while tempo < 0.5:
        stages.append("atempo=0.5")
        tempo /= 0.5
    while tempo > 2.0:
        stages.append("atempo=2.0")
        tempo /= 2.0
    stages.append(f"atempo={tempo:.6f}")
    return ",".join(stages)
