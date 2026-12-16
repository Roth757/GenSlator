"""
Smart silence-aware long-video splitter and lossless dubbed-clip merger.

Splitting (`split_long_video`):
    - Splits multi-hour `.mp4` videos into ~30-minute clips (`part_01.mp4`, `part_02.mp4`, ...)
      inside `input/` using lossless FFmpeg stream copy (`-c copy`), without ever cutting mid-sentence.
    - Around each ~30-minute target mark, searches a flexible window (default ±3 minutes, e.g. 27:00-33:00)
      for a natural speech pause using:
        1. Gaps between subtitle blocks in a matching `.srt` file (if available), or
        2. Bundled FFmpeg `silencedetect` on that audio window (with adaptive noise-floor fallback).
    - Aligns the cut point with an actual video keyframe inside the silent pause so `-c copy`
      never snaps forward into spoken dialogue.

Merging (`merge_dubbed_clips`):
    - Losslessly concatenates finished dubbed `.mp4` clips from `output/` back into a single
      full-length video (`output/merged_final_video.mp4`) using FFmpeg `-c copy`.
"""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from config import settings
from core.utils import (
    FFMPEG_EXE,
    SubtitleBlock,
    ms_to_timestamp,
    parse_srt_blocks,
    probe_video,
    run_ffmpeg,
    write_srt,
)

_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?\d+(?:\.\d+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*(-?\d+(?:\.\d+)?)")
_PTS_TIME_RE = re.compile(r"pts_time:\s*(-?\d+(?:\.\d+)?)")
_PART_DUBBED_RE = re.compile(r"(?i)^(?:.+_)?part_\d+(?:_khmer|_dubbed)?$")


@dataclass
class PauseInterval:
    """A detected silent speech pause in seconds."""
    start_sec: float
    end_sec: float
    source: str  # "srt" or "silencedetect"

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def midpoint_sec(self) -> float:
        return (self.start_sec + self.end_sec) / 2.0


def _format_hms(seconds: float) -> str:
    return ms_to_timestamp(seconds * 1000).split(",")[0]


def _natural_sort_key(path: Path) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


# ==========================================
# 1. PAUSE & KEYFRAME DETECTION
# ==========================================
def find_srt_pauses(
    blocks: list[SubtitleBlock],
    win_start_sec: float,
    win_end_sec: float,
    min_gap_sec: float = 0.15,
) -> list[PauseInterval]:
    """Extracts speech-free gaps between SRT subtitle blocks inside `[win_start_sec, win_end_sec]`."""
    if not blocks:
        return []

    ordered = sorted(blocks, key=lambda b: (b.start_ms, b.end_ms))
    # Only trust the SRT in this window if subtitles actually span up to or past win_start_sec
    if ordered[-1].end_ms / 1000.0 < win_start_sec:
        return []

    pauses: list[PauseInterval] = []
    prev_end = ordered[0].end_ms / 1000.0
    for blk in ordered[1:]:
        cur_start = blk.start_ms / 1000.0
        cur_end = blk.end_ms / 1000.0
        if cur_start > prev_end:
            gap_start = max(prev_end, win_start_sec)
            gap_end = min(cur_start, win_end_sec)
            if gap_end - gap_start >= min_gap_sec:
                pauses.append(PauseInterval(gap_start, gap_end, source="srt"))
        prev_end = max(prev_end, cur_end)
        if prev_end > win_end_sec:
            break
    return pauses


def _run_silencedetect_pass(
    video_path: Path,
    win_start_sec: float,
    win_end_sec: float,
    noise_db: float,
    min_dur_sec: float,
) -> list[PauseInterval]:
    """Runs FFmpeg `silencedetect` on `[win_start_sec, win_end_sec]` only."""
    win_dur = max(0.1, win_end_sec - win_start_sec)
    cmd = [
        FFMPEG_EXE,
        "-hide_banner",
        "-ss", f"{win_start_sec:.3f}",
        "-t", f"{win_dur:.3f}",
        "-i", str(video_path),
        "-vn",
        "-af", f"silencedetect=noise={noise_db:.1f}dB:d={min_dur_sec:.2f}",
        "-f", "null",
        "-",
    ]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    log = result.stderr.decode("utf-8", errors="replace")

    pauses: list[PauseInterval] = []
    current_start: float | None = None

    for line in log.splitlines():
        if "silencedetect" not in line:
            continue
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            current_start = max(0.0, float(m_start.group(1)))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end:
            rel_end = min(win_dur, max(0.0, float(m_end.group(1))))
            rel_start = 0.0 if current_start is None else current_start
            current_start = None
            if rel_end > rel_start:
                pauses.append(PauseInterval(
                    win_start_sec + rel_start,
                    win_start_sec + rel_end,
                    source="silencedetect",
                ))

    # Handle silence extending all the way to the end of the window
    if current_start is not None and win_dur - current_start >= min_dur_sec:
        pauses.append(PauseInterval(
            win_start_sec + current_start,
            win_end_sec,
            source="silencedetect",
        ))
    return pauses


def detect_audio_pauses(video_path: Path, win_start_sec: float, win_end_sec: float) -> list[PauseInterval]:
    """Detects silent speech pauses in `[win_start_sec, win_end_sec]` with adaptive noise fallback."""
    passes = [
        (settings.SPLIT_SILENCE_NOISE_DB, settings.SPLIT_SILENCE_MIN_DURATION_SEC),
        (max(-30.0, settings.SPLIT_SILENCE_NOISE_DB + 5.0), 0.25),
        (-24.0, 0.20),
    ]
    for noise_db, min_dur in passes:
        pauses = _run_silencedetect_pass(video_path, win_start_sec, win_end_sec, noise_db, min_dur)
        if pauses:
            return pauses
    return []


def detect_window_keyframes(video_path: Path, win_start_sec: float, win_end_sec: float) -> list[float]:
    """Lists video keyframe timestamps (seconds) inside `[win_start_sec, win_end_sec]`."""
    win_dur = max(0.1, win_end_sec - win_start_sec)
    cmd = [
        FFMPEG_EXE,
        "-hide_banner",
        "-skip_frame", "nokey",
        "-ss", f"{win_start_sec:.3f}",
        "-t", f"{win_dur:.3f}",
        "-i", str(video_path),
        "-an",
        "-vf", "showinfo",
        "-f", "null",
        "-",
    ]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    log = result.stderr.decode("utf-8", errors="replace")

    keyframes: list[float] = []
    for line in log.splitlines():
        if "Parsed_showinfo" not in line:
            continue
        match = _PTS_TIME_RE.search(line)
        if match:
            ts = win_start_sec + float(match.group(1))
            if win_start_sec <= ts <= win_end_sec:
                keyframes.append(ts)
    return sorted(set(round(ts, 4) for ts in keyframes))


def choose_pause_cut(
    pauses: list[PauseInterval],
    keyframes: list[float],
    target_sec: float,
    window_half_sec: float,
) -> tuple[float, float, PauseInterval | None]:
    """
    Chooses the optimal cut timestamp and FFmpeg `-segment_times` trigger argument.

    Returns `(expected_cut_sec, segment_time_arg_sec, chosen_pause)`.
    When keyframes are available, picks a keyframe sitting inside a silent pause and sets
    `segment_time_arg_sec` slightly before that keyframe (strictly after the previous keyframe)
    so `-c copy` cuts right inside the silence without snapping forward into speech.
    """
    span = max(1.0, window_half_sec)

    if not pauses:
        if keyframes:
            kf = min(keyframes, key=lambda k: abs(k - target_sec))
            idx = keyframes.index(kf)
            prev_kf = keyframes[idx - 1] if idx > 0 else kf - 1.0
            trigger = max(prev_kf + 0.002, kf - 0.005)
            return kf, trigger, None
        return target_sec, target_sec, None

    def pause_score(p: PauseInterval, point_sec: float) -> float:
        # Reward natural sentence/topic pauses (capped at 2.5s) and closeness to target_sec
        length_bonus = min(p.duration_sec, 2.5)
        margin_bonus = min(point_sec - p.start_sec, p.end_sec - point_sec, 1.0) * 0.5
        dist_penalty = 0.25 * (abs(point_sec - target_sec) / span)
        return length_bonus + margin_bonus - dist_penalty

    if keyframes:
        # 1. Prefer keyframes that fall strictly inside a detected silent pause
        inside_candidates: list[tuple[float, float, float, PauseInterval]] = []
        for idx, kf in enumerate(keyframes):
            prev_kf = keyframes[idx - 1] if idx > 0 else kf - 1.0
            trigger = max(prev_kf + 0.002, kf - 0.005)
            for p in pauses:
                if p.start_sec <= kf <= p.end_sec:
                    inside_candidates.append((pause_score(p, kf), kf, trigger, p))

        if inside_candidates:
            _, best_kf, best_trigger, best_pause = max(inside_candidates, key=lambda c: c[0])
            return best_kf, best_trigger, best_pause

        # 2. Long-GOP fallback: pick the keyframe closest to any silent pause boundary
        nearest_candidates: list[tuple[float, float, float, PauseInterval]] = []
        for idx, kf in enumerate(keyframes):
            prev_kf = keyframes[idx - 1] if idx > 0 else kf - 1.0
            trigger = max(prev_kf + 0.002, kf - 0.005)
            for p in pauses:
                dist_to_pause = max(p.start_sec - kf, kf - p.end_sec, 0.0)
                score = min(p.duration_sec, 2.0) - dist_to_pause * 2.0 - 0.2 * (abs(kf - target_sec) / span)
                nearest_candidates.append((score, kf, trigger, p))

        _, best_kf, best_trigger, best_pause = max(nearest_candidates, key=lambda c: c[0])
        return best_kf, best_trigger, best_pause

    best_pause = max(pauses, key=lambda p: pause_score(p, p.midpoint_sec))
    mid = best_pause.midpoint_sec
    return mid, mid, best_pause


# ==========================================
# 2. MATCHING SRT SPLITTER
# ==========================================
def _split_matching_srt(source_srt: Path, part_videos: list[Path]) -> list[Path]:
    """Slices `source_srt` into time-shifted `<part_stem>.srt` files aligned to each split clip."""
    blocks = parse_srt_blocks(source_srt)
    if not blocks:
        return []

    written: list[Path] = []
    cursor_ms = 0
    for part_video in part_videos:
        dur_ms = probe_video(part_video).duration_ms
        end_ms = cursor_ms + dur_ms
        part_blocks: list[SubtitleBlock] = []

        for b in blocks:
            mid_ms = (b.start_ms + b.end_ms) // 2
            if cursor_ms <= mid_ms < end_ms or (part_video == part_videos[-1] and mid_ms >= cursor_ms):
                shifted_start = max(0, b.start_ms - cursor_ms)
                shifted_end = max(shifted_start + 50, min(dur_ms, b.end_ms - cursor_ms))
                part_blocks.append(SubtitleBlock(
                    index=len(part_blocks) + 1,
                    start_ms=shifted_start,
                    end_ms=shifted_end,
                    text=b.text,
                ))

        if part_blocks:
            out_srt = part_video.with_suffix(".srt")
            write_srt(part_blocks, out_srt)
            written.append(out_srt)
        cursor_ms = end_ms
    return written


# ==========================================
# 3. PUBLIC SPLIT & MERGE API
# ==========================================
def split_long_video(
    video_path: Path,
    output_dir: Path | None = None,
    target_minutes: float | None = None,
    window_minutes: float | None = None,
    min_tail_minutes: float | None = None,
    part_prefix: str | None = None,
) -> list[Path]:
    """
    Splits `video_path` into lossless ~30-minute clips (`part_01.mp4`, `part_02.mp4`, ...)
    inside `output_dir` (defaults to `settings.INPUT_DIR`) at natural silent speech pauses.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video '{video_path}' not found.")

    output_dir = Path(output_dir) if output_dir else settings.INPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    target_sec = (target_minutes if target_minutes is not None else settings.SPLIT_TARGET_MINUTES) * 60.0
    window_sec = (window_minutes if window_minutes is not None else settings.SPLIT_SEARCH_WINDOW_MINUTES) * 60.0
    min_tail_sec = (min_tail_minutes if min_tail_minutes is not None else settings.SPLIT_MIN_TAIL_MINUTES) * 60.0
    prefix = part_prefix or settings.SPLIT_PART_PREFIX

    info = probe_video(video_path)
    total_sec = info.duration_ms / 1000.0
    print(f"[SPLIT] Inspecting '{video_path.name}' (Duration: {_format_hms(total_sec)} / "
          f"{total_sec / 60:.1f} min)...")

    if total_sec <= target_sec + min_tail_sec:
        print(f"[INFO] Video is {total_sec / 60:.1f} min (<= {(target_sec + min_tail_sec) / 60:.1f} min threshold). "
              "No splitting needed — run Mode [1] directly.")
        return [video_path]

    # Check for a matching English SRT file to assist pause detection
    matching_srt = video_path.with_suffix(".srt")
    if not matching_srt.exists():
        alt_srt = settings.INPUT_DIR / f"{video_path.stem}.srt"
        if alt_srt.exists():
            matching_srt = alt_srt
    srt_blocks = parse_srt_blocks(matching_srt) if matching_srt.exists() else []
    if srt_blocks:
        print(f"   [INFO] Found matching SRT '{matching_srt.name}' ({len(srt_blocks)} blocks) for pause analysis.")
    else:
        print("   [INFO] Using FFmpeg audio silencedetect to locate natural speech pauses.")

    # Locate optimal silence-aligned cut timestamps around every ~30-minute mark
    segment_triggers: list[float] = []
    prev_cut_sec = 0.0
    cut_num = 1

    while total_sec - prev_cut_sec > target_sec + min_tail_sec:
        ideal_sec = prev_cut_sec + target_sec
        win_start = max(prev_cut_sec + 60.0, ideal_sec - window_sec)
        win_end = min(total_sec - min_tail_sec, ideal_sec + window_sec)
        if win_end <= win_start:
            win_start = max(prev_cut_sec + 1.0, ideal_sec - min(window_sec, target_sec * 0.25))
            win_end = min(total_sec - 1.0, ideal_sec + min(window_sec, target_sec * 0.25))

        print(f"   [SEARCH] Cut #{cut_num}: scanning window {_format_hms(win_start)} - {_format_hms(win_end)} "
              f"(target {_format_hms(ideal_sec)})...")

        pauses = find_srt_pauses(srt_blocks, win_start, win_end)
        if not pauses and info.has_audio:
            pauses = detect_audio_pauses(video_path, win_start, win_end)

        keyframes = detect_window_keyframes(video_path, win_start, win_end)
        cut_sec, trigger_sec, chosen_pause = choose_pause_cut(pauses, keyframes, ideal_sec, window_sec)

        if chosen_pause is not None:
            print(f"   [OK] Cut #{cut_num} at {_format_hms(cut_sec)} ({cut_sec:.2f}s) "
                  f"inside {chosen_pause.duration_sec:.2f}s {chosen_pause.source} pause")
        else:
            print(f"   [WARN] Cut #{cut_num}: no silent pause detected in window; cutting at keyframe "
                  f"{_format_hms(cut_sec)} ({cut_sec:.2f}s)")

        segment_triggers.append(trigger_sec)
        prev_cut_sec = cut_sec
        cut_num += 1

    # Remove stale part_XX.mp4 files from previous split runs so part numbering is clean
    ext = video_path.suffix.lower() or ".mp4"
    stale_parts = sorted(output_dir.glob(f"{prefix}_[0-9]*{ext}"), key=_natural_sort_key)
    for stale in stale_parts:
        if stale.resolve() != video_path.resolve():
            stale.unlink(missing_ok=True)

    pattern = output_dir / f"{prefix}_%02d{ext}"
    times_arg = ",".join(f"{t:.4f}" for t in segment_triggers)
    expected_parts = len(segment_triggers) + 1
    print(f"[PROCESSING] Splitting losslessly (-c copy) into {expected_parts} clips in '{output_dir}'...")

    run_ffmpeg([
        "-i", str(video_path),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-c", "copy",
        "-f", "segment",
        "-segment_times", times_arg,
        "-segment_start_number", "1",
        "-reset_timestamps", "1",
        str(pattern),
    ])

    created = sorted(output_dir.glob(f"{prefix}_[0-9]*{ext}"), key=_natural_sort_key)
    created = [p for p in created if p.resolve() != video_path.resolve()]
    if not created:
        raise RuntimeError("FFmpeg segment muxer completed without producing clip files.")

    print(f"[SUCCESS] Created {len(created)} clips in '{output_dir}':")
    for clip in created:
        clip_dur = probe_video(clip).duration_ms / 1000.0
        print(f"   -> {clip.name} ({_format_hms(clip_dur)} / {clip_dur / 60:.2f} min)")

    if srt_blocks:
        split_srts = _split_matching_srt(matching_srt, created)
        if split_srts:
            print(f"   [INFO] Also split matching SRT into {len(split_srts)} aligned subtitle files.")

    return created


def is_split_part_video(video_path: Path) -> bool:
    """Returns True if `video_path` is a split part clip such as `part_01.mp4`."""
    return bool(_PART_DUBBED_RE.match(video_path.stem))


def find_dubbed_clips(output_dir: Path | None = None) -> list[Path]:
    """
    Finds dubbed `.mp4` clips in `output_dir` ready to be merged, sorted in natural part order.
    """
    output_dir = Path(output_dir) if output_dir else settings.OUTPUT_DIR
    if not output_dir.exists():
        return []

    excluded = {settings.MERGED_VIDEO_NAME.lower()}
    all_mp4s = [
        p for p in output_dir.glob("*.mp4")
        if p.is_file() and p.name.lower() not in excluded
    ]
    # If part_XX dubbed clips exist, exclude standalone single-run `final_khmer_video.mp4`
    part_clips = [p for p in all_mp4s if is_split_part_video(p)]
    if len(part_clips) >= 2:
        return sorted(part_clips, key=_natural_sort_key)

    candidates = [p for p in all_mp4s if p.name.lower() != settings.FINAL_VIDEO_NAME.lower()] or all_mp4s
    return sorted(candidates, key=_natural_sort_key)


def merge_dubbed_clips(
    clip_paths: list[Path] | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Losslessly concatenates dubbed `.mp4` clips into `output/merged_final_video.mp4` using `-c copy`.
    """
    clips = [Path(p) for p in clip_paths] if clip_paths is not None else find_dubbed_clips()
    if len(clips) < 2:
        raise ValueError(
            f"Need at least 2 dubbed MP4 clips in '{settings.OUTPUT_DIR}' to merge "
            f"(found {len(clips)}). Dub each split part first (e.g., part_01_khmer.mp4, part_02_khmer.mp4)."
        )

    output_path = Path(output_path) if output_path else settings.OUTPUT_DIR / settings.MERGED_VIDEO_NAME
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[MERGE] Preparing lossless concatenation of {len(clips)} dubbed clips:")
    total_ms = 0
    for idx, clip in enumerate(clips, 1):
        if not clip.exists():
            raise FileNotFoundError(f"Clip '{clip}' not found.")
        dur_ms = probe_video(clip).duration_ms
        total_ms += dur_ms
        print(f"   [{idx}] {clip.name} ({_format_hms(dur_ms / 1000.0)})")

    settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    concat_list = settings.TEMP_DIR / "merge_dubbed_clips.txt"
    concat_list.write_text(
        "".join(f"file '{c.resolve().as_posix()}'\n" for c in clips),
        encoding="utf-8",
    )

    try:
        print(f"[PROCESSING] Merging into '{output_path.name}' (-c copy)...")
        run_ffmpeg([
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_path),
        ])
    finally:
        concat_list.unlink(missing_ok=True)

    merged_sec = probe_video(output_path).duration_ms / 1000.0
    print(f"[SUCCESS] Merged full-length video saved to '{output_path}' "
          f"({_format_hms(merged_sec)} / {merged_sec / 60:.2f} min).")
    return output_path
