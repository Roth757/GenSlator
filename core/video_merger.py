"""
Step 4: Zero-drift audio-visual synchronization.

The original video is cut into spoken-block segments and silent-gap segments.
Spoken segments are slowed down (setpts) whenever the Khmer clip is longer than the
original slot, so visuals always match the speech. Gap segments stay at 1.0x.

Drift prevention:
    Every segment boundary is computed on a cumulative timeline and rounded to an
    exact video frame. The audio track is then built sample-accurately from those same
    frame boundaries, so rounding error never accumulates (max error < 1 frame).
"""

import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from pydub import AudioSegment

from config import settings
from core.tts_engine import SAMPLE_WIDTH, load_clip, load_manifest, segment_from_pcm
from core.utils import SubtitleBlock, VideoInfo, atempo_chain, parse_srt_blocks, probe_video, run_ffmpeg, write_srt


@dataclass
class Segment:
    """One piece of the output timeline."""
    position: int
    kind: str                 # "speech" or "gap"
    src_start_ms: float
    src_end_ms: float
    target_ms: float
    clip_path: str | None = None
    block_index: int | None = None
    frame_start: int = 0
    frames: int = 0

    @property
    def src_ms(self) -> float:
        return self.src_end_ms - self.src_start_ms


class EncoderFailure(RuntimeError):
    """Raised when the active video encoder cannot encode a segment."""


# ==========================================
# 1. TIMELINE
# ==========================================
def build_timeline(blocks: list[dict], info: VideoInfo) -> list[Segment]:
    """Builds ordered speech/gap segments and assigns exact frame boundaries."""
    video_end = float(info.duration_ms)
    min_ms = settings.MIN_SEGMENT_MS
    segments: list[Segment] = []
    cursor = 0.0

    def add(kind: str, start: float, end: float, target: float,
            clip: str | None = None, block_index: int | None = None) -> None:
        segments.append(Segment(len(segments), kind, start, end, target, clip, block_index))

    for b in blocks:
        start = min(max(float(b["orig_start_ms"]), cursor), video_end)
        end = min(max(float(b["orig_end_ms"]), start), video_end)
        audio_ms = float(b.get("actual_audio_ms") or 0)
        clip = b.get("clip_path") if audio_ms > 0 else None
        blk_idx = int(b["index"]) if b.get("index") is not None else None

        if start - cursor >= min_ms:
            add("gap", cursor, start, start - cursor)
        elif segments and start > cursor and abs(segments[-1].src_end_ms - cursor) < 1e-6:
            # Absorb tiny gaps into the previous segment's source range
            prev = segments[-1]
            prev.target_ms *= (start - prev.src_start_ms) / max(prev.src_ms, 1.0)
            prev.src_end_ms = start

        slot = end - start
        if slot < min_ms:
            if not clip:
                cursor = max(cursor, end)
                continue
            # Block is (almost) fully overlapped or past the end: borrow a short source window
            src_start = max(0.0, min(start, video_end - min_ms))
            add("speech", src_start, src_start + min_ms, max(audio_ms, min_ms), clip, blk_idx)
            cursor = max(cursor, end)
            continue

        add("speech", start, end, max(slot, audio_ms), clip, blk_idx)
        cursor = end

    if video_end - cursor >= min_ms:
        add("gap", cursor, video_end, video_end - cursor)

    # Assign frame-exact boundaries on the cumulative output timeline
    fps = info.fps
    cumulative_ms = 0.0
    frame_cursor = 0
    for seg in segments:
        cumulative_ms += seg.target_ms
        frame_end = int(round(Fraction(cumulative_ms) * fps / 1000))
        seg.frame_start = frame_cursor
        seg.frames = max(0, frame_end - frame_cursor)
        frame_cursor = frame_end

    return [s for s in segments if s.frames > 0]


def _is_unstretched(seg: Segment, tolerance_ms: float = 20.0) -> bool:
    return abs(seg.target_ms - seg.src_ms) <= tolerance_ms


def _coalesce_encode_runs(segments: list[Segment]) -> list[Segment]:
    """
    Merges adjacent contiguous unstretched segments into single FFmpeg encode runs.

    Drastically cuts FFmpeg process spawns and video seeks while keeping exact total frame
    counts identical to `segments` (preserving zero-drift audio/subtitle sync).
    """
    if len(segments) < 2:
        return list(segments)

    runs: list[Segment] = []
    for seg in segments:
        if (
            runs
            and _is_unstretched(runs[-1])
            and _is_unstretched(seg)
            and abs(seg.src_start_ms - runs[-1].src_end_ms) <= 1.0
        ):
            prev = runs[-1]
            prev.src_end_ms = seg.src_end_ms
            prev.target_ms += seg.target_ms
            prev.frames += seg.frames
        else:
            runs.append(Segment(
                position=len(runs),
                kind=seg.kind,
                src_start_ms=seg.src_start_ms,
                src_end_ms=seg.src_end_ms,
                target_ms=seg.target_ms,
                clip_path=seg.clip_path,
                block_index=seg.block_index,
                frame_start=seg.frame_start,
                frames=seg.frames,
            ))
    return runs


# ==========================================
# 2. VIDEO ENCODING
# ==========================================
def _encoder_args(use_gpu: bool) -> list[str]:
    if use_gpu:
        if settings.VIDEO_CODEC_GPU == "h264_videotoolbox":
            return [
                "-c:v", settings.VIDEO_CODEC_GPU,
                "-q:v", str(settings.VIDEOTOOLBOX_QUALITY),
                "-profile:v", "high",
            ]
        return ["-c:v", settings.VIDEO_CODEC_GPU, "-preset", settings.NVENC_PRESET,
                "-rc", "vbr", "-cq", str(settings.NVENC_CQ), "-b:v", "0", "-profile:v", "high"]
    return ["-c:v", settings.VIDEO_CODEC_CPU, "-preset", settings.X264_PRESET,
            "-crf", str(settings.X264_CRF), "-profile:v", "high"]


def hw_encoder_available() -> bool:
    """Runs a tiny test encode to verify hardware video encoding works (VideoToolbox / NVENC)."""
    try:
        run_ffmpeg(["-f", "lavfi", "-i", "color=black:s=256x256:d=0.2",
                    "-pix_fmt", "yuv420p", *_encoder_args(True), "-f", "null", "-"])
        return True
    except RuntimeError:
        return False


# Backwards-compatible alias
nvenc_available = hw_encoder_available


def _track_timescale(fps: Fraction) -> int:
    timescale = fps.numerator
    while timescale < 10000:
        timescale *= 2
    return timescale


def _encode_segment(video: Path, seg: Segment, out_path: Path, fps: Fraction, use_gpu: bool) -> None:
    exact_target_s = Fraction(seg.frames) / fps
    factor = float(exact_target_s * 1000 / Fraction(max(seg.src_ms, 1.0)))
    vf = ",".join([
        f"setpts={factor:.6f}*(PTS-STARTPTS)",
        f"fps={fps.numerator}/{fps.denominator}",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "format=yuv420p",
        "tpad=stop_mode=clone:stop_duration=5",
    ])
    args = [
        "-ss", f"{seg.src_start_ms / 1000:.3f}",
        "-t", f"{seg.src_ms / 1000:.3f}",
        "-i", str(video),
        "-an", "-sn", "-dn",
        "-filter:v", vf,
        "-frames:v", str(seg.frames),
        *_encoder_args(use_gpu),
        "-video_track_timescale", str(_track_timescale(fps)),
        str(out_path),
    ]
    last_error = None
    for _ in range(2):
        try:
            run_ffmpeg(args)
            return
        except RuntimeError as e:
            last_error = e
    raise EncoderFailure(f"Segment {seg.position} failed: {last_error}")


def encode_segments(video: Path, segments: list[Segment], seg_dir: Path, fps: Fraction,
                    use_gpu: bool) -> list[Path]:
    seg_dir.mkdir(parents=True, exist_ok=True)
    paths = [seg_dir / f"seg_{s.position:05d}.mp4" for s in segments]
    total = len(segments)
    done = 0
    workers = settings.VIDEO_ENCODE_WORKERS if use_gpu else max(1, settings.VIDEO_ENCODE_WORKERS - 1)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_encode_segment, video, s, p, fps, use_gpu): s
                   for s, p in zip(segments, paths)}
        for future in as_completed(futures):
            future.result()  # Propagates EncoderFailure
            done += 1
            print(f"\r   [PROCESSING] Encoded {done}/{total} video segments", end="", flush=True)
    print()
    return paths


# ==========================================
# 3. AUDIO TRACK
# ==========================================
def _fit_pcm(data: bytes, n_samples: int) -> bytes:
    frame_bytes = SAMPLE_WIDTH * settings.AUDIO_CHANNELS
    needed = n_samples * frame_bytes
    data = data[:needed]
    return data + b"\x00" * (needed - len(data))


def _read_clip_pcm(path: str | Path) -> bytes:
    """Reads pre-normalized WAV PCM bytes directly via stdlib `wave` (falls back to pydub)."""
    try:
        with wave.open(str(path), "rb") as wf:
            if (
                wf.getframerate() == settings.AUDIO_SAMPLE_RATE
                and wf.getnchannels() == settings.AUDIO_CHANNELS
                and wf.getsampwidth() == SAMPLE_WIDTH
            ):
                return wf.readframes(wf.getnframes())
    except (OSError, wave.Error):
        pass
    return load_clip(path).raw_data


def _original_audio(video: Path, seg: Segment, factor: float, n_samples: int) -> AudioSegment | None:
    """Extracts the original audio for a segment, time-stretched to match and volume-reduced."""
    filters = [f"volume={settings.KEEP_ORIGINAL_BG_VOLUME}"]
    if abs(factor - 1.0) > 1e-4:
        filters.insert(0, atempo_chain(1.0 / factor))
    try:
        result = run_ffmpeg([
            "-ss", f"{seg.src_start_ms / 1000:.3f}", "-t", f"{seg.src_ms / 1000:.3f}",
            "-i", str(video), "-vn", "-af", ",".join(filters),
            "-ar", str(settings.AUDIO_SAMPLE_RATE), "-ac", str(settings.AUDIO_CHANNELS),
            "-f", "s16le", "-",
        ], capture_stdout=True)
    except RuntimeError:
        return None
    return segment_from_pcm(_fit_pcm(result.stdout, n_samples))


def build_audio_track(video: Path, segments: list[Segment], info: VideoInfo, out_wav: Path) -> None:
    """Writes the full dubbed WAV track aligned sample-accurately to the frame timeline."""
    sr = settings.AUDIO_SAMPLE_RATE
    fps = info.fps
    use_bg = settings.KEEP_ORIGINAL_BG_VOLUME > 0 and info.has_audio

    with wave.open(str(out_wav), "wb") as wav:
        wav.setnchannels(settings.AUDIO_CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(sr)

        for seg in segments:
            sample_start = int(round(Fraction(seg.frame_start) * sr / fps))
            sample_end = int(round(Fraction(seg.frame_start + seg.frames) * sr / fps))
            n_samples = sample_end - sample_start

            if not use_bg:
                raw_pcm = _read_clip_pcm(seg.clip_path) if seg.clip_path else b""
                wav.writeframes(_fit_pcm(raw_pcm, n_samples))
                continue

            piece = segment_from_pcm(_fit_pcm(b"", n_samples))
            factor = float(Fraction(seg.frames) / fps * 1000 / Fraction(max(seg.src_ms, 1.0)))
            bg = _original_audio(video, seg, factor, n_samples)
            if bg is not None:
                piece = bg
            if seg.clip_path:
                piece = piece.overlay(load_clip(seg.clip_path), position=0)

            wav.writeframes(_fit_pcm(piece.raw_data, n_samples))


def _build_synced_subtitles(segments: list[Segment], fps: Fraction, khmer_srt: Path, out_srt: Path) -> Path | None:
    """Re-times `khmer_srt` onto the stretched output frame timeline so muxed subtitles stay zero-drift."""
    if not khmer_srt.exists():
        return None
    text_by_index = {b.index: b.text for b in parse_srt_blocks(khmer_srt)}
    synced: list[SubtitleBlock] = []
    for seg in segments:
        if seg.kind != "speech" or seg.block_index is None:
            continue
        text = text_by_index.get(seg.block_index, "").strip()
        if not text:
            continue
        start_ms = int(round(float(Fraction(seg.frame_start) * 1000 / fps)))
        end_ms = int(round(float(Fraction(seg.frame_start + seg.frames) * 1000 / fps)))
        if end_ms <= start_ms:
            continue
        synced.append(SubtitleBlock(index=len(synced) + 1, start_ms=start_ms, end_ms=end_ms, text=text))
    if not synced:
        return None
    write_srt(synced, out_srt)
    return out_srt


# ==========================================
# 4. PUBLIC API
# ==========================================
def merge_video(
    video_path: Path,
    manifest_path: Path,
    output_path: Path,
    work_dir: Path,
    khmer_srt: Path | None = None,
) -> Path:
    """Creates the final Khmer dubbed MP4 from the original video and the TTS manifest."""
    video_path, output_path, work_dir = Path(video_path), Path(output_path), Path(work_dir)
    print(f"[STEP 4] Synchronizing video '{video_path.name}' with Khmer audio...")

    info = probe_video(video_path)
    manifest = load_manifest(manifest_path)
    segments = build_timeline(manifest["blocks"], info)
    if not segments:
        raise RuntimeError("Timeline is empty: nothing to render.")

    total_frames = segments[-1].frame_start + segments[-1].frames
    out_seconds = float(Fraction(total_frames) / info.fps)
    stretched = sum(1 for s in segments if s.kind == "speech" and s.target_ms > s.src_ms + 1)
    encode_runs = _coalesce_encode_runs(segments)
    print(f"   [INFO] Source: {info.width}x{info.height} @ {float(info.fps):.3f} fps, "
          f"{info.duration_ms / 1000:.2f}s")
    print(f"   [INFO] Timeline: {len(segments)} segments ({stretched} stretched) -> "
          f"{len(encode_runs)} encode runs, output length {out_seconds:.2f}s")

    use_gpu = hw_encoder_available()
    print(f"   [INFO] Video encoder: {settings.VIDEO_CODEC_GPU if use_gpu else settings.VIDEO_CODEC_CPU}")

    seg_dir = work_dir / "segments"
    try:
        seg_paths = encode_segments(video_path, encode_runs, seg_dir, info.fps, use_gpu)
    except EncoderFailure as e:
        if not use_gpu:
            raise
        print(f"\n   [WARN] Hardware encoding ({settings.VIDEO_CODEC_GPU}) failed ({str(e)[:120]}). "
              f"Re-encoding with {settings.VIDEO_CODEC_CPU}...")
        for leftover in seg_dir.glob("seg_*.mp4"):
            leftover.unlink(missing_ok=True)
        seg_paths = encode_segments(video_path, encode_runs, seg_dir, info.fps, use_gpu=False)

    print("   [PROCESSING] Building sample-accurate Khmer audio track...")
    audio_wav = work_dir / "dubbed_track.wav"
    build_audio_track(video_path, segments, info, audio_wav)

    concat_list = work_dir / "segments.txt"
    concat_list.write_text(
        "".join(f"file '{p.resolve().as_posix()}'\n" for p in seg_paths), encoding="utf-8"
    )

    synced_srt: Path | None = None
    if khmer_srt and getattr(settings, "MUX_KHMER_SUBTITLES", True):
        synced_srt = _build_synced_subtitles(segments, info.fps, Path(khmer_srt), work_dir / "synced_khmer.srt")

    ffmpeg_args: list[str] = [
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio_wav),
    ]
    if synced_srt:
        ffmpeg_args.extend(["-i", str(synced_srt)])

    ffmpeg_args.extend(["-map", "0:v:0", "-map", "1:a:0"])
    if synced_srt:
        ffmpeg_args.extend([
            "-map", "2:s:0",
            "-c:s", "mov_text",
            "-metadata:s:s:0", "language=khm",
            "-metadata:s:s:0", "title=Khmer",
        ])

    ffmpeg_args.extend(["-c:v", "copy"])
    if getattr(settings, "AUDIO_LOUDNORM_ENABLED", True):
        target_i = getattr(settings, "AUDIO_LOUDNORM_TARGET_I", -16.0)
        target_tp = getattr(settings, "AUDIO_LOUDNORM_TARGET_TP", -1.5)
        target_lra = getattr(settings, "AUDIO_LOUDNORM_TARGET_LRA", 11.0)
        ffmpeg_args.extend(["-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"])

    ffmpeg_args.extend([
        "-c:a", settings.AUDIO_CODEC, "-b:a", settings.AUDIO_BITRATE,
        "-ar", str(settings.AUDIO_SAMPLE_RATE),
        "-movflags", "+faststart",
        str(output_path),
    ])

    print(f"   [PROCESSING] Concatenating segments into '{output_path.name}'...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(ffmpeg_args)
    if synced_srt:
        print("   [INFO] Embedded synced Khmer soft subtitle track (mov_text).")
    print(f"[SUCCESS] Final dubbed video saved to '{output_path}' ({out_seconds:.2f}s).")
    return output_path
