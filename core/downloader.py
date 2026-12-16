"""
Utility: Download YouTube videos directly into `input/` using `yt-dlp`.

Uses GenSlator's bundled FFmpeg (`core.utils.FFMPEG_EXE`) so video and audio streams
merge cleanly into `.mp4` without requiring a system FFmpeg installation.
"""

import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from config import settings

_ALLOWED_SCHEMES = {"http", "https"}


def _get_ffmpeg_location() -> str | None:
    """Returns bundled FFmpeg if `imageio_ffmpeg` is installed, otherwise system `ffmpeg`."""
    try:
        from core.utils import FFMPEG_EXE
        return FFMPEG_EXE
    except ImportError:
        return shutil.which("ffmpeg")


def validate_url(url: str) -> str:
    """Validates and normalizes a video URL (including Douyin `modal_id` links)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(f"Invalid URL: '{url}'. Please provide a full http(s):// link.")
    if "douyin.com" in parsed.netloc.lower():
        modal_ids = parse_qs(parsed.query).get("modal_id")
        if modal_ids and modal_ids[0].isdigit():
            return f"https://www.douyin.com/video/{modal_ids[0]}"
    if "rednote.com" in parsed.netloc.lower():
        return parsed._replace(netloc="www.xiaohongshu.com").geturl()
    return cleaned


def sanitize_filename(name: str) -> str:
    """Removes filesystem-unsafe characters from a video title."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "youtube_video"


def _download_with_python_api(url: str, output_dir: Path, download_subs: bool) -> Path:
    import yt_dlp  # type: ignore[import-not-found]

    downloaded_path: list[Path] = []

    def _postprocessor_hook(d: dict) -> None:
        if d.get("status") == "finished":
            fp = d.get("info_dict", {}).get("filepath")
            if fp:
                downloaded_path.append(Path(fp))

    ffmpeg_loc = _get_ffmpeg_location()
    fmt = (
        "bv*[ext=mp4][vcodec^=avc]+ba[ext=m4a]/bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
        if ffmpeg_loc
        else "b[ext=mp4][vcodec^=avc]/b[ext=mp4]/b"
    )
    ydl_opts: dict = {
        "format": fmt,
        "outtmpl": str(output_dir / "%(title)s.%(ext)s"),
        "restrictfilenames": False,
        "noplaylist": True,
        "postprocessor_hooks": [_postprocessor_hook],
    }
    if ffmpeg_loc:
        ydl_opts["ffmpeg_location"] = ffmpeg_loc
        ydl_opts["merge_output_format"] = "mp4"
    browser = getattr(settings, "YTDLP_COOKIES_FROM_BROWSER", "").strip()
    if browser:
        ydl_opts["cookiesfrombrowser"] = (browser,)
    if download_subs:
        ydl_opts.update({
            "writesubtitles": True,
            "subtitleslangs": ["en"],
            "subtitlesformat": "srt",
            "postprocessors": [{"key": "FFmpegSubtitlesConvertor", "format": "srt"}],
        })

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if downloaded_path and downloaded_path[-1].exists():
            return downloaded_path[-1]
        expected = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
        if expected.exists():
            return expected

    raise RuntimeError("yt-dlp finished without producing an output video file.")


def _download_with_cli(url: str, output_dir: Path, download_subs: bool) -> Path:
    yt_dlp_exe = shutil.which("yt-dlp")
    if not yt_dlp_exe:
        raise RuntimeError(
            "yt-dlp is not installed. Install it with: pip install yt-dlp"
        )

    before = set(output_dir.glob("*.mp4"))
    ffmpeg_loc = _get_ffmpeg_location()
    fmt = (
        "bv*[ext=mp4][vcodec^=avc]+ba[ext=m4a]/bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
        if ffmpeg_loc
        else "b[ext=mp4][vcodec^=avc]/b[ext=mp4]/b"
    )
    cmd = [
        yt_dlp_exe,
        "-f", fmt,
        "--no-playlist",
        "-o", str(output_dir / "%(title)s.%(ext)s"),
    ]
    if ffmpeg_loc:
        cmd.extend(["--merge-output-format", "mp4", "--ffmpeg-location", ffmpeg_loc])
    browser = getattr(settings, "YTDLP_COOKIES_FROM_BROWSER", "").strip()
    if browser:
        cmd.extend(["--cookies-from-browser", browser])
    if download_subs:
        cmd.extend(["--write-sub", "--sub-lang", "en", "--convert-subs", "srt"])
    cmd.append(url)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed with exit code {result.returncode}.")

    after = sorted(
        set(output_dir.glob("*.mp4")) - before,
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if after:
        return after[0]

    # File may already have existed before the download
    existing = sorted(output_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if existing:
        return existing[0]
    raise RuntimeError("yt-dlp finished without producing an output MP4 file.")


def download_youtube_video(
    url: str,
    output_dir: Path | None = None,
    download_subs: bool = False,
) -> Path:
    """
    Downloads a YouTube video as `.mp4` into `output_dir` (defaults to `settings.INPUT_DIR`).

    Returns the downloaded `.mp4` path.
    """
    valid_url = validate_url(url)
    target_dir = Path(output_dir) if output_dir else settings.INPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[DOWNLOAD] Fetching video from '{valid_url}' into '{target_dir}'...")
    try:
        video_path = _download_with_python_api(valid_url, target_dir, download_subs)
    except ImportError:
        video_path = _download_with_cli(valid_url, target_dir, download_subs)

    print(f"[SUCCESS] Video downloaded to '{video_path}'.")
    return video_path
