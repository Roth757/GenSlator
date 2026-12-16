"""
GenSlator - English to Khmer video dubbing pipeline.

Interactive usage:
    python main.py

Non-interactive usage:
    python main.py --mode 1 --file lesson.mp4
    python main.py --mode 1 --url "https://www.youtube.com/watch?v=..."
    python main.py --mode 2 --file lesson.srt
    python main.py --mode 3 --file lesson_kh.srt
    python main.py --mode 4 --file lesson_kh.srt
    python main.py --mode 5 --file long_course.mp4
    python main.py --mode 6
    python main.py --mode 8 --url "https://www.youtube.com/watch?v=..."
"""

import argparse
import asyncio
import shutil
import sys
import time
from pathlib import Path

from config import settings

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}

MODES = {
    "1": "Full Pipeline (MP4 -> SRT -> Khmer SRT -> Synced Khmer Dubbed MP4)",
    "2": "Translate Only (English SRT -> Khmer SRT)",
    "3": "Podcast Audio Only (Khmer SRT -> Continuous MP3)",
    "4": "Dubbed Audio Only (Khmer SRT -> Synced MP3)",
    "5": "Smart Split Long Video (~30-min clips at speech pauses)",
    "6": "Merge Dubbed Clips into One Video",
    "7": "List Available Gemini Models",
    "8": "Download Video from YouTube URL",
}


# ==========================================
# FILE DISCOVERY
# ==========================================
def ensure_directories() -> None:
    for folder in (settings.INPUT_DIR, settings.OUTPUT_DIR, settings.TEMP_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def is_khmer_srt(path: Path) -> bool:
    return path.name.lower().endswith(settings.KHMER_SRT_SUFFIX)


def find_videos(exclude_parts: bool = False) -> list[Path]:
    from core.video_splitter import is_split_part_video

    videos = sorted(p for p in settings.INPUT_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if exclude_parts:
        non_parts = [p for p in videos if not is_split_part_video(p)]
        if non_parts:
            return non_parts
    return videos


def find_english_srts() -> list[Path]:
    return sorted(p for p in settings.INPUT_DIR.glob("*.srt") if not is_khmer_srt(p))


def find_khmer_srts() -> list[Path]:
    candidates = list(settings.OUTPUT_DIR.glob("*.srt")) + [p for p in settings.INPUT_DIR.glob("*.srt") if is_khmer_srt(p)]
    return sorted(set(candidates), key=lambda p: (p.parent.name, p.name))


def resolve_file(name: str, search_dirs: list[Path]) -> Path:
    path = Path(name)
    if path.exists():
        return path.resolve()
    for folder in search_dirs:
        if (folder / name).exists():
            return (folder / name).resolve()
    raise FileNotFoundError(f"File '{name}' not found in {', '.join(str(d) for d in search_dirs)}.")


# ==========================================
# INTERACTIVE PROMPTS
# ==========================================
def _prompt(message: str) -> str:
    return input(message).strip().lstrip("\ufeff")


def choose_file(files: list[Path], description: str) -> Path | None:
    if not files:
        print(f"[ERROR] No {description} found. Please place files in '{settings.INPUT_DIR}'.")
        return None
    print(f"\nAvailable {description}:")
    for i, path in enumerate(files, 1):
        rel = path.relative_to(settings.BASE_DIR) if path.is_relative_to(settings.BASE_DIR) else path
        print(f"  [{i}] {rel}")
    while True:
        choice = _prompt(f"Select a file [1-{len(files)}] (or 0 to cancel): ")
        if choice == "0":
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            return files[int(choice) - 1]
        print("[WARN] Invalid selection, please try again.")


def confirm(question: str, default: bool = True, interactive: bool = True) -> bool:
    if not interactive:
        return default
    suffix = "[Y/n]" if default else "[y/N]"
    answer = _prompt(f"{question} {suffix}: ").lower()
    return default if not answer else answer in ("y", "yes")


def cleanup(work_dir: Path) -> None:
    if settings.AUTO_CLEAN_TEMP:
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"[INFO] Temporary files cleaned up ('{work_dir.name}').")


def work_dir_for(path: Path) -> Path:
    return settings.TEMP_DIR / path.stem


# ==========================================
# PIPELINE MODES
# ==========================================
def get_khmer_srt(english_srt: Path, interactive: bool) -> Path:
    """Translates the English SRT unless a finished Khmer SRT already exists and the user reuses it."""
    from core import translator

    khmer_srt = settings.OUTPUT_DIR / f"{english_srt.stem}{settings.KHMER_SRT_SUFFIX}"
    in_progress = (settings.TEMP_DIR / f"{khmer_srt.stem}_translation_progress.json").exists()
    if khmer_srt.exists() and not in_progress:
        if confirm(f"[INFO] '{khmer_srt.name}' already exists. Reuse it instead of translating again?",
                   default=True, interactive=interactive):
            print(f"[STEP 2] Reusing existing Khmer SRT '{khmer_srt.name}'.")
            return khmer_srt
    return translator.translate_srt(english_srt, khmer_srt)


def run_full_pipeline(video: Path, interactive: bool) -> None:
    from core import transcriber, tts_engine, video_merger, video_splitter

    english_srt = transcriber.transcribe(video, settings.INPUT_DIR / f"{video.stem}.srt")
    khmer_srt = get_khmer_srt(english_srt, interactive)

    work_dir = work_dir_for(video)
    manifest = asyncio.run(tts_engine.generate_clips(khmer_srt, work_dir))

    # Preserve distinct output filenames for split clips (part_01_khmer.mp4, part_02_khmer.mp4, ...)
    if video_splitter.is_split_part_video(video):
        out_video = settings.OUTPUT_DIR / f"{video.stem}_khmer.mp4"
    else:
        out_video = settings.OUTPUT_DIR / settings.FINAL_VIDEO_NAME

    video_merger.merge_video(video, manifest, out_video, work_dir, khmer_srt=khmer_srt)
    cleanup(work_dir)


def run_translate_only(english_srt: Path, interactive: bool) -> None:
    get_khmer_srt(english_srt, interactive)


def run_podcast_only(khmer_srt: Path) -> None:
    from core import tts_engine

    work_dir = work_dir_for(khmer_srt)
    asyncio.run(tts_engine.generate_podcast(khmer_srt, settings.OUTPUT_DIR / settings.PODCAST_AUDIO_NAME, work_dir))
    cleanup(work_dir)


def run_dubbed_only(khmer_srt: Path) -> None:
    from core import tts_engine

    work_dir = work_dir_for(khmer_srt)
    asyncio.run(tts_engine.generate_dubbed_mp3(khmer_srt, settings.OUTPUT_DIR / settings.DUBBED_AUDIO_NAME, work_dir))
    cleanup(work_dir)


def run_smart_split(video: Path) -> None:
    from core import video_splitter

    video_splitter.split_long_video(video, output_dir=settings.INPUT_DIR)


def run_merge_clips(interactive: bool) -> None:
    from core import video_splitter

    clips = video_splitter.find_dubbed_clips(settings.OUTPUT_DIR)
    if len(clips) < 2:
        print(f"[ERROR] Found {len(clips)} dubbed MP4 clip(s) in '{settings.OUTPUT_DIR}'. "
              "At least 2 clips (e.g., part_01_khmer.mp4, part_02_khmer.mp4) are required to merge.")
        return

    print(f"\nFound {len(clips)} dubbed clips in '{settings.OUTPUT_DIR}':")
    for idx, clip in enumerate(clips, 1):
        print(f"  [{idx}] {clip.name}")
    if not confirm(f"Merge these {len(clips)} clips into '{settings.MERGED_VIDEO_NAME}'?",
                   default=True, interactive=interactive):
        print("[INFO] Merge cancelled.")
        return

    video_splitter.merge_dubbed_clips(clips, settings.OUTPUT_DIR / settings.MERGED_VIDEO_NAME)


def run_list_models() -> None:
    from core import translator

    print("\n=== Available Gemini Models ===")
    for name in translator.list_available_models():
        marker = "  (in fallback chain)" if name in settings.MODELS else ""
        print(f"  {name}{marker}")


def run_download_youtube(url: str | None, interactive: bool) -> Path | None:
    from core import downloader

    target_url = (url or "").strip()
    if not target_url:
        if not interactive:
            raise ValueError("Please provide a YouTube link with --url.")
        target_url = _prompt("Paste YouTube URL (or 0 to cancel): ")
        if not target_url or target_url == "0":
            return None

    download_subs = confirm("Also download English subtitles if available?", default=False, interactive=interactive)
    return downloader.download_youtube_video(target_url, output_dir=settings.INPUT_DIR, download_subs=download_subs)


def execute(mode: str, file_name: str | None, interactive: bool, url: str | None = None) -> None:
    started = time.time()
    if mode == "7":
        run_list_models()
        return

    if mode == "8":
        print(f"\n[INFO] Mode: {MODES[mode]}")
        downloaded = run_download_youtube(url, interactive)
        if downloaded and interactive and confirm(
            f"Run Full Pipeline on '{downloaded.name}' now?", default=True, interactive=True
        ):
            run_full_pipeline(downloaded, interactive=True)
        elapsed = time.time() - started
        print(f"\n[DONE] Finished in {int(elapsed // 60)}m {elapsed % 60:.1f}s.")
        return

    if mode == "6":
        print(f"\n[INFO] Mode: {MODES[mode]}")
        run_merge_clips(interactive)
        elapsed = time.time() - started
        print(f"\n[DONE] Finished in {int(elapsed // 60)}m {elapsed % 60:.1f}s.")
        return

    if mode == "1":
        if url:
            source = run_download_youtube(url, interactive=False)
        else:
            source = resolve_file(file_name, [settings.INPUT_DIR]) if file_name else choose_file(find_videos(), "video files")
    elif mode == "2":
        source = resolve_file(file_name, [settings.INPUT_DIR]) if file_name else choose_file(find_english_srts(), "English SRT files")
    elif mode == "5":
        if url:
            source = run_download_youtube(url, interactive=False)
        else:
            source = (resolve_file(file_name, [settings.INPUT_DIR]) if file_name
                      else choose_file(find_videos(exclude_parts=True), "long video files"))
    else:
        source = (resolve_file(file_name, [settings.OUTPUT_DIR, settings.INPUT_DIR]) if file_name
                  else choose_file(find_khmer_srts(), "Khmer SRT files"))
    if source is None:
        return

    print(f"\n[INFO] Mode: {MODES[mode]}")
    print(f"[INFO] Input: {source.name}\n")

    if mode == "1":
        run_full_pipeline(source, interactive)
    elif mode == "2":
        run_translate_only(source, interactive)
    elif mode == "3":
        run_podcast_only(source)
    elif mode == "4":
        run_dubbed_only(source)
    elif mode == "5":
        run_smart_split(source)

    elapsed = time.time() - started
    print(f"\n[DONE] Finished in {int(elapsed // 60)}m {elapsed % 60:.1f}s.")


# ==========================================
# ENTRY POINT
# ==========================================
def print_menu() -> None:
    print("\n" + "=" * 64)
    print("  GenSlator - English to Khmer Video Dubbing Pipeline")
    print("=" * 64)
    for key, label in MODES.items():
        print(f"  [{key}] {label}")
    print("  [0] Exit")
    print("-" * 64)


def interactive_loop() -> None:
    while True:
        print_menu()
        choice = _prompt("Select an option: ")
        if choice == "0":
            print("Goodbye!")
            return
        if choice not in MODES:
            print("[WARN] Invalid option, please try again.")
            continue
        try:
            execute(choice, None, interactive=True)
        except KeyboardInterrupt:
            print("\n[INFO] Operation cancelled by user. Progress (if any) has been saved.")
        except Exception as e:  # noqa: BLE001
            print(f"\n[ERROR] {e}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="GenSlator - English to Khmer video dubbing pipeline")
    parser.add_argument("--mode", choices=list(MODES), help="Pipeline mode to run (skips the menu)")
    parser.add_argument("--file", help="Input file name (looked up in input/ or output/) or path")
    parser.add_argument("--url", help="YouTube video URL to download into input/ (Modes 1, 5, or 8)")
    args = parser.parse_args()

    ensure_directories()
    if not args.mode:
        try:
            interactive_loop()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
        return 0

    try:
        execute(args.mode, args.file, interactive=(args.file is None and args.url is None), url=args.url)
    except KeyboardInterrupt:
        print("\n[INFO] Operation cancelled by user.")
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"\n[ERROR] {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
