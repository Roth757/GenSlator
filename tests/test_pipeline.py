"""
Unit tests for GenSlator core pipeline modules (zero-network, fast).
"""

import importlib.util
import sys
import tempfile
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock


def _stub_if_missing(module_name: str) -> None:
    """Stubs optional third-party runtime packages only when absent from the test interpreter."""
    root = module_name.split(".")[0]
    if module_name in sys.modules:
        return
    try:
        if importlib.util.find_spec(module_name) is not None:
            return
    except (ImportError, ModuleNotFoundError, ValueError):
        pass

    if root not in sys.modules:
        pkg = types.ModuleType(root)
        pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules[root] = pkg

    if "." in module_name:
        sub = MagicMock()
        sys.modules[module_name] = sub
        setattr(sys.modules[root], module_name.split(".", 1)[1], sub)
    else:
        sys.modules[module_name] = MagicMock()


for _dep in ("google.genai", "google.genai.types", "edge_tts", "pydub", "pydub.silence", "imageio_ffmpeg"):
    _stub_if_missing(_dep)

from config import settings
from core.downloader import sanitize_filename, validate_url
from core.transcriber import coalesce_subtitle_blocks
from core.translator import _align_translated_batch, _is_model_unavailable_error, _is_overloaded_error
from core.tts_engine import PronunciationFixer, _active_voice_id, _clip_fingerprint, convert_numbers_to_khmer, int_to_khmer
from core.utils import SubtitleBlock, VideoInfo, atempo_chain, ms_to_timestamp, parse_srt_blocks, timestamp_to_ms, write_srt
from core.video_merger import _build_synced_subtitles, _coalesce_encode_runs, build_timeline
from core.video_splitter import PauseInterval, choose_pause_cut


class TestUtils(unittest.TestCase):
    def test_timestamp_roundtrip(self) -> None:
        self.assertEqual(timestamp_to_ms("01:02:03,450"), 3_723_450)
        self.assertEqual(ms_to_timestamp(3_723_450), "01:02:03,450")
        self.assertEqual(timestamp_to_ms("00:00:01.5"), 1_500)

    def test_atempo_chain_bounds(self) -> None:
        self.assertEqual(atempo_chain(1.25), "atempo=1.250000")
        self.assertEqual(atempo_chain(3.0), "atempo=2.0,atempo=1.500000")
        self.assertEqual(atempo_chain(0.25), "atempo=0.5,atempo=0.500000")

    def test_write_and_parse_srt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = Path(tmp) / "sample.srt"
            blocks = [
                SubtitleBlock(1, 0, 1500, "Hello world"),
                SubtitleBlock(2, 2000, 4250, "Second line"),
            ]
            write_srt(blocks, srt_path)
            parsed = parse_srt_blocks(srt_path)
            self.assertEqual(parsed, blocks)


class TestPronunciationAndNumbers(unittest.TestCase):
    def setUp(self) -> None:
        self.fixer = PronunciationFixer()

    def test_khmer_integers(self) -> None:
        self.assertEqual(int_to_khmer(0), "សូន្យ")
        self.assertEqual(int_to_khmer(45_000), "បួនម៉ឺនប្រាំពាន់")
        self.assertEqual(int_to_khmer(1_250), "មួយពាន់ពីររយហាសិប")
        self.assertEqual(int_to_khmer(1_000_000), "មួយលាន")

    def test_numbers_decimals_currency_percent_and_suffixes(self) -> None:
        self.assertIn("មួយក្បៀសប្រាំ", convert_numbers_to_khmer("1.5"))
        self.assertIn("ហាសិបភាគរយ", convert_numbers_to_khmer("50%"))
        self.assertIn("ដកប្រាំភាគរយ", convert_numbers_to_khmer("-5%"))
        self.assertIn("មួយរយពាន់ដុល្លារ", convert_numbers_to_khmer("$100K"))
        self.assertIn("ពីរក្បៀសប្រាំលាន", convert_numbers_to_khmer("2.5M"))
        self.assertIn("មួយក្បៀសពីរពាន់លាន", convert_numbers_to_khmer("1.2B"))

    def test_identifiers_and_ips_untouched(self) -> None:
        text = "Web3 uses IP 192.168.1.1 and ERC20"
        fixed_nums = convert_numbers_to_khmer(text)
        self.assertIn("Web3", fixed_nums)
        self.assertIn("192.168.1.1", fixed_nums)
        self.assertIn("ERC20", fixed_nums)

    def test_glossary_networking_and_ai_terms(self) -> None:
        fixed = self.fixer.fix("Claude uses MCP over TCP and DNS")
        self.assertIn("ក្លូដ", fixed)
        self.assertIn("អិម ស៊ី ភី", fixed)
        self.assertIn("ធី ស៊ី ភី", fixed)
        self.assertIn("ឌី អិន អេស", fixed)

    def test_unknown_acronym_spelling(self) -> None:
        fixed = self.fixer.fix("Check FOMC today")
        self.assertIn("អេហ្វ អូ អិម ស៊ី", fixed)


class TestTranslatorAlignment(unittest.TestCase):
    def test_align_preserves_exact_source_timestamps(self) -> None:
        source_blocks = [
            "1\n00:00:01,000 --> 00:00:03,500\nHello everyone",
            "2\n00:00:04,000 --> 00:00:06,250\nLet's start",
        ]
        # Simulate model slightly drifting timestamps and indices
        drifted_output = (
            "10\n00:00:01,100 --> 00:00:03,900\nសួស្តីអ្នកទាំងអស់គ្នា\n\n"
            "11\n00:00:04,500 --> 00:00:07,000\nតោះចាប់ផ្តើម"
        )
        aligned = _align_translated_batch(source_blocks, drifted_output)
        self.assertIn("1\n00:00:01,000 --> 00:00:03,500\nសួស្តីអ្នកទាំងអស់គ្នា", aligned)
        self.assertIn("2\n00:00:04,000 --> 00:00:06,250\nតោះចាប់ផ្តើម", aligned)

    def test_align_raises_on_count_mismatch(self) -> None:
        source_blocks = [
            "1\n00:00:01,000 --> 00:00:02,000\nOne",
            "2\n00:00:02,500 --> 00:00:04,000\nTwo",
        ]
        with self.assertRaises(ValueError):
            _align_translated_batch(source_blocks, "1\n00:00:01,000 --> 00:00:02,000\nមួយ")

    def test_model_unavailable_detection(self) -> None:
        self.assertTrue(_is_model_unavailable_error(RuntimeError("404 NOT_FOUND: model not found")))
        self.assertFalse(_is_model_unavailable_error(RuntimeError("429 RESOURCE_EXHAUSTED")))

    def test_overloaded_error_detection(self) -> None:
        self.assertTrue(_is_overloaded_error(RuntimeError("503 UNAVAILABLE: high demand")))
        self.assertTrue(_is_overloaded_error(RuntimeError("504 DEADLINE_EXCEEDED")))
        self.assertTrue(_is_overloaded_error(RuntimeError("429 RESOURCE_EXHAUSTED")))
        self.assertFalse(_is_overloaded_error(RuntimeError("400 INVALID_ARGUMENT")))


class TestTranscriberCoalescing(unittest.TestCase):
    def test_coalesce_merges_short_fragments_and_respects_punctuation(self) -> None:
        blocks = [
            SubtitleBlock(1, 0, 1000, "Hello everyone"),
            SubtitleBlock(2, 1200, 2400, "welcome back."),
            SubtitleBlock(3, 2500, 3500, "Next sentence"),
            SubtitleBlock(4, 5000, 6000, "After long pause"),
        ]
        merged = coalesce_subtitle_blocks(blocks, max_gap_ms=600, max_duration_ms=7500, max_chars=220)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0].text, "Hello everyone welcome back.")
        self.assertEqual((merged[0].start_ms, merged[0].end_ms), (0, 2400))
        self.assertEqual(merged[1].text, "Next sentence")
        self.assertEqual(merged[2].text, "After long pause")


class TestVideoMergerTimeline(unittest.TestCase):
    def test_timeline_stretching_and_synced_subtitles(self) -> None:
        info = VideoInfo(duration_ms=10_000, fps=Fraction(30), width=1920, height=1080, has_audio=True)
        blocks = [
            {"index": 1, "orig_start_ms": 1000, "orig_end_ms": 3000, "actual_audio_ms": 3500, "clip_path": "a.wav"},
            {"index": 2, "orig_start_ms": 5000, "orig_end_ms": 7000, "actual_audio_ms": 1800, "clip_path": "b.wav"},
        ]
        segments = build_timeline(blocks, info)
        # Expect: gap(0-1s), speech1(stretched to 3.5s), gap(3-5s=2s), speech2(2s), gap(7-10s=3s) -> total 11.5s = 345 frames
        total_frames = segments[-1].frame_start + segments[-1].frames
        self.assertEqual(total_frames, 345)

        speech_segs = [s for s in segments if s.kind == "speech"]
        self.assertEqual([s.block_index for s in speech_segs], [1, 2])

        with tempfile.TemporaryDirectory() as tmp:
            kh_srt = Path(tmp) / "orig_kh.srt"
            out_srt = Path(tmp) / "synced_kh.srt"
            write_srt([
                SubtitleBlock(1, 1000, 3000, "ឃ្លាទីមួយ"),
                SubtitleBlock(2, 5000, 7000, "ឃ្លាទីពីរ"),
            ], kh_srt)
            result = _build_synced_subtitles(segments, info.fps, kh_srt, out_srt)
            self.assertEqual(result, out_srt)
            synced = parse_srt_blocks(out_srt)
            self.assertEqual(len(synced), 2)
            # Block 1 stretched to 1000..4500ms; Block 2 shifted by +1500ms to 6500..8500ms
            self.assertEqual((synced[0].start_ms, synced[0].end_ms), (1000, 4500))
            self.assertEqual((synced[1].start_ms, synced[1].end_ms), (6500, 8500))

    def test_coalesce_encode_runs_preserves_total_frames(self) -> None:
        info = VideoInfo(duration_ms=10_000, fps=Fraction(30), width=1920, height=1080, has_audio=True)
        blocks = [
            {"index": 1, "orig_start_ms": 1000, "orig_end_ms": 3000, "actual_audio_ms": 3500, "clip_path": "a.wav"},
            {"index": 2, "orig_start_ms": 5000, "orig_end_ms": 7000, "actual_audio_ms": 1800, "clip_path": "b.wav"},
        ]
        segments = build_timeline(blocks, info)
        runs = _coalesce_encode_runs(segments)
        # Segments: [gap0(1s), speech1(stretched 3.5s), gap1(2s), speech2(2s), gap2(3s)]
        # Unstretched tail [gap1, speech2, gap2] coalesces into 1 run -> 3 runs total instead of 5
        self.assertEqual(len(segments), 5)
        self.assertEqual(len(runs), 3)
        self.assertEqual(sum(r.frames for r in runs), sum(s.frames for s in segments))


class TestTtsBackendConfig(unittest.TestCase):
    def test_fingerprint_changes_with_backend(self) -> None:
        orig_backend = settings.TTS_BACKEND
        try:
            settings.TTS_BACKEND = "edge"
            fp_edge = _clip_fingerprint("សួស្តី", 2000)
            settings.TTS_BACKEND = "elevenlabs"
            fp_el = _clip_fingerprint("សួស្តី", 2000)
            self.assertNotEqual(fp_edge, fp_el)
            self.assertEqual(_active_voice_id("edge"), settings.VOICE)
        finally:
            settings.TTS_BACKEND = orig_backend


class TestVideoSplitter(unittest.TestCase):
    def test_choose_pause_cut_prefers_keyframe_inside_pause(self) -> None:
        pauses = [PauseInterval(1790.0, 1793.0, source="silencedetect")]
        keyframes = [1785.0, 1791.5, 1800.0]
        cut_sec, trigger_sec, chosen = choose_pause_cut(pauses, keyframes, target_sec=1800.0, window_half_sec=180.0)
        self.assertEqual(cut_sec, 1791.5)
        self.assertLess(trigger_sec, 1791.5)
        self.assertGreater(trigger_sec, 1785.0)
        self.assertIsNotNone(chosen)


class TestDownloader(unittest.TestCase):
    def test_validate_url(self) -> None:
        self.assertEqual(
            validate_url("  https://www.youtube.com/watch?v=dQw4w9WgXcQ  "),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        self.assertEqual(
            validate_url("https://www.douyin.com/jingxuan?modal_id=7719536312416025003"),
            "https://www.douyin.com/video/7719536312416025003",
        )
        with self.assertRaises(ValueError):
            validate_url("not-a-url")
        with self.assertRaises(ValueError):
            validate_url("ftp://example.com/video.mp4")

    def test_sanitize_filename(self) -> None:
        self.assertEqual(sanitize_filename('Intro: TCP/IP & DNS?'), "Intro_ TCP_IP & DNS_")
        self.assertEqual(sanitize_filename("   "), "youtube_video")


if __name__ == "__main__":
    unittest.main()
