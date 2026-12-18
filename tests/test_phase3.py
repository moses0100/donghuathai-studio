"""Unit tests for Phase 3 (Anti-Overlap Timeline Planner, Dynamic atempo, WAV Assembly)."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

from app.core.dubber import (
    PCM_CHANNELS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH,
    assemble_voice_track_wav,
    build_atempo_filter,
    compute_tts_hash,
    escape_ffmpeg_subtitle_path,
    plan_dubbing_timeline,
)
from app.models.schemas import SubtitleSegment


def _make_dummy_wav(path: Path, duration_ms: int) -> None:
    num_frames = int(round((duration_ms / 1000.0) * PCM_SAMPLE_RATE))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(PCM_CHANNELS)
        wf.setsampwidth(PCM_SAMPLE_WIDTH)
        wf.setframerate(PCM_SAMPLE_RATE)
        wf.writeframes(b"\x01\x00" * num_frames * PCM_CHANNELS)


class TestPhase3(unittest.TestCase):
    def test_atempo_filter_chain(self) -> None:
        self.assertEqual(build_atempo_filter(1.0), "anull")
        self.assertEqual(build_atempo_filter(1.25), "atempo=1.2500")
        self.assertIn("atempo=2.0,", build_atempo_filter(2.5))

    def test_escape_windows_sub_path(self) -> None:
        p = Path("C:/Users/Test/sub_th.srt")
        esc = escape_ffmpeg_subtitle_path(p)
        self.assertIn("\\:", esc)

    def test_anti_overlap_and_dynamic_atempo_planner(self) -> None:
        segs = [
            # Line 1: 0-2000ms, next at 2100ms -> gap window 2020ms, raw=2400ms -> should speed up ~1.19x
            SubtitleSegment(id=1, start_ms=0, end_ms=2000, zh="a", th="ประโยคหนึ่ง"),
            # Line 2: 2100-3100ms, next at 3200ms -> tight window 1020ms, raw=2000ms -> clamp at 1.35x (eff ~1481ms), pushes Line 3!
            SubtitleSegment(id=2, start_ms=2100, end_ms=3100, zh="b", th="ประโยคสองยาวมาก"),
            # Line 3: 3200-5000ms, next at 10000ms -> pushed forward cleanly, borrows silence -> 1.0x
            SubtitleSegment(id=3, start_ms=3200, end_ms=5000, zh="c", th="ประโยคสาม"),
            # Line 4: 10000-12000ms -> after big silence, snaps back to exact 10000ms!
            SubtitleSegment(id=4, start_ms=10000, end_ms=12000, zh="d", th="ประโยคสี่"),
        ]
        raw_durs = {1: 2400, 2: 2000, 3: 1500, 4: 1800}
        files = {i: Path(f"dummy_{i}.mp3") for i in range(1, 5)}
        hashes = {i: compute_tts_hash(f"t{i}", "v", "+0%") for i in range(1, 5)}

        planned = plan_dubbing_timeline(
            segs,
            raw_durs,
            files,
            hashes,
            max_atempo=1.35,
            min_gap_ms=80,
        )
        self.assertEqual(len(planned), 4)

        # Line 1 sped up gently within limit
        self.assertGreater(planned[0].applied_atempo, 1.0)
        self.assertLessEqual(planned[0].applied_atempo, 1.35)

        # Line 2 capped at max_atempo 1.35
        self.assertAlmostEqual(planned[1].applied_atempo, 1.35, places=2)

        # Line 3 never overlaps Line 2 (min_gap_ms respected)
        self.assertGreaterEqual(planned[2].placed_start_ms, planned[1].placed_end_ms + 80)
        self.assertEqual(planned[2].applied_atempo, 1.0)

        # Line 4 snaps back to exact SRT start time after silence gap
        self.assertEqual(planned[3].placed_start_ms, 10000)
        self.assertEqual(planned[3].applied_atempo, 1.0)

    def test_assemble_voice_track_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            w1 = tmp_path / "1.wav"
            w2 = tmp_path / "2.wav"
            _make_dummy_wav(w1, 500)
            _make_dummy_wav(w2, 500)

            segs = [
                SubtitleSegment(id=1, start_ms=500, end_ms=1000, zh="a", th="a"),
                SubtitleSegment(id=2, start_ms=2000, end_ms=2500, zh="b", th="b"),
            ]
            planned = plan_dubbing_timeline(
                segs,
                {1: 500, 2: 500},
                {1: w1, 2: w2},
                {1: "h1", 2: "h2"},
            )
            out_wav = tmp_path / "voice.wav"
            assemble_voice_track_wav(planned, {1: w1, 2: w2}, out_wav, target_total_ms=3000)

            with wave.open(str(out_wav), "rb") as rf:
                dur_ms = int(round((rf.getnframes() / float(rf.getframerate())) * 1000))
            self.assertAlmostEqual(dur_ms, 3000, delta=5)


if __name__ == "__main__":
    unittest.main()
