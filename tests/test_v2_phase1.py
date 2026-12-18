"""Unit tests for v2 Phase 1 (Vocal Separation with Demucs & BGM/SFX mixing integration)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.core.dubber import PCM_CHANNELS, PCM_SAMPLE_RATE, PCM_SAMPLE_WIDTH
from app.core.job_manager import JobManager
from app.core.separator import (
    _concat_wav_files,
    check_demucs_available,
    run_vocal_separation,
)
from app.models.schemas import SourceType
from tests.test_phase3 import _make_dummy_wav


class TestV2Phase1Separation(unittest.TestCase):
    def test_check_demucs_available_shape(self) -> None:
        info = check_demucs_available()
        self.assertIn("available", info)
        self.assertIn("device", info)
        self.assertIn(info["device"], ("cuda", "cpu"))

    def test_concat_wav_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            w1 = tmp_path / "c1.wav"
            w2 = tmp_path / "c2.wav"
            _make_dummy_wav(w1, 400)
            _make_dummy_wav(w2, 600)

            out = tmp_path / "merged.wav"
            _concat_wav_files([w1, w2], out)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, w1.stat().st_size)

    def test_run_vocal_separation_graceful_skip_when_no_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jm = JobManager(db_path=tmp_path / "jobs.db", jobs_dir=tmp_path / "jobs")
            job = jm.create_job(title="SRT Only", source_type=SourceType.UPLOAD_SRT)
            res = run_vocal_separation(job.job_id, jm)
            self.assertFalse(res.checkpoint.separation_done)

    def test_run_vocal_separation_mocked_demucs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jm = JobManager(db_path=tmp_path / "jobs.db", jobs_dir=tmp_path / "jobs")
            job = jm.create_job(title="Mock Demucs Test", source_type=SourceType.UPLOAD_AUDIO)

            # Create dummy source audio
            src_wav = jm.source_dir(job.job_id) / "uploaded.wav"
            _make_dummy_wav(src_wav, 1000)
            job.input.audio_path = jm.make_relative(job.job_id, src_wav)
            jm.save_job(job)

            def _fake_demucs(input_wav: Path, out_dir: Path, model_name: str, device: str):
                v = out_dir / "vocals.wav"
                b = out_dir / "no_vocals.wav"
                out_dir.mkdir(parents=True, exist_ok=True)
                _make_dummy_wav(v, 1000)
                _make_dummy_wav(b, 1000)
                return v, b

            with (
                patch("app.core.separator.check_demucs_available", return_value={"available": True, "device": "cpu"}),
                patch("app.core.separator._run_demucs_single", side_effect=_fake_demucs),
            ):
                updated = run_vocal_separation(job.job_id, jm)

            self.assertTrue(updated.checkpoint.separation_done)
            self.assertIsNotNone(updated.input.vocals_path)
            self.assertIsNotNone(updated.input.bgm_sfx_path)
            self.assertTrue(jm.resolve_job_file(job.job_id, updated.input.vocals_path).exists())
            self.assertTrue(jm.resolve_job_file(job.job_id, updated.input.bgm_sfx_path).exists())


if __name__ == "__main__":
    unittest.main()
