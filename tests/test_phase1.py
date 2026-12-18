"""Unit tests verifying Phase 1 modules (Schemas, SRT utils, JobManager, Downloader helpers)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.core.downloader import ingest_uploaded_file, parse_playlist_items
from app.core.job_manager import JobManager, JobPausedError
from app.models.schemas import (
    GlossaryCharacter,
    GlossaryData,
    GlossaryTerm,
    JobStatus,
    SourceType,
    SubtitleSegment,
)
from app.utils.srt_utils import (
    format_srt,
    ms_to_srt_time,
    parse_srt,
    parse_vtt,
    srt_time_to_ms,
)


class TestPhase1(unittest.TestCase):
    def test_srt_time_roundtrip(self) -> None:
        self.assertEqual(ms_to_srt_time(0), "00:00:00,000")
        self.assertEqual(ms_to_srt_time(3_723_456), "01:02:03,456")
        self.assertEqual(srt_time_to_ms("01:02:03,456"), 3_723_456)
        self.assertEqual(srt_time_to_ms("02:03.50"), 123_500)

    def test_parse_and_format_srt_and_vtt(self) -> None:
        raw_srt = (
            "1\n"
            "00:00:01,200 --> 00:00:04,500\n"
            "<i>卧槽，这副本的诡异怎么来了！</i>\n\n"
            "2\n"
            "00:00:05,000 --> 00:00:07,800\n"
            "快跑！\n"
        )
        segs = parse_srt(raw_srt)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].zh, "卧槽，这副本的诡异怎么来了！")
        self.assertEqual(segs[0].start_ms, 1200)
        self.assertEqual(segs[1].id, 2)

        segs[0].th = "เชี่ย! ตัวประหลาดในดันเจี้ยนมาแล้ว!"
        segs[1].th = "หนีเร็ว!"
        bilingual = format_srt(segs, mode="bilingual")
        self.assertIn("เชี่ย! ตัวประหลาดในดันเจี้ยนมาแล้ว!\n卧槽，这副本的诡异怎么来了！", bilingual)

        raw_vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n你好世界\n"
        vtt_segs = parse_vtt(raw_vtt)
        self.assertEqual(len(vtt_segs), 1)
        self.assertEqual(vtt_segs[0].zh, "你好世界")

    def test_parse_playlist_items(self) -> None:
        self.assertEqual(parse_playlist_items("1-3,5,7-8", 10), [1, 2, 3, 5, 7, 8])
        self.assertEqual(parse_playlist_items("3-1,2", 5), [1, 2, 3])
        self.assertEqual(parse_playlist_items("", 3), [1, 2, 3])

    def test_job_manager_and_srt_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jm = JobManager(
                db_path=tmp_path / "jobs.db",
                jobs_dir=tmp_path / "jobs",
            )
            job = jm.create_job(
                title="ทดสอบตอนที่ 1",
                source_type=SourceType.UPLOAD_SRT,
            )
            self.assertEqual(job.status, JobStatus.CREATED)

            # Upload SRT file
            srt_file = tmp_path / "ep01.srt"
            srt_file.write_text(
                "1\n00:00:00,500 --> 00:00:02,000\n林夜进入副本。\n",
                encoding="utf-8",
            )
            updated = ingest_uploaded_file(job.job_id, srt_file, jm)
            self.assertTrue(updated.checkpoint.ingest_done)
            self.assertTrue(updated.checkpoint.asr_done)
            self.assertEqual(len(updated.segments), 1)
            self.assertEqual(updated.segments[0].zh, "林夜进入副本。")

            # Glossary roundtrip
            glossary = GlossaryData(
                glossary_id=updated.glossary_id or "g_test",
                characters=[GlossaryCharacter(zh="林夜", th="หลินเย่", role="พระเอก")],
                terms=[GlossaryTerm(zh="副本", th="ดันเจี้ยน", category="system")],
            )
            jm.save_glossary(updated.job_id, glossary, sync_shared=False)
            loaded_g = jm.load_glossary(updated.job_id)
            self.assertEqual(loaded_g.characters[0].th, "หลินเย่")
            self.assertEqual(loaded_g.terms[0].th, "ดันเจี้ยน")

            # Pause flag
            jm.request_pause(updated.job_id)
            with self.assertRaises(JobPausedError):
                jm.check_pause(updated.job_id)
            jm.clear_pause(updated.job_id)
            jm.check_pause(updated.job_id)

            # SQLite list & delete
            summaries = jm.list_jobs()
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].id, updated.job_id)
            self.assertTrue(jm.delete_job(updated.job_id))
            self.assertEqual(len(jm.list_jobs()), 0)


if __name__ == "__main__":
    unittest.main()
