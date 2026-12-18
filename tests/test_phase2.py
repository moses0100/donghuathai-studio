"""Unit tests for Phase 2 (Prompts, Strict JSON Validator, Auto-Glossary, Sliding Window, Retry, Resume)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Optional

from app.core.job_manager import JobManager
from app.core.translator import (
    extract_glossary,
    extract_json_value,
    parse_batch_translation_json,
    refine_single_line,
    run_translation,
)
from app.models.schemas import (
    GenrePreset,
    JobStatus,
    SourceType,
    SubtitleSegment,
)


class MockLLMClient:
    """Deterministic mock LLM client for testing glossary, batching, retry, and refine."""

    def __init__(self, responses: list[str]):
        self.provider = "mock"
        self.model = "mock-v1"
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.35,
        json_mode: bool = True,
        max_transport_retries: int = 3,
        check_cancel: Optional[Callable[[], None]] = None,
    ) -> str:
        if check_cancel:
            check_cancel()
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
            }
        )
        if not self.responses:
            raise RuntimeError("MockLLMClient ran out of scripted responses")
        return self.responses.pop(0)


class TestPhase2(unittest.TestCase):
    def test_extract_json_with_think_and_fences(self) -> None:
        raw = (
            "<think>Let me translate carefully...</think>\n"
            "```json\n"
            '[{"id": 1, "th": "เชี่ย! มาแล้ว!"}]\n'
            "```"
        )
        parsed = extract_json_value(raw)
        self.assertIsInstance(parsed, list)
        self.assertEqual(parsed[0]["id"], 1)

    def test_parse_batch_validation_missing_ids(self) -> None:
        raw = json.dumps([{"id": 1, "th": "บรรทัดหนึ่ง"}, {"id": 3, "th": "บรรทัดสาม"}])
        valid, missing = parse_batch_translation_json(raw, [1, 2, 3])
        self.assertEqual(valid, {1: "บรรทัดหนึ่ง", 3: "บรรทัดสาม"})
        self.assertEqual(missing, [2])

    def test_glossary_batch_sliding_window_retry_and_refine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jm = JobManager(db_path=tmp_path / "jobs.db", jobs_dir=tmp_path / "jobs")
            job = jm.create_job(title="ทดสอบแปล", source_type=SourceType.UPLOAD_SRT)
            job.config.translation.batch_size = 5
            job.config.translation.context_window = 3
            job.config.translation.genre_preset = GenrePreset.SURVIVAL_HORROR
            job.segments = [
                SubtitleSegment(
                    id=i,
                    start_ms=(i - 1) * 2000,
                    end_ms=i * 2000,
                    zh=f"林夜第{i}句副本诡异",
                )
                for i in range(1, 9)  # 8 lines -> 2 batches (5 + 3)
            ]
            jm.save_job(job)

            # 1. Auto-Glossary
            glossary_resp = json.dumps(
                {
                    "characters": [
                        {"zh": "林夜", "th": "หลินเย่", "gender": "male", "role": "พระเอก", "pronouns": "ผม/นาย"}
                    ],
                    "terms": [
                        {"zh": "副本", "th": "ดันเจี้ยน", "category": "system"},
                        {"zh": "诡异", "th": "ตัวประหลาด", "category": "monster"},
                    ],
                    "style_notes": "กระชับ ตื่นเต้น",
                },
                ensure_ascii=False,
            )
            mock_g = MockLLMClient([glossary_resp])
            g = extract_glossary(job.job_id, jm, llm_client=mock_g)
            self.assertEqual(g.characters[0].th, "หลินเย่")
            self.assertEqual(jm.load_job(job.job_id).status, JobStatus.AWAITING_GLOSSARY)

            # 2. Batch Translation with simulated missing ID on Batch 1 Attempt 1 -> Retry fixes it
            batch1_partial = json.dumps(
                [{"id": i, "th": f"หลินเย่ประโยค {i}"} for i in [1, 2, 3, 4]],
                ensure_ascii=False,
            )
            batch1_retry_missing = json.dumps(
                [{"id": 5, "th": "หลินเย่ประโยค 5"}],
                ensure_ascii=False,
            )
            batch2_full = json.dumps(
                [{"id": i, "th": f"หลินเย่ประโยค {i}"} for i in [6, 7, 8]],
                ensure_ascii=False,
            )
            mock_t = MockLLMClient([batch1_partial, batch1_retry_missing, batch2_full])
            done_job = run_translation(job.job_id, jm, llm_client=mock_t)

            self.assertEqual(done_job.status, JobStatus.AWAITING_REVIEW)
            self.assertEqual(done_job.checkpoint.last_translated_segment_id, 8)
            self.assertEqual(done_job.segments[4].th, "หลินเย่ประโยค 5")
            self.assertEqual(done_job.segments[7].th, "หลินเย่ประโยค 8")

            # Verify Batch 2 received prev_context of last 3 translated lines (IDs 3, 4, 5)
            batch2_prompt = mock_t.calls[-1]["user_prompt"]
            self.assertIn("หลินเย่ประโยค 3", batch2_prompt)
            self.assertIn("หลินเย่ประโยค 5", batch2_prompt)

            # 3. Single-Line Refine
            mock_r = MockLLMClient([json.dumps({"id": 2, "th": "หลินเย่พูดแบบดุดัน!"}, ensure_ascii=False)])
            refined = refine_single_line(job.job_id, 2, jm, instruction="ดุดันขึ้น", llm_client=mock_r)
            self.assertEqual(refined.th, "หลินเย่พูดแบบดุดัน!")
            self.assertTrue(refined.th_edited)


if __name__ == "__main__":
    unittest.main()
