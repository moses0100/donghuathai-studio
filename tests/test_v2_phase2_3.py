"""Unit & API tests for v2 Phase 2 (Multi-Speaker & Emotion) and Phase 3 (Pluggable Multi-Engine TTS)."""

from __future__ import annotations

import io
import json
import unittest

from fastapi.testclient import TestClient

from app.core.dubber import compute_tts_hash, resolve_segment_cast
from app.core.translator import build_default_voice_cast, parse_batch_translation_rich
from app.core.tts_engines import TTS_ENGINE_CATALOG, _combine_edge_prosody
from app.main import app
from app.models.schemas import (
    DubbingConfig,
    GlossaryCharacter,
    GlossaryData,
    SubtitleSegment,
    VoiceCastEntry,
)


class TestV2Phase2And3(unittest.TestCase):
    def test_parse_rich_speaker_and_emotion(self) -> None:
        raw = json.dumps(
            [
                {"id": 1, "speaker": "หลินเย่", "emotion": "scared", "th": "เชี่ย! มันมาแล้ว!"},
                {"id": 2, "speaker": "ระบบ", "emotion": "invalid_emo", "th": "ติ๊ง! ภารกิจเริ่มขึ้น"},
            ],
            ensure_ascii=False,
        )
        rich, missing = parse_batch_translation_rich(raw, [1, 2])
        self.assertEqual(missing, [])
        self.assertEqual(rich[1]["speaker"], "หลินเย่")
        self.assertEqual(rich[1]["emotion"], "scared")
        self.assertEqual(rich[2]["speaker"], "ระบบ")
        self.assertEqual(rich[2]["emotion"], "normal")

    def test_auto_voice_cast_assigns_distinct_voices(self) -> None:
        glossary = GlossaryData(
            glossary_id="g_test",
            characters=[
                GlossaryCharacter(zh="林夜", th="หลินเย่", gender="male"),
                GlossaryCharacter(zh="苏清", th="ซูชิง", gender="female"),
            ],
        )
        segs = [
            SubtitleSegment(id=1, start_ms=0, end_ms=1000, zh="a", th="a", speaker="หลินเย่"),
            SubtitleSegment(id=2, start_ms=1000, end_ms=2000, zh="b", th="b", speaker="ซูชิง"),
            SubtitleSegment(id=3, start_ms=2000, end_ms=3000, zh="c", th="c", speaker="ผู้บรรยาย"),
        ]

        cast_edge = build_default_voice_cast(segs, glossary, default_engine="edge_tts")
        self.assertEqual(len(cast_edge), 3)
        by_sp = {c.speaker: c for c in cast_edge}
        self.assertEqual(by_sp["หลินเย่"].voice_id, "th-TH-NiwatNeural")
        self.assertEqual(by_sp["ซูชิง"].voice_id, "th-TH-PremwadeeNeural")
        self.assertNotEqual(by_sp["หลินเย่"].pitch, by_sp["ผู้บรรยาย"].pitch)

        cast_gem = build_default_voice_cast(segs, glossary, default_engine="gemini_tts")
        gem_voices = {c.voice_id for c in cast_gem}
        self.assertEqual(len(gem_voices), 3)

    def test_edge_emotion_prosody_and_hash_isolation(self) -> None:
        r_ang, p_ang = _combine_edge_prosody("+0%", "+0Hz", "angry")
        self.assertEqual(r_ang, "+8%")
        self.assertEqual(p_ang, "-4Hz")

        h1 = compute_tts_hash("สวัสดี", "Charon", "+0%", engine="gemini_tts", emotion="normal")
        h2 = compute_tts_hash("สวัสดี", "Charon", "+0%", engine="gemini_tts", emotion="angry")
        self.assertNotEqual(h1, h2)

        cfg = DubbingConfig(
            tts_engine="edge_tts",
            enable_multi_speaker=True,
            voice_cast=[VoiceCastEntry(speaker="ซูชิง", engine="gemini_tts", voice_id="Kore")],
        )
        seg = SubtitleSegment(id=1, start_ms=0, end_ms=1000, zh="a", th="a", speaker="ซูชิง")
        resolved = resolve_segment_cast(seg, cfg)
        self.assertEqual(resolved.engine, "gemini_tts")
        self.assertEqual(resolved.voice_id, "Kore")
        self.assertGreaterEqual(len(TTS_ENGINE_CATALOG), 5)

    def test_voice_cast_and_speaker_api_endpoints(self) -> None:
        client = TestClient(app)
        srt_bytes = b"1\n00:00:00,500 --> 00:00:02,000\n\xe6\x9e\x97\xe5\xa4\x9c\xe5\xbf\xab\xe8\xb7\x91\xef\xbc\x81\n"
        r = client.post(
            "/api/jobs/upload",
            files={"file": ("cast_test.srt", io.BytesIO(srt_bytes), "text/plain")},
            data={"title": "Cast API Test", "auto_start": "false"},
        )
        self.assertEqual(r.status_code, 200)
        job_id = r.json()["job"]["job_id"]
        try:
            r_seg = client.patch(
                f"/api/jobs/{job_id}/segments/1",
                json={"th": "หลินเย่หนีเร็ว!", "speaker": "ซูชิง", "emotion": "scared"},
            )
            self.assertEqual(r_seg.status_code, 200)
            self.assertEqual(r_seg.json()["segment"]["speaker"], "ซูชิง")
            self.assertEqual(r_seg.json()["segment"]["emotion"], "scared")

            r_auto = client.post(f"/api/jobs/{job_id}/voice-cast/auto-cast?engine=gemini_tts")
            self.assertEqual(r_auto.status_code, 200)
            self.assertEqual(r_auto.json()["voice_cast"][0]["engine"], "gemini_tts")
        finally:
            client.delete(f"/api/jobs/{job_id}")


if __name__ == "__main__":
    unittest.main()
