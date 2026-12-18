"""End-to-end FastAPI route & static asset verification tests."""

from __future__ import annotations

import io
import unittest

from fastapi.testclient import TestClient

from app.main import app


class TestPhase4API(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_and_static_assets(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("DonghuaThai Studio", r_idx.text)

        r_js = self.client.get("/static/app.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("openJobStudio", r_js.text)

        r_css = self.client.get("/static/styles.css")
        self.assertEqual(r_css.status_code, 200)

    def test_settings_endpoint(self) -> None:
        r = self.client.get("/api/settings")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(len(body["presets"]), 3)
        self.assertEqual(len(body["voices"]), 2)
        self.assertIn("ffmpeg", body["system"])

    def test_upload_srt_edit_glossary_export_and_delete(self) -> None:
        srt_bytes = (
            "1\n00:00:00,500 --> 00:00:02,500\n卧槽，这副本的诡异来了！\n\n"
            "2\n00:00:03,000 --> 00:00:05,000\n林夜快跑！\n"
        ).encode("utf-8")

        r = self.client.post(
            "/api/jobs/upload",
            files={"file": ("test_ep01.srt", io.BytesIO(srt_bytes), "text/plain")},
            data={"title": "API Test EP01", "auto_start": "false"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        job_id = r.json()["job"]["job_id"]

        try:
            # Verify job listed
            r_list = self.client.get("/api/jobs")
            self.assertEqual(r_list.status_code, 200)
            self.assertTrue(any(j["id"] == job_id for j in r_list.json()["jobs"]))

            # Save glossary
            r_g = self.client.put(
                f"/api/jobs/{job_id}/glossary",
                json={
                    "glossary_id": f"g_{job_id}",
                    "genre_preset": "survival_horror",
                    "characters": [{"zh": "林夜", "th": "หลินเย่", "gender": "male", "role": "พระเอก", "pronouns": "ผม/นาย", "notes": ""}],
                    "terms": [{"zh": "副本", "th": "ดันเจี้ยน", "category": "system", "notes": ""}],
                    "style_notes": "กระชับ",
                },
            )
            self.assertEqual(r_g.status_code, 200, r_g.text)

            # Edit segment 1
            r_seg = self.client.patch(
                f"/api/jobs/{job_id}/segments/1",
                json={"th": "เชี่ย! ตัวประหลาดในดันเจี้ยนมาแล้ว!"},
            )
            self.assertEqual(r_seg.status_code, 200, r_seg.text)
            self.assertEqual(r_seg.json()["segment"]["th"], "เชี่ย! ตัวประหลาดในดันเจี้ยนมาแล้ว!")

            # Export Thai-only & Bilingual SRT
            r_th = self.client.get(f"/api/jobs/{job_id}/export/srt_th")
            self.assertEqual(r_th.status_code, 200)
            self.assertIn("เชี่ย! ตัวประหลาดในดันเจี้ยนมาแล้ว!", r_th.text)

            r_bi = self.client.get(f"/api/jobs/{job_id}/export/srt_bilingual")
            self.assertEqual(r_bi.status_code, 200)
            self.assertIn("卧槽，这副本的诡异来了！", r_bi.text)
        finally:
            r_del = self.client.delete(f"/api/jobs/{job_id}")
            self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()
