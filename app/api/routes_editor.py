"""Glossary Editor, Subtitle Review Editor, AI Refine, and TTS Preview endpoints."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.dubber import compute_tts_hash, synthesize_preview_audio
from app.core.job_manager import job_manager
from app.core.translator import refine_single_line
from app.models.schemas import GlossaryData
from app.utils.srt_utils import write_srt_file

router = APIRouter(prefix="/api/jobs/{job_id}", tags=["editor"])


class SegmentPatchRequest(BaseModel):
    th: str
    zh: Optional[str] = None


class RefineLineRequest(BaseModel):
    instruction: str = ""


class PreviewTTSRequest(BaseModel):
    text: Optional[str] = None
    voice: Optional[str] = None
    base_rate: Optional[str] = None


@router.get("/glossary")
def get_glossary(job_id: str) -> dict[str, Any]:
    try:
        glossary = job_manager.load_glossary(job_id)
        return {"glossary": glossary.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc


@router.put("/glossary")
def save_glossary(job_id: str, glossary: GlossaryData) -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    glossary.glossary_id = job.glossary_id or glossary.glossary_id or f"g_{job_id}"
    saved = job_manager.save_glossary(job_id, glossary, sync_shared=True)
    job.checkpoint.glossary_done = True
    job_manager.save_job(job)
    return {"ok": True, "glossary": saved.model_dump()}


@router.patch("/segments/{segment_id}")
def update_segment(job_id: str, segment_id: int, req: SegmentPatchRequest) -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    target = next((s for s in job.segments if s.id == segment_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบบรรทัด ID={segment_id}")

    target.th = req.th.strip()
    target.th_edited = True
    if req.zh is not None:
        target.zh = req.zh.strip()
    job_manager.save_job(job)

    # Keep exported SRTs up to date
    out_dir = job_manager.output_dir(job_id)
    if (out_dir / "sub_th.srt").exists():
        write_srt_file(out_dir / "sub_th.srt", job.segments, mode="th")
    if (out_dir / "sub_zh_th.srt").exists():
        write_srt_file(out_dir / "sub_zh_th.srt", job.segments, mode="bilingual")

    return {"ok": True, "segment": target.model_dump()}


@router.post("/segments/{segment_id}/refine")
def api_refine_segment(job_id: str, segment_id: int, req: RefineLineRequest) -> dict[str, Any]:
    try:
        updated = refine_single_line(
            job_id=job_id,
            segment_id=segment_id,
            jm=job_manager,
            instruction=req.instruction,
        )
        return {"ok": True, "segment": updated.model_dump()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/segments/{segment_id}/preview-tts")
def preview_segment_tts(job_id: str, segment_id: int, req: PreviewTTSRequest) -> FileResponse:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    target = next((s for s in job.segments if s.id == segment_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"ไม่พบบรรทัด ID={segment_id}")

    text = (req.text if req.text is not None else target.th).strip()
    if not text:
        raise HTTPException(status_code=400, detail="ไม่มีข้อความภาษาไทยสำหรับสร้างเสียงตัวอย่าง")

    voice = req.voice or job.config.dubbing.voice
    rate = req.base_rate or job.config.dubbing.base_rate
    h = compute_tts_hash(text, voice, rate)
    out_mp3 = job_manager.tts_cache_dir(job_id) / f"{segment_id:05d}_{h}.mp3"

    if not (out_mp3.exists() and out_mp3.stat().st_size > 100):
        try:
            synthesize_preview_audio(text=text, voice=voice, base_rate=rate, out_path=out_mp3)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"สร้างเสียงตัวอย่างไม่สำเร็จ: {exc}") from exc

    return FileResponse(out_mp3, media_type="audio/mpeg")
