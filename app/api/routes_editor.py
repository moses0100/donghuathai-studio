"""Glossary Editor, Subtitle Review Editor, AI Refine, and TTS Preview endpoints."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.dubber import compute_tts_hash, resolve_segment_cast, synthesize_preview_audio
from app.core.job_manager import job_manager
from app.core.translator import build_default_voice_cast, refine_single_line
from app.models.schemas import GlossaryData, VoiceCastEntry
from app.utils.srt_utils import write_srt_file

router = APIRouter(prefix="/api/jobs/{job_id}", tags=["editor"])


class SegmentPatchRequest(BaseModel):
    th: str
    zh: Optional[str] = None
    speaker: Optional[str] = None
    emotion: Optional[str] = None


class RefineLineRequest(BaseModel):
    instruction: str = ""


class PreviewTTSRequest(BaseModel):
    text: Optional[str] = None
    voice: Optional[str] = None
    base_rate: Optional[str] = None
    engine: Optional[str] = None
    pitch: Optional[str] = None
    emotion: Optional[str] = None


class VoiceCastUpdateRequest(BaseModel):
    enable_multi_speaker: bool = True
    tts_engine: Optional[str] = None
    voice_cast: list[VoiceCastEntry] = []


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
    if req.speaker is not None and req.speaker.strip():
        target.speaker = req.speaker.strip()
    if req.emotion is not None and req.emotion.strip():
        target.emotion = req.emotion.strip()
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

    cast = resolve_segment_cast(target, job.config.dubbing)
    engine = req.engine or cast.engine or job.config.dubbing.tts_engine
    voice = req.voice or cast.voice_id or job.config.dubbing.voice
    rate = req.base_rate or cast.rate or job.config.dubbing.base_rate
    pitch = req.pitch or cast.pitch or "+0Hz"
    emotion = req.emotion or target.emotion or "normal"
    ref_path = job_manager.resolve_job_file(job_id, cast.ref_audio_path) if cast.ref_audio_path else None

    h = compute_tts_hash(
        text,
        voice,
        rate,
        engine=engine,
        pitch=pitch,
        emotion=emotion,
        ref_audio=cast.ref_audio_path or "",
    )
    out_mp3 = job_manager.tts_cache_dir(job_id) / f"{segment_id:05d}_{h}.mp3"

    if not (out_mp3.exists() and out_mp3.stat().st_size > 100):
        try:
            synthesize_preview_audio(
                text=text,
                voice=voice,
                base_rate=rate,
                out_path=out_mp3,
                engine=engine,
                pitch=pitch,
                emotion=emotion,
                ref_audio_path=ref_path,
                ref_text=cast.ref_text or "",
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"สร้างเสียงตัวอย่างไม่สำเร็จ: {exc}") from exc

    return FileResponse(out_mp3, media_type="audio/mpeg")


@router.put("/voice-cast")
def update_voice_cast(job_id: str, req: VoiceCastUpdateRequest) -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    job.config.dubbing.enable_multi_speaker = req.enable_multi_speaker
    if req.tts_engine:
        job.config.dubbing.tts_engine = req.tts_engine
    job.config.dubbing.voice_cast = req.voice_cast
    job_manager.save_job(job)
    return {"ok": True, "voice_cast": [c.model_dump() for c in job.config.dubbing.voice_cast]}


@router.post("/voice-cast/auto-cast")
def auto_generate_voice_cast(job_id: str, engine: str = "edge_tts") -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    glossary = job_manager.load_glossary(job_id)
    cast = build_default_voice_cast(
        segments=job.segments,
        glossary=glossary,
        default_engine=engine,
        existing_cast=[],
    )
    job.config.dubbing.tts_engine = engine
    job.config.dubbing.voice_cast = cast
    job_manager.save_job(job)
    return {"ok": True, "voice_cast": [c.model_dump() for c in cast]}


@router.post("/voice-cast/upload-ref")
async def upload_voice_ref_audio(
    job_id: str,
    speaker: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    if not file.filename:
        raise HTTPException(status_code=400, detail="กรุณาเลือกไฟล์เสียงตัวอย่าง (.wav/.mp3)")

    ext = Path(file.filename).suffix.lower() or ".wav"
    refs_dir = job_manager.job_dir(job_id) / "voice_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    safe_sp = "".join(c if c.isalnum() or c in "_-" else "_" for c in speaker).strip() or "speaker"
    dest = refs_dir / f"{safe_sp}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    rel_path = job_manager.make_relative(job_id, dest)
    updated = False
    for entry in job.config.dubbing.voice_cast:
        if entry.speaker.strip() == speaker.strip():
            entry.ref_audio_path = rel_path
            updated = True
            break
    if not updated:
        job.config.dubbing.voice_cast.append(
            VoiceCastEntry(
                speaker=speaker.strip(),
                engine="f5_tts_thai",
                voice_id="custom_ref",
                ref_audio_path=rel_path,
            )
        )
    job_manager.save_job(job)
    return {"ok": True, "speaker": speaker, "ref_audio_path": rel_path}
