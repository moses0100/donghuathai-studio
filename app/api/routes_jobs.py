"""Job management, URL inspection, file upload, SSE progress stream, and export routes."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.config import load_runtime_settings
from app.core.downloader import (
    ingest_uploaded_file,
    inspect_url,
    parse_playlist_items,
)
from app.core.job_manager import job_manager
from app.core.pipeline import TargetStage, pipeline_runner
from app.models.schemas import (
    ASRConfig,
    DubbingConfig,
    GenrePreset,
    JobConfig,
    SourceType,
    TranslationConfig,
)
from app.utils.srt_utils import write_srt_file

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


class RunStageRequest(BaseModel):
    stage: TargetStage = "auto"
    force_glossary: bool = False


class JobConfigPatch(BaseModel):
    asr: Optional[dict[str, Any]] = None
    translation: Optional[dict[str, Any]] = None
    dubbing: Optional[dict[str, Any]] = None


def _build_job_config(
    genre_preset: str,
    asr_model: Optional[str],
    asr_device: Optional[str],
    batch_size: Optional[int],
    tts_voice: Optional[str],
    original_volume: Optional[float],
    separate_vocals: bool,
    bgm_volume: Optional[float],
    burn_subtitles: bool,
    export_format: str,
) -> JobConfig:
    rs = load_runtime_settings()
    try:
        preset_enum = GenrePreset(genre_preset)
    except ValueError:
        preset_enum = GenrePreset.SURVIVAL_HORROR

    return JobConfig(
        asr=ASRConfig(
            model=asr_model or rs.asr_model,
            device=asr_device or rs.asr_device,
            compute_type=rs.asr_compute_type,
        ),
        translation=TranslationConfig(
            provider=rs.active_provider,
            model=rs.active_model,
            genre_preset=preset_enum,
            batch_size=batch_size or rs.batch_size,
            context_window=rs.context_window,
            max_retries=rs.max_retries,
        ),
        dubbing=DubbingConfig(
            voice=tts_voice or rs.tts_voice,
            base_rate=rs.tts_base_rate,
            max_atempo=rs.max_atempo,
            min_gap_ms=rs.min_gap_ms,
            original_volume=original_volume if original_volume is not None else rs.original_volume,
            separate_vocals=separate_vocals,
            separator_model=rs.separator_model,
            bgm_volume=bgm_volume if bgm_volume is not None else rs.bgm_volume,
            burn_subtitles=burn_subtitles,
            export_format=export_format if export_format in ("mp4", "mp3", "both") else "mp4",
        ),
    )


@router.get("")
def list_jobs() -> dict[str, Any]:
    jobs = job_manager.list_jobs()
    return {
        "jobs": [
            {
                **j.model_dump(),
                "is_running": pipeline_runner.is_running(j.id),
            }
            for j in jobs
        ]
    }


@router.post("/inspect-url")
async def api_inspect_url(
    url: str = Form(...),
    cookies: Optional[UploadFile] = File(default=None),
) -> dict[str, Any]:
    tmp_cookie: Optional[Path] = None
    try:
        if cookies and cookies.filename:
            fd, tmp_name = tempfile.mkstemp(suffix=".txt")
            tmp_cookie = Path(tmp_name)
            with open(fd, "wb") as f:
                f.write(await cookies.read())
        result = inspect_url(url.strip(), cookies_path=tmp_cookie)
        return result.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_cookie and tmp_cookie.exists():
            tmp_cookie.unlink(missing_ok=True)


@router.post("/from-url")
async def create_jobs_from_url(
    url: str = Form(...),
    title: str = Form(default=""),
    playlist_items: str = Form(default=""),
    total_entries: int = Form(default=1),
    genre_preset: str = Form(default="survival_horror"),
    asr_model: Optional[str] = Form(default=None),
    asr_device: Optional[str] = Form(default=None),
    batch_size: Optional[int] = Form(default=None),
    tts_voice: Optional[str] = Form(default=None),
    original_volume: Optional[float] = Form(default=None),
    separate_vocals: bool = Form(default=True),
    bgm_volume: Optional[float] = Form(default=None),
    burn_subtitles: bool = Form(default=False),
    export_format: str = Form(default="both"),
    auto_start: bool = Form(default=True),
    cookies: Optional[UploadFile] = File(default=None),
) -> dict[str, Any]:
    cookie_bytes = await cookies.read() if (cookies and cookies.filename) else None

    cfg = _build_job_config(
        genre_preset=genre_preset,
        asr_model=asr_model,
        asr_device=asr_device,
        batch_size=batch_size,
        tts_voice=tts_voice,
        original_volume=original_volume,
        separate_vocals=separate_vocals,
        bgm_volume=bgm_volume,
        burn_subtitles=burn_subtitles,
        export_format=export_format,
    )

    indices: list[Optional[int]] = [None]
    if playlist_items.strip():
        parsed = parse_playlist_items(playlist_items.strip(), max(1, total_entries, 999))
        if parsed:
            indices = parsed

    # Share a single glossary_id across multi-part episodes from the same URL
    shared_glossary_id = f"g_{job_manager.generate_job_id()}" if len(indices) > 1 else None
    created_jobs = []

    for idx in indices:
        ep_label = f"p{idx:02d}" if idx is not None else None
        base_title = title.strip() or url.strip()[:60]
        job_title = f"{base_title} ({ep_label})" if ep_label else base_title

        job = job_manager.create_job(
            title=job_title,
            source_type=SourceType.URL,
            url=url.strip(),
            playlist_item=str(idx) if idx is not None else None,
            episode_label=ep_label,
            glossary_id=shared_glossary_id,
            config=cfg.model_copy(deep=True),
        )
        if cookie_bytes:
            (job_manager.job_dir(job.job_id) / "cookies.txt").write_bytes(cookie_bytes)
            job.input.has_cookies = True
            job_manager.save_job(job)

        if auto_start:
            pipeline_runner.submit(job.job_id, target_stage="prepare")

        created_jobs.append(job.model_dump())

    return {"ok": True, "jobs": created_jobs}


@router.post("/upload")
async def create_job_from_upload(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    genre_preset: str = Form(default="survival_horror"),
    asr_model: Optional[str] = Form(default=None),
    asr_device: Optional[str] = Form(default=None),
    batch_size: Optional[int] = Form(default=None),
    tts_voice: Optional[str] = Form(default=None),
    original_volume: Optional[float] = Form(default=None),
    separate_vocals: bool = Form(default=True),
    bgm_volume: Optional[float] = Form(default=None),
    burn_subtitles: bool = Form(default=False),
    export_format: str = Form(default="both"),
    auto_start: bool = Form(default=True),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="กรุณาเลือกไฟล์ที่ต้องการอัปโหลด")

    ext = Path(file.filename).suffix.lower()
    src_type = (
        SourceType.UPLOAD_SRT
        if ext in (".srt", ".vtt")
        else SourceType.UPLOAD_AUDIO
        if ext in (".mp3", ".wav", ".m4a", ".flac", ".ogg")
        else SourceType.UPLOAD_VIDEO
    )

    cfg = _build_job_config(
        genre_preset=genre_preset,
        asr_model=asr_model,
        asr_device=asr_device,
        batch_size=batch_size,
        tts_voice=tts_voice,
        original_volume=original_volume,
        separate_vocals=separate_vocals,
        bgm_volume=bgm_volume,
        burn_subtitles=burn_subtitles,
        export_format=export_format,
    )

    job = job_manager.create_job(
        title=title.strip() or Path(file.filename).stem,
        source_type=src_type,
        config=cfg,
        original_filename=file.filename,
    )

    dest = job_manager.source_dir(job.job_id) / f"uploaded{ext}"
    with dest.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    try:
        updated = ingest_uploaded_file(job.job_id, dest, job_manager)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if auto_start:
        pipeline_runner.submit(job.job_id, target_stage="prepare")

    return {"ok": True, "job": updated.model_dump()}


@router.get("/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    glossary = job_manager.load_glossary(job_id)
    return {
        "job": job.model_dump(),
        "glossary": glossary.model_dump(),
        "is_running": pipeline_runner.is_running(job_id),
    }


@router.patch("/{job_id}/config")
def update_job_config(job_id: str, patch: JobConfigPatch) -> dict[str, Any]:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    cfg_dict = job.config.model_dump()
    if patch.asr:
        cfg_dict["asr"].update(patch.asr)
    if patch.translation:
        cfg_dict["translation"].update(patch.translation)
    if patch.dubbing:
        cfg_dict["dubbing"].update(patch.dubbing)

    job.config = JobConfig.model_validate(cfg_dict)
    job_manager.save_job(job)
    return {"ok": True, "config": job.config.model_dump()}


@router.post("/{job_id}/run")
def run_job_stage(job_id: str, req: RunStageRequest) -> dict[str, Any]:
    try:
        job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    started = pipeline_runner.submit(
        job_id,
        target_stage=req.stage,
        force_glossary=req.force_glossary,
    )
    if not started:
        raise HTTPException(status_code=409, detail="โปรเจกต์นี้กำลังทำงานอยู่แล้ว")
    return {"ok": True, "job_id": job_id, "stage": req.stage}


@router.post("/{job_id}/pause")
def pause_job(job_id: str) -> dict[str, Any]:
    pipeline_runner.pause(job_id)
    return {"ok": True, "job_id": job_id}


@router.delete("/{job_id}")
def delete_job(job_id: str) -> dict[str, Any]:
    deleted = job_manager.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้")
    return {"ok": True}


@router.get("/{job_id}/events")
async def job_events_sse(job_id: str) -> StreamingResponse:
    async def _stream():
        async for ev in job_manager.subscribe(job_id):
            event_name = ev.get("event", "message")
            data_str = json.dumps(ev.get("data", {}), ensure_ascii=False)
            yield f"event: {event_name}\ndata: {data_str}\n\n"

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{job_id}/export/{artifact}")
def export_artifact(
    job_id: str,
    artifact: Literal["srt_th", "srt_bilingual", "srt_zh", "mp3", "mp4"],
) -> FileResponse:
    try:
        job = job_manager.load_job(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="ไม่พบโปรเจกต์นี้") from exc

    out_dir = job_manager.output_dir(job_id)
    safe_stem = "".join(c if c.isalnum() or c in " _-()[]" else "_" for c in job.title).strip()[:60] or job_id

    if artifact == "srt_th":
        path = write_srt_file(out_dir / "sub_th.srt", job.segments, mode="th")
        return FileResponse(path, filename=f"{safe_stem}_TH.srt", media_type="text/plain; charset=utf-8")

    if artifact == "srt_bilingual":
        path = write_srt_file(out_dir / "sub_zh_th.srt", job.segments, mode="bilingual")
        return FileResponse(path, filename=f"{safe_stem}_ZH_TH.srt", media_type="text/plain; charset=utf-8")

    if artifact == "srt_zh":
        path = write_srt_file(out_dir / "sub_zh.srt", job.segments, mode="zh")
        return FileResponse(path, filename=f"{safe_stem}_ZH.srt", media_type="text/plain; charset=utf-8")

    if artifact == "mp3":
        path = job_manager.resolve_job_file(job_id, job.outputs.audio_mp3)
        if not path or not path.exists():
            raise HTTPException(status_code=404, detail="ยังไม่ได้สร้างไฟล์เสียง MP3")
        return FileResponse(path, filename=f"{safe_stem}_TH_dub.mp3", media_type="audio/mpeg")

    if artifact == "mp4":
        path = job_manager.resolve_job_file(job_id, job.outputs.video_mp4)
        if not path or not path.exists():
            raise HTTPException(status_code=404, detail="ยังไม่ได้สร้างไฟล์วิดีโอ MP4")
        return FileResponse(path, filename=f"{safe_stem}_TH_dub.mp4", media_type="video/mp4")

    raise HTTPException(status_code=400, detail="ไม่รองรับประเภทไฟล์ที่ระบุ")
