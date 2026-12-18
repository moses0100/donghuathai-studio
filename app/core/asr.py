"""Chinese speech-to-text transcription using faster-whisper."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Optional

from app.core.job_manager import JobManager, JobPausedError
from app.models.schemas import JobData, JobStatus, SubtitleSegment
from app.utils.ffmpeg_utils import extract_audio_for_asr, probe_media
from app.utils.srt_utils import write_srt_file

logger = logging.getLogger(__name__)

SUPPORTED_ASR_MODELS = [
    "small",
    "medium",
    "large-v3-turbo",
    "large-v3",
]

# Prompt guiding Whisper toward clean Simplified Chinese with punctuation
ZH_INITIAL_PROMPT = "以下是普通话简体中文动漫对话，请准确断句并使用简体中文标点符号。"

_model_lock = threading.Lock()
_cached_key: Optional[tuple[str, str, str]] = None
_cached_model: Any = None


def detect_best_device() -> tuple[str, str]:
    """Detect whether CUDA is usable via ctranslate2; return (device, compute_type)."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def resolve_device_and_compute(
    requested_device: str,
    requested_compute: str,
) -> tuple[str, str]:
    """Resolve 'auto' settings into concrete (device, compute_type)."""
    auto_dev, auto_comp = detect_best_device()
    device = auto_dev if requested_device in ("", "auto") else requested_device
    if requested_compute in ("", "auto"):
        compute_type = "float16" if device == "cuda" else "int8"
    else:
        compute_type = requested_compute
    return device, compute_type


def _get_whisper_model(model_name: str, device: str, compute_type: str) -> Any:
    """Load and cache a WhisperModel instance."""
    global _cached_key, _cached_model
    from faster_whisper import WhisperModel

    key = (model_name, device, compute_type)
    with _model_lock:
        if _cached_model is not None and _cached_key == key:
            return _cached_model

        # Release previous model before loading a different one
        _cached_model = None
        _cached_key = None

        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:
            if device == "cuda":
                logger.warning(
                    "CUDA initialization failed (%s). Falling back to CPU (int8).",
                    exc,
                )
                device = "cpu"
                compute_type = "int8"
                key = (model_name, device, compute_type)
                model = WhisperModel(
                    model_name,
                    device=device,
                    compute_type=compute_type,
                )
            else:
                raise

        _cached_model = model
        _cached_key = key
        return model


def unload_whisper_model() -> None:
    """Explicitly free the cached Whisper model to reclaim VRAM/RAM."""
    global _cached_key, _cached_model
    with _model_lock:
        _cached_model = None
        _cached_key = None


def run_asr(job_id: str, jm: JobManager) -> JobData:
    """Transcribe Chinese audio into timestamped segments and source_zh.srt."""
    job = jm.load_job(job_id)

    # Checkpoint skip: already have softsub or finished ASR
    if job.checkpoint.asr_done and job.segments:
        jm.append_log(
            job_id,
            "asr",
            f"ข้ามขั้นตอน ASR เนื่องจากมีซับต้นฉบับแล้ว ({len(job.segments)} บรรทัด)",
        )
        return job

    # Prefer clean Demucs-separated vocals if available for higher ASR accuracy
    vocals_path = jm.resolve_job_file(job_id, job.input.vocals_path)
    audio_path = (
        vocals_path
        if (vocals_path and vocals_path.exists())
        else jm.resolve_job_file(job_id, job.input.audio_path)
    )
    if not audio_path or not audio_path.exists():
        # Attempt to extract audio from video_path if present
        video_path = jm.resolve_job_file(job_id, job.input.video_path)
        if video_path and video_path.exists():
            wav_path = jm.source_dir(job_id) / "audio_16k.wav"
            extract_audio_for_asr(video_path, wav_path)
            job.input.audio_path = jm.make_relative(job_id, wav_path)
            jm.save_job(job)
            audio_path = wav_path
        else:
            raise FileNotFoundError("ไม่พบไฟล์เสียงหรือวิดีโอสำหรับถอดเสียง (ASR)")

    asr_cfg = job.config.asr
    device, compute_type = resolve_device_and_compute(
        asr_cfg.device,
        asr_cfg.compute_type,
    )

    jm.update_progress(
        job_id,
        status=JobStatus.ASR_RUNNING,
        stage="asr",
        progress=2.0,
        clear_error=True,
        message=f"กำลังโหลดโมเดล faster-whisper ({asr_cfg.model} | {device}/{compute_type})...",
    )

    try:
        jm.check_pause(job_id)
        model = _get_whisper_model(asr_cfg.model, device, compute_type)

        total_duration = job.input.duration_sec or 0.0
        if total_duration <= 0.0:
            try:
                total_duration = probe_media(audio_path)["duration_sec"]
            except Exception:
                total_duration = 0.0

        jm.update_progress(
            job_id,
            progress=8.0,
            message="กำลังถอดเสียงภาษาจีน...",
        )

        segments_iter, info = model.transcribe(
            str(audio_path),
            language=asr_cfg.language or "zh",
            beam_size=asr_cfg.beam_size,
            vad_filter=asr_cfg.vad_filter,
            vad_parameters={"min_silence_duration_ms": 400} if asr_cfg.vad_filter else None,
            initial_prompt=ZH_INITIAL_PROMPT,
            condition_on_previous_text=True,
        )

        if total_duration <= 0.0 and getattr(info, "duration", None):
            total_duration = float(info.duration)

        collected: list[SubtitleSegment] = []
        last_reported_pct = 8.0

        for seg in segments_iter:
            jm.check_pause(job_id)
            text = (seg.text or "").strip()
            if not text:
                continue

            start_ms = max(0, int(round(seg.start * 1000)))
            end_ms = max(start_ms + 250, int(round(seg.end * 1000)))

            collected.append(
                SubtitleSegment(
                    id=len(collected) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    zh=text,
                )
            )

            if total_duration > 0:
                pct = 8.0 + min(1.0, seg.end / total_duration) * 88.0
                if pct - last_reported_pct >= 2.5:
                    last_reported_pct = pct
                    jm.update_progress(
                        job_id,
                        progress=pct,
                        message=f"ถอดเสียงแล้ว {len(collected)} บรรทัด ({seg.end:.0f}s / {total_duration:.0f}s)",
                    )

        if not collected:
            raise RuntimeError("faster-whisper ไม่พบเสียงพูดในไฟล์นี้")

        srt_path = jm.source_dir(job_id) / "source_zh.srt"
        write_srt_file(srt_path, collected, mode="zh")

        job = jm.load_job(job_id)
        job.input.source_srt_path = jm.make_relative(job_id, srt_path)
        job.input.duration_sec = total_duration or job.input.duration_sec
        job.segments = collected
        job.checkpoint.total_segments = len(collected)
        job.checkpoint.asr_done = True
        jm.save_job(job)

        jm.update_progress(
            job_id,
            progress=100.0,
            message=f"ถอดเสียงจีนเสร็จสมบูรณ์ ({len(collected)} บรรทัด)",
        )
        return jm.load_job(job_id)

    except JobPausedError:
        jm.update_progress(
            job_id,
            status=JobStatus.PAUSED,
            message="หยุดการถอดเสียงชั่วคราวตามคำสั่งผู้ใช้",
        )
        raise
    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"ถอดเสียง (ASR) ล้มเหลว: {exc}",
            level="ERROR",
        )
        raise
