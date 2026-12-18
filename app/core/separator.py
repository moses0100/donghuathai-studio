"""Vocal separation (Demucs) to strip Chinese speech and preserve 100% crisp BGM & SFX."""

from __future__ import annotations

import importlib.util
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from app.core.job_manager import JobManager, JobPausedError
from app.models.schemas import JobData, JobStatus
from app.utils.ffmpeg_utils import (
    FFmpegError,
    extract_audio_for_asr,
    get_ffmpeg_bin,
    probe_media,
)

logger = logging.getLogger(__name__)

# Split audio into 10-minute chunks so 3-hour donghua compilations never OOM in Demucs
DEFAULT_CHUNK_SEC = 600


def check_demucs_available() -> dict[str, Any]:
    """Check if demucs & torch are installed and whether CUDA is available for separation."""
    has_demucs = importlib.util.find_spec("demucs") is not None
    cuda_ok = False
    if has_demucs:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
    return {
        "available": has_demucs,
        "device": "cuda" if cuda_ok else "cpu",
    }


def _extract_stereo_wav(input_media: Path, output_wav: Path) -> Path:
    """Extract 44.1kHz stereo 16-bit WAV suitable for Demucs."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_media),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav.exists():
        raise FFmpegError(f"แยกเสียงสำหรับ Demucs ไม่สำเร็จ: {proc.stderr[-400:]}")
    return output_wav


def _split_audio_chunks(input_wav: Path, chunks_dir: Path, chunk_sec: int = DEFAULT_CHUNK_SEC) -> list[Path]:
    """Split a long WAV into sequential chunk files using ffmpeg segment muxer."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()
    pattern = str(chunks_dir / "chunk_%04d.wav")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_wav),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_sec),
        "-c",
        "copy",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise FFmpegError(f"แบ่งไฟล์เสียงเป็นช่วงไม่สำเร็จ: {proc.stderr[-400:]}")
    chunks = sorted(chunks_dir.glob("chunk_*.wav"))
    if not chunks:
        raise FFmpegError("ไม่พบไฟล์เสียงที่แบ่งไว้")
    return chunks


def _concat_wav_files(files: list[Path], output_wav: Path) -> Path:
    """Losslessly concatenate WAV files using ffmpeg concat demuxer."""
    if len(files) == 1:
        shutil.copy2(files[0], output_wav)
        return output_wav

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    list_file = output_wav.parent / f".concat_{output_wav.stem}.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in files]
    list_file.write_text("\n".join(lines), encoding="utf-8")

    ffmpeg = get_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(output_wav),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not output_wav.exists():
            raise FFmpegError(f"รวมไฟล์เสียงที่แยกแล้วไม่สำเร็จ: {proc.stderr[-400:]}")
        return output_wav
    finally:
        list_file.unlink(missing_ok=True)


def _run_demucs_single(
    input_wav: Path,
    out_dir: Path,
    model_name: str,
    device: str,
) -> tuple[Path, Path]:
    """Run demucs --two-stems=vocals on one WAV file and return (vocals_wav, no_vocals_wav)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-n",
        model_name,
        "-d",
        device,
        "-o",
        str(out_dir),
        str(input_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Demucs ล้มเหลว: {(proc.stderr or proc.stdout)[-500:]}")

    stem_dir = out_dir / model_name / input_wav.stem
    vocals = stem_dir / "vocals.wav"
    no_vocals = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not no_vocals.exists():
        raise RuntimeError(f"ไม่พบไฟล์ผลลัพธ์ vocals.wav / no_vocals.wav ใน {stem_dir}")
    return vocals, no_vocals


def run_vocal_separation(
    job_id: str,
    jm: JobManager,
    *,
    force: bool = False,
    chunk_sec: int = DEFAULT_CHUNK_SEC,
) -> JobData:
    """Separate Chinese vocals from BGM & SFX using Demucs (chunked for long videos)."""
    job = jm.load_job(job_id)

    if not job.config.dubbing.separate_vocals and not force:
        return job

    if job.checkpoint.separation_done and not force:
        bgm_p = jm.resolve_job_file(job_id, job.input.bgm_sfx_path)
        if bgm_p and bgm_p.exists():
            jm.append_log(job_id, "separate", "ข้ามขั้นตอนแยกเสียง (มีไฟล์ BGM/SFX แยกไว้แล้ว)")
            return job

    # Locate source media (video or audio)
    orig_video = jm.resolve_job_file(job_id, job.input.video_path)
    orig_audio = jm.resolve_job_file(job_id, job.input.audio_path)
    media_src = orig_video if (orig_video and orig_video.exists()) else orig_audio

    if not media_src or not media_src.exists():
        jm.append_log(job_id, "separate", "ไม่มีไฟล์เสียง/วิดีโอต้นฉบับ (เช่น อัปโหลดเฉพาะ .srt) ข้ามการแยกเสียง")
        return job

    demucs_info = check_demucs_available()
    if not demucs_info["available"]:
        msg = "ยังไม่ได้ติดตั้ง Demucs (pip install demucs) จะใช้โหมดลดเสียงต้นฉบับแทน"
        jm.append_log(job_id, "separate", msg, level="WARNING")
        if force:
            raise RuntimeError(msg)
        return job

    model_name = job.config.dubbing.separator_model or "htdemucs"
    device = demucs_info["device"]
    src_dir = jm.source_dir(job_id)

    jm.update_progress(
        job_id,
        status=JobStatus.SEPARATING,
        stage="separate",
        progress=3.0,
        clear_error=True,
        message=f"กำลังเตรียมแยกเสียงพูดจีนออกจาก BGM/SFX ด้วย Demucs ({model_name} | {device})...",
    )

    try:
        jm.check_pause(job_id)
        with tempfile.TemporaryDirectory(prefix="dts_demucs_") as tmp:
            tmp_path = Path(tmp)
            full_stereo = tmp_path / "full_stereo.wav"
            _extract_stereo_wav(media_src, full_stereo)

            dur_sec = probe_media(full_stereo)["duration_sec"]
            if dur_sec > chunk_sec * 1.15:
                chunks = _split_audio_chunks(full_stereo, tmp_path / "chunks", chunk_sec=chunk_sec)
            else:
                chunks = [full_stereo]

            vocals_parts: list[Path] = []
            bgm_parts: list[Path] = []
            total_chunks = len(chunks)

            for idx, chunk_wav in enumerate(chunks, start=1):
                jm.check_pause(job_id)
                pct_start = 8.0 + ((idx - 1) / total_chunks) * 82.0
                jm.update_progress(
                    job_id,
                    progress=pct_start,
                    message=f"Demucs กำลังแยกเสียงช่วงที่ {idx}/{total_chunks}...",
                )
                v_part, b_part = _run_demucs_single(
                    input_wav=chunk_wav,
                    out_dir=tmp_path / f"out_{idx:04d}",
                    model_name=model_name,
                    device=device,
                )
                vocals_parts.append(v_part)
                bgm_parts.append(b_part)

            jm.update_progress(job_id, progress=92.0, message="กำลังรวมแทร็กเสียงพูด (Vocals) และ BGM/SFX...")
            final_vocals = src_dir / "vocals.wav"
            final_bgm = src_dir / "bgm_sfx.wav"
            _concat_wav_files(vocals_parts, final_vocals)
            _concat_wav_files(bgm_parts, final_bgm)

            # Prepare 16kHz mono vocals WAV for cleaner faster-whisper ASR
            vocals_16k = src_dir / "vocals_16k.wav"
            extract_audio_for_asr(final_vocals, vocals_16k)

        job = jm.load_job(job_id)
        job.input.vocals_path = jm.make_relative(job_id, vocals_16k)
        job.input.bgm_sfx_path = jm.make_relative(job_id, final_bgm)
        job.checkpoint.separation_done = True
        jm.save_job(job)

        jm.update_progress(
            job_id,
            progress=100.0,
            message="แยกเสียงพูดจีนออกจาก BGM/SFX เรียบร้อยแล้ว! (พร้อมถอดเสียงชัดๆ และมิกซ์ BGM 100%)",
        )
        return jm.load_job(job_id)

    except JobPausedError:
        jm.update_progress(
            job_id,
            status=JobStatus.PAUSED,
            message="หยุดการแยกเสียงชั่วคราวตามคำสั่งผู้ใช้",
        )
        raise
    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"แยกเสียงด้วย Demucs ล้มเหลว: {exc}",
            level="ERROR",
        )
        raise
