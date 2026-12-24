"""Smart Thai TTS Dubbing, Dynamic atempo Sync, Anti-Overlap Timeline, and FFmpeg Mixing."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.core.job_manager import JobManager, JobPausedError
from app.core.tts_engines import synthesize_line_async
from app.models.schemas import (
    DubbingConfig,
    JobData,
    JobStatus,
    SegmentDubInfo,
    SubtitleSegment,
    VoiceCastEntry,
)
from app.utils.ffmpeg_utils import FFmpegError, get_audio_duration_ms, get_ffmpeg_bin
from app.utils.srt_utils import write_srt_file

logger = logging.getLogger(__name__)

THAI_VOICES: list[dict[str, str]] = [
    {
        "id": "th-TH-NiwatNeural",
        "name": "นิวัฒน์ (ชาย - NiwatNeural)",
        "gender": "male",
        "description": "เสียงผู้ชายไทยโทนชัด สุขุม เหมาะกับพระเอก/เล่าเรื่อง",
    },
    {
        "id": "th-TH-PremwadeeNeural",
        "name": "เปรมวดี (หญิง - PremwadeeNeural)",
        "gender": "female",
        "description": "เสียงผู้หญิงไทยโทนเป็นธรรมชาติ เหมาะกับนางเอก/เล่าเรื่อง",
    },
]

PCM_SAMPLE_RATE = 44100
PCM_CHANNELS = 2
PCM_SAMPLE_WIDTH = 2  # 16-bit PCM
BYTES_PER_MS = (PCM_SAMPLE_RATE * PCM_CHANNELS * PCM_SAMPLE_WIDTH) / 1000.0


@dataclass
class PlannedClip:
    segment_id: int
    source_mp3: Path
    raw_duration_ms: int
    applied_atempo: float
    placed_start_ms: int
    placed_end_ms: int
    text_hash: str


# ------------------------------------------------------------------
# Helpers: Hash, Duration, FFmpeg atempo Filter
# ------------------------------------------------------------------


def compute_tts_hash(
    text: str,
    voice: str,
    base_rate: str,
    *,
    engine: str = "edge_tts",
    pitch: str = "+0Hz",
    emotion: str = "normal",
    ref_audio: str = "",
) -> str:
    payload = f"{engine}|{voice}|{base_rate}|{pitch}|{emotion}|{ref_audio}|{text.strip()}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:10]


def resolve_segment_cast(
    seg: SubtitleSegment,
    dub_cfg: DubbingConfig,
) -> VoiceCastEntry:
    """Resolve the VoiceCastEntry to use for a given segment's speaker."""
    if dub_cfg.enable_multi_speaker and dub_cfg.voice_cast:
        sp = (seg.speaker or "ผู้บรรยาย").strip()
        for entry in dub_cfg.voice_cast:
            if entry.speaker.strip() == sp:
                return entry
    return VoiceCastEntry(
        speaker=seg.speaker or "ผู้บรรยาย",
        engine=dub_cfg.tts_engine or "edge_tts",
        voice_id=dub_cfg.voice or "th-TH-NiwatNeural",
        pitch="+0Hz",
        rate=dub_cfg.base_rate or "+0%",
    )


def measure_mp3_duration_ms(path: Path) -> int:
    """Fast MP3 duration probe via mutagen, with ffprobe fallback."""
    try:
        from mutagen.mp3 import MP3

        audio = MP3(str(path))
        if audio.info and audio.info.length > 0:
            return int(round(audio.info.length * 1000))
    except Exception:
        pass
    return get_audio_duration_ms(path)


def build_atempo_filter(tempo: float) -> str:
    """Build a valid FFmpeg atempo filter chain (each stage within [0.5, 2.0])."""
    t = max(0.5, float(tempo))
    if abs(t - 1.0) < 0.01:
        return "anull"
    stages: list[str] = []
    while t > 2.0:
        stages.append("atempo=2.0")
        t /= 2.0
    while t < 0.5:
        stages.append("atempo=0.5")
        t /= 0.5
    stages.append(f"atempo={t:.4f}")
    return ",".join(stages)


def escape_ffmpeg_subtitle_path(path: Path) -> str:
    """Escape a Windows or POSIX file path for FFmpeg's subtitles filter."""
    s = path.resolve().as_posix()
    # Escape drive colon (e.g. C:/... -> C\:/...) and single quotes
    s = s.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return s


# ------------------------------------------------------------------
# Step 1: Anti-Overlap + Dynamic atempo Timeline Planner
# ------------------------------------------------------------------


def plan_dubbing_timeline(
    segments: list[SubtitleSegment],
    raw_durations_ms: dict[int, int],
    source_files: dict[int, Path],
    text_hashes: dict[int, str],
    *,
    max_atempo: float = 1.35,
    min_gap_ms: int = 80,
) -> list[PlannedClip]:
    """Compute non-overlapping start/end times and natural dynamic atempo per line.

    Strategy:
    - Never overlap the previous line (`placed_start_ms >= cursor_ms`).
    - Borrow available silence before the next line's `start_ms` before accelerating.
    - If speech still exceeds the available window, apply dynamic `atempo` capped at `max_atempo` (e.g. 1.35x).
    - If still slightly longer than the gap even at `max_atempo`, gently shift the next line forward
      instead of cutting off speech mid-sentence; future silent pauses naturally pull sync back.
    """
    planned: list[PlannedClip] = []
    valid_segs = [
        s for s in segments if s.id in raw_durations_ms and raw_durations_ms[s.id] > 0
    ]
    cursor_ms = 0

    for idx, seg in enumerate(valid_segs):
        raw_dur = raw_durations_ms[seg.id]
        placed_start = max(seg.start_ms, cursor_ms)

        next_seg = valid_segs[idx + 1] if idx + 1 < len(valid_segs) else None
        slot_ms = max(250, seg.end_ms - placed_start)

        if next_seg is not None:
            gap_window = next_seg.start_ms - min_gap_ms - placed_start
            # Allow borrowing silence after seg.end_ms up to next_seg.start_ms - min_gap_ms
            available_ms = max(250, gap_window)
        else:
            # Final line: no next line to collide with, keep natural 1.0x speed
            available_ms = max(slot_ms, raw_dur)

        if raw_dur <= available_ms:
            applied_atempo = 1.0
            effective_dur = raw_dur
        else:
            needed_ratio = raw_dur / float(available_ms)
            applied_atempo = min(max(1.0, max_atempo), round(needed_ratio, 3))
            effective_dur = int(round(raw_dur / applied_atempo))

        placed_end = placed_start + effective_dur
        cursor_ms = placed_end + min_gap_ms

        planned.append(
            PlannedClip(
                segment_id=seg.id,
                source_mp3=source_files[seg.id],
                raw_duration_ms=raw_dur,
                applied_atempo=applied_atempo,
                placed_start_ms=placed_start,
                placed_end_ms=placed_end,
                text_hash=text_hashes[seg.id],
            )
        )

    return planned


# ------------------------------------------------------------------
# Step 2: Edge-TTS Synthesis with Content-Hash Cache
# ------------------------------------------------------------------


async def _synthesize_single_edge_tts(
    text: str,
    voice: str,
    rate: str,
    out_path: Path,
    retries: int = 3,
) -> Path:
    import edge_tts

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".mp3.tmp")
    last_exc: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
            await comm.save(str(tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 100:
                tmp_path.replace(out_path)
                return out_path
            raise RuntimeError("edge-tts returned empty audio file")
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                await asyncio.sleep(1.5 * attempt)

    raise RuntimeError(f"edge-tts ล้มเหลวหลังลอง {retries} ครั้ง: {last_exc}")


async def _synthesize_all_lines_async(
    job_id: str,
    segments: list[SubtitleSegment],
    dub_cfg: DubbingConfig,
    cache_dir: Path,
    jm: JobManager,
    concurrency: int = 4,
) -> tuple[dict[int, Path], dict[int, int], dict[int, str]]:
    """Synthesize all Thai lines concurrently with multi-speaker casting & content-hash caching."""
    # Limit concurrency for Cloud/Local heavy TTS engines to avoid rate limits/VRAM OOM
    eff_conc = 2 if dub_cfg.tts_engine in ("gemini_tts", "f5_tts_thai", "elevenlabs") else concurrency
    sem = asyncio.Semaphore(eff_conc)
    total = len(segments)
    completed = 0
    files_map: dict[int, Path] = {}
    dur_map: dict[int, int] = {}
    hash_map: dict[int, str] = {}

    async def _worker(seg: SubtitleSegment) -> None:
        nonlocal completed
        jm.check_pause(job_id)

        text = (seg.th or "").strip()
        if not text:
            completed += 1
            return

        cast = resolve_segment_cast(seg, dub_cfg)
        ref_path = jm.resolve_job_file(job_id, cast.ref_audio_path) if cast.ref_audio_path else None
        h = compute_tts_hash(
            text=text,
            voice=cast.voice_id,
            base_rate=cast.rate or dub_cfg.base_rate,
            engine=cast.engine,
            pitch=cast.pitch,
            emotion=seg.emotion or "normal",
            ref_audio=cast.ref_audio_path or "",
        )
        out_mp3 = cache_dir / f"{seg.id:05d}_{h}.mp3"

        if not (out_mp3.exists() and out_mp3.stat().st_size > 100):
            async with sem:
                jm.check_pause(job_id)
                await synthesize_line_async(
                    engine=cast.engine,
                    text=text,
                    voice_id=cast.voice_id,
                    rate=cast.rate or dub_cfg.base_rate,
                    pitch=cast.pitch or "+0Hz",
                    emotion=seg.emotion or "normal",
                    ref_audio_path=ref_path,
                    ref_text=cast.ref_text or "",
                    out_mp3=out_mp3,
                )

        dur_ms = measure_mp3_duration_ms(out_mp3)
        files_map[seg.id] = out_mp3
        dur_map[seg.id] = dur_ms
        hash_map[seg.id] = h

        completed += 1
        if completed % 10 == 0 or completed == total:
            pct = (completed / max(1, total)) * 65.0
            jm.update_progress(
                job_id,
                progress=pct,
                message=f"สร้างเสียงพากย์แล้ว {completed}/{total} บรรทัด",
            )

    tasks = [asyncio.create_task(_worker(seg)) for seg in segments]
    await asyncio.gather(*tasks)
    return files_map, dur_map, hash_map


def synthesize_preview_audio(
    text: str,
    voice: str,
    base_rate: str,
    out_path: Path,
    *,
    engine: str = "edge_tts",
    pitch: str = "+0Hz",
    emotion: str = "normal",
    ref_audio_path: Optional[Path] = None,
    ref_text: str = "",
) -> Path:
    """Synchronously synthesize a single preview line using any configured TTS engine."""
    return asyncio.run(
        synthesize_line_async(
            engine=engine,
            text=text.strip(),
            voice_id=voice,
            rate=base_rate,
            pitch=pitch,
            emotion=emotion,
            ref_audio_path=ref_audio_path,
            ref_text=ref_text,
            out_mp3=out_path,
        )
    )


# ------------------------------------------------------------------
# Step 3: Render Adjusted Clips & Sample-Accurate Voice Track Assembly
# ------------------------------------------------------------------


def _render_clip_to_pcm_wav(clip: PlannedClip, wav_dir: Path) -> tuple[int, Path]:
    """Decode MP3 (applying dynamic atempo if > 1.01) into standard 44.1kHz stereo 16-bit PCM WAV."""
    tempo_tag = f"{int(round(clip.applied_atempo * 100)):03d}"
    out_wav = wav_dir / f"{clip.segment_id:05d}_{clip.text_hash}_t{tempo_tag}.wav"
    if out_wav.exists() and out_wav.stat().st_size > 44:
        return clip.segment_id, out_wav

    ffmpeg = get_ffmpeg_bin()
    af = build_atempo_filter(clip.applied_atempo)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(clip.source_mp3),
        "-af",
        af,
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(PCM_SAMPLE_RATE),
        "-ac",
        str(PCM_CHANNELS),
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_wav.exists():
        raise FFmpegError(
            f"ปรับความเร็วเสียงบรรทัด #{clip.segment_id} ไม่สำเร็จ: {proc.stderr[-300:]}"
        )
    return clip.segment_id, out_wav


def assemble_voice_track_wav(
    planned: list[PlannedClip],
    wav_paths: dict[int, Path],
    output_wav: Path,
    target_total_ms: int = 0,
) -> Path:
    """Assemble strictly non-overlapping clips into one sample-accurate WAV without FFmpeg CLI limits."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    frame_size = PCM_CHANNELS * PCM_SAMPLE_WIDTH
    silence_chunk = b"\x00" * (PCM_SAMPLE_RATE * frame_size)  # 1 second of silence

    def _write_silence_frames(wf: wave.Wave_write, num_frames: int) -> None:
        remaining_bytes = num_frames * frame_size
        while remaining_bytes > 0:
            take = min(len(silence_chunk), remaining_bytes)
            wf.writeframes(silence_chunk[:take])
            remaining_bytes -= take

    written_frames = 0
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(PCM_CHANNELS)
        wf.setsampwidth(PCM_SAMPLE_WIDTH)
        wf.setframerate(PCM_SAMPLE_RATE)

        for clip in planned:
            clip_wav = wav_paths.get(clip.segment_id)
            if not clip_wav or not clip_wav.exists():
                continue

            target_start_frame = int(round((clip.placed_start_ms / 1000.0) * PCM_SAMPLE_RATE))
            if target_start_frame > written_frames:
                _write_silence_frames(wf, target_start_frame - written_frames)
                written_frames = target_start_frame

            with wave.open(str(clip_wav), "rb") as rf:
                while True:
                    frames = rf.readframes(PCM_SAMPLE_RATE)
                    if not frames:
                        break
                    wf.writeframes(frames)
                    written_frames += len(frames) // frame_size

        # Pad trailing silence to match original video length if longer
        if target_total_ms > 0:
            target_end_frame = int(round((target_total_ms / 1000.0) * PCM_SAMPLE_RATE))
            if target_end_frame > written_frames:
                _write_silence_frames(wf, target_end_frame - written_frames)

    return output_wav


# ------------------------------------------------------------------
# Step 4: FFmpeg Audio Mixing & Video Export
# ------------------------------------------------------------------


def _mix_audio_to_mp3(
    voice_wav: Path,
    original_media: Optional[Path],
    output_mp3: Path,
    original_volume: float,
) -> Path:
    """Mix Thai voice track over ducked original audio (e.g. 15-20%) into 192kbps MP3."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()

    if original_media and original_media.exists() and original_volume > 0.001:
        vol = max(0.0, min(1.0, float(original_volume)))
        filter_complex = (
            f"[0:a]volume={vol:.3f}[orig];"
            f"[1:a]volume=1.0[dub];"
            f"[orig][dub]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.95[mix]"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(original_media),
            "-i",
            str(voice_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "[mix]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_mp3),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(voice_wav),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_mp3),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_mp3.exists():
        raise FFmpegError(f"มิกซ์เสียง MP3 ไม่สำเร็จ: {proc.stderr[-500:]}")
    return output_mp3


def _mux_video_mp4(
    original_video: Path,
    mixed_audio_mp3: Path,
    output_mp4: Path,
    *,
    burn_subtitles: bool = False,
    subtitle_srt: Optional[Path] = None,
) -> Path:
    """Mux original video with dubbed Thai audio track (optionally burning in Thai subtitles)."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()

    if burn_subtitles and subtitle_srt and subtitle_srt.exists():
        sub_escaped = escape_ffmpeg_subtitle_path(subtitle_srt)
        vf = (
            f"subtitles='{sub_escaped}':"
            "force_style='FontName=Tahoma,FontSize=20,PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=24'"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(original_video),
            "-i",
            str(mixed_audio_mp3),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_mp4),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(original_video),
            "-i",
            str(mixed_audio_mp3),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_mp4),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_mp4.exists():
        raise FFmpegError(f"รวมไฟล์วิดีโอ MP4 ไม่สำเร็จ: {proc.stderr[-500:]}")
    return output_mp4


# ------------------------------------------------------------------
# Main Pipeline Entrypoint
# ------------------------------------------------------------------


def run_dubbing(job_id: str, jm: JobManager) -> JobData:
    """Full Phase 3 pipeline: Edge-TTS -> Dynamic atempo Plan -> Voice Track -> Audio/Video Mix."""
    job = jm.load_job(job_id)
    if not job.segments:
        raise ValueError("ยังไม่มีซับไตเติลสำหรับสร้างเสียงพากย์")

    if not any(s.th.strip() for s in job.segments):
        raise ValueError("ยังไม่มีคำแปลภาษาไทย กรุณาแปลซับก่อนเริ่มพากย์เสียง")

    dub_cfg = job.config.dubbing
    cache_dir = jm.tts_cache_dir(job_id)
    wav_dir = cache_dir / "wav_rendered"
    wav_dir.mkdir(parents=True, exist_ok=True)
    out_dir = jm.output_dir(job_id)

    jm.update_progress(
        job_id,
        status=JobStatus.DUBBING,
        stage="dub",
        progress=2.0,
        clear_error=True,
        message=f"เริ่มสร้างเสียงพากย์ไทย ({dub_cfg.voice} | rate {dub_cfg.base_rate}) ทั้งหมด {len(job.segments)} บรรทัด...",
    )

    try:
        # 1. Synthesize all Thai lines via multi-engine TTS (with cache & multi-speaker casting)
        files_map, dur_map, hash_map = asyncio.run(
            _synthesize_all_lines_async(
                job_id=job_id,
                segments=job.segments,
                dub_cfg=dub_cfg,
                cache_dir=cache_dir,
                jm=jm,
            )
        )

        jm.check_pause(job_id)

        # 2. Plan non-overlapping timeline with dynamic atempo
        jm.update_progress(
            job_id,
            progress=68.0,
            message=f"กำลังคำนวณจังหวะเสียงพากย์และ Dynamic atempo (สูงสุด {dub_cfg.max_atempo:.2f}x)...",
        )
        planned = plan_dubbing_timeline(
            segments=job.segments,
            raw_durations_ms=dur_map,
            source_files=files_map,
            text_hashes=hash_map,
            max_atempo=dub_cfg.max_atempo,
            min_gap_ms=dub_cfg.min_gap_ms,
        )

        sped_up_count = sum(1 for c in planned if c.applied_atempo > 1.01)
        jm.append_log(
            job_id,
            "dub",
            f"วางไทม์ไลน์เสร็จสิ้น {len(planned)} คลิป (เร่ง atempo {sped_up_count} ประโยค, สูงสุด {max((c.applied_atempo for c in planned), default=1.0):.2f}x)",
        )

        # Save dub info back into job.segments checkpoint
        planned_by_id = {c.segment_id: c for c in planned}
        job = jm.load_job(job_id)
        for seg in job.segments:
            c = planned_by_id.get(seg.id)
            if c:
                seg.dub = SegmentDubInfo(
                    audio_file=jm.make_relative(job_id, c.source_mp3),
                    text_hash=c.text_hash,
                    raw_duration_ms=c.raw_duration_ms,
                    applied_atempo=c.applied_atempo,
                    placed_start_ms=c.placed_start_ms,
                    placed_end_ms=c.placed_end_ms,
                )
        job.checkpoint.last_dubbed_segment_id = planned[-1].segment_id if planned else 0
        jm.save_job(job)

        # 3. Render clips to standardized PCM WAV with dynamic atempo in parallel
        jm.update_progress(
            job_id,
            status=JobStatus.MIXING,
            stage="mix",
            progress=72.0,
            message="กำลังปรับความเร็วเสียง (atempo) และประกอบแทร็กเสียงพากย์...",
        )

        wav_paths: dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(_render_clip_to_pcm_wav, clip, wav_dir): clip.segment_id
                for clip in planned
            }
            done_cnt = 0
            for fut in as_completed(futures):
                jm.check_pause(job_id)
                seg_id, wav_p = fut.result()
                wav_paths[seg_id] = wav_p
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(planned):
                    pct = 72.0 + (done_cnt / max(1, len(planned))) * 13.0
                    jm.update_progress(job_id, progress=pct)

        target_total_ms = int(round((job.input.duration_sec or 0.0) * 1000))
        voice_track_wav = out_dir / "voice_track.wav"
        assemble_voice_track_wav(
            planned=planned,
            wav_paths=wav_paths,
            output_wav=voice_track_wav,
            target_total_ms=target_total_ms,
        )

        # 4. Mix voice track with clean BGM/SFX (Demucs) OR ducked original audio -> MP3
        orig_video = jm.resolve_job_file(job_id, job.input.video_path)
        orig_audio = jm.resolve_job_file(job_id, job.input.audio_path)
        bgm_sfx = jm.resolve_job_file(job_id, job.input.bgm_sfx_path)

        if bgm_sfx and bgm_sfx.exists() and dub_cfg.separate_vocals:
            mix_bg_media = bgm_sfx
            mix_bg_vol = dub_cfg.bgm_volume
            mix_msg = f"กำลังมิกซ์เสียงพากย์กับแทร็ก BGM/SFX ล้วน ({int(mix_bg_vol * 100)}%)..."
        else:
            mix_bg_media = orig_video if (orig_video and orig_video.exists()) else orig_audio
            mix_bg_vol = dub_cfg.original_volume
            mix_msg = f"กำลังมิกซ์เสียงพากย์กับเสียงต้นฉบับ ({int(mix_bg_vol * 100)}%)..."

        jm.update_progress(job_id, progress=88.0, message=mix_msg)

        mixed_mp3 = out_dir / "dubbed_mix.mp3"
        _mix_audio_to_mp3(
            voice_wav=voice_track_wav,
            original_media=mix_bg_media,
            output_mp3=mixed_mp3,
            original_volume=mix_bg_vol,
        )

        # Ensure latest SRT files exist before optional burn-in
        srt_th_path = write_srt_file(out_dir / "sub_th.srt", job.segments, mode="th")
        srt_bi_path = write_srt_file(out_dir / "sub_zh_th.srt", job.segments, mode="bilingual")

        # 5. Export final MP4 if requested and original video exists
        final_mp4: Optional[Path] = None
        if dub_cfg.export_format in ("mp4", "both") and orig_video and orig_video.exists():
            jm.update_progress(
                job_id,
                progress=94.0,
                message=(
                    "กำลังรวมไฟล์วิดีโอ MP4 (ฝังซับไทย)..."
                    if dub_cfg.burn_subtitles
                    else "กำลังรวมไฟล์วิดีโอ MP4 (Stream Copy ความเร็วสูง)..."
                ),
            )
            final_mp4 = _mux_video_mp4(
                original_video=orig_video,
                mixed_audio_mp3=mixed_mp3,
                output_mp4=out_dir / "dubbed_final.mp4",
                burn_subtitles=dub_cfg.burn_subtitles,
                subtitle_srt=srt_th_path,
            )

        # Clean up large temporary uncompressed voice_track.wav to save disk space
        try:
            voice_track_wav.unlink(missing_ok=True)
        except OSError:
            pass

        job = jm.load_job(job_id)
        job.outputs.srt_th = jm.make_relative(job_id, srt_th_path)
        job.outputs.srt_bilingual = jm.make_relative(job_id, srt_bi_path)
        job.outputs.audio_mp3 = jm.make_relative(job_id, mixed_mp3)
        if final_mp4:
            job.outputs.video_mp4 = jm.make_relative(job_id, final_mp4)
        jm.save_job(job)

        jm.update_progress(
            job_id,
            status=JobStatus.COMPLETED,
            stage="completed",
            progress=100.0,
            message="สร้างเสียงพากย์และ Export ไฟล์เสร็จสมบูรณ์!",
        )
        return jm.load_job(job_id)

    except JobPausedError:
        jm.update_progress(
            job_id,
            status=JobStatus.PAUSED,
            message="หยุดการสร้างเสียงพากย์ชั่วคราว (ไฟล์ที่สร้างแล้วถูกแคชไว้ กดทำต่อได้ทันที)",
        )
        raise
    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"สร้างเสียงพากย์ล้มเหลว: {exc}",
            level="ERROR",
        )
        raise
