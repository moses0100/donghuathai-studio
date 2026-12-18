"""Media ingestion via yt-dlp (YouTube/Bilibili) and local file uploads."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Optional

import yt_dlp

from app.core.job_manager import JobManager, JobPausedError
from app.models.schemas import (
    JobData,
    JobStatus,
    PlaylistEntryInfo,
    SourceType,
    UrlInspectResult,
)
from app.utils.ffmpeg_utils import (
    extract_audio_for_asr,
    get_ffmpeg_bin,
    probe_media,
)
from app.utils.srt_utils import load_subtitle_file, write_srt_file

logger = logging.getLogger(__name__)

# Ordered preference for Chinese softsub language codes
ZH_SUB_PRIORITY = [
    "zh-Hans",
    "zh-CN",
    "zh-SG",
    "zh",
    "zh-Hant",
    "zh-TW",
    "zh-HK",
    "ai-zh",
    "cmn",
]

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".flv", ".ts"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
SUB_EXTS = {".srt", ".vtt"}


def _base_ydl_opts(cookies_path: Optional[Path] = None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        "nocheckcertificate": True,
    }
    ffmpeg_bin = get_ffmpeg_bin()
    if ffmpeg_bin and Path(ffmpeg_bin).exists():
        opts["ffmpeg_location"] = str(Path(ffmpeg_bin).parent)
    if cookies_path and cookies_path.exists():
        opts["cookiefile"] = str(cookies_path)
    return opts


def _find_zh_sub_langs(info: dict[str, Any]) -> tuple[list[str], bool]:
    """Return (matching_langs, is_auto_caption) from yt-dlp metadata."""
    manual_subs: dict[str, Any] = info.get("subtitles") or {}
    auto_subs: dict[str, Any] = info.get("automatic_captions") or {}

    def _match(pool: dict[str, Any]) -> list[str]:
        found: list[str] = []
        lower_map = {k.lower(): k for k in pool.keys()}
        for pref in ZH_SUB_PRIORITY:
            if pref.lower() in lower_map:
                found.append(lower_map[pref.lower()])
        for k in pool.keys():
            kl = k.lower()
            if (kl.startswith("zh") or kl == "ai-zh") and k not in found:
                found.append(k)
        return found

    manual_matches = _match(manual_subs)
    if manual_matches:
        return manual_matches, False

    auto_matches = _match(auto_subs)
    if auto_matches:
        return auto_matches, True

    return [], False


def parse_playlist_items(spec: str, max_count: int) -> list[int]:
    """Parse yt-dlp style --playlist-items spec (e.g. '1-3,5,7-8') into 1-based sorted unique indices."""
    if not spec or not spec.strip():
        return list(range(1, max_count + 1))

    result: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            start = int(bounds[0].strip()) if bounds[0].strip() else 1
            end = int(bounds[1].strip()) if bounds[1].strip() else max_count
            if end < start:
                start, end = end, start
            for idx in range(max(1, start), min(max_count, end) + 1):
                if idx not in seen:
                    seen.add(idx)
                    result.append(idx)
        else:
            idx = int(part)
            if 1 <= idx <= max_count and idx not in seen:
                seen.add(idx)
                result.append(idx)
    return result


def inspect_url(url: str, cookies_path: Optional[Path] = None) -> UrlInspectResult:
    """Inspect a YouTube/Bilibili URL for title, multi-part entries, and Chinese softsubs."""
    opts = _base_ydl_opts(cookies_path)
    opts["extract_flat"] = "in_playlist"
    opts["skip_download"] = True

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise RuntimeError("ไม่สามารถดึงข้อมูลจากลิงก์นี้ได้")

    entries_raw = info.get("entries")
    if entries_raw is not None:
        entries_list = list(entries_raw)
        entries: list[PlaylistEntryInfo] = []
        for i, entry in enumerate(entries_list, start=1):
            if not entry:
                continue
            entries.append(
                PlaylistEntryInfo(
                    index=i,
                    id=str(entry.get("id") or i),
                    title=str(entry.get("title") or f"Part {i:02d}"),
                    duration=entry.get("duration"),
                    url=entry.get("url") or entry.get("webpage_url"),
                )
            )
        return UrlInspectResult(
            url=url,
            title=str(info.get("title") or "Untitled Playlist"),
            extractor=str(info.get("extractor") or ""),
            is_playlist=len(entries) > 1,
            entry_count=len(entries),
            duration=info.get("duration"),
            has_zh_subtitles=False,
            available_zh_subs=[],
            entries=entries,
        )

    zh_langs, _ = _find_zh_sub_langs(info)
    return UrlInspectResult(
        url=url,
        title=str(info.get("title") or "Untitled Video"),
        extractor=str(info.get("extractor") or ""),
        is_playlist=False,
        entry_count=1,
        duration=info.get("duration"),
        has_zh_subtitles=bool(zh_langs),
        available_zh_subs=zh_langs,
        entries=[
            PlaylistEntryInfo(
                index=1,
                id=str(info.get("id") or "1"),
                title=str(info.get("title") or "Part 01"),
                duration=info.get("duration"),
                url=info.get("webpage_url") or url,
            )
        ],
    )


def ingest_from_url(
    job_id: str,
    jm: JobManager,
    *,
    download_video: bool = True,
) -> JobData:
    """Download media (and Chinese softsub if available) from a URL using yt-dlp."""
    job = jm.load_job(job_id)
    if not job.input.url:
        raise ValueError("Job has no source URL")

    url = job.input.url
    src_dir = jm.source_dir(job_id)
    cookies_path = jm.job_dir(job_id) / "cookies.txt"
    if not cookies_path.exists():
        cookies_path = None

    jm.update_progress(
        job_id,
        status=JobStatus.INGESTING,
        stage="ingest",
        progress=2.0,
        clear_error=True,
        message=f"กำลังตรวจสอบลิงก์: {url}",
    )

    try:
        jm.check_pause(job_id)

        # Step 1: Probe single item metadata to detect Chinese softsubs
        probe_opts = _base_ydl_opts(cookies_path)
        probe_opts["skip_download"] = True
        if job.input.playlist_item:
            probe_opts["playlist_items"] = str(job.input.playlist_item)
        else:
            probe_opts["noplaylist"] = True

        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            meta = ydl.extract_info(url, download=False)

        # Unwrap single-entry playlist if playlist_items was used
        if meta and meta.get("entries"):
            entries = [e for e in meta["entries"] if e]
            if not entries:
                raise RuntimeError("ไม่พบตอนที่เลือกจากลิงก์นี้")
            meta = entries[0]

        if not meta:
            raise RuntimeError("ไม่สามารถอ่านข้อมูลวิดีโอจากลิงก์ได้")

        zh_langs, is_auto_sub = _find_zh_sub_langs(meta)
        has_softsub = bool(zh_langs)

        if has_softsub:
            jm.append_log(
                job_id,
                "ingest",
                f"พบ Softsub ภาษาจีน ({zh_langs[0]}{' - auto' if is_auto_sub else ''}) จะดึงซับมาใช้ทันที",
            )
        else:
            jm.append_log(
                job_id,
                "ingest",
                "ไม่พบ Softsub ภาษาจีน จะดาวน์โหลดสื่อเพื่อส่งเข้า faster-whisper ถอดเสียง",
            )

        # Step 2: Download media (+ softsub if available)
        last_pct = [5.0]

        def _progress_hook(d: dict[str, Any]) -> None:
            jm.check_pause(job_id)
            if d.get("status") == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                if total > 0:
                    pct = 5.0 + (downloaded / total) * 75.0
                    if pct - last_pct[0] >= 3.0:
                        last_pct[0] = pct
                        jm.update_progress(job_id, progress=pct)

        dl_opts = _base_ydl_opts(cookies_path)
        dl_opts["outtmpl"] = str(src_dir / "media.%(ext)s")
        dl_opts["progress_hooks"] = [_progress_hook]
        dl_opts["overwrites"] = True

        if job.input.playlist_item:
            dl_opts["playlist_items"] = str(job.input.playlist_item)
        else:
            dl_opts["noplaylist"] = True

        if download_video:
            dl_opts["format"] = (
                "bestvideo[ext=mp4]+bestaudio[ext=m4a]/"
                "bestvideo+bestaudio/best[ext=mp4]/best"
            )
            dl_opts["merge_output_format"] = "mp4"
        else:
            dl_opts["format"] = "bestaudio/best"

        if has_softsub:
            target_lang = zh_langs[0]
            if is_auto_sub:
                dl_opts["writeautomaticsub"] = True
            else:
                dl_opts["writesubtitles"] = True
            dl_opts["subtitleslangs"] = [target_lang]
            dl_opts["subtitlesformat"] = "srt/vtt/best"

        jm.update_progress(job_id, progress=8.0, message="กำลังดาวน์โหลดไฟล์สื่อ...")

        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            ydl.download([url])

        jm.check_pause(job_id)

        # Locate downloaded media and subtitle files
        media_file = _find_downloaded_media(src_dir)
        sub_file = _find_downloaded_sub(src_dir)

        job = jm.load_job(job_id)
        if not job.title or job.title.startswith("Job "):
            job.title = str(meta.get("title") or job.title)

        if media_file:
            media_info = probe_media(media_file)
            job.input.duration_sec = media_info["duration_sec"]
            if media_info["has_video"]:
                job.input.video_path = jm.make_relative(job_id, media_file)
            else:
                job.input.audio_path = jm.make_relative(job_id, media_file)

        # Handle Softsub if downloaded and non-empty
        used_softsub = False
        if sub_file:
            segments = load_subtitle_file(sub_file)
            if segments:
                norm_srt = src_dir / "source_zh.srt"
                write_srt_file(norm_srt, segments, mode="zh")
                job.input.source_srt_path = jm.make_relative(job_id, norm_srt)
                job.input.used_softsub = True
                job.segments = segments
                job.checkpoint.total_segments = len(segments)
                job.checkpoint.asr_done = True
                used_softsub = True
                jm.append_log(
                    job_id,
                    "ingest",
                    f"ดึง Softsub ภาษาจีนสำเร็จ ({len(segments)} บรรทัด) ข้ามขั้นตอน ASR",
                )

        # If no softsub, extract 16kHz mono WAV for faster-whisper
        if not used_softsub:
            if not media_file:
                raise RuntimeError("ดาวน์โหลดไฟล์สื่อไม่สำเร็จ ไม่พบไฟล์ในโฟลเดอร์ source/")
            jm.update_progress(
                job_id,
                progress=85.0,
                message="กำลังแยกเสียง 16kHz WAV เพื่อเตรียมเข้า faster-whisper...",
            )
            wav_path = src_dir / "audio_16k.wav"
            extract_audio_for_asr(media_file, wav_path)
            job.input.audio_path = jm.make_relative(job_id, wav_path)
            job.input.used_softsub = False
            job.checkpoint.asr_done = False

        job.checkpoint.ingest_done = True
        jm.save_job(job)

        jm.update_progress(
            job_id,
            progress=100.0,
            message="นำเข้าสื่อเรียบร้อยแล้ว",
        )
        return jm.load_job(job_id)

    except JobPausedError:
        jm.update_progress(
            job_id,
            status=JobStatus.PAUSED,
            message="หยุดการดาวน์โหลดชั่วคราวตามคำสั่งผู้ใช้",
        )
        raise
    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"ดาวน์โหลดล้มเหลว: {exc}",
            level="ERROR",
        )
        raise


def ingest_uploaded_file(
    job_id: str,
    uploaded_path: Path,
    jm: JobManager,
) -> JobData:
    """Process a locally uploaded .mp4/.mp3/.srt file into the job's source folder."""
    ext = uploaded_path.suffix.lower()
    src_dir = jm.source_dir(job_id)

    jm.update_progress(
        job_id,
        status=JobStatus.INGESTING,
        stage="ingest",
        progress=10.0,
        clear_error=True,
        message=f"กำลังนำเข้าไฟล์: {uploaded_path.name}",
    )

    try:
        dest_path = src_dir / f"uploaded{ext}"
        if uploaded_path.resolve() != dest_path.resolve():
            shutil.copy2(uploaded_path, dest_path)

        job = jm.load_job(job_id)
        job.input.original_filename = uploaded_path.name

        if ext in SUB_EXTS:
            job.input.source_type = SourceType.UPLOAD_SRT
            segments = load_subtitle_file(dest_path)
            if not segments:
                raise ValueError("ไม่พบบรรทัดซับไตเติลในไฟล์ที่อัปโหลด")
            norm_srt = src_dir / "source_zh.srt"
            write_srt_file(norm_srt, segments, mode="zh")
            job.input.source_srt_path = jm.make_relative(job_id, norm_srt)
            job.input.used_softsub = True
            job.segments = segments
            job.checkpoint.total_segments = len(segments)
            job.checkpoint.ingest_done = True
            job.checkpoint.asr_done = True
            jm.save_job(job)
            jm.update_progress(
                job_id,
                progress=100.0,
                message=f"นำเข้าไฟล์ซับไตเติลสำเร็จ ({len(segments)} บรรทัด)",
            )
            return jm.load_job(job_id)

        if ext in VIDEO_EXTS or ext in AUDIO_EXTS:
            media_info = probe_media(dest_path)
            job.input.duration_sec = media_info["duration_sec"]
            if media_info["has_video"]:
                job.input.source_type = SourceType.UPLOAD_VIDEO
                job.input.video_path = jm.make_relative(job_id, dest_path)
            else:
                job.input.source_type = SourceType.UPLOAD_AUDIO

            jm.update_progress(
                job_id,
                progress=50.0,
                message="กำลังแยกเสียง 16kHz WAV เพื่อเตรียมเข้า faster-whisper...",
            )
            wav_path = src_dir / "audio_16k.wav"
            extract_audio_for_asr(dest_path, wav_path)
            job.input.audio_path = jm.make_relative(job_id, wav_path)
            job.input.used_softsub = False
            job.checkpoint.ingest_done = True
            job.checkpoint.asr_done = False
            jm.save_job(job)

            jm.update_progress(
                job_id,
                progress=100.0,
                message=f"นำเข้าไฟล์สื่อสำเร็จ (ความยาว {media_info['duration_sec']:.1f} วินาที)",
            )
            return jm.load_job(job_id)

        raise ValueError(f"ไม่รองรับนามสกุลไฟล์: {ext} (รองรับ .mp4, .mkv, .mp3, .wav, .m4a, .srt, .vtt)")

    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"นำเข้าไฟล์ล้มเหลว: {exc}",
            level="ERROR",
        )
        raise


def _find_downloaded_media(src_dir: Path) -> Optional[Path]:
    candidates = [
        p
        for p in src_dir.iterdir()
        if p.is_file()
        and p.name.startswith("media.")
        and p.suffix.lower() in (VIDEO_EXTS | AUDIO_EXTS)
    ]
    if not candidates:
        return None
    # Prefer mp4/video over raw audio if multiple files exist
    candidates.sort(key=lambda p: (p.suffix.lower() != ".mp4", -p.stat().st_size))
    return candidates[0]


def _find_downloaded_sub(src_dir: Path) -> Optional[Path]:
    candidates = [
        p
        for p in src_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUB_EXTS and p.name != "source_zh.srt"
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.suffix.lower() != ".srt", -p.stat().st_size))
    return candidates[0]
