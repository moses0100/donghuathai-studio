"""FFmpeg / FFprobe discovery, media probing, and audio extraction utilities."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from app.config import env_settings


class FFmpegError(RuntimeError):
    """Raised when an ffmpeg or ffprobe command fails."""


def get_ffmpeg_bin() -> str:
    """Locate ffmpeg executable from config or system PATH."""
    if env_settings.ffmpeg_path and Path(env_settings.ffmpeg_path).exists():
        return env_settings.ffmpeg_path
    found = shutil.which("ffmpeg")
    if found:
        return found
    return "ffmpeg"


def get_ffprobe_bin() -> str:
    """Locate ffprobe executable from config or system PATH."""
    if env_settings.ffprobe_path and Path(env_settings.ffprobe_path).exists():
        return env_settings.ffprobe_path
    found = shutil.which("ffprobe")
    if found:
        return found
    return "ffprobe"


def check_ffmpeg_available() -> dict[str, Any]:
    """Check whether ffmpeg and ffprobe are callable and return version info."""
    ffmpeg = get_ffmpeg_bin()
    ffprobe = get_ffprobe_bin()
    result: dict[str, Any] = {
        "ffmpeg_ok": False,
        "ffprobe_ok": False,
        "ffmpeg_path": ffmpeg,
        "ffprobe_path": ffprobe,
        "version": "",
    }
    try:
        proc = subprocess.run(
            [ffmpeg, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            result["ffmpeg_ok"] = True
            first_line = (proc.stdout or "").splitlines()[0] if proc.stdout else ""
            result["version"] = first_line
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [ffprobe, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            result["ffprobe_ok"] = True
    except Exception:
        pass

    return result


def probe_media(path: Path) -> dict[str, Any]:
    """Run ffprobe on a media file and return normalized stream/duration metadata."""
    ffprobe = get_ffprobe_bin()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {path.name}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    duration_sec = 0.0
    try:
        duration_sec = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration_sec = 0.0

    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    return {
        "duration_sec": duration_sec,
        "duration_ms": int(round(duration_sec * 1000)),
        "has_video": has_video,
        "has_audio": has_audio,
        "format_name": fmt.get("format_name", ""),
        "size_bytes": int(fmt.get("size") or 0),
    }


def get_audio_duration_ms(path: Path) -> int:
    """Return exact duration of an audio file in milliseconds using ffprobe."""
    info = probe_media(path)
    return int(info["duration_ms"])


def extract_audio_for_asr(input_path: Path, output_wav: Path) -> Path:
    """Extract 16kHz mono 16-bit PCM WAV optimal for faster-whisper."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_wav.exists():
        raise FFmpegError(
            f"Failed to extract WAV from {input_path.name}: {proc.stderr[-500:]}"
        )
    return output_wav
