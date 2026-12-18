"""SRT / VTT subtitle parsing, formatting, and export helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from app.models.schemas import SubtitleSegment

_TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")


def ms_to_srt_time(ms: int) -> str:
    """Convert milliseconds to SRT timestamp format HH:MM:SS,mmm."""
    if ms < 0:
        ms = 0
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def srt_time_to_ms(ts: str) -> int:
    """Parse SRT/VTT timestamp (HH:MM:SS,mmm or MM:SS.mmm) into milliseconds."""
    m = _TIME_RE.search(ts.strip())
    if not m:
        raise ValueError(f"Invalid subtitle timestamp: {ts!r}")
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2))
    seconds = int(m.group(3))
    millis_str = m.group(4).ljust(3, "0")[:3]
    millis = int(millis_str)
    return ((hours * 3600) + (minutes * 60) + seconds) * 1000 + millis


def clean_subtitle_text(text: str) -> str:
    """Strip HTML/ASS styling tags and normalize whitespace."""
    cleaned = _TAG_RE.sub("", text)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return " ".join(lines).strip()


def parse_srt(content: str) -> list[SubtitleSegment]:
    """Parse SRT text into a list of SubtitleSegment objects (re-indexed 1..N)."""
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", text.strip())
    segments: list[SubtitleSegment] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue

        # Find the line containing '-->'
        time_line_idx = -1
        for i, ln in enumerate(lines):
            if "-->" in ln:
                time_line_idx = i
                break
        if time_line_idx == -1:
            continue

        time_parts = lines[time_line_idx].split("-->")
        if len(time_parts) < 2:
            continue

        try:
            start_ms = srt_time_to_ms(time_parts[0])
            end_ms = srt_time_to_ms(time_parts[1].split()[0])
        except ValueError:
            continue

        body = clean_subtitle_text("\n".join(lines[time_line_idx + 1 :]))
        if not body:
            continue

        if end_ms <= start_ms:
            end_ms = start_ms + 500

        segments.append(
            SubtitleSegment(
                id=len(segments) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                zh=body,
            )
        )

    return segments


def parse_vtt(content: str) -> list[SubtitleSegment]:
    """Parse WebVTT text into SubtitleSegment list."""
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    # Remove WEBVTT header and NOTE blocks
    text = re.sub(r"^WEBVTT[^\n]*\n+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"NOTE\b.*?(?:\n{2,}|$)", "\n\n", text, flags=re.DOTALL)
    return parse_srt(text)


def load_subtitle_file(path: Path) -> list[SubtitleSegment]:
    """Load an .srt or .vtt file with UTF-8 / GB18030 fallback encoding."""
    raw_bytes = path.read_bytes()
    content = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "cp874"):
        try:
            content = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        content = raw_bytes.decode("utf-8", errors="replace")

    if path.suffix.lower() == ".vtt" or content.lstrip().upper().startswith("WEBVTT"):
        return parse_vtt(content)
    return parse_srt(content)


def format_srt(
    segments: list[SubtitleSegment],
    mode: Literal["th", "zh", "bilingual"] = "th",
) -> str:
    """Render SubtitleSegment list into SRT text."""
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        start = ms_to_srt_time(seg.start_ms)
        end = ms_to_srt_time(seg.end_ms)

        if mode == "zh":
            body = seg.zh.strip()
        elif mode == "bilingual":
            th_text = seg.th.strip() or seg.zh.strip()
            zh_text = seg.zh.strip()
            body = f"{th_text}\n{zh_text}" if th_text != zh_text else th_text
        else:  # "th"
            body = seg.th.strip() or seg.zh.strip()

        if not body:
            continue

        blocks.append(f"{idx}\n{start} --> {end}\n{body}")
        idx += 1

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def write_srt_file(
    path: Path,
    segments: list[SubtitleSegment],
    mode: Literal["th", "zh", "bilingual"] = "th",
) -> Path:
    """Write segments to an SRT file (UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_srt(segments, mode=mode), encoding="utf-8")
    return path
