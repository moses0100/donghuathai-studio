"""Core data schemas for Jobs, Checkpoints, Segments, and Glossary."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class JobStatus(str, Enum):
    CREATED = "CREATED"
    INGESTING = "INGESTING"
    SEPARATING = "SEPARATING"
    ASR_RUNNING = "ASR_RUNNING"
    GLOSSARY_EXTRACTING = "GLOSSARY_EXTRACTING"
    AWAITING_GLOSSARY = "AWAITING_GLOSSARY"
    TRANSLATING = "TRANSLATING"
    AWAITING_REVIEW = "AWAITING_REVIEW"
    DUBBING = "DUBBING"
    MIXING = "MIXING"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"
    FAILED = "FAILED"


class SourceType(str, Enum):
    URL = "url"
    UPLOAD_VIDEO = "upload_video"
    UPLOAD_AUDIO = "upload_audio"
    UPLOAD_SRT = "upload_srt"


class GenrePreset(str, Enum):
    SURVIVAL_HORROR = "survival_horror"
    CULTIVATION_WUXIA = "cultivation_wuxia"
    SYSTEM_COMEDY = "system_comedy"


class JobInput(BaseModel):
    source_type: SourceType = SourceType.URL
    url: Optional[str] = None
    playlist_item: Optional[str] = None
    episode_label: Optional[str] = None
    has_cookies: bool = False
    original_filename: Optional[str] = None
    video_path: Optional[str] = None
    audio_path: Optional[str] = None
    vocals_path: Optional[str] = None
    bgm_sfx_path: Optional[str] = None
    source_srt_path: Optional[str] = None
    used_softsub: bool = False
    duration_sec: Optional[float] = None


class ASRConfig(BaseModel):
    model: str = "large-v3-turbo"
    device: str = "auto"  # 'auto' | 'cuda' | 'cpu'
    compute_type: str = "auto"  # 'auto' | 'float16' | 'int8' | 'int8_float16'
    language: str = "zh"
    vad_filter: bool = True
    beam_size: int = 5


class TranslationConfig(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    genre_preset: GenrePreset = GenrePreset.SURVIVAL_HORROR
    batch_size: int = Field(default=25, ge=5, le=60)
    context_window: int = Field(default=5, ge=0, le=15)
    max_retries: int = Field(default=3, ge=1, le=6)


class VoiceCastEntry(BaseModel):
    """Per-character voice assignment for multi-speaker dubbing."""

    speaker: str
    engine: str = "edge_tts"  # 'edge_tts' | 'gemini_tts' | 'f5_tts_thai' | 'elevenlabs' | 'botnoi'
    voice_id: str = "th-TH-NiwatNeural"
    pitch: str = "+0Hz"
    rate: str = "+0%"
    ref_audio_path: Optional[str] = None
    ref_text: str = ""


class DubbingConfig(BaseModel):
    tts_engine: str = "edge_tts"
    voice: str = "th-TH-NiwatNeural"
    base_rate: str = "+0%"
    max_atempo: float = Field(default=1.35, ge=1.0, le=2.0)
    min_gap_ms: int = Field(default=80, ge=0, le=500)
    original_volume: float = Field(default=0.18, ge=0.0, le=1.0)
    separate_vocals: bool = True
    separator_model: str = "htdemucs"
    bgm_volume: float = Field(default=0.85, ge=0.0, le=1.5)
    enable_multi_speaker: bool = True
    voice_cast: list[VoiceCastEntry] = Field(default_factory=list)
    burn_subtitles: bool = False
    export_format: Literal["mp4", "mp3", "both"] = "mp4"


class JobConfig(BaseModel):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    dubbing: DubbingConfig = Field(default_factory=DubbingConfig)


class JobCheckpoint(BaseModel):
    ingest_done: bool = False
    separation_done: bool = False
    asr_done: bool = False
    glossary_done: bool = False
    glossary_approved: bool = False
    last_translated_segment_id: int = 0
    total_segments: int = 0
    last_dubbed_segment_id: int = 0
    failed_batches: list[list[int]] = Field(default_factory=list)


class SegmentDubInfo(BaseModel):
    audio_file: Optional[str] = None
    text_hash: Optional[str] = None
    raw_duration_ms: Optional[int] = None
    applied_atempo: float = 1.0
    placed_start_ms: Optional[int] = None
    placed_end_ms: Optional[int] = None


class SubtitleSegment(BaseModel):
    id: int
    start_ms: int
    end_ms: int
    zh: str
    th: str = ""
    speaker: str = "ผู้บรรยาย"
    emotion: str = "normal"  # normal | angry | scared | whisper | excited | sad | sarcastic
    th_edited: bool = False
    dub: Optional[SegmentDubInfo] = None


class JobOutputs(BaseModel):
    srt_th: Optional[str] = None
    srt_bilingual: Optional[str] = None
    audio_mp3: Optional[str] = None
    video_mp4: Optional[str] = None


class JobLogEntry(BaseModel):
    ts: str = Field(default_factory=utc_now_iso)
    level: Literal["INFO", "WARNING", "ERROR"] = "INFO"
    stage: str = "system"
    msg: str


class JobData(BaseModel):
    job_id: str
    title: str
    glossary_id: Optional[str] = None
    status: JobStatus = JobStatus.CREATED
    current_stage: str = "created"
    progress: float = 0.0
    error_message: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    input: JobInput = Field(default_factory=JobInput)
    config: JobConfig = Field(default_factory=JobConfig)
    checkpoint: JobCheckpoint = Field(default_factory=JobCheckpoint)
    segments: list[SubtitleSegment] = Field(default_factory=list)
    outputs: JobOutputs = Field(default_factory=JobOutputs)
    logs: list[JobLogEntry] = Field(default_factory=list)


class JobSummary(BaseModel):
    """Lightweight row representation stored in SQLite for fast listing."""

    id: str
    title: str
    source_type: str
    source_url: Optional[str] = None
    episode_label: Optional[str] = None
    glossary_id: Optional[str] = None
    status: str
    progress: float = 0.0
    current_stage: str = "created"
    error_message: Optional[str] = None
    created_at: str
    updated_at: str


# --- Glossary Schemas ---


class GlossaryCharacter(BaseModel):
    zh: str
    th: str
    gender: str = "unknown"  # 'male' | 'female' | 'unknown'
    role: str = ""
    pronouns: str = ""
    notes: str = ""


class GlossaryTerm(BaseModel):
    zh: str
    th: str
    category: str = "term"  # 'realm' | 'skill' | 'location' | 'monster' | 'system' | 'term'
    notes: str = ""


class GlossaryData(BaseModel):
    glossary_id: str
    genre_preset: GenrePreset = GenrePreset.SURVIVAL_HORROR
    characters: list[GlossaryCharacter] = Field(default_factory=list)
    terms: list[GlossaryTerm] = Field(default_factory=list)
    style_notes: str = ""


# --- Downloader Inspection Schemas ---


class PlaylistEntryInfo(BaseModel):
    index: int
    id: str
    title: str
    duration: Optional[float] = None
    url: Optional[str] = None


class UrlInspectResult(BaseModel):
    url: str
    title: str
    extractor: str = ""
    is_playlist: bool = False
    entry_count: int = 1
    duration: Optional[float] = None
    has_zh_subtitles: bool = False
    available_zh_subs: list[str] = Field(default_factory=list)
    entries: list[PlaylistEntryInfo] = Field(default_factory=list)
