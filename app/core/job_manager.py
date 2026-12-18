"""Job lifecycle, SQLite index, atomic JSON checkpoints, Glossary storage, and SSE event bus."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Optional

from app.config import ensure_data_dirs, env_settings, load_runtime_settings
from app.models.schemas import (
    ASRConfig,
    DubbingConfig,
    GenrePreset,
    GlossaryData,
    JobConfig,
    JobData,
    JobInput,
    JobLogEntry,
    JobStatus,
    JobSummary,
    SourceType,
    TranslationConfig,
    utc_now_iso,
)


MAX_STORED_LOGS = 500


class JobPausedError(Exception):
    """Raised internally when a running pipeline stage honors a pause request."""


class JobManager:
    """Thread-safe manager for jobs, checkpoints, glossaries, and real-time SSE events."""

    def __init__(self, db_path: Optional[Path] = None, jobs_dir: Optional[Path] = None):
        ensure_data_dirs()
        self.db_path = db_path or env_settings.db_path
        self.jobs_dir = jobs_dir or env_settings.jobs_dir
        self.glossaries_dir = env_settings.glossaries_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.glossaries_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._pause_flags: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

        self._init_db()

    # ------------------------------------------------------------------
    # SQLite Index
    # ------------------------------------------------------------------
    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_url TEXT,
                    episode_label TEXT,
                    glossary_id TEXT,
                    status TEXT NOT NULL,
                    progress REAL DEFAULT 0.0,
                    current_stage TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _sync_sqlite(self, job: JobData) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, title, source_type, source_url, episode_label,
                    glossary_id, status, progress, current_stage,
                    error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    source_type = excluded.source_type,
                    source_url = excluded.source_url,
                    episode_label = excluded.episode_label,
                    glossary_id = excluded.glossary_id,
                    status = excluded.status,
                    progress = excluded.progress,
                    current_stage = excluded.current_stage,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    job.job_id,
                    job.title,
                    job.input.source_type.value,
                    job.input.url,
                    job.input.episode_label,
                    job.glossary_id,
                    job.status.value,
                    float(job.progress),
                    job.current_stage,
                    job.error_message,
                    job.created_at,
                    job.updated_at,
                ),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def job_json_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def glossary_json_path(self, job_id: str, glossary_id: Optional[str] = None) -> Path:
        if glossary_id:
            shared = self.glossaries_dir / f"{glossary_id}.json"
            if shared.exists():
                return shared
        return self.job_dir(job_id) / "glossary.json"

    def source_dir(self, job_id: str) -> Path:
        p = self.job_dir(job_id) / "source"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def tts_cache_dir(self, job_id: str) -> Path:
        p = self.job_dir(job_id) / "tts_cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def output_dir(self, job_id: str) -> Path:
        p = self.job_dir(job_id) / "output"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def resolve_job_file(self, job_id: str, rel_or_abs: Optional[str]) -> Optional[Path]:
        """Resolve a path stored in job.json (relative to job_dir or absolute)."""
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.job_dir(job_id) / p
        return p

    def make_relative(self, job_id: str, path: Path) -> str:
        """Store paths relative to job_dir with POSIX slashes for portability."""
        try:
            return path.resolve().relative_to(self.job_dir(job_id).resolve()).as_posix()
        except ValueError:
            return str(path)

    # ------------------------------------------------------------------
    # Job CRUD & Atomic Checkpoint
    # ------------------------------------------------------------------
    @staticmethod
    def generate_job_id() -> str:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uid = uuid.uuid4().hex[:6]
        return f"{stamp}_{short_uid}"

    def create_job(
        self,
        title: str,
        source_type: SourceType,
        url: Optional[str] = None,
        playlist_item: Optional[str] = None,
        episode_label: Optional[str] = None,
        glossary_id: Optional[str] = None,
        config: Optional[JobConfig] = None,
        original_filename: Optional[str] = None,
    ) -> JobData:
        """Create a new job directory, initial job.json, and SQLite row."""
        job_id = self.generate_job_id()
        jdir = self.job_dir(job_id)
        (jdir / "source").mkdir(parents=True, exist_ok=True)
        (jdir / "tts_cache").mkdir(parents=True, exist_ok=True)
        (jdir / "output").mkdir(parents=True, exist_ok=True)

        if config is None:
            rs = load_runtime_settings()
            config = JobConfig(
                asr=ASRConfig(
                    model=rs.asr_model,
                    device=rs.asr_device,
                    compute_type=rs.asr_compute_type,
                ),
                translation=TranslationConfig(
                    provider=rs.active_provider,
                    model=rs.active_model,
                    batch_size=rs.batch_size,
                    context_window=rs.context_window,
                    max_retries=rs.max_retries,
                ),
                dubbing=DubbingConfig(
                    voice=rs.tts_voice,
                    base_rate=rs.tts_base_rate,
                    max_atempo=rs.max_atempo,
                    min_gap_ms=rs.min_gap_ms,
                    original_volume=rs.original_volume,
                ),
            )

        job = JobData(
            job_id=job_id,
            title=title.strip() or f"Job {job_id}",
            glossary_id=glossary_id or f"g_{job_id}",
            status=JobStatus.CREATED,
            current_stage="created",
            progress=0.0,
            input=JobInput(
                source_type=source_type,
                url=url,
                playlist_item=playlist_item,
                episode_label=episode_label,
                original_filename=original_filename,
            ),
            config=config,
        )
        self.save_job(job)
        return job

    def save_job(self, job: JobData) -> JobData:
        """Atomically persist job.json and update SQLite index."""
        with self._lock:
            job.updated_at = utc_now_iso()
            if len(job.logs) > MAX_STORED_LOGS:
                job.logs = job.logs[-MAX_STORED_LOGS:]

            path = self.job_json_path(job.job_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp_path, path)
            self._sync_sqlite(job)
            return job

    def load_job(self, job_id: str) -> JobData:
        """Load full JobData from disk."""
        path = self.job_json_path(job_id)
        if not path.exists():
            raise FileNotFoundError(f"Job not found: {job_id}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return JobData.model_validate(raw)

    def list_jobs(self, limit: int = 100) -> list[JobSummary]:
        """List jobs ordered by most recently updated."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [JobSummary.model_validate(dict(r)) for r in rows]

    def delete_job(self, job_id: str) -> bool:
        """Delete job from SQLite and remove its directory."""
        self.request_pause(job_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                conn.commit()
                existed = cur.rowcount > 0
            jdir = self.job_dir(job_id)
            if jdir.exists():
                shutil.rmtree(jdir, ignore_errors=True)
                existed = True
            self._pause_flags.pop(job_id, None)
            return existed

    # ------------------------------------------------------------------
    # Status, Progress, & Logs
    # ------------------------------------------------------------------
    def update_progress(
        self,
        job_id: str,
        *,
        status: Optional[JobStatus] = None,
        stage: Optional[str] = None,
        progress: Optional[float] = None,
        error_message: Optional[str] = None,
        clear_error: bool = False,
        message: Optional[str] = None,
        level: Literal["INFO", "WARNING", "ERROR"] = "INFO",
    ) -> JobData:
        """Update job state, optionally append a log entry, persist, and broadcast SSE."""
        with self._lock:
            job = self.load_job(job_id)
            if status is not None:
                job.status = status
            if stage is not None:
                job.current_stage = stage
            if progress is not None:
                job.progress = round(max(0.0, min(100.0, float(progress))), 2)
            if clear_error:
                job.error_message = None
            elif error_message is not None:
                job.error_message = error_message

            log_entry: Optional[JobLogEntry] = None
            if message:
                log_entry = JobLogEntry(
                    level=level,
                    stage=job.current_stage,
                    msg=message,
                )
                job.logs.append(log_entry)

            self.save_job(job)

        self.publish_event(
            job_id,
            "progress",
            {
                "job_id": job.job_id,
                "status": job.status.value,
                "stage": job.current_stage,
                "progress": job.progress,
                "error_message": job.error_message,
                "log": log_entry.model_dump() if log_entry else None,
            },
        )
        return job

    def append_log(
        self,
        job_id: str,
        stage: str,
        msg: str,
        level: Literal["INFO", "WARNING", "ERROR"] = "INFO",
    ) -> JobLogEntry:
        """Append a single log line and stream it to SSE subscribers."""
        entry = JobLogEntry(level=level, stage=stage, msg=msg)
        with self._lock:
            job = self.load_job(job_id)
            job.logs.append(entry)
            self.save_job(job)
        self.publish_event(job_id, "log", entry.model_dump())
        return entry

    # ------------------------------------------------------------------
    # Glossary Persistence (Per-Job + Shared across Multi-Part Episodes)
    # ------------------------------------------------------------------
    def load_glossary(self, job_id: str) -> GlossaryData:
        """Load glossary for a job (prefers shared glossary_id if present)."""
        job = self.load_job(job_id)
        shared_path = (
            self.glossaries_dir / f"{job.glossary_id}.json"
            if job.glossary_id
            else None
        )
        local_path = self.job_dir(job_id) / "glossary.json"

        for candidate in (local_path, shared_path):
            if candidate and candidate.exists():
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                return GlossaryData.model_validate(raw)

        return GlossaryData(
            glossary_id=job.glossary_id or f"g_{job_id}",
            genre_preset=job.config.translation.genre_preset,
        )

    def save_glossary(
        self,
        job_id: str,
        glossary: GlossaryData,
        *,
        sync_shared: bool = True,
    ) -> GlossaryData:
        """Atomically save glossary to the job folder and optionally shared store."""
        with self._lock:
            local_path = self.job_dir(job_id) / "glossary.json"
            local_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = local_path.with_suffix(".json.tmp")
            payload = glossary.model_dump_json(indent=2)
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, local_path)

            if sync_shared and glossary.glossary_id:
                shared_path = self.glossaries_dir / f"{glossary.glossary_id}.json"
                shared_tmp = shared_path.with_suffix(".json.tmp")
                shared_tmp.write_text(payload, encoding="utf-8")
                os.replace(shared_tmp, shared_path)

        return glossary

    # ------------------------------------------------------------------
    # Pause / Resume Control Tokens
    # ------------------------------------------------------------------
    def request_pause(self, job_id: str) -> None:
        with self._lock:
            ev = self._pause_flags.setdefault(job_id, threading.Event())
            ev.set()

    def clear_pause(self, job_id: str) -> None:
        with self._lock:
            ev = self._pause_flags.setdefault(job_id, threading.Event())
            ev.clear()

    def is_paused(self, job_id: str) -> bool:
        with self._lock:
            ev = self._pause_flags.get(job_id)
            return bool(ev and ev.is_set())

    def check_pause(self, job_id: str) -> None:
        """Raise JobPausedError if the user requested a pause."""
        if self.is_paused(job_id):
            raise JobPausedError(f"Job {job_id} paused by user")

    # ------------------------------------------------------------------
    # SSE Event Bus
    # ------------------------------------------------------------------
    def publish_event(self, job_id: str, event_type: str, data: dict[str, Any]) -> None:
        """Thread-safe broadcast to all SSE subscribers of job_id."""
        payload = {"event": event_type, "data": data}
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._safe_put, queue, payload)

    @staticmethod
    def _safe_put(queue: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        """Async generator yielding SSE events for a given job_id."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        entry = (loop, queue)

        with self._lock:
            self._subscribers.setdefault(job_id, []).append(entry)

        try:
            # Send initial snapshot immediately upon connect
            try:
                job = self.load_job(job_id)
                yield {
                    "event": "snapshot",
                    "data": {
                        "job_id": job.job_id,
                        "status": job.status.value,
                        "stage": job.current_stage,
                        "progress": job.progress,
                        "error_message": job.error_message,
                        "total_segments": job.checkpoint.total_segments,
                        "last_translated_segment_id": job.checkpoint.last_translated_segment_id,
                        "last_dubbed_segment_id": job.checkpoint.last_dubbed_segment_id,
                    },
                }
            except FileNotFoundError:
                pass

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": {"ts": utc_now_iso()}}
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id, [])
                if entry in subs:
                    subs.remove(entry)


# Singleton instance for the application
job_manager = JobManager()
