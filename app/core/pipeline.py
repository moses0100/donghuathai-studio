"""Background pipeline orchestrator with resume, pause, and concurrency safety."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Literal

from app.core.asr import run_asr
from app.core.downloader import ingest_from_url
from app.core.dubber import run_dubbing
from app.core.job_manager import JobManager, JobPausedError, job_manager
from app.core.separator import run_vocal_separation
from app.core.translator import extract_glossary, run_translation
from app.models.schemas import JobStatus, SourceType

logger = logging.getLogger(__name__)

TargetStage = Literal["auto", "prepare", "separate", "glossary", "translate", "dub"]


class PipelineRunner:
    """Runs resumable pipeline stages in background worker threads."""

    def __init__(self, jm: JobManager, max_workers: int = 2):
        self.jm = jm
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dts-worker")
        self._lock = threading.Lock()
        self._active: dict[str, Future] = {}

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            fut = self._active.get(job_id)
            return bool(fut and not fut.done())

    def submit(self, job_id: str, target_stage: TargetStage = "auto", *, force_glossary: bool = False) -> bool:
        """Schedule a job stage in the background. Returns False if already running."""
        with self._lock:
            existing = self._active.get(job_id)
            if existing and not existing.done():
                return False

            self.jm.clear_pause(job_id)
            fut = self._executor.submit(
                self._run_worker,
                job_id,
                target_stage,
                force_glossary,
            )
            self._active[job_id] = fut
            return True

    def pause(self, job_id: str) -> None:
        self.jm.request_pause(job_id)

    def _run_worker(self, job_id: str, target_stage: TargetStage, force_glossary: bool) -> None:
        try:
            job = self.jm.load_job(job_id)

            if target_stage == "prepare":
                self._run_prepare(job_id, force_glossary=force_glossary)
            elif target_stage == "separate":
                run_vocal_separation(job_id, self.jm, force=True)
            elif target_stage == "glossary":
                extract_glossary(job_id, self.jm, force=True)
            elif target_stage == "translate":
                if not job.checkpoint.ingest_done or not job.checkpoint.asr_done:
                    self._run_prepare(job_id, stop_at_glossary=False)
                run_translation(job_id, self.jm)
            elif target_stage == "dub":
                run_dubbing(job_id, self.jm)
            else:  # "auto" smart resume
                if not job.checkpoint.ingest_done or not job.checkpoint.asr_done or not job.checkpoint.glossary_done:
                    self._run_prepare(job_id, force_glossary=force_glossary)
                elif job.status == JobStatus.AWAITING_GLOSSARY and not job.checkpoint.glossary_approved:
                    run_translation(job_id, self.jm)
                elif any(not s.th.strip() for s in job.segments):
                    run_translation(job_id, self.jm)
                else:
                    run_dubbing(job_id, self.jm)
        except JobPausedError:
            logger.info("Job %s paused cleanly.", job_id)
        except Exception as exc:
            logger.exception("Pipeline error for job %s: %s", job_id, exc)
        finally:
            with self._lock:
                self._active.pop(job_id, None)

    def _run_prepare(
        self,
        job_id: str,
        *,
        force_glossary: bool = False,
        stop_at_glossary: bool = True,
    ) -> None:
        job = self.jm.load_job(job_id)

        if not job.checkpoint.ingest_done and job.input.source_type == SourceType.URL:
            download_video = job.config.dubbing.export_format in ("mp4", "both")
            ingest_from_url(job_id, self.jm, download_video=download_video)
            job = self.jm.load_job(job_id)

        if job.config.dubbing.separate_vocals and not job.checkpoint.separation_done:
            run_vocal_separation(job_id, self.jm)
            job = self.jm.load_job(job_id)

        if not job.checkpoint.asr_done:
            run_asr(job_id, self.jm)
            job = self.jm.load_job(job_id)

        if stop_at_glossary and (not job.checkpoint.glossary_done or force_glossary):
            extract_glossary(job_id, self.jm, force=force_glossary)


pipeline_runner = PipelineRunner(job_manager)
