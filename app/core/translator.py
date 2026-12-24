"""Context-Aware AI Translation Engine: Auto-Glossary, Batch + Sliding Window, Retry & Checkpoint."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from app.core.job_manager import JobManager, JobPausedError
from app.core.llm_client import LLMClient
from app.core.prompts import (
    GLOSSARY_SYSTEM_PROMPT,
    build_glossary_user_prompt,
    build_refine_prompts,
    build_translation_system_prompt,
    build_translation_user_prompt,
)
from app.models.schemas import (
    GlossaryCharacter,
    GlossaryData,
    GlossaryTerm,
    JobData,
    JobStatus,
    SubtitleSegment,
    VoiceCastEntry,
)
from app.utils.srt_utils import write_srt_file

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


# ------------------------------------------------------------------
# Strict JSON Extraction & Validation
# ------------------------------------------------------------------


def extract_json_value(raw_text: str) -> Any:
    """Robustly extract a JSON array or object from raw LLM output."""
    cleaned = _THINK_TAG_RE.sub("", raw_text or "").strip()

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Direct parse attempt
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Locate first '[' or '{' and matching closing bracket
    first_arr = cleaned.find("[")
    first_obj = cleaned.find("{")
    candidates: list[tuple[int, str, str]] = []
    if first_arr != -1:
        candidates.append((first_arr, "[", "]"))
    if first_obj != -1:
        candidates.append((first_obj, "{", "}"))
    candidates.sort(key=lambda x: x[0])

    for start_idx, _, close_ch in candidates:
        end_idx = cleaned.rfind(close_ch)
        if end_idx > start_idx:
            snippet = cleaned[start_idx : end_idx + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"ไม่สามารถแปลงผลลัพธ์เป็น JSON ได้: {cleaned[:240]}")


VALID_EMOTIONS = {"normal", "angry", "scared", "whisper", "excited", "sad", "sarcastic"}


def parse_batch_translation_rich(
    raw_text: str,
    expected_ids: list[int],
) -> tuple[dict[int, dict[str, str]], list[int]]:
    """Parse JSON array [{'id': 1, 'th': '...', 'speaker': '...', 'emotion': '...'}]."""
    parsed = extract_json_value(raw_text)

    items: Any = parsed
    if isinstance(parsed, dict):
        for key in ("translations", "items", "lines", "data", "result"):
            if isinstance(parsed.get(key), list):
                items = parsed[key]
                break

    if not isinstance(items, list):
        raise ValueError("ผลลัพธ์ JSON ไม่ใช่ Array ของ {id, th}")

    expected_set = set(expected_ids)
    valid_map: dict[int, dict[str, str]] = {}

    for entry in items:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        raw_th = entry.get("th")
        if raw_id is None or raw_th is None:
            continue
        try:
            seg_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        th_text = str(raw_th).strip()
        if seg_id in expected_set and th_text:
            speaker = str(entry.get("speaker") or "").strip() or "ผู้บรรยาย"
            raw_emo = str(entry.get("emotion") or "normal").strip().lower()
            emotion = raw_emo if raw_emo in VALID_EMOTIONS else "normal"
            valid_map[seg_id] = {
                "th": th_text,
                "speaker": speaker,
                "emotion": emotion,
            }

    missing_ids = [sid for sid in expected_ids if sid not in valid_map]
    return valid_map, missing_ids


def parse_batch_translation_json(
    raw_text: str,
    expected_ids: list[int],
) -> tuple[dict[int, str], list[int]]:
    """Backward-compatible helper returning ({id: th}, missing_ids)."""
    rich_map, missing_ids = parse_batch_translation_rich(raw_text, expected_ids)
    return {k: v["th"] for k, v in rich_map.items()}, missing_ids


# ------------------------------------------------------------------
# Layer 1: Auto-Glossary Extractor
# ------------------------------------------------------------------


def _sample_segments_for_glossary(
    segments: list[SubtitleSegment],
    max_chunk_size: int = 120,
    max_chunks: int = 3,
) -> list[list[SubtitleSegment]]:
    """Pick representative chunks across a short or multi-hour script."""
    total = len(segments)
    if total == 0:
        return []
    if total <= max_chunk_size:
        return [segments]

    chunks: list[list[SubtitleSegment]] = []
    # Chunk 1: Beginning (character introductions & setting)
    chunks.append(segments[:max_chunk_size])

    if total > max_chunk_size * 2 and max_chunks >= 2:
        mid_start = max(max_chunk_size, (total // 2) - (max_chunk_size // 3))
        chunks.append(segments[mid_start : mid_start + (max_chunk_size // 2)])

    if total > max_chunk_size * 3 and max_chunks >= 3:
        late_start = max(0, int(total * 0.78))
        chunks.append(segments[late_start : late_start + (max_chunk_size // 2)])

    return chunks


def _merge_glossary(existing: GlossaryData, parsed_obj: dict[str, Any]) -> GlossaryData:
    """Merge newly extracted characters/terms into existing GlossaryData without duplicating zh keys."""
    char_by_zh = {c.zh.strip(): c for c in existing.characters if c.zh.strip()}
    term_by_zh = {t.zh.strip(): t for t in existing.terms if t.zh.strip()}

    for raw_c in parsed_obj.get("characters") or []:
        if not isinstance(raw_c, dict):
            continue
        zh = str(raw_c.get("zh") or "").strip()
        th = str(raw_c.get("th") or "").strip()
        if not zh or not th:
            continue
        if zh not in char_by_zh:
            char_by_zh[zh] = GlossaryCharacter(
                zh=zh,
                th=th,
                gender=str(raw_c.get("gender") or "unknown").strip(),
                role=str(raw_c.get("role") or "").strip(),
                pronouns=str(raw_c.get("pronouns") or "").strip(),
                notes=str(raw_c.get("notes") or "").strip(),
            )

    for raw_t in parsed_obj.get("terms") or []:
        if not isinstance(raw_t, dict):
            continue
        zh = str(raw_t.get("zh") or "").strip()
        th = str(raw_t.get("th") or "").strip()
        if not zh or not th:
            continue
        if zh not in term_by_zh:
            term_by_zh[zh] = GlossaryTerm(
                zh=zh,
                th=th,
                category=str(raw_t.get("category") or "term").strip(),
                notes=str(raw_t.get("notes") or "").strip(),
            )

    style_notes = str(parsed_obj.get("style_notes") or "").strip()
    if style_notes and not existing.style_notes:
        existing.style_notes = style_notes

    existing.characters = list(char_by_zh.values())
    existing.terms = list(term_by_zh.values())
    return existing


def extract_glossary(
    job_id: str,
    jm: JobManager,
    *,
    llm_client: Optional[LLMClient] = None,
    force: bool = False,
) -> GlossaryData:
    """Extract character names, realms, skills, and pronoun rules before translation."""
    job = jm.load_job(job_id)
    if not job.segments:
        raise ValueError("ยังไม่มีซับไตเติลต้นฉบับสำหรับสกัดคลังศัพท์")

    if job.checkpoint.glossary_done and not force:
        jm.append_log(job_id, "glossary", "ใช้คลังศัพท์ที่มีอยู่แล้ว (ข้ามการสกัดซ้ำ)")
        return jm.load_glossary(job_id)

    client = llm_client or LLMClient.from_settings(
        provider=job.config.translation.provider,
        model=job.config.translation.model,
    )
    glossary = jm.load_glossary(job_id)
    glossary.genre_preset = job.config.translation.genre_preset

    chunks = _sample_segments_for_glossary(job.segments)
    jm.update_progress(
        job_id,
        status=JobStatus.GLOSSARY_EXTRACTING,
        stage="glossary",
        progress=5.0,
        clear_error=True,
        message=f"กำลังสกัดคลังศัพท์จากบทพูด ({len(chunks)} ช่วง) ด้วย {client.provider}/{client.model}...",
    )

    try:
        for idx, chunk in enumerate(chunks, start=1):
            jm.check_pause(job_id)
            user_prompt = build_glossary_user_prompt(
                chunk,
                job.config.translation.genre_preset,
            )
            raw = client.generate(
                system_prompt=GLOSSARY_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.2,
                json_mode=True,
                check_cancel=lambda: jm.check_pause(job_id),
            )
            parsed = extract_json_value(raw)
            if isinstance(parsed, dict):
                glossary = _merge_glossary(glossary, parsed)

            pct = 10.0 + (idx / len(chunks)) * 85.0
            jm.update_progress(
                job_id,
                progress=pct,
                message=f"สกัดคลังศัพท์ช่วงที่ {idx}/{len(chunks)} แล้ว (ตัวละคร {len(glossary.characters)}, ศัพท์เฉพาะ {len(glossary.terms)})",
            )

        jm.save_glossary(job_id, glossary, sync_shared=True)

        job = jm.load_job(job_id)
        job.checkpoint.glossary_done = True
        jm.save_job(job)

        jm.update_progress(
            job_id,
            status=JobStatus.AWAITING_GLOSSARY,
            stage="glossary",
            progress=100.0,
            message=(
                f"สกัดคลังศัพท์เสร็จสิ้น: ตัวละคร {len(glossary.characters)} คน, "
                f"ศัพท์เฉพาะ {len(glossary.terms)} คำ (พร้อมให้ตรวจสอบ/แก้ไขก่อนแปลจริง)"
            ),
        )
        return glossary

    except JobPausedError:
        jm.update_progress(
            job_id,
            status=JobStatus.PAUSED,
            message="หยุดการสกัดคลังศัพท์ชั่วคราวตามคำสั่งผู้ใช้",
        )
        raise
    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"สกัดคลังศัพท์ล้มเหลว: {exc}",
            level="ERROR",
        )
        raise


# ------------------------------------------------------------------
# Layer 2 & 3: Batch + Sliding Window Translator with 3x Retry & Checkpoint
# ------------------------------------------------------------------


def _translate_batch_with_retry(
    client: LLMClient,
    system_prompt: str,
    batch: list[SubtitleSegment],
    prev_context: list[SubtitleSegment],
    max_retries: int,
    check_cancel: Any,
) -> tuple[dict[int, dict[str, str]], list[int]]:
    """Translate a batch enforcing strict JSON array & ID count, retrying up to max_retries."""
    expected_ids = [s.id for s in batch]
    collected: dict[int, dict[str, str]] = {}
    retry_hint = ""

    for attempt in range(1, max_retries + 1):
        check_cancel()
        remaining = [s for s in batch if s.id not in collected]
        target_ids = [s.id for s in remaining]
        if not remaining:
            return collected, []

        user_prompt = build_translation_user_prompt(
            batch=remaining,
            prev_context=prev_context,
            retry_hint=retry_hint,
        )
        try:
            raw = client.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.35 if attempt == 1 else 0.2,
                json_mode=True,
                check_cancel=check_cancel,
            )
            valid_map, missing_ids = parse_batch_translation_rich(raw, target_ids)
            collected.update(valid_map)

            if not missing_ids:
                return collected, []

            retry_hint = (
                f"ครั้งที่แล้วส่งคืนไม่ครบ ขาด id: {missing_ids[:15]}. "
                f"กรุณาตอบกลับเป็น JSON Array [{{'id': ..., 'speaker': '...', 'emotion': '...', 'th': '...'}}] ให้ครบทั้ง {len(missing_ids)} รายการ"
            )
            logger.warning(
                "Batch attempt %d/%d missing %d IDs: %s",
                attempt,
                max_retries,
                len(missing_ids),
                missing_ids[:10],
            )
        except Exception as exc:
            retry_hint = (
                f"ครั้งที่แล้ว JSON พัง ({exc}). "
                'ห้ามมีข้อความอื่นนอก JSON Array เด็ดขาด ต้องเป็นรูปแบบ [{"id": 1, "speaker": "...", "emotion": "normal", "th": "..."}]'
            )
            logger.warning("Batch attempt %d/%d JSON error: %s", attempt, max_retries, exc)

    still_missing = [sid for sid in expected_ids if sid not in collected]
    return collected, still_missing


def build_default_voice_cast(
    segments: list[SubtitleSegment],
    glossary: GlossaryData,
    default_engine: str = "edge_tts",
    existing_cast: Optional[list[VoiceCastEntry]] = None,
) -> list[VoiceCastEntry]:
    """Auto-assign distinct voices/pitches for every unique speaker found in segments."""
    existing_by_speaker = {c.speaker: c for c in (existing_cast or [])}
    gender_by_name = {c.th.strip(): c.gender for c in glossary.characters if c.th.strip()}

    # Pitch presets to differentiate multiple male/female characters on edge_tts
    male_pitches = ["+0Hz", "-12Hz", "+10Hz", "-20Hz", "+16Hz"]
    female_pitches = ["+0Hz", "+12Hz", "-10Hz", "+18Hz", "-16Hz"]
    gemini_male = ["Charon", "Fenrir", "Orus", "Puck"]
    gemini_female = ["Kore", "Aoede", "Leda", "Zephyr"]

    m_idx = 0
    f_idx = 0
    seen: list[str] = []
    for seg in segments:
        sp = (seg.speaker or "ผู้บรรยาย").strip() or "ผู้บรรยาย"
        if sp not in seen:
            seen.append(sp)

    cast: list[VoiceCastEntry] = []
    for sp in seen:
        if sp in existing_by_speaker:
            cast.append(existing_by_speaker[sp])
            continue

        g = gender_by_name.get(sp, "unknown")
        if g == "unknown":
            if any(k in sp for k in ("หญิง", "สาว", "แม่", "พี่สาว", "น้องสาว", "นางเอก", "ระบบ")):
                g = "female"
            else:
                g = "male"

        if default_engine == "gemini_tts":
            if g == "female":
                vid = gemini_female[f_idx % len(gemini_female)]
                f_idx += 1
            else:
                vid = gemini_male[m_idx % len(gemini_male)]
                m_idx += 1
            cast.append(VoiceCastEntry(speaker=sp, engine="gemini_tts", voice_id=vid))
        else:
            if g == "female":
                pitch = female_pitches[f_idx % len(female_pitches)]
                f_idx += 1
                cast.append(
                    VoiceCastEntry(
                        speaker=sp,
                        engine="edge_tts",
                        voice_id="th-TH-PremwadeeNeural",
                        pitch=pitch,
                    )
                )
            else:
                pitch = male_pitches[m_idx % len(male_pitches)]
                m_idx += 1
                cast.append(
                    VoiceCastEntry(
                        speaker=sp,
                        engine="edge_tts",
                        voice_id="th-TH-NiwatNeural",
                        pitch=pitch,
                    )
                )
    return cast


def run_translation(
    job_id: str,
    jm: JobManager,
    *,
    llm_client: Optional[LLMClient] = None,
) -> JobData:
    """Run resumable Batch + 5-line Sliding Window translation with per-batch checkpointing."""
    job = jm.load_job(job_id)
    if not job.segments:
        raise ValueError("ยังไม่มีซับไตเติลต้นฉบับสำหรับแปล")

    t_cfg = job.config.translation
    client = llm_client or LLMClient.from_settings(
        provider=t_cfg.provider,
        model=t_cfg.model,
    )
    glossary = jm.load_glossary(job_id)
    system_prompt = build_translation_system_prompt(t_cfg.genre_preset, glossary)

    total = len(job.segments)
    batch_size = max(5, min(60, t_cfg.batch_size))
    ctx_window = max(0, min(15, t_cfg.context_window))
    max_retries = max(1, t_cfg.max_retries)

    # Mark glossary approved once user starts translation
    job.checkpoint.glossary_approved = True
    job.checkpoint.total_segments = total
    jm.save_job(job)

    # Partition into fixed batches
    batches: list[list[int]] = [
        list(range(start, min(start + batch_size, total)))
        for start in range(0, total, batch_size)
    ]
    total_batches = len(batches)

    jm.update_progress(
        job_id,
        status=JobStatus.TRANSLATING,
        stage="translate",
        progress=0.0,
        clear_error=True,
        message=(
            f"เริ่มแปล {total} บรรทัด ({total_batches} ชุด, ชุดละ {batch_size} บรรทัด, "
            f"prev_context {ctx_window} บรรทัด) ด้วย {client.provider}/{client.model}"
        ),
    )

    try:
        for b_idx, seg_indices in enumerate(batches, start=1):
            jm.check_pause(job_id)
            job = jm.load_job(job_id)

            batch_segs = [job.segments[i] for i in seg_indices]
            # Checkpoint resume: skip if every segment in this batch already has Thai text
            if all(s.th.strip() for s in batch_segs):
                pct = (b_idx / total_batches) * 100.0
                jm.update_progress(job_id, progress=pct)
                continue

            # Build prev_context from the last `ctx_window` already-translated lines before this batch
            first_idx = seg_indices[0]
            ctx_start = max(0, first_idx - ctx_window)
            prev_context = [
                job.segments[i]
                for i in range(ctx_start, first_idx)
                if job.segments[i].th.strip()
            ]

            translated_map, missing_ids = _translate_batch_with_retry(
                client=client,
                system_prompt=system_prompt,
                batch=batch_segs,
                prev_context=prev_context,
                max_retries=max_retries,
                check_cancel=lambda: jm.check_pause(job_id),
            )

            # Fallback: if full batch failed to return all IDs after 3 retries, split into small sub-batches
            if missing_ids:
                jm.append_log(
                    job_id,
                    "translate",
                    f"ชุดที่ {b_idx}/{total_batches} ยังขาด {len(missing_ids)} บรรทัดหลังลอง {max_retries} ครั้ง กำลังใช้ Fallback แบ่งย่อย...",
                    level="WARNING",
                )
                missing_segs = [s for s in batch_segs if s.id in set(missing_ids)]
                sub_size = max(1, min(5, len(missing_segs) // 2 or 1))
                for s_start in range(0, len(missing_segs), sub_size):
                    sub_batch = missing_segs[s_start : s_start + sub_size]
                    sub_map, _ = _translate_batch_with_retry(
                        client=client,
                        system_prompt=system_prompt,
                        batch=sub_batch,
                        prev_context=prev_context,
                        max_retries=2,
                        check_cancel=lambda: jm.check_pause(job_id),
                    )
                    translated_map.update(sub_map)

            still_missing = [s.id for s in batch_segs if s.id not in translated_map]

            # Apply translations, speaker, and emotion to job.segments
            for idx in seg_indices:
                seg = job.segments[idx]
                if seg.id in translated_map:
                    item = translated_map[seg.id]
                    seg.th = item["th"]
                    seg.speaker = item["speaker"]
                    seg.emotion = item["emotion"]
                elif not seg.th.strip():
                    seg.th = f"[รอแก้] {seg.zh}"

            if still_missing:
                job.checkpoint.failed_batches.append(still_missing)
                jm.append_log(
                    job_id,
                    "translate",
                    f"ชุดที่ {b_idx}/{total_batches} มี {len(still_missing)} บรรทัดที่ Fallback ไม่สำเร็จ (ID: {still_missing}) ใส่แท็ก [รอแก้] ไว้แล้ว",
                    level="WARNING",
                )

            job.checkpoint.last_translated_segment_id = batch_segs[-1].id
            jm.save_job(job)  # Atomic checkpoint after EVERY batch

            pct = (b_idx / total_batches) * 100.0
            jm.update_progress(
                job_id,
                progress=pct,
                message=f"แปลชุดที่ {b_idx}/{total_batches} สำเร็จ (ID {batch_segs[0].id}-{batch_segs[-1].id})",
            )

        # Export Thai-only and Bilingual SRT + auto-populate multi-speaker Voice Cast
        job = jm.load_job(job_id)
        job.config.dubbing.voice_cast = build_default_voice_cast(
            segments=job.segments,
            glossary=glossary,
            default_engine=job.config.dubbing.tts_engine,
            existing_cast=job.config.dubbing.voice_cast,
        )
        out_dir = jm.output_dir(job_id)
        srt_th_path = write_srt_file(out_dir / "sub_th.srt", job.segments, mode="th")
        srt_bi_path = write_srt_file(out_dir / "sub_zh_th.srt", job.segments, mode="bilingual")
        job.outputs.srt_th = jm.make_relative(job_id, srt_th_path)
        job.outputs.srt_bilingual = jm.make_relative(job_id, srt_bi_path)
        jm.save_job(job)

        jm.update_progress(
            job_id,
            status=JobStatus.AWAITING_REVIEW,
            stage="translate",
            progress=100.0,
            message=f"แปลซับครบทั้ง {total} บรรทัดแล้ว พร้อมตรวจแก้หรือเริ่มพากย์เสียงไทย",
        )
        return jm.load_job(job_id)

    except JobPausedError:
        jm.update_progress(
            job_id,
            status=JobStatus.PAUSED,
            message="หยุดการแปลชั่วคราว (บันทึก Checkpoint เรียบร้อย กดทำต่อได้ทันที)",
        )
        raise
    except Exception as exc:
        jm.update_progress(
            job_id,
            status=JobStatus.FAILED,
            error_message=str(exc),
            message=f"การแปลหยุดชะงัก: {exc} (สามารถกด Resume เพื่อทำต่อจากจุดล่าสุดได้)",
            level="ERROR",
        )
        raise


# ------------------------------------------------------------------
# Single-Line AI Refine (for Subtitle Review Editor)
# ------------------------------------------------------------------


def refine_single_line(
    job_id: str,
    segment_id: int,
    jm: JobManager,
    *,
    instruction: str = "",
    llm_client: Optional[LLMClient] = None,
) -> SubtitleSegment:
    """Use LLM with surrounding context + glossary to polish a single Thai subtitle line."""
    job = jm.load_job(job_id)
    target_idx = next((i for i, s in enumerate(job.segments) if s.id == segment_id), -1)
    if target_idx == -1:
        raise ValueError(f"ไม่พบบรรทัดซับไตเติล ID={segment_id}")

    target = job.segments[target_idx]
    before = job.segments[max(0, target_idx - 3) : target_idx]
    after = job.segments[target_idx + 1 : min(len(job.segments), target_idx + 4)]

    glossary = jm.load_glossary(job_id)
    sys_prompt, user_prompt = build_refine_prompts(
        target=target,
        before=before,
        after=after,
        preset=job.config.translation.genre_preset,
        glossary=glossary,
        instruction=instruction,
    )

    client = llm_client or LLMClient.from_settings(
        provider=job.config.translation.provider,
        model=job.config.translation.model,
    )
    raw = client.generate(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        temperature=0.45,
        json_mode=True,
    )
    parsed = extract_json_value(raw)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict) or not str(parsed.get("th") or "").strip():
        raise ValueError("LLM ไม่ได้คืนค่าคำแปลที่เกลาแล้วในรูปแบบ JSON ที่ถูกต้อง")

    new_th = str(parsed["th"]).strip()
    job.segments[target_idx].th = new_th
    job.segments[target_idx].th_edited = True
    jm.save_job(job)

    # Refresh exported SRT files if they already exist
    out_dir = jm.output_dir(job_id)
    if (out_dir / "sub_th.srt").exists():
        write_srt_file(out_dir / "sub_th.srt", job.segments, mode="th")
    if (out_dir / "sub_zh_th.srt").exists():
        write_srt_file(out_dir / "sub_zh_th.srt", job.segments, mode="bilingual")

    jm.append_log(job_id, "review", f"AI เกลาบรรทัด #{segment_id} ใหม่เรียบร้อย")
    return job.segments[target_idx]
