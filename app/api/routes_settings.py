"""Settings, LLM provider configuration, and system capability endpoints."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.config import load_runtime_settings, update_runtime_settings
from app.core.asr import SUPPORTED_ASR_MODELS, detect_best_device
from app.core.dubber import THAI_VOICES
from app.core.llm_client import LLMClient
from app.core.prompts import GENRE_PRESETS
from app.core.separator import check_demucs_available
from app.core.tts_engines import EMOTION_OPTIONS, TTS_ENGINE_CATALOG
from app.utils.ffmpeg_utils import check_ffmpeg_available

router = APIRouter(prefix="/api/settings", tags=["settings"])


class TestLLMRequest(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None


@router.get("")
def get_settings() -> dict[str, Any]:
    rs = load_runtime_settings()
    device, compute_type = detect_best_device()
    return {
        "settings": rs.model_dump(),
        "presets": list(GENRE_PRESETS.values()),
        "voices": THAI_VOICES,
        "tts_engines": TTS_ENGINE_CATALOG,
        "emotions": EMOTION_OPTIONS,
        "asr_models": SUPPORTED_ASR_MODELS,
        "system": {
            "ffmpeg": check_ffmpeg_available(),
            "demucs": check_demucs_available(),
            "detected_device": device,
            "detected_compute_type": compute_type,
        },
    }


@router.put("")
def put_settings(patch: dict[str, Any]) -> dict[str, Any]:
    try:
        updated = update_runtime_settings(patch)
        return {"ok": True, "settings": updated.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/test-llm")
def test_llm_connection(req: TestLLMRequest) -> dict[str, Any]:
    rs = load_runtime_settings()
    prov = (req.provider or rs.active_provider).strip().lower()
    prov_cfg = rs.providers.get(prov)
    if not prov_cfg:
        raise HTTPException(status_code=400, detail=f"ไม่รู้จัก provider: {prov}")

    client = LLMClient(
        provider=prov,
        model=(req.model or prov_cfg.default_model or rs.active_model).strip(),
        api_key=req.api_key if req.api_key is not None else prov_cfg.api_key,
        base_url=req.base_url if req.base_url is not None else prov_cfg.base_url,
    )
    try:
        return client.test_connection()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
