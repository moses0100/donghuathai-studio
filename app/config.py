"""Application configuration and runtime settings persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class EnvSettings(BaseSettings):
    """Environment-backed base configuration."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    data_dir: str = "data"

    ffmpeg_path: str = ""
    ffprobe_path: str = ""

    default_asr_model: str = "large-v3-turbo"
    default_asr_device: str = "auto"
    default_asr_compute_type: str = "auto"

    gemini_api_key: str = ""
    deepseek_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    default_llm_provider: str = "gemini"
    default_llm_model: str = "gemini-2.5-flash"
    default_batch_size: int = 25
    default_context_window: int = 5

    default_tts_voice: str = "th-TH-NiwatNeural"
    default_tts_rate: str = "+0%"
    default_max_atempo: float = 1.35
    default_original_volume: float = 0.18

    @property
    def resolved_data_dir(self) -> Path:
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p

    @property
    def jobs_dir(self) -> Path:
        return self.resolved_data_dir / "jobs"

    @property
    def glossaries_dir(self) -> Path:
        return self.resolved_data_dir / "glossaries"

    @property
    def db_path(self) -> Path:
        return self.resolved_data_dir / "jobs.db"

    @property
    def runtime_settings_path(self) -> Path:
        return self.resolved_data_dir / "settings.json"


class ProviderConfig(BaseModel):
    """Configuration for a single LLM provider."""

    api_key: str = ""
    base_url: str = ""
    default_model: str = ""


class RuntimeSettings(BaseModel):
    """User-editable settings stored in data/settings.json."""

    active_provider: str = "gemini"
    active_model: str = "gemini-2.5-flash"

    providers: dict[str, ProviderConfig] = Field(
        default_factory=lambda: {
            "gemini": ProviderConfig(
                api_key="",
                base_url="",
                default_model="gemini-2.5-flash",
            ),
            "deepseek": ProviderConfig(
                api_key="",
                base_url="https://api.deepseek.com/v1",
                default_model="deepseek-chat",
            ),
            "groq": ProviderConfig(
                api_key="",
                base_url="https://api.groq.com/openai/v1",
                default_model="llama-3.3-70b-versatile",
            ),
            "ollama": ProviderConfig(
                api_key="ollama",
                base_url="http://localhost:11434/v1",
                default_model="qwen2.5:14b",
            ),
            "openai_compatible": ProviderConfig(
                api_key="",
                base_url="https://api.openai.com/v1",
                default_model="gpt-4o-mini",
            ),
        }
    )

    asr_model: str = "large-v3-turbo"
    asr_device: str = "auto"
    asr_compute_type: str = "auto"

    batch_size: int = 25
    context_window: int = 5
    max_retries: int = 3

    tts_engine: str = "edge_tts"
    tts_voice: str = "th-TH-NiwatNeural"
    tts_base_rate: str = "+0%"
    max_atempo: float = 1.35
    min_gap_ms: int = 80
    original_volume: float = 0.18
    separate_vocals: bool = True
    separator_model: str = "htdemucs"
    bgm_volume: float = 0.85
    gemini_tts_model: str = "gemini-2.5-flash-preview-tts"
    elevenlabs_api_key: str = ""
    botnoi_api_token: str = ""
    f5_tts_api_url: str = "http://127.0.0.1:7860"


env_settings = EnvSettings()


def ensure_data_dirs() -> None:
    """Create required runtime directories if missing."""
    env_settings.resolved_data_dir.mkdir(parents=True, exist_ok=True)
    env_settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    env_settings.glossaries_dir.mkdir(parents=True, exist_ok=True)


def _default_runtime_settings() -> RuntimeSettings:
    """Build initial RuntimeSettings seeded from environment variables."""
    rs = RuntimeSettings(
        active_provider=env_settings.default_llm_provider,
        active_model=env_settings.default_llm_model,
        asr_model=env_settings.default_asr_model,
        asr_device=env_settings.default_asr_device,
        asr_compute_type=env_settings.default_asr_compute_type,
        batch_size=env_settings.default_batch_size,
        context_window=env_settings.default_context_window,
        tts_voice=env_settings.default_tts_voice,
        tts_base_rate=env_settings.default_tts_rate,
        max_atempo=env_settings.default_max_atempo,
        original_volume=env_settings.default_original_volume,
    )
    rs.providers["gemini"].api_key = env_settings.gemini_api_key
    rs.providers["deepseek"].api_key = env_settings.deepseek_api_key
    rs.providers["groq"].api_key = env_settings.groq_api_key
    rs.providers["ollama"].base_url = env_settings.ollama_base_url
    rs.providers["openai_compatible"].api_key = env_settings.openai_api_key
    return rs


def load_runtime_settings() -> RuntimeSettings:
    """Load runtime settings from data/settings.json, falling back to env defaults."""
    ensure_data_dirs()
    path = env_settings.runtime_settings_path
    defaults = _default_runtime_settings()
    if not path.exists():
        save_runtime_settings(defaults)
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        loaded = RuntimeSettings.model_validate(raw)
        # Ensure all built-in provider keys exist even after upgrades
        for key, prov in defaults.providers.items():
            if key not in loaded.providers:
                loaded.providers[key] = prov
        return loaded
    except Exception:
        return defaults


def save_runtime_settings(settings: RuntimeSettings) -> None:
    """Atomically persist runtime settings to data/settings.json."""
    ensure_data_dirs()
    path = env_settings.runtime_settings_path
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        settings.model_dump_json(indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def update_runtime_settings(patch: dict[str, Any]) -> RuntimeSettings:
    """Deep-merge a partial dict into RuntimeSettings and persist."""
    current = load_runtime_settings().model_dump()
    for k, v in patch.items():
        if k == "providers" and isinstance(v, dict):
            current.setdefault("providers", {})
            for pk, pv in v.items():
                if isinstance(pv, dict):
                    current["providers"].setdefault(pk, {})
                    current["providers"][pk].update(pv)
        else:
            current[k] = v
    updated = RuntimeSettings.model_validate(current)
    save_runtime_settings(updated)
    return updated
