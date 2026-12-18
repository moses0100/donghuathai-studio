"""Unified LLM Client supporting Google GenAI SDK and OpenAI-compatible SDKs."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from app.config import RuntimeSettings, load_runtime_settings

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """Raised when an LLM API call fails after retries."""


class LLMClient:
    """Unified wrapper for Gemini (google-genai) and OpenAI-compatible APIs (DeepSeek, Groq, Ollama)."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str = "",
        base_url: str = "",
        timeout: float = 120.0,
    ):
        self.provider = provider.strip().lower()
        self.model = model.strip()
        self.api_key = api_key.strip()
        self.base_url = base_url.strip()
        self.timeout = timeout

    @classmethod
    def from_settings(
        cls,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        settings: Optional[RuntimeSettings] = None,
    ) -> "LLMClient":
        rs = settings or load_runtime_settings()
        prov_name = (provider or rs.active_provider).strip().lower()
        prov_cfg = rs.providers.get(prov_name)

        if prov_cfg is None:
            raise ValueError(f"ไม่รู้จัก LLM provider: {prov_name}")

        chosen_model = (model or prov_cfg.default_model or rs.active_model).strip()
        return cls(
            provider=prov_name,
            model=chosen_model,
            api_key=prov_cfg.api_key,
            base_url=prov_cfg.base_url,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.35,
        json_mode: bool = True,
        max_transport_retries: int = 3,
        check_cancel: Optional[Callable[[], None]] = None,
    ) -> str:
        """Send a chat completion request with exponential backoff for transient network/429 errors."""
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_transport_retries + 1):
            if check_cancel:
                check_cancel()
            try:
                if self.provider == "gemini":
                    return self._call_gemini(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        json_mode=json_mode,
                    )
                return self._call_openai_compatible(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    json_mode=json_mode,
                )
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                is_transient = any(
                    kw in err_str
                    for kw in (
                        "429",
                        "rate limit",
                        "resource_exhausted",
                        "quota",
                        "timeout",
                        "timed out",
                        "503",
                        "502",
                        "500",
                        "overloaded",
                        "connection",
                    )
                )
                if not is_transient or attempt >= max_transport_retries:
                    break
                backoff = min(30.0, (2 ** attempt) * 1.5)
                logger.warning(
                    "LLM transient error (%s) on attempt %d/%d. Retrying in %.1fs...",
                    exc,
                    attempt,
                    max_transport_retries,
                    backoff,
                )
                # Sleep in short slices so pause/cancel responds quickly
                slept = 0.0
                while slept < backoff:
                    if check_cancel:
                        check_cancel()
                    step = min(0.5, backoff - slept)
                    time.sleep(step)
                    slept += step

        raise LLMClientError(
            f"เรียกใช้งาน LLM ({self.provider}/{self.model}) ไม่สำเร็จ: {last_exc}"
        ) from last_exc

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        if not self.api_key:
            raise LLMClientError("ยังไม่ได้ตั้งค่า Gemini API Key ในหน้า Settings")

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        text = getattr(response, "text", None)
        if not text:
            raise LLMClientError("Gemini ไม่ได้ส่งข้อความตอบกลับมา (empty response)")
        return text.strip()

    def _call_openai_compatible(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        if self.provider != "ollama" and not self.api_key:
            raise LLMClientError(f"ยังไม่ได้ตั้งค่า API Key สำหรับ {self.provider} ในหน้า Settings")

        from openai import OpenAI

        client = OpenAI(
            api_key=self.api_key or "ollama",
            base_url=self.base_url or None,
            timeout=self.timeout,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        # Note: Some OpenAI-compatible endpoints only allow response_format=json_object
        # when returning a JSON object (not a top-level array). Our prompt requests a strict
        # JSON array, so we rely on strong prompting + parser rather than forcing json_object
        # which can reject top-level arrays on some providers.

        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content if resp.choices else None
        if not content:
            raise LLMClientError(f"{self.provider} ไม่ได้ส่งข้อความตอบกลับมา (empty response)")
        return content.strip()

    def test_connection(self) -> dict[str, Any]:
        """Quick connectivity check returning latency and reply snippet."""
        t0 = time.perf_counter()
        reply = self.generate(
            system_prompt="You are a connection test assistant. Reply briefly.",
            user_prompt='Reply with valid JSON: {"ok": true, "msg": "connected"}',
            temperature=0.0,
            json_mode=True,
            max_transport_retries=1,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "ok": True,
            "provider": self.provider,
            "model": self.model,
            "latency_ms": elapsed_ms,
            "reply": reply[:200],
        }
