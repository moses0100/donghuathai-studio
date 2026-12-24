"""Pluggable Multi-Engine Expressive Thai TTS Adapters.

Supports:
1. edge_tts     - Microsoft Edge Neural TTS with per-character pitch & emotion prosody
2. gemini_tts   - Google Gemini 2.5 Native TTS with Thai emotion/acting direction
3. f5_tts_thai  - Local/API F5-TTS-THAI zero-shot Thai voice cloning (5-10s ref audio)
4. elevenlabs   - ElevenLabs Multilingual v2 API
5. botnoi       - Botnoi Voice Thai Studio API
"""

from __future__ import annotations

import asyncio
import base64
import logging
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import RuntimeSettings, load_runtime_settings
from app.utils.ffmpeg_utils import FFmpegError, get_ffmpeg_bin

logger = logging.getLogger(__name__)

TTS_ENGINE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "edge_tts",
        "name": "Edge-TTS (ฟรี + ปรับ Pitch/อารมณ์แยกตัวละคร)",
        "requires_key": False,
        "voices": [
            {"id": "th-TH-NiwatNeural", "name": "นิวัฒน์ (ชาย)", "gender": "male"},
            {"id": "th-TH-PremwadeeNeural", "name": "เปรมวดี (หญิง)", "gender": "female"},
        ],
    },
    {
        "id": "gemini_tts",
        "name": "Gemini 2.5 Native TTS (มีอารมณ์สมจริง + หลายเสียง)",
        "requires_key": True,
        "voices": [
            {"id": "Charon", "name": "Charon (ชาย สุขุม/เล่าเรื่อง)", "gender": "male"},
            {"id": "Fenrir", "name": "Fenrir (ชาย ดุดัน/ตัวร้าย)", "gender": "male"},
            {"id": "Orus", "name": "Orus (ชาย จริงจัง/ผู้ใหญ่)", "gender": "male"},
            {"id": "Puck", "name": "Puck (ชาย วัยรุ่น/กวนๆ)", "gender": "male"},
            {"id": "Kore", "name": "Kore (หญิง ชัดเจน/นางเอก)", "gender": "female"},
            {"id": "Aoede", "name": "Aoede (หญิง นุ่มนวล/เล่าเรื่อง)", "gender": "female"},
            {"id": "Leda", "name": "Leda (หญิง วัยรุ่น/สดใส)", "gender": "female"},
            {"id": "Zephyr", "name": "Zephyr (หญิง กระฉับกระเฉง/ระบบ)", "gender": "female"},
        ],
    },
    {
        "id": "f5_tts_thai",
        "name": "F5-TTS-THAI (โคลนเสียงไทยฟรีจากคลิป 5-10 วิ)",
        "requires_key": False,
        "voices": [
            {"id": "custom_ref", "name": "ใช้ไฟล์เสียงตัวอย่างของตัวละคร (Ref Audio)", "gender": "unknown"},
        ],
    },
    {
        "id": "elevenlabs",
        "name": "ElevenLabs Multilingual v2 (เสียงสตูดิโอ API)",
        "requires_key": True,
        "voices": [
            {"id": "pNInz6obpgDQGcFmaJgB", "name": "Adam (ชาย ทุ้ม)", "gender": "male"},
            {"id": "EXAVITQu4vr4xnSDxMaL", "name": "Sarah (หญิง นุ่ม)", "gender": "female"},
            {"id": "ErXwobaYiN019PkySvjV", "name": "Antoni (ชาย วัยรุ่น)", "gender": "male"},
            {"id": "21m00Tcm4TlvDq8ikWAM", "name": "Rachel (หญิง เล่าเรื่อง)", "gender": "female"},
        ],
    },
    {
        "id": "botnoi",
        "name": "Botnoi Voice (เสียงไทยแท้หลายบุคลิก API)",
        "requires_key": True,
        "voices": [
            {"id": "1", "name": "Botnoi Speaker #1 (Ava หญิง)", "gender": "female"},
            {"id": "2", "name": "Botnoi Speaker #2 (ชาย)", "gender": "male"},
            {"id": "3", "name": "Botnoi Speaker #3 (ชาย ทุ้ม)", "gender": "male"},
            {"id": "8", "name": "Botnoi Speaker #8 (หญิง วัยรุ่น)", "gender": "female"},
        ],
    },
]

EMOTION_OPTIONS: list[dict[str, str]] = [
    {"id": "normal", "label": "ปกติ"},
    {"id": "angry", "label": "โกรธ / ดุดัน"},
    {"id": "scared", "label": "ตกใจ / หวาดกลัว"},
    {"id": "whisper", "label": "กระซิบ / ลึกลับ"},
    {"id": "excited", "label": "ตื่นเต้น / ดีใจ"},
    {"id": "sad", "label": "เศร้า / หมดหวัง"},
    {"id": "sarcastic", "label": "เยาะเย้ย / กวนๆ"},
]

# Emotion-based prosody offsets for Edge-TTS
_EDGE_EMOTION_OFFSETS: dict[str, tuple[int, int]] = {
    # emotion: (rate_delta_pct, pitch_delta_hz)
    "normal": (0, 0),
    "angry": (8, -4),
    "scared": (12, 8),
    "whisper": (-8, -6),
    "excited": (10, 6),
    "sad": (-10, -8),
    "sarcastic": (3, 4),
}

_GEMINI_EMOTION_DIRECTIONS: dict[str, str] = {
    "normal": "พูดภาษาไทยด้วยน้ำเสียงธรรมชาติเหมือนนักพากย์อนิเมะ",
    "angry": "พูดภาษาไทยด้วยน้ำเสียงโกรธ ดุดัน หนักแน่น",
    "scared": "พูดภาษาไทยด้วยน้ำเสียงตื่นตระหนก ตกใจ เร่งรีบ",
    "whisper": "พูดภาษาไทยด้วยน้ำเสียงกระซิบ เบา ลึกลับ น่ากลัว",
    "excited": "พูดภาษาไทยด้วยน้ำเสียงตื่นเต้น กระตือรือร้น สดใส",
    "sad": "พูดภาษาไทยด้วยน้ำเสียงเศร้า สั่นเครือ ช้าลงเล็กน้อย",
    "sarcastic": "พูดภาษาไทยด้วยน้ำเสียงกวนๆ เยาะเย้ย ขี้เล่น",
}


def _parse_signed_int(val: str, suffix: str) -> int:
    s = (val or "").strip().replace(suffix, "").replace("+", "")
    try:
        return int(s)
    except ValueError:
        return 0


def _combine_edge_prosody(base_rate: str, base_pitch: str, emotion: str) -> tuple[str, str]:
    dr, dp = _EDGE_EMOTION_OFFSETS.get(emotion, (0, 0))
    rate_val = max(-40, min(50, _parse_signed_int(base_rate, "%") + dr))
    pitch_val = max(-35, min(35, _parse_signed_int(base_pitch, "Hz") + dp))
    return f"{rate_val:+d}%", f"{pitch_val:+d}Hz"


def _convert_pcm_or_wav_to_mp3(src_bytes: bytes, out_mp3: Path, *, is_raw_pcm24k: bool = False) -> Path:
    """Convert raw 24kHz s16le mono PCM (Gemini TTS) or WAV bytes into MP3."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_bin()
    tmp_mp3 = out_mp3.with_suffix(".mp3.tmp")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)

    try:
        if is_raw_pcm24k:
            with wave.open(str(tmp_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(src_bytes)
        else:
            tmp_wav.write_bytes(src_bytes)

        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(tmp_wav),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(tmp_mp3),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_mp3.exists():
            raise FFmpegError(f"แปลงเสียง TTS เป็น MP3 ไม่สำเร็จ: {proc.stderr[-300:]}")
        tmp_mp3.replace(out_mp3)
        return out_mp3
    finally:
        tmp_wav.unlink(missing_ok=True)
        tmp_mp3.unlink(missing_ok=True)


# ------------------------------------------------------------------
# Engine 1: Enhanced Edge-TTS
# ------------------------------------------------------------------


async def synth_edge_tts(
    text: str,
    voice_id: str,
    rate: str,
    pitch: str,
    emotion: str,
    out_mp3: Path,
    retries: int = 3,
) -> Path:
    import edge_tts

    eff_rate, eff_pitch = _combine_edge_prosody(rate, pitch, emotion)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_mp3.with_suffix(".mp3.tmp")
    last_exc: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            comm = edge_tts.Communicate(
                text=text,
                voice=voice_id or "th-TH-NiwatNeural",
                rate=eff_rate,
                pitch=eff_pitch,
            )
            await comm.save(str(tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 100:
                tmp_path.replace(out_mp3)
                return out_mp3
            raise RuntimeError("edge-tts returned empty file")
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                await asyncio.sleep(1.2 * attempt)

    raise RuntimeError(f"edge-tts ล้มเหลว: {last_exc}")


# ------------------------------------------------------------------
# Engine 2: Gemini 2.5 Native TTS (Emotion-Aware)
# ------------------------------------------------------------------


def synth_gemini_tts_sync(
    text: str,
    voice_id: str,
    emotion: str,
    out_mp3: Path,
    settings: RuntimeSettings,
) -> Path:
    api_key = (settings.providers.get("gemini").api_key if settings.providers.get("gemini") else "").strip()
    if not api_key:
        raise RuntimeError("ยังไม่ได้ตั้งค่า Gemini API Key สำหรับ Gemini Native TTS")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    direction = _GEMINI_EMOTION_DIRECTIONS.get(emotion, _GEMINI_EMOTION_DIRECTIONS["normal"])
    prompt = f"{direction}: {text}"

    response = client.models.generate_content(
        model=settings.gemini_tts_model or "gemini-2.5-flash-preview-tts",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice_id or "Charon",
                    )
                )
            ),
        ),
    )

    audio_bytes: Optional[bytes] = None
    mime_type = "audio/L16"
    for cand in getattr(response, "candidates", []) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                data = inline.data
                audio_bytes = base64.b64decode(data) if isinstance(data, str) else bytes(data)
                mime_type = getattr(inline, "mime_type", "") or mime_type
                break
        if audio_bytes:
            break

    if not audio_bytes:
        raise RuntimeError("Gemini TTS ไม่ได้ส่งข้อมูลเสียงกลับมา")

    is_pcm = "pcm" in mime_type.lower() or "l16" in mime_type.lower()
    return _convert_pcm_or_wav_to_mp3(audio_bytes, out_mp3, is_raw_pcm24k=is_pcm)


# ------------------------------------------------------------------
# Engine 3: F5-TTS-THAI (Local / API Zero-Shot Voice Cloning)
# ------------------------------------------------------------------


async def synth_f5_tts_thai(
    text: str,
    ref_audio_path: Optional[Path],
    ref_text: str,
    out_mp3: Path,
    settings: RuntimeSettings,
) -> Path:
    base_url = (settings.f5_tts_api_url or "http://127.0.0.1:7860").rstrip("/")
    if not ref_audio_path or not ref_audio_path.exists():
        raise RuntimeError("F5-TTS-THAI ต้องแนบไฟล์เสียงตัวอย่าง (Ref Audio 5-10 วิ) ของตัวละครนี้ก่อน")

    async with httpx.AsyncClient(timeout=120.0) as client:
        with ref_audio_path.open("rb") as rf:
            files = {"ref_audio": (ref_audio_path.name, rf, "audio/wav")}
            data = {"ref_text": ref_text or "", "gen_text": text}
            resp = await client.post(f"{base_url}/api/tts", data=data, files=files)

        if resp.status_code != 200 or len(resp.content) < 200:
            raise RuntimeError(
                f"เรียก F5-TTS-THAI ({base_url}/api/tts) ไม่สำเร็จ: HTTP {resp.status_code} {resp.text[:200]}"
            )
        return _convert_pcm_or_wav_to_mp3(resp.content, out_mp3, is_raw_pcm24k=False)


# ------------------------------------------------------------------
# Engine 4: ElevenLabs Multilingual v2
# ------------------------------------------------------------------


async def synth_elevenlabs(
    text: str,
    voice_id: str,
    emotion: str,
    out_mp3: Path,
    settings: RuntimeSettings,
) -> Path:
    api_key = (settings.elevenlabs_api_key or "").strip()
    if not api_key:
        raise RuntimeError("ยังไม่ได้ตั้งค่า ElevenLabs API Key ในหน้า Settings")

    style_val = 0.65 if emotion in ("angry", "scared", "excited") else 0.35
    stability = 0.35 if emotion in ("angry", "scared", "excited") else 0.55

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id or 'pNInz6obpgDQGcFmaJgB'}"
    headers = {"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"}
    payload = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": stability,
            "similarity_boost": 0.78,
            "style": style_val,
            "use_speaker_boost": True,
        },
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code != 200 or len(resp.content) < 200:
            raise RuntimeError(f"ElevenLabs API ล้มเหลว: HTTP {resp.status_code} {resp.text[:200]}")
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(resp.content)
        return out_mp3


# ------------------------------------------------------------------
# Engine 5: Botnoi Voice Thai API
# ------------------------------------------------------------------


async def synth_botnoi(
    text: str,
    voice_id: str,
    out_mp3: Path,
    settings: RuntimeSettings,
) -> Path:
    token = (settings.botnoi_api_token or "").strip()
    if not token:
        raise RuntimeError("ยังไม่ได้ตั้งค่า Botnoi API Token ในหน้า Settings")

    headers = {"Botnoi-Token": token, "Content-Type": "application/json"}
    payload = {
        "text": text,
        "speaker": str(voice_id or "1"),
        "volume": 1,
        "speed": 1,
        "type_media": "mp3",
        "save_file": "true",
        "language": "th",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api-voice.botnoi.ai/openapi/v1/generate_audio",
            headers=headers,
            json=payload,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Botnoi API ล้มเหลว: HTTP {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        audio_url = data.get("audio_url")
        if not audio_url:
            raise RuntimeError(f"Botnoi ไม่ได้ส่ง audio_url กลับมา: {data}")
        dl = await client.get(audio_url)
        if dl.status_code != 200 or len(dl.content) < 200:
            raise RuntimeError("ดาวน์โหลดไฟล์เสียงจาก Botnoi ไม่สำเร็จ")
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(dl.content)
        return out_mp3


# ------------------------------------------------------------------
# Unified Dispatcher
# ------------------------------------------------------------------


async def synthesize_line_async(
    *,
    engine: str,
    text: str,
    voice_id: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    emotion: str = "normal",
    ref_audio_path: Optional[Path] = None,
    ref_text: str = "",
    out_mp3: Path,
    settings: Optional[RuntimeSettings] = None,
) -> Path:
    """Dispatch synthesis to the selected TTS engine and save MP3 to out_mp3."""
    rs = settings or load_runtime_settings()
    eng = (engine or "edge_tts").strip().lower()

    if eng == "gemini_tts":
        return await asyncio.to_thread(
            synth_gemini_tts_sync,
            text,
            voice_id,
            emotion,
            out_mp3,
            rs,
        )
    if eng == "f5_tts_thai":
        return await synth_f5_tts_thai(text, ref_audio_path, ref_text, out_mp3, rs)
    if eng == "elevenlabs":
        return await synth_elevenlabs(text, voice_id, emotion, out_mp3, rs)
    if eng == "botnoi":
        return await synth_botnoi(text, voice_id, out_mp3, rs)

    return await synth_edge_tts(
        text=text,
        voice_id=voice_id,
        rate=rate,
        pitch=pitch,
        emotion=emotion,
        out_mp3=out_mp3,
    )
