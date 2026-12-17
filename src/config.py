"""Configuration loader for the Streaming Voice AI Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_base_url: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    groq_stt_model: str = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
    groq_llm_model: str = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-20b")
    tts_provider: str = os.getenv("TTS_PROVIDER", "edge_tts")
    tts_voice: str = os.getenv("TTS_VOICE", "en-US-AriaNeural")
    db_path: Path = ROOT_DIR / os.getenv("DB_PATH", "data/voice_support.db")
    trace_dir: Path = ROOT_DIR / os.getenv("TRACE_DIR", "traces")
    vad_rms_threshold: float = float(os.getenv("VAD_RMS_THRESHOLD", "500.0"))
    turn_end_silence_ms: int = int(os.getenv("TURN_END_SILENCE_MS", "400"))
    barge_in_min_speech_frames: int = int(os.getenv("BARGE_IN_MIN_SPEECH_FRAMES", "3"))


def get_settings() -> Settings:
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        groq_stt_model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
        groq_llm_model=os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-20b"),
        tts_provider=os.getenv("TTS_PROVIDER", "edge_tts"),
        tts_voice=os.getenv("TTS_VOICE", "en-US-AriaNeural"),
        db_path=ROOT_DIR / os.getenv("DB_PATH", "data/voice_support.db"),
        trace_dir=ROOT_DIR / os.getenv("TRACE_DIR", "traces"),
    )
