"""Streaming-compatible Speech-to-Text via Groq Whisper (`whisper-large-v3-turbo`)."""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass

import httpx

from src.config import Settings


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit PCM bytes in a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    stt_ms: float
    model: str
    provider: str


class GroqSttClient:
    """Low-latency Whisper ASR client with domain-conditioned vocabulary hints."""

    DEFAULT_PROMPT = (
        "Customer support voice call. Numeric order IDs like 4821, 4822, 4823, 4824. "
        "Delivery rescheduling, shipment status, human agent handoff."
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(timeout=20.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "utterance.mp3",
        is_raw_pcm16: bool = False,
        prompt: str | None = None,
        language: str = "en",
    ) -> TranscriptionResult:
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured for live STT.")

        payload_bytes = pcm16_to_wav_bytes(audio_bytes) if is_raw_pcm16 else audio_bytes
        if is_raw_pcm16 and filename.endswith(".pcm"):
            filename = "utterance.wav"

        mime = "audio/wav" if filename.endswith(".wav") else "audio/mpeg"
        t0 = time.perf_counter()
        resp = await self._client.post(
            f"{self.settings.groq_base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
            data={
                "model": self.settings.groq_stt_model,
                "language": language,
                "temperature": "0",
                "prompt": prompt or self.DEFAULT_PROMPT,
            },
            files={"file": (filename, payload_bytes, mime)},
        )
        stt_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        text = resp.json().get("text", "").strip()
        return TranscriptionResult(
            text=text,
            stt_ms=round(stt_ms, 2),
            model=self.settings.groq_stt_model,
            provider="groq",
        )
