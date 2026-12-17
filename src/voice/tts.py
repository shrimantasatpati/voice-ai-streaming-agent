"""Streaming Text-to-Speech engine using edge-tts with TTFA measurement."""

from __future__ import annotations

import time
from typing import AsyncIterator

import edge_tts

from src.config import Settings


class StreamingTtsEngine:
    """Streams synthesized audio bytes chunks and records time-to-first-audio-byte."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def stream_audio(
        self,
        text: str,
        voice: str | None = None,
        rate: str = "+0%",
        on_first_byte: list[float] | None = None,
    ) -> AsyncIterator[bytes]:
        chosen_voice = voice or self.settings.tts_voice
        t0 = time.perf_counter()
        first_recorded = False
        comm = edge_tts.Communicate(text=text, voice=chosen_voice, rate=rate)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                if not first_recorded:
                    first_recorded = True
                    ttfb = round((time.perf_counter() - t0) * 1000, 2)
                    if on_first_byte is not None:
                        on_first_byte.append(ttfb)
                yield chunk["data"]
