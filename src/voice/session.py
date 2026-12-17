"""Full-duplex streaming voice call session with barge-in cancellation and DTMF fallback."""

from __future__ import annotations

import asyncio
import base64
import time
from typing import Awaitable, Callable

from src.config import Settings
from src.db.store import VoiceSupportStore
from src.telemetry.tracer import TraceRecorder
from src.voice.llm_agent import LlmStreamStats, VoiceLlmOrchestrator
from src.voice.stt import GroqSttClient
from src.voice.tts import StreamingTtsEngine
from src.voice.vad import StreamingTurnDetector

SendEventFn = Callable[[dict], Awaitable[None]]


class VoiceCallSession:
    """Manages one live caller session across STT, LLM streaming, TTS streaming, and barge-in."""

    def __init__(
        self,
        call_id: str,
        settings: Settings,
        store: VoiceSupportStore,
        stt: GroqSttClient,
        llm: VoiceLlmOrchestrator,
        tts: StreamingTtsEngine,
        tracer: TraceRecorder,
        send_event: SendEventFn,
    ) -> None:
        self.call_id = call_id
        self.settings = settings
        self.store = store
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.tracer = tracer
        self.send_event = send_event
        self.vad = StreamingTurnDetector(
            rms_threshold=settings.vad_rms_threshold,
            turn_end_silence_ms=settings.turn_end_silence_ms,
            barge_in_min_speech_frames=settings.barge_in_min_speech_frames,
        )
        self.history: list[dict[str, str]] = []
        self.turn_index = 0
        self._active_task: asyncio.Task | None = None
        self._spoken_so_far: list[str] = []
        self._last_barge_in_cancel_ms = 0.0
        self._pending_barge_in_flag = False

    async def handle_barge_in(self) -> float:
        """Cancel any in-flight LLM/TTS response immediately and log cancellation latency."""
        if self._active_task and not self._active_task.done():
            t0 = time.perf_counter()
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
            cancel_ms = round((time.perf_counter() - t0) * 1000, 2)
            self._last_barge_in_cancel_ms = cancel_ms
            self._pending_barge_in_flag = True
            self.vad.set_agent_speaking(False)

            partial = " ".join(self._spoken_so_far).strip()
            if partial:
                self.history.append({"role": "assistant", "content": f"{partial} [interrupted]"})

            await self.send_event(
                {
                    "type": "agent_interrupted",
                    "call_id": self.call_id,
                    "barge_in_cancel_ms": cancel_ms,
                    "spoken_before_interrupt": partial,
                }
            )
            return cancel_ms
        return 0.0

    async def handle_dtmf(self, digits: str) -> None:
        """Handle keypad input (e.g., 0 triggers human handoff immediately)."""
        cleaned = "".join(c for c in digits if c in "0123456789*#")
        if not cleaned:
            return
        await self.handle_barge_in()
        if "0" in cleaned:
            tid = self.store.create_handoff_ticket(self.call_id, "Caller pressed 0 for operator", cleaned)
            await self.start_response_turn(
                transcript=f"[DTMF:{cleaned}]",
                override_reply=f"Transferring you to a live support agent now. Your ticket number is {tid}.",
                tool_called="dtmf_handoff",
                stt_ms=0.0,
            )
        else:
            await self.start_response_turn(
                transcript=f"Check order {cleaned}",
                stt_ms=0.0,
            )

    async def handle_pcm_frame(self, pcm_bytes: bytes) -> None:
        sig = self.vad.push_frame(pcm_bytes)
        if sig["barge_in"]:
            await self.handle_barge_in()
        if sig["turn_ended"]:
            audio = self.vad.flush_audio()
            if audio:
                await self.process_audio_utterance(audio, filename="turn.pcm", is_raw_pcm16=True)

    async def process_audio_utterance(
        self, audio_bytes: bytes, filename: str = "utterance.mp3", is_raw_pcm16: bool = False
    ) -> None:
        await self.handle_barge_in()
        stt_res = await self.stt.transcribe_audio(
            audio_bytes, filename=filename, is_raw_pcm16=is_raw_pcm16
        )
        await self.send_event(
            {
                "type": "transcript",
                "call_id": self.call_id,
                "text": stt_res.text,
                "stt_ms": stt_res.stt_ms,
                "model": stt_res.model,
            }
        )
        await self.start_response_turn(transcript=stt_res.text, stt_ms=stt_res.stt_ms)

    async def start_response_turn(
        self,
        transcript: str,
        stt_ms: float = 0.0,
        override_reply: str | None = None,
        tool_called: str | None = None,
    ) -> None:
        await self.handle_barge_in()
        self.turn_index += 1
        turn_id = self.turn_index
        self._spoken_so_far = []
        barge_triggered = self._pending_barge_in_flag
        barge_cancel_ms = self._last_barge_in_cancel_ms
        self._pending_barge_in_flag = False
        self._last_barge_in_cancel_ms = 0.0

        async def _run_turn() -> None:
            t_pipeline_start = time.perf_counter()
            self.vad.set_agent_speaking(True)
            llm_stats = LlmStreamStats()
            first_tts_ttfb: list[float] = []
            e2e_ttfa_ms = 0.0
            tts_audio_bytes = 0

            try:
                if override_reply is not None:
                    sentences = [override_reply]
                    llm_stats.ttft_ms = 0.5
                    llm_stats.total_ms = 0.5
                    llm_stats.full_text = override_reply
                    if tool_called:
                        llm_stats.tools_called = [tool_called]
                    sentence_iter = _async_list(sentences)
                else:
                    sentence_iter = self.llm.stream_reply_sentences(
                        self.call_id, self.history[-8:], transcript, llm_stats
                    )

                async for sentence in sentence_iter:
                    self._spoken_so_far.append(sentence)
                    await self.send_event(
                        {"type": "agent_text_chunk", "call_id": self.call_id, "text": sentence}
                    )
                    async for audio_chunk in self.tts.stream_audio(
                        sentence, on_first_byte=first_tts_ttfb if not first_tts_ttfb else None
                    ):
                        if e2e_ttfa_ms == 0.0:
                            e2e_ttfa_ms = round(stt_ms + (time.perf_counter() - t_pipeline_start) * 1000, 2)
                        tts_audio_bytes += len(audio_chunk)
                        await self.send_event(
                            {
                                "type": "audio_chunk",
                                "call_id": self.call_id,
                                "format": "mp3",
                                "data_b64": base64.b64encode(audio_chunk).decode("ascii"),
                            }
                        )

                self.history.append({"role": "user", "content": transcript})
                self.history.append({"role": "assistant", "content": llm_stats.full_text})

                trace = {
                    "call_id": self.call_id,
                    "turn_index": turn_id,
                    "transcript": transcript,
                    "response_text": llm_stats.full_text,
                    "stt_ms": round(stt_ms, 2),
                    "llm_ttft_ms": llm_stats.ttft_ms,
                    "llm_total_ms": llm_stats.total_ms,
                    "tts_ttfb_ms": first_tts_ttfb[0] if first_tts_ttfb else 0.0,
                    "e2e_ttfa_ms": e2e_ttfa_ms,
                    "tts_audio_bytes": tts_audio_bytes,
                    "barge_in_triggered": barge_triggered,
                    "barge_in_cancel_ms": barge_cancel_ms,
                    "tool_called": ",".join(llm_stats.tools_called),
                    "task_completed": llm_stats.task_completed,
                }
                self.store.record_turn_trace(trace)
                self.tracer.write(trace)
                await self.send_event({"type": "turn_complete", "trace": trace})
            finally:
                self.vad.set_agent_speaking(False)

        self._active_task = asyncio.create_task(_run_turn())
        try:
            await self._active_task
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass


async def _async_list(items: list[str]):
    for item in items:
        yield item
