"""Automated unit and integration tests for the Streaming Voice AI Agent."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.app import create_app
from src.config import Settings
from src.db.store import VoiceSupportStore
from src.eval.wer_eval import compute_wer
from src.telemetry.tracer import TraceRecorder
from src.voice.llm_agent import VoiceLlmOrchestrator
from src.voice.session import VoiceCallSession
from src.voice.stt import GroqSttClient, pcm16_to_wav_bytes
from src.voice.vad import StreamingTurnDetector, compute_pcm16_rms


class FakeTts:
    """Fast async chunked TTS fake for deterministic barge-in and WebSocket tests."""

    def __init__(self, delay_per_chunk: float = 0.03, chunks: int = 8) -> None:
        self.delay_per_chunk = delay_per_chunk
        self.chunks = chunks

    async def stream_audio(self, text: str, voice=None, rate="+0%", on_first_byte=None):
        for idx in range(self.chunks):
            await asyncio.sleep(self.delay_per_chunk)
            if idx == 0 and on_first_byte is not None:
                on_first_byte.append(round(self.delay_per_chunk * 1000, 2))
            yield b"FAKE_MP3_" + str(idx).encode()


def _make_pcm_frame(amplitude: int, samples: int = 320) -> bytes:
    arr = np.full(samples, amplitude, dtype=np.int16)
    return arr.tobytes()


def test_vad_turn_end_and_barge_in_detection():
    vad = StreamingTurnDetector(
        rms_threshold=400.0,
        frame_duration_ms=20,
        turn_end_silence_ms=60,
        barge_in_min_speech_frames=3,
    )
    silence = _make_pcm_frame(0)
    speech = _make_pcm_frame(1500)

    assert compute_pcm16_rms(speech) > 400.0

    vad.set_agent_speaking(True)
    assert vad.push_frame(speech)["barge_in"] is False
    assert vad.push_frame(speech)["barge_in"] is False
    assert vad.push_frame(speech)["barge_in"] is True

    assert vad.push_frame(silence)["turn_ended"] is False
    assert vad.push_frame(silence)["turn_ended"] is False
    assert vad.push_frame(silence)["turn_ended"] is True
    assert len(vad.flush_audio()) > 0


def test_store_order_lookup_reschedule_and_handoff(tmp_path: Path):
    store = VoiceSupportStore(tmp_path / "test.db")
    order = store.lookup_order("order #4821")
    assert order is not None
    assert order["customer_name"] == "Aarav Mehta"

    updated = store.reschedule_delivery("4821", "Saturday 10 AM - 1 PM")
    assert updated is not None
    assert updated["status"] == "Rescheduled"
    assert updated["delivery_window"] == "Saturday 10 AM - 1 PM"

    tid = store.create_handoff_ticket("call-1", "Caller pressed 0", "0")
    assert tid >= 1


def test_barge_in_cancels_inflight_tts_and_preserves_recovery(tmp_path: Path):
    async def _run():
        settings = Settings(groq_api_key="", db_path=tmp_path / "t.db", trace_dir=tmp_path / "tr")
        store = VoiceSupportStore(settings.db_path)
        stt = GroqSttClient(settings)
        llm = VoiceLlmOrchestrator(settings, store)
        tts = FakeTts(delay_per_chunk=0.05, chunks=20)
        tracer = TraceRecorder(settings.trace_dir)
        events: list[dict] = []

        async def _send(e: dict):
            events.append(e)

        sess = VoiceCallSession("call-barge", settings, store, stt, llm, tts, tracer, _send)
        t1 = asyncio.create_task(sess.start_response_turn("Check order 4821 please", stt_ms=10.0))
        await asyncio.sleep(0.12)
        cancel_ms = await sess.handle_barge_in()
        await t1

        assert cancel_ms >= 0.0
        assert any(e["type"] == "agent_interrupted" for e in events)
        assert any("[interrupted]" in m["content"] for m in sess.history if m["role"] == "assistant")

        # Recovery turn after interruption succeeds end-to-end
        await sess.start_response_turn("Reschedule order 4821 to tomorrow evening", stt_ms=12.0)
        completes = [e for e in events if e["type"] == "turn_complete"]
        assert len(completes) >= 1
        assert "rescheduled" in completes[-1]["trace"]["response_text"].lower()
        assert completes[-1]["trace"]["barge_in_triggered"] is True
        await stt.aclose()
        await llm.aclose()

    asyncio.run(_run())


def test_wer_and_pcm_wav_wrapper():
    assert compute_wer("Please check order 4821!", "please check order 4821") == 0.0
    assert compute_wer("check order 4821", "check order 4825") > 0.0
    wav = pcm16_to_wav_bytes(_make_pcm_frame(500, samples=160))
    assert wav[:4] == b"RIFF"


def test_fastapi_health_rest_and_websocket(tmp_path: Path):
    settings = Settings(groq_api_key="", db_path=tmp_path / "api.db", trace_dir=tmp_path / "tr")
    app = create_app(settings)
    app.state.tts = FakeTts(delay_per_chunk=0.005, chunks=3)

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        resp = client.post("/api/turn/text", json={"text": "Check status of order 4822"})
        assert resp.status_code == 200
        trace = resp.json()["trace"]
        assert trace["tool_called"] == "lookup_order"
        assert "Shipped" in trace["response_text"]

        with client.websocket_connect("/ws/voice") as ws:
            started = ws.receive_json()
            assert started["type"] == "session_started"
            ws.send_json({"type": "dtmf", "digits": "0"})
            seen_complete = False
            for _ in range(10):
                evt = ws.receive_json()
                if evt["type"] == "turn_complete":
                    seen_complete = True
                    assert evt["trace"]["tool_called"] == "dtmf_handoff"
                    break
            assert seen_complete is True


def test_empty_transcript_triggers_clarification_recovery(tmp_path: Path):
    settings = Settings(groq_api_key="", db_path=tmp_path / "rec.db", trace_dir=tmp_path / "tr")
    app = create_app(settings)
    app.state.tts = FakeTts(delay_per_chunk=0.005, chunks=2)

    with TestClient(app) as client:
        resp = client.post("/api/turn/text", json={"text": "   "})
        assert resp.status_code == 200
        trace = resp.json()["trace"]
        assert trace["task_completed"] == 0 or trace["task_completed"] is False
        assert "press zero" in trace["response_text"].lower()
