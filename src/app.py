"""FastAPI REST + Full-Duplex WebSocket Voice AI Server."""

from __future__ import annotations

import asyncio
import base64
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.db.store import VoiceSupportStore
from src.telemetry.tracer import TraceRecorder
from src.voice.llm_agent import VoiceLlmOrchestrator
from src.voice.session import VoiceCallSession
from src.voice.stt import GroqSttClient
from src.voice.tts import StreamingTtsEngine

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class TextTurnRequest(BaseModel):
    call_id: str | None = None
    text: str


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    store = VoiceSupportStore(cfg.db_path)
    stt = GroqSttClient(cfg)
    llm = VoiceLlmOrchestrator(cfg, store)
    tts = StreamingTtsEngine(cfg)
    tracer = TraceRecorder(cfg.trace_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await stt.aclose()
        await llm.aclose()

    app = FastAPI(title="Voice AI Streaming Agent", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.store = store
    app.state.stt = stt
    app.state.llm = llm
    app.state.tts = tts
    app.state.tracer = tracer

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "stt_model": cfg.groq_stt_model,
            "llm_model": cfg.groq_llm_model,
            "tts_provider": cfg.tts_provider,
            "tts_voice": cfg.tts_voice,
            "groq_configured": bool(cfg.groq_api_key),
        }

    @app.get("/api/traces")
    async def traces(limit: int = 30):
        rows = store.get_recent_traces(limit=limit)
        return {"traces": rows, "summary": tracer.summarize_latencies(rows)}

    @app.post("/api/turn/audio")
    async def audio_turn(file: UploadFile = File(...), call_id: str | None = None):
        cid = call_id or f"rest-{uuid.uuid4().hex[:8]}"
        events: list[dict] = []

        async def _collect(evt: dict) -> None:
            events.append(evt)

        session = VoiceCallSession(
            cid, cfg, app.state.store, app.state.stt, app.state.llm, app.state.tts, app.state.tracer, _collect
        )
        audio_bytes = await file.read()
        await session.process_audio_utterance(audio_bytes, filename=file.filename or "turn.mp3")
        complete = [e["trace"] for e in events if e.get("type") == "turn_complete"]
        audio_b64 = "".join(e["data_b64"] for e in events if e.get("type") == "audio_chunk")
        return {
            "call_id": cid,
            "trace": complete[0] if complete else None,
            "audio_chunk_count": sum(1 for e in events if e.get("type") == "audio_chunk"),
            "audio_b64": audio_b64,
        }

    @app.post("/api/turn/text")
    async def text_turn(req: TextTurnRequest):
        cid = req.call_id or f"text-{uuid.uuid4().hex[:8]}"
        events: list[dict] = []

        async def _collect(evt: dict) -> None:
            events.append(evt)

        session = VoiceCallSession(
            cid, cfg, app.state.store, app.state.stt, app.state.llm, app.state.tts, app.state.tracer, _collect
        )
        await session.start_response_turn(req.text, stt_ms=0.0)
        complete = [e["trace"] for e in events if e.get("type") == "turn_complete"]
        return {"call_id": cid, "trace": complete[0] if complete else None}

    @app.websocket("/ws/voice")
    async def voice_ws(ws: WebSocket):
        await ws.accept()
        call_id = f"call-{uuid.uuid4().hex[:8]}"
        send_lock = asyncio.Lock()

        async def _send_json(payload: dict) -> None:
            async with send_lock:
                await ws.send_json(payload)

        session = VoiceCallSession(
            call_id, cfg, app.state.store, app.state.stt, app.state.llm, app.state.tts, app.state.tracer, _send_json
        )
        await _send_json({"type": "session_started", "call_id": call_id})
        background_tasks: set[asyncio.Task] = set()

        def _spawn(coro) -> None:
            task = asyncio.create_task(coro)
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

        try:
            while True:
                msg = await ws.receive_json()
                mtype = msg.get("type")
                if mtype == "barge_in":
                    await session.handle_barge_in()
                elif mtype == "dtmf":
                    _spawn(session.handle_dtmf(str(msg.get("digits", ""))))
                elif mtype == "text_turn":
                    _spawn(session.start_response_turn(str(msg.get("text", "")), stt_ms=0.0))
                elif mtype == "audio_utterance":
                    raw = base64.b64decode(msg.get("data_b64", ""))
                    fname = str(msg.get("filename", "utterance.mp3"))
                    is_pcm = bool(msg.get("is_raw_pcm16", False))
                    _spawn(session.process_audio_utterance(raw, filename=fname, is_raw_pcm16=is_pcm))
                elif mtype == "pcm_frame":
                    raw = base64.b64decode(msg.get("data_b64", ""))
                    _spawn(session.handle_pcm_frame(raw))
                elif mtype == "ping":
                    await _send_json({"type": "pong", "call_id": call_id})
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()
            for t in list(background_tasks):
                if not t.done():
                    t.cancel()

    return app


app = create_app()
