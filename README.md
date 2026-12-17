# Streaming Voice AI Agent (STT → Groq LLM → Streaming TTS)

A real-time, full-duplex streaming Voice AI agent and telemetry benchmark harness built with **FastAPI**, **WebSockets**, **Groq (`whisper-large-v3-turbo` STT + `openai/gpt-oss-20b` streaming tool-calling LLM)**, **`edge-tts` streaming neural TTS**, **SQLite**, and **`jiwer` WER evaluation**.

---

## Architecture

```text
Caller Audio / PCM16 Frames / DTMF / Text (/ws/voice or /api/turn/audio)
        │
        ▼
[1. Turn Detection & VAD]  src/voice/vad.py
  • PCM16 RMS energy detector (500.0 threshold)
  • 400 ms silence hangover for end-of-turn
  • 3 consecutive speech frames while agent speaks -> immediate Barge-In
        │
        ▼
[2. Speech-to-Text (STT)]  src/voice/stt.py
  • Groq whisper-large-v3-turbo with domain/SKU vocabulary prompt conditioning
        │
        ▼
[3. Streaming LLM + Tool Calling + Recovery]  src/voice/llm_agent.py
  • Groq openai/gpt-oss-20b (reasoning_effort="low", streaming SSE)
  • Sentence-boundary chunker starts TTS while LLM continues streaming
  • SQLite tools: lookup_order, reschedule_delivery, request_human_handoff
  • Graceful 429/5xx rate-limit fallback + empty-ASR clarification recovery
        │
        ▼
[4. Streaming TTS & Barge-In Cancel]  src/voice/tts.py + session.py
  • edge-tts MP3 streaming with first-byte TTFB tracking
  • Cancelable asyncio.Task aborts in-flight LLM/TTS on barge-in (~0.79 ms)
  • Appends [interrupted] marker so caller context survives mid-sentence cutoff
        │
        ▼
[5. Per-Turn Tracing & WER Eval]  src/telemetry/tracer.py + eval/wer_eval.py
  • Logs STT, LLM TTFT, TTS TTFB, E2E TTFA, barge-in cancel ms, tool calls, WER
```

---

## Measured Benchmark Results (`benchmarks/run_benchmark.py`)

Measured across `5` multi-accent audio turns (`en-US`, `en-IN`, `en-GB`) + `1` live mid-TTS barge-in cancellation test:

| Stage | P50 Latency | P95 Latency |
|---|---:|---:|
| **STT** (`whisper-large-v3-turbo`) | **554.66 ms** | **1,055.77 ms** |
| **LLM TTFT** (`openai/gpt-oss-20b` + tool call) | **1,034.44 ms** | **1,137.17 ms** |
| **TTS First Audio Byte** (`edge-tts`) | **837.59 ms** | **937.26 ms** |
| **End-to-End Time-to-First-Audio (TTFA)** | **2,453.39 ms** | **3,040.05 ms** |

- **Task / Tool Completion Rate:** `100.0%` (`5/5`)
- **Mean Multi-Accent WER (`jiwer`):** `0.0286` (`2.86%`; `0.0` on `en-US`/`en-GB` & `en-IN` handoff, `0.1429` on fast `en-IN` `"to"` drop without affecting `reschedule_delivery`)
- **Live Mid-TTS Barge-In Cancel Latency:** `0.79 ms` (interrupted context preserved; recovery turn completed via `request_human_handoff` in `1,526.78 ms` E2E TTFA)

### Real Failures Found & Fixed During Benchmarking
1. **Silent Reasoning Token Exhaustion (`openai/gpt-oss-20b`):** Initial runs with `max_tokens=180` exhausted reasoning tokens before emitting spoken text or tool calls (`0.0 ms` TTS, empty reply). Setting `reasoning_effort="low"`, raising `max_tokens=512`, expanding tool loop to 4 rounds, and adding deterministic fallback eliminated silent turns (`80%` → `100%` completion).
2. **Groq Burst `429` Protection:** Rapid sequential turns hit rate limits; catching `429`/`5xx` into deterministic recovery ensures active calls finish gracefully instead of dropping.
3. **Bottleneck Diagnosis:** Per-stage spans showed LLM tool round-trips (`~1.03 s` P50) plus public WebSocket `edge-tts` handshake (`~838 ms` P50) accounted for ~77% of E2E TTFA; in production, switching TTS to an in-region low-latency endpoint (e.g., Cartesia/ElevenLabs Flash) and streaming speculative partials brings TTFA sub-second.

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
uvicorn src.app:app --reload
```

Open `http://localhost:8000` for the live WebSocket Voice & Latency Console.

### Run Automated Tests & Benchmarks
```bash
pytest -v
python benchmarks/run_benchmark.py
```
