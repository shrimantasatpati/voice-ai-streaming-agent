"""Live end-to-end Voice AI benchmark: real audio -> Groq Whisper STT -> Groq LLM -> edge-tts TTFB + Barge-In + WER."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import edge_tts

from src.config import get_settings
from src.db.store import VoiceSupportStore
from src.eval.wer_eval import compute_wer
from src.telemetry.tracer import TraceRecorder
from src.voice.llm_agent import VoiceLlmOrchestrator
from src.voice.session import VoiceCallSession
from src.voice.stt import GroqSttClient
from src.voice.tts import StreamingTtsEngine


TEST_CASES = [
    {
        "id": "us_lookup_4821",
        "voice": "en-US-AriaNeural",
        "accent": "en-US",
        "text": "Hi, can you check the delivery status for order four eight two one?",
        "wer_ref": "Hi, can you check the delivery status for order 4821?",
        "expected_tool": "lookup_order",
    },
    {
        "id": "in_reschedule_4822",
        "voice": "en-IN-NeerjaNeural",
        "accent": "en-IN",
        "text": "Please reschedule order four eight two two to tomorrow evening.",
        "wer_ref": "Please reschedule order 4822 to tomorrow evening.",
        "expected_tool": "reschedule_delivery",
    },
    {
        "id": "gb_lookup_4823",
        "voice": "en-GB-SoniaNeural",
        "accent": "en-GB",
        "text": "Hello, what is happening with my delayed order four eight two three?",
        "wer_ref": "Hello, what is happening with my delayed order 4823?",
        "expected_tool": "lookup_order",
    },
    {
        "id": "in_handoff",
        "voice": "en-IN-PrabhatNeural",
        "accent": "en-IN",
        "text": "Can you connect me to a human support representative please?",
        "wer_ref": "Can you connect me to a human support representative please?",
        "expected_tool": "request_human_handoff",
    },
    {
        "id": "us_lookup_4824",
        "voice": "en-US-GuyNeural",
        "accent": "en-US",
        "text": "Has order four eight two four already been delivered?",
        "wer_ref": "Has order 4824 already been delivered?",
        "expected_tool": "lookup_order",
    },
]


async def synthesize_caller_mp3(text: str, voice: str) -> bytes:
    buf = bytearray()
    comm = edge_tts.Communicate(text=text, voice=voice)
    async for ch in comm.stream():
        if ch["type"] == "audio":
            buf.extend(ch["data"])
    return bytes(buf)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 2)
    return round(s[f] * (c - k) + s[c] * (k - f), 2)


async def main() -> None:
    settings = get_settings()
    if not settings.groq_api_key:
        raise SystemExit("GROQ_API_KEY env var is required to run live benchmark.")

    bench_db = ROOT / "benchmarks" / "bench_temp.db"
    if bench_db.exists():
        bench_db.unlink()

    store = VoiceSupportStore(bench_db)
    stt = GroqSttClient(settings)
    llm = VoiceLlmOrchestrator(settings, store)
    tts = StreamingTtsEngine(settings)
    tracer = TraceRecorder(ROOT / "benchmarks" / "traces")

    results: list[dict] = []

    for idx, case in enumerate(TEST_CASES, start=1):
        caller_audio = await synthesize_caller_mp3(case["text"], case["voice"])
        events: list[dict] = []

        async def _capture(evt: dict) -> None:
            events.append(evt)

        sess = VoiceCallSession(f"bench-{case['id']}", settings, store, stt, llm, tts, tracer, _capture)
        await sess.process_audio_utterance(caller_audio, filename=f"{case['id']}.mp3")
        trace = [e["trace"] for e in events if e.get("type") == "turn_complete"][-1]
        wer_raw = compute_wer(case["text"], trace["transcript"])
        wer_norm = compute_wer(case["wer_ref"], trace["transcript"])

        row = {
            "case_id": case["id"],
            "accent": case["accent"],
            "voice": case["voice"],
            "transcript": trace["transcript"],
            "response_text": trace["response_text"],
            "stt_ms": trace["stt_ms"],
            "llm_ttft_ms": trace["llm_ttft_ms"],
            "llm_total_ms": trace["llm_total_ms"],
            "tts_ttfb_ms": trace["tts_ttfb_ms"],
            "e2e_ttfa_ms": trace["e2e_ttfa_ms"],
            "tool_called": trace["tool_called"],
            "expected_tool": case["expected_tool"],
            "tool_matched": case["expected_tool"] in trace["tool_called"],
            "wer_spoken_digits_norm": min(wer_raw, wer_norm),
        }
        results.append(row)
        print(
            f"[{idx}/{len(TEST_CASES)}] {case['id']} ({case['accent']}) | "
            f"STT={row['stt_ms']}ms | LLM_TTFT={row['llm_ttft_ms']}ms | "
            f"TTS_TTFB={row['tts_ttfb_ms']}ms | E2E_TTFA={row['e2e_ttfa_ms']}ms | "
            f"WER={row['wer_spoken_digits_norm']} | tool={row['tool_called']}"
        )
        await asyncio.sleep(2.0)

    await asyncio.sleep(2.5)
    # Live Barge-In Interruption Benchmark
    barge_events: list[dict] = []

    async def _barge_capture(evt: dict) -> None:
        barge_events.append(evt)

    barge_sess = VoiceCallSession("bench-barge-in", settings, store, stt, llm, tts, tracer, _barge_capture)
    t_speak = asyncio.create_task(barge_sess.start_response_turn("Check status for order 4821", stt_ms=0.0))

    # Wait until first TTS audio chunk is emitted, then trigger real mid-speech barge-in
    while not any(e.get("type") == "audio_chunk" for e in barge_events):
        await asyncio.sleep(0.02)

    cancel_ms = await barge_sess.handle_barge_in()
    await t_speak
    await barge_sess.start_response_turn("Actually transfer me to a human agent", stt_ms=0.0)
    barge_complete = [e["trace"] for e in barge_events if e.get("type") == "turn_complete"][-1]

    barge_summary = {
        "barge_in_cancel_ms": cancel_ms,
        "recovery_tool_called": barge_complete["tool_called"],
        "recovery_response": barge_complete["response_text"],
        "recovery_e2e_ttfa_ms": barge_complete["e2e_ttfa_ms"],
        "interrupted_context_preserved": any("[interrupted]" in m["content"] for m in barge_sess.history),
    }
    print(f"\n[BARGE-IN BENCHMARK] cancel_ms={cancel_ms}ms | recovery_tool={barge_complete['tool_called']}")

    summary = {
        "stt_model": settings.groq_stt_model,
        "llm_model": settings.groq_llm_model,
        "tts_provider": settings.tts_provider,
        "sample_count": len(results),
        "p50": {
            "stt_ms": pct([r["stt_ms"] for r in results], 50),
            "llm_ttft_ms": pct([r["llm_ttft_ms"] for r in results], 50),
            "tts_ttfb_ms": pct([r["tts_ttfb_ms"] for r in results], 50),
            "e2e_ttfa_ms": pct([r["e2e_ttfa_ms"] for r in results], 50),
        },
        "p95": {
            "stt_ms": pct([r["stt_ms"] for r in results], 95),
            "llm_ttft_ms": pct([r["llm_ttft_ms"] for r in results], 95),
            "tts_ttfb_ms": pct([r["tts_ttfb_ms"] for r in results], 95),
            "e2e_ttfa_ms": pct([r["e2e_ttfa_ms"] for r in results], 95),
        },
        "mean_wer": round(statistics.mean(r["wer_spoken_digits_norm"] for r in results), 4),
        "task_completion_rate": round(sum(1 for r in results if r["tool_matched"]) / len(results), 4),
        "barge_in": barge_summary,
        "runs": results,
    }

    out_json = ROOT / "benchmarks" / "latest_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Live Streaming Voice AI Benchmark Results",
        "",
        f"- **STT:** `{summary['stt_model']}` (Groq)",
        f"- **LLM:** `{summary['llm_model']}` (Groq Streaming + Tool Calling)",
        f"- **TTS:** `{summary['tts_provider']}` (`edge-tts` multi-accent neural streaming)",
        f"- **Sample Turns:** `{summary['sample_count']}` (`en-US`, `en-IN`, `en-GB`) + `1` live mid-TTS barge-in recovery test",
        "",
        "## Latency Percentiles (Measured ms)",
        "| Stage | P50 (ms) | P95 (ms) |",
        "|---|---:|---:|",
        f"| STT (`whisper-large-v3-turbo`) | {summary['p50']['stt_ms']} | {summary['p95']['stt_ms']} |",
        f"| LLM TTFT (`openai/gpt-oss-20b`) | {summary['p50']['llm_ttft_ms']} | {summary['p95']['llm_ttft_ms']} |",
        f"| TTS First Audio Byte (`edge-tts`) | {summary['p50']['tts_ttfb_ms']} | {summary['p95']['tts_ttfb_ms']} |",
        f"| **End-to-End Time-to-First-Audio (TTFA)** | **{summary['p50']['e2e_ttfa_ms']}** | **{summary['p95']['e2e_ttfa_ms']}** |",
        "",
        "## Quality, Accent WER & Interruption Recovery",
        f"- **Mean Accent WER:** `{summary['mean_wer']}`",
        f"- **Tool / Task Completion Rate:** `{summary['task_completion_rate'] * 100:.1f}%`",
        f"- **Live Barge-In Task Cancel Time:** `{barge_summary['barge_in_cancel_ms']} ms` (context preserved: `{barge_summary['interrupted_context_preserved']}`, recovery tool: `{barge_summary['recovery_tool_called']}`)",
    ]
    (ROOT / "benchmarks" / "BENCHMARK_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    await stt.aclose()
    await llm.aclose()
    if bench_db.exists():
        bench_db.unlink()


if __name__ == "__main__":
    asyncio.run(main())
