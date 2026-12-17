"""Streaming LLM Orchestrator with Groq tool calling, sentence pipelining, and recovery."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

from src.config import Settings
from src.db.store import VoiceSupportStore

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

SYSTEM_PROMPT = """You are a concise, natural phone support voice agent for an electronics store.
Rules:
- Keep spoken replies under 2 short sentences so time-to-first-audio stays fast and easy to hear over a phone call.
- Never read markdown, bullet lists, asterisks, or URLs aloud.
- Always verify order numbers using `lookup_order` before stating order status or delivery windows.
- If the caller asks to change a delivery window, call `reschedule_delivery`.
- If the caller asks for a human or if ASR appears garbled twice, call `request_human_handoff`.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order by its numeric order ID (e.g. 4821).",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "4-digit order ID"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_delivery",
            "description": "Reschedule an order's delivery window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "new_window": {"type": "string", "description": "Requested delivery window"},
                },
                "required": ["order_id", "new_window"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_human_handoff",
            "description": "Transfer the caller to a human specialist and log a ticket.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]


@dataclass
class LlmStreamStats:
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    full_text: str = ""
    tools_called: list[str] = field(default_factory=list)
    task_completed: bool = True


class VoiceLlmOrchestrator:
    """Streams spoken responses from Groq with tool calling and sentence-level emission."""

    def __init__(self, settings: Settings, store: VoiceSupportStore) -> None:
        self.settings = settings
        self.store = store
        self._client = httpx.AsyncClient(timeout=30.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _execute_tool(self, call_id: str, name: str, args_json: str) -> str:
        try:
            args = json.loads(args_json) if args_json else {}
        except json.JSONDecodeError:
            args = {}

        if name == "lookup_order":
            order = self.store.lookup_order(args.get("order_id", ""))
            if not order:
                return json.dumps({"found": False, "message": "Order ID not found in database."})
            return json.dumps({"found": True, "order": order})

        if name == "reschedule_delivery":
            updated = self.store.reschedule_delivery(
                args.get("order_id", ""), args.get("new_window", "Tomorrow 2 PM - 5 PM")
            )
            if not updated:
                return json.dumps({"updated": False, "message": "Order ID not found."})
            return json.dumps({"updated": True, "order": updated})

        if name == "request_human_handoff":
            ticket_id = self.store.create_handoff_ticket(
                call_id, args.get("reason", "Caller requested human handoff")
            )
            return json.dumps({"handoff_initiated": True, "ticket_id": ticket_id})

        return json.dumps({"error": f"Unknown tool: {name}"})

    def _offline_fallback(self, call_id: str, transcript: str) -> tuple[str, list[str]]:
        lower = transcript.lower()
        digits = re.findall(r"\b\d{4}\b", transcript)
        if any(w in lower for w in ("human", "agent", "representative", "operator")):
            tid = self.store.create_handoff_ticket(call_id, "Caller requested human agent")
            return f"Connecting you to a live specialist now. Your reference ticket is {tid}.", ["request_human_handoff"]
        if digits:
            oid = digits[0]
            if any(w in lower for w in ("reschedule", "change", "move", "tomorrow", "evening")):
                updated = self.store.reschedule_delivery(oid, "Tomorrow 4:00 PM - 7:00 PM")
                if updated:
                    return f"Done. Order {oid} is rescheduled to {updated['delivery_window']}.", ["reschedule_delivery"]
            order = self.store.lookup_order(oid)
            if order:
                return (
                    f"Order {oid} for {order['item_summary']} is currently {order['status']}, scheduled for {order['delivery_window']}.",
                    ["lookup_order"],
                )
            return f"I could not find order {oid}. Please check the four-digit number or say agent to transfer.", ["lookup_order"]
        return "Could you please repeat your four-digit order number, or say representative for a human agent?", []

    async def stream_reply_sentences(
        self,
        call_id: str,
        history: list[dict[str, str]],
        transcript: str,
        stats_out: LlmStreamStats,
    ) -> AsyncIterator[str]:
        """Yields spoken sentence chunks as soon as punctuation completes."""
        t0 = time.perf_counter()

        if not transcript.strip():
            stats_out.ttft_ms = 1.0
            stats_out.total_ms = 1.0
            msg = "Sorry, I did not hear anything clearly. Please share your four-digit order number or press zero for an agent."
            stats_out.full_text = msg
            stats_out.task_completed = False
            yield msg
            return

        if not self.settings.groq_api_key:
            msg, tools = self._offline_fallback(call_id, transcript)
            stats_out.ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
            stats_out.total_ms = stats_out.ttft_ms
            stats_out.full_text = msg
            stats_out.tools_called = tools
            yield msg
            return

        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": transcript}]

        # Up to 4 tool-call resolution rounds (e.g. lookup_order -> reschedule_delivery -> reply)
        for _ in range(4):
            payload = {
                "model": self.settings.groq_llm_model,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "reasoning_effort": "low",
                "temperature": 0.2,
                "max_tokens": 512,
                "stream": True,
            }

            tool_calls_acc: dict[int, dict[str, str]] = {}
            text_buffer = ""
            emitted_parts: list[str] = []
            saw_tool_calls = False

            try:
                async with self._client.stream(
                    "POST",
                    f"{self.settings.groq_base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    async for raw_line in resp.aiter_lines():
                        if not raw_line.startswith("data: "):
                            continue
                        data_str = raw_line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {})

                        if delta.get("tool_calls"):
                            saw_tool_calls = True
                            for tc in delta["tool_calls"]:
                                idx = tc.get("index", 0)
                                entry = tool_calls_acc.setdefault(idx, {"id": tc.get("id", f"call_{idx}"), "name": "", "arguments": ""})
                                if tc.get("id"):
                                    entry["id"] = tc["id"]
                                fn = tc.get("function", {})
                                if fn.get("name"):
                                    entry["name"] += fn["name"]
                                if fn.get("arguments"):
                                    entry["arguments"] += fn["arguments"]

                        token = delta.get("content")
                        if token:
                            if stats_out.ttft_ms == 0.0:
                                stats_out.ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                            text_buffer += token
                            parts = SENTENCE_BOUNDARY_RE.split(text_buffer)
                            if len(parts) > 1:
                                for sentence in parts[:-1]:
                                    cleaned = sentence.strip()
                                    if cleaned:
                                        emitted_parts.append(cleaned)
                                        yield cleaned
                                text_buffer = parts[-1]
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429 or exc.response.status_code >= 500:
                    msg, tools = self._offline_fallback(call_id, transcript)
                    stats_out.ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
                    stats_out.total_ms = stats_out.ttft_ms
                    stats_out.full_text = msg
                    stats_out.tools_called.extend(t for t in tools if t not in stats_out.tools_called)
                    yield msg
                    return
                raise

            if saw_tool_calls and tool_calls_acc:
                assistant_tool_msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for _, tc in sorted(tool_calls_acc.items())
                    ],
                }
                messages.append(assistant_tool_msg)
                for _, tc in sorted(tool_calls_acc.items()):
                    stats_out.tools_called.append(tc["name"])
                    tool_result = self._execute_tool(call_id, tc["name"], tc["arguments"])
                    messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": tool_result}
                    )
                continue

            tail = text_buffer.strip()
            if tail:
                emitted_parts.append(tail)
                yield tail
            full = " ".join(emitted_parts).strip()
            if full:
                stats_out.full_text = full
                stats_out.total_ms = round((time.perf_counter() - t0) * 1000, 2)
                return
            break

        msg, tools = self._offline_fallback(call_id, transcript)
        stats_out.ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
        stats_out.total_ms = stats_out.ttft_ms
        stats_out.full_text = msg
        stats_out.tools_called.extend(t for t in tools if t not in stats_out.tools_called)
        yield msg
