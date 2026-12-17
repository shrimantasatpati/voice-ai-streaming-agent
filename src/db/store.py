"""SQLite relational store for voice support orders, appointments, and call telemetry."""

from __future__ import annotations

from contextlib import closing, contextmanager
import sqlite3
from pathlib import Path
from typing import Any, Iterator


class VoiceSupportStore:
    """Thread-safe SQLite store backing voice tool calls and call telemetry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_defaults()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(str(self.db_path), check_same_thread=False)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    item_summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    delivery_window TEXT NOT NULL,
                    amount_inr INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS handoff_tickets (
                    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    dtmf_digits TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS call_traces (
                    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    transcript TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    stt_ms REAL NOT NULL,
                    llm_ttft_ms REAL NOT NULL,
                    llm_total_ms REAL NOT NULL,
                    tts_ttfb_ms REAL NOT NULL,
                    e2e_ttfa_ms REAL NOT NULL,
                    barge_in_triggered INTEGER NOT NULL DEFAULT 0,
                    barge_in_cancel_ms REAL DEFAULT 0.0,
                    tool_called TEXT DEFAULT '',
                    task_completed INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def _seed_defaults(self) -> None:
        orders = [
            ("4821", "Aarav Mehta", "2x Ergonomic Standing Desk Mat", "Out for delivery", "Today 4:00 PM - 6:00 PM", 3499),
            ("4822", "Priya Nair", "Noise-Cancelling USB Headset", "Shipped", "Tomorrow 11:00 AM - 2:00 PM", 6299),
            ("4823", "Rohan Kapoor", "4K Webcam Pro", "Delayed - Weather Hold", "Friday 2:00 PM - 5:00 PM", 8999),
            ("4824", "Ananya Sen", "Mechanical Tactile Keyboard", "Delivered", "Delivered yesterday at 5:15 PM", 5499),
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO orders (order_id, customer_name, item_summary, status, delivery_window, amount_inr)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                orders,
            )

    def lookup_order(self, order_id: str) -> dict[str, Any] | None:
        cleaned = "".join(ch for ch in str(order_id) if ch.isdigit())
        if not cleaned:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (cleaned,)).fetchone()
        return dict(row) if row else None

    def reschedule_delivery(self, order_id: str, new_window: str) -> dict[str, Any] | None:
        cleaned = "".join(ch for ch in str(order_id) if ch.isdigit())
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE orders SET delivery_window = ?, status = ? WHERE order_id = ?",
                (new_window.strip()[:80], "Rescheduled", cleaned),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (cleaned,)).fetchone()
        return dict(row) if row else None

    def create_handoff_ticket(self, call_id: str, reason: str, dtmf_digits: str = "") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO handoff_tickets (call_id, reason, dtmf_digits) VALUES (?, ?, ?)",
                (call_id, reason[:240], dtmf_digits[:16]),
            )
            return int(cur.lastrowid)

    def record_turn_trace(self, trace: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO call_traces (
                    call_id, turn_index, transcript, response_text,
                    stt_ms, llm_ttft_ms, llm_total_ms, tts_ttfb_ms, e2e_ttfa_ms,
                    barge_in_triggered, barge_in_cancel_ms, tool_called, task_completed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace["call_id"],
                    int(trace["turn_index"]),
                    trace["transcript"],
                    trace["response_text"],
                    float(trace["stt_ms"]),
                    float(trace["llm_ttft_ms"]),
                    float(trace["llm_total_ms"]),
                    float(trace["tts_ttfb_ms"]),
                    float(trace["e2e_ttfa_ms"]),
                    1 if trace.get("barge_in_triggered") else 0,
                    float(trace.get("barge_in_cancel_ms", 0.0)),
                    trace.get("tool_called", ""),
                    1 if trace.get("task_completed", True) else 0,
                ),
            )

    def get_recent_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM call_traces ORDER BY trace_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]
