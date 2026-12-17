# Live Streaming Voice AI Benchmark Results

- **STT:** `whisper-large-v3-turbo` (Groq)
- **LLM:** `openai/gpt-oss-20b` (Groq Streaming + Tool Calling)
- **TTS:** `edge_tts` (`edge-tts` multi-accent neural streaming)
- **Sample Turns:** `5` (`en-US`, `en-IN`, `en-GB`) + `1` live mid-TTS barge-in recovery test

## Latency Percentiles (Measured ms)
| Stage | P50 (ms) | P95 (ms) |
|---|---:|---:|
| STT (`whisper-large-v3-turbo`) | 554.66 | 1055.77 |
| LLM TTFT (`openai/gpt-oss-20b`) | 1034.44 | 1137.17 |
| TTS First Audio Byte (`edge-tts`) | 837.59 | 937.26 |
| **End-to-End Time-to-First-Audio (TTFA)** | **2453.39** | **3040.05** |

## Quality, Accent WER & Interruption Recovery
- **Mean Accent WER:** `0.0286`
- **Tool / Task Completion Rate:** `100.0%`
- **Live Barge-In Task Cancel Time:** `0.79 ms` (context preserved: `True`, recovery tool: `request_human_handoff`)
