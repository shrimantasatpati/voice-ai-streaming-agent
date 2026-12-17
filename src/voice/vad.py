"""Voice Activity Detection (VAD) and end-of-turn / barge-in state tracker."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute root-mean-square energy of little-endian 16-bit PCM bytes."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


@dataclass
class TurnDetectorState:
    speaking: bool = False
    speech_frames: int = 0
    silence_ms: int = 0
    agent_speaking: bool = False


class StreamingTurnDetector:
    """Tracks caller speech frames for end-of-turn detection and barge-in triggers."""

    def __init__(
        self,
        rms_threshold: float = 500.0,
        frame_duration_ms: int = 20,
        turn_end_silence_ms: int = 400,
        barge_in_min_speech_frames: int = 3,
    ) -> None:
        self.rms_threshold = rms_threshold
        self.frame_duration_ms = frame_duration_ms
        self.turn_end_silence_ms = turn_end_silence_ms
        self.barge_in_min_speech_frames = barge_in_min_speech_frames
        self.state = TurnDetectorState()
        self._buffer = bytearray()

    def set_agent_speaking(self, speaking: bool) -> None:
        self.state.agent_speaking = speaking
        if speaking:
            self.state.speech_frames = 0

    def push_frame(self, pcm_bytes: bytes) -> dict[str, bool | float]:
        """Process one PCM16 audio frame and return turn/barge-in signals."""
        rms = compute_pcm16_rms(pcm_bytes)
        is_speech = rms >= self.rms_threshold
        barge_in = False
        turn_ended = False

        if is_speech:
            self.state.speech_frames += 1
            self.state.silence_ms = 0
            self.state.speaking = True
            self._buffer.extend(pcm_bytes)

            if (
                self.state.agent_speaking
                and self.state.speech_frames >= self.barge_in_min_speech_frames
            ):
                barge_in = True
                self.state.agent_speaking = False
        else:
            if self.state.speaking:
                self._buffer.extend(pcm_bytes)
                self.state.silence_ms += self.frame_duration_ms
                if self.state.silence_ms >= self.turn_end_silence_ms:
                    turn_ended = True
                    self.state.speaking = False
                    self.state.speech_frames = 0
                    self.state.silence_ms = 0
            else:
                self.state.speech_frames = 0

        return {
            "rms": rms,
            "is_speech": is_speech,
            "barge_in": barge_in,
            "turn_ended": turn_ended,
        }

    def flush_audio(self) -> bytes:
        audio = bytes(self._buffer)
        self._buffer.clear()
        self.state.speaking = False
        self.state.speech_frames = 0
        self.state.silence_ms = 0
        return audio
