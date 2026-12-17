"""Word Error Rate (WER) evaluation helper across caller accents and noisy utterances."""

from __future__ import annotations

import re
from jiwer import wer


def normalize_for_wer(text: str) -> str:
    """Normalize punctuation, case, and whitespace so semantic WER isn't skewed by commas."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(cleaned.split())


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_wer(reference)
    hyp = normalize_for_wer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(float(wer(ref, hyp)), 4)
