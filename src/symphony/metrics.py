"""Objective music metrics on note lists [(pitch, velocity, start, end), ...]."""
import math
from collections import Counter

from .tokenizer import Note, decode_tokens


def pitch_class_entropy(notes: list[Note]) -> float:
    """Shannon entropy (bits) of the 12 pitch-class histogram: 0 for one class, log2(12) = 3.58 for uniform."""
    counts = Counter(n[0] % 12 for n in notes)
    total = sum(counts.values())
    return -sum(c / total * math.log2(c / total) for c in counts.values()) if total else 0.0


def note_density(notes: list[Note]) -> float:
    """Notes per second between the first onset and the last release."""
    if not notes:
        return 0.0
    span = max(n[3] for n in notes) - min(n[2] for n in notes)
    return len(notes) / span if span > 0 else 0.0


def repetition(notes: list[Note], n: int = 4) -> float:
    """Self-similarity: share of pitch-interval n-grams (in onset order) that already occurred earlier.

    Intervals make it transposition-invariant; 0 = nothing recurs, towards 1 = a loop.
    """
    pitches = [p for p, _, _, _ in notes]
    intervals = [b - a for a, b in zip(pitches, pitches[1:])]
    grams = [tuple(intervals[i : i + n]) for i in range(len(intervals) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


METRICS = {"pitch_class_entropy": pitch_class_entropy, "note_density": note_density, "repetition": repetition}


def music_metrics(token_sequences) -> dict:
    """Mean of each metric over token sequences."""
    pieces = [decode_tokens(t) for t in token_sequences]
    return {name: sum(fn(p) for p in pieces) / len(pieces) for name, fn in METRICS.items()}
