"""Music-theory reward for RL fine-tuning, computed on a sampled token sequence.

Each rule returns a value in [0, 1]. The total is

    reward = w.in_key * in_key + w.leaps * leaps + w.motifs * motifs
             - w.repeats * repeats - w.silence * silence

Rules that speak about melody use the "skyline": the highest pitch of every group of notes
struck at the same tick, which is the usual stand-in for the melody of a piano texture.
"""
from collections import Counter
from dataclasses import dataclass

from .tokenizer import NOTE_ON, TICK, TIME_SHIFT, is_note_on, is_time_shift

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
LEAP = 7  # a leap is a melodic interval larger than a perfect fifth
STEP_BACK = 4  # ... resolved by moving back by at most a major third
MOTIF_LEN = 3  # skyline intervals, i.e. four-note motifs
MOTIF_TARGET = 0.5
REPEAT_LEN = 16  # tokens
SILENCE_GAP = 2.0  # seconds


@dataclass
class RewardWeights:
    in_key: float = 1.0
    leaps: float = 1.0
    motifs: float = 1.0
    repeats: float = 1.0
    silence: float = 1.0


def estimate_key(pitches) -> int:
    """Tonic pitch class (0-11) of the major scale containing the most notes; relative minors share it."""
    counts = Counter(p % 12 for p in pitches)
    return max(range(12), key=lambda k: sum(counts[(k + d) % 12] for d in MAJOR_SCALE))


def onset_pitches(tokens) -> list[int]:
    return [t - NOTE_ON for t in tokens if is_note_on(t)]


def skyline(tokens) -> list[int]:
    melody, top = [], None
    for t in tokens:
        if is_note_on(t):
            top = t if top is None else max(top, t)
        elif is_time_shift(t) and top is not None:
            melody.append(top - NOTE_ON)
            top = None
    if top is not None:
        melody.append(top - NOTE_ON)
    return melody


def in_key(tokens, key: int | None = None) -> float:
    """Share of struck notes inside the diatonic scale of `key` (estimated from the sample if None)."""
    pitches = onset_pitches(tokens)
    if not pitches:
        return 0.0
    if key is None:
        key = estimate_key(pitches)
    scale = {(key + d) % 12 for d in MAJOR_SCALE}
    return sum(p % 12 in scale for p in pitches) / len(pitches)


def resolved_leaps(tokens) -> float:
    """Share of skyline leaps followed by a step back in the opposite direction; 1 if there are none.

    A leap in the final position cannot be judged and is not counted.
    """
    melody = skyline(tokens)
    moves = [b - a for a, b in zip(melody, melody[1:])]
    leaps = resolved = 0
    for move, nxt in zip(moves, moves[1:]):
        if abs(move) > LEAP:
            leaps += 1
            resolved += move * nxt < 0 and abs(nxt) <= STEP_BACK
    if not melody:
        return 0.0
    return resolved / leaps if leaps else 1.0


def motif_recurrence(tokens) -> float:
    """Share of four-note skyline motifs (as interval trigrams, so transposed copies count) heard more than once.

    Saturates at MOTIF_TARGET so the rule rewards development, not looping; all-zero intervals
    (one repeated pitch) are not motifs.
    """
    melody = skyline(tokens)
    moves = [b - a for a, b in zip(melody, melody[1:])]
    grams = [tuple(moves[i : i + MOTIF_LEN]) for i in range(len(moves) - MOTIF_LEN + 1)]
    grams = [g for g in grams if any(g)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    recurring = sum(c for c in counts.values() if c > 1) / len(grams)
    return min(recurring, MOTIF_TARGET) / MOTIF_TARGET


def long_repeats(tokens) -> float:
    """Penalty: share of REPEAT_LEN-token windows that are exact copies of an earlier window."""
    tokens = list(tokens)
    grams = [tuple(tokens[i : i + REPEAT_LEN]) for i in range(len(tokens) - REPEAT_LEN + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def silence(tokens) -> float:
    """Penalty: share of the sample's duration spent in stretches longer than SILENCE_GAP without a new note.

    Onsets are used instead of sounding notes so that one key held forever still counts as silence.
    A sample that never strikes a note is all silence (1.0).
    """
    now, last_onset, silent, struck = 0, 0, 0, False
    gap = round(SILENCE_GAP / TICK)
    for t in tokens:
        if is_time_shift(t):
            now += t - TIME_SHIFT + 1
        elif is_note_on(t):
            struck = True
            if now - last_onset > gap:
                silent += now - last_onset
            last_onset = now
    if not struck:
        return 1.0
    if now - last_onset > gap:
        silent += now - last_onset
    return silent / now if now else 0.0


def reward_terms(tokens, key: int | None = None) -> dict:
    tokens = [int(t) for t in tokens]
    return {
        "in_key": in_key(tokens, key),
        "leaps": resolved_leaps(tokens),
        "motifs": motif_recurrence(tokens),
        "repeats": long_repeats(tokens),
        "silence": silence(tokens),
    }


def total_reward(terms: dict, weights: RewardWeights = RewardWeights()) -> float:
    return (
        weights.in_key * terms["in_key"]
        + weights.leaps * terms["leaps"]
        + weights.motifs * terms["motifs"]
        - weights.repeats * terms["repeats"]
        - weights.silence * terms["silence"]
    )
