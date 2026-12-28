import pytest

from symphony.rewards import (
    RewardWeights, estimate_key, in_key, long_repeats, motif_recurrence,
    resolved_leaps, reward_terms, silence, skyline, total_reward,
)
from symphony.tokenizer import NOTE_ON, TIME_SHIFT, encode_notes


def melody(pitches, step=0.25):
    return encode_notes([(p, 64, i * step, (i + 1) * step) for i, p in enumerate(pitches)])


C_MAJOR = [60, 62, 64, 65, 67, 69, 71, 72]


def test_estimate_key():
    assert estimate_key(C_MAJOR) == 0
    assert estimate_key([p + 2 for p in C_MAJOR]) == 2


def test_in_key():
    assert in_key(melody(C_MAJOR)) == 1.0
    assert in_key(melody(C_MAJOR), key=0) == 1.0
    assert in_key(melody(C_MAJOR), key=6) == pytest.approx(2 / 8)  # F# major shares only F and B
    assert in_key(melody(range(60, 72)), key=0) == pytest.approx(7 / 12)
    assert in_key([TIME_SHIFT + 99]) == 0.0


def test_skyline_takes_top_note_of_each_chord():
    chords = encode_notes([(60, 64, 0.0, 0.5), (72, 64, 0.0, 0.5), (64, 64, 0.5, 1.0), (55, 64, 0.5, 1.0)])
    assert skyline(chords) == [72, 64]


def test_resolved_leaps():
    assert resolved_leaps(melody([60, 72, 71, 69])) == 1.0  # octave up, step down
    assert resolved_leaps(melody([60, 72, 74, 76])) == 0.0  # keeps climbing
    assert resolved_leaps(melody([60, 72, 60, 72, 71])) == pytest.approx(1 / 3)
    assert resolved_leaps(melody(C_MAJOR)) == 1.0  # no leaps to resolve


def test_motif_recurrence():
    motif = [60, 64, 62, 67]
    development = motif + [59, 57, 50, 61] + [p + 5 for p in motif] + [80, 70, 75, 60]
    assert motif_recurrence(melody(development)) > 0
    assert motif_recurrence(melody([60, 61, 63, 66, 70, 75, 81, 88, 96])) == 0.0
    assert motif_recurrence(melody([60] * 20)) == 0.0  # a repeated pitch is not a motif
    assert motif_recurrence(melody(motif * 8)) == 1.0  # saturates


def test_long_repeats():
    assert long_repeats(melody(range(40, 100))) == 0.0
    assert long_repeats(melody([60, 62] * 40)) > 0.9


def test_silence():
    assert silence(melody(C_MAJOR)) == 0.0
    assert silence([TIME_SHIFT + 99] * 5) == 1.0
    gap = encode_notes([(60, 64, 0.0, 0.5), (62, 64, 8.0, 8.5), (64, 64, 8.5, 10.0)])
    assert silence(gap) == pytest.approx(0.8)
    held = [NOTE_ON + 60] + [TIME_SHIFT + 99] * 10  # one key held for 10 s is still silence
    assert silence(held) == 1.0


def test_total_reward_combines_terms_with_weights():
    terms = reward_terms(melody(C_MAJOR))
    assert set(terms) == {"in_key", "leaps", "motifs", "repeats", "silence"}
    assert total_reward(terms) == pytest.approx(
        terms["in_key"] + terms["leaps"] + terms["motifs"] - terms["repeats"] - terms["silence"]
    )
    assert total_reward(terms, RewardWeights(in_key=2, leaps=0, motifs=0, repeats=0, silence=0)) == 2.0


def test_good_melody_beats_degenerate_ones():
    good = melody([60, 64, 62, 67, 65, 69, 67, 72, 71, 67, 69, 65, 67, 64, 65, 62] * 2)
    loop = melody([60, 61] * 40)
    quiet = [NOTE_ON + 61] + [TIME_SHIFT + 99] * 20
    score = lambda t: total_reward(reward_terms(t, key=0))
    assert score(good) > score(loop) > score(quiet)
