import math

import pytest

from symphony.metrics import music_metrics, note_density, pitch_class_entropy, repetition
from symphony.tokenizer import encode_notes


def melody(pitches, step=0.5):
    return [(p, 64, i * step, (i + 1) * step) for i, p in enumerate(pitches)]


def test_pitch_class_entropy():
    assert pitch_class_entropy(melody([60, 72, 48])) == 0.0
    assert pitch_class_entropy(melody(range(60, 72))) == pytest.approx(math.log2(12))
    assert pitch_class_entropy([]) == 0.0


def test_note_density():
    assert note_density(melody([60, 62, 64, 65], step=0.5)) == pytest.approx(2.0)
    assert note_density([]) == 0.0


def test_repetition():
    loop = melody([60, 62, 64, 62] * 10)
    varied = melody([60, 61, 63, 66, 70, 75, 81, 88, 96, 85, 73, 62, 50])
    assert repetition(loop) > 0.8
    assert repetition(varied) == 0.0


def test_music_metrics_on_tokens():
    m = music_metrics([encode_notes(melody([60, 62, 64, 65]))])
    assert set(m) == {"pitch_class_entropy", "note_density", "repetition"}
    assert m["pitch_class_entropy"] == pytest.approx(2.0)
