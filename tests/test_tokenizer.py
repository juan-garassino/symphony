from symphony.tokenizer import (
    END, NOTE_OFF, NOTE_ON, PAD, TIME_SHIFT, VELOCITY, VOCAB_SIZE,
    decode_tokens, encode_midi, encode_notes, notes_to_midi,
)

NOTES = [
    (60, 64, 0.0, 0.5),
    (64, 64, 0.0, 0.5),
    (67, 80, 0.5, 1.0),
    (67, 80, 1.0, 1.25),  # same pitch re-struck exactly when it is released
    (72, 100, 4.0, 4.01),  # gap longer than one TIME_SHIFT token
]


def test_notes_round_trip_exactly_on_the_grid():
    decoded = decode_tokens(encode_notes(NOTES))
    assert len(decoded) == len(NOTES)
    for (p, v, s, e), (dp, dv, ds, de) in zip(NOTES, decoded):
        assert (p, v) == (dp, dv)
        assert abs(s - ds) < 1e-9 and abs(e - de) < 1e-9


def test_tokens_round_trip():
    tokens = encode_notes(NOTES)
    assert encode_notes(decode_tokens(tokens)) == tokens


def test_vocabulary_layout():
    assert (NOTE_ON, NOTE_OFF, TIME_SHIFT, VELOCITY, END, PAD, VOCAB_SIZE) == (0, 128, 256, 356, 388, 389, 390)
    tokens = encode_notes(NOTES)
    assert all(0 <= t < END for t in tokens)
    assert tokens[:3] == [VELOCITY + 16, NOTE_ON + 60, NOTE_ON + 64]


def test_long_gap_is_split_into_full_shifts():
    tokens = encode_notes([(60, 64, 0.0, 0.1), (62, 64, 2.6, 2.7)])
    shifts = [t - TIME_SHIFT + 1 for t in tokens if TIME_SHIFT <= t < VELOCITY]
    assert shifts == [10, 100, 100, 50, 10]


def test_decode_tolerates_model_output():
    tokens = [NOTE_OFF + 60, NOTE_ON + 60, TIME_SHIFT + 49, PAD, END, NOTE_ON + 62]
    assert decode_tokens(tokens) == [(60, 64, 0.0, 0.5)]


def test_midi_file_round_trip(tmp_path):
    path = tmp_path / "x.mid"
    notes_to_midi(NOTES, path)
    assert encode_midi(path) == encode_notes(NOTES)
