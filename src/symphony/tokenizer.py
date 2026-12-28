"""Event tokenizer for piano MIDI.

Vocabulary (390 ids): 128 NOTE_ON, 128 NOTE_OFF, 100 TIME_SHIFT (10 ms each),
32 VELOCITY bins, END, PAD. A note is a tuple (pitch, velocity, start, end) in seconds.
"""
from pathlib import Path

import pretty_midi

NOTE_ON = 0
NOTE_OFF = 128
TIME_SHIFT = 256
VELOCITY = 356
END = 388
PAD = 389
VOCAB_SIZE = 390

N_SHIFT = 100
TICK = 0.01
VEL_STEP = 4

Note = tuple[int, int, float, float]


def is_note_on(t: int) -> bool:
    return NOTE_ON <= t < NOTE_OFF


def is_time_shift(t: int) -> bool:
    return TIME_SHIFT <= t < VELOCITY


def encode_notes(notes: list[Note]) -> list[int]:
    events = []
    for pitch, velocity, start, end in notes:
        on, off = round(start / TICK), round(end / TICK)
        off = max(off, on + 1)
        events.append((on, 1, pitch, velocity // VEL_STEP))
        events.append((off, 0, pitch, 0))
    # offs sort before ons at the same tick so a re-struck pitch closes first
    events.sort()

    tokens, now, vel_bin = [], 0, None
    for tick, is_on, pitch, vbin in events:
        gap = tick - now
        while gap > 0:
            step = min(gap, N_SHIFT)
            tokens.append(TIME_SHIFT + step - 1)
            gap -= step
        now = tick
        if is_on:
            if vbin != vel_bin:
                tokens.append(VELOCITY + vbin)
                vel_bin = vbin
            tokens.append(NOTE_ON + pitch)
        else:
            tokens.append(NOTE_OFF + pitch)
    return tokens


def decode_tokens(tokens) -> list[Note]:
    """Tolerant of model output: unmatched NOTE_OFFs are dropped, hanging notes end at the last tick."""
    notes, active, now, velocity = [], {}, 0, 64

    def close(pitch):
        start, vel = active.pop(pitch)
        if now > start:
            notes.append((pitch, vel, start * TICK, now * TICK))

    for t in tokens:
        t = int(t)
        if t == END:
            break
        if t == PAD:
            continue
        if t < NOTE_OFF:
            if t in active:
                close(t)
            active[t] = (now, velocity)
        elif t < TIME_SHIFT:
            if t - NOTE_OFF in active:
                close(t - NOTE_OFF)
        elif t < VELOCITY:
            now += t - TIME_SHIFT + 1
        else:
            velocity = (t - VELOCITY) * VEL_STEP
    for pitch in list(active):
        close(pitch)
    notes.sort(key=lambda n: (n[2], n[0]))
    return notes


def midi_to_notes(path: str | Path) -> list[Note]:
    """Read every non-drum note, holding notes through the sustain pedal (CC64) as MAESTRO expects."""
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = []
    for inst in midi.instruments:
        if inst.is_drum:
            continue
        pedal_up = _pedal_releases(inst.control_changes)
        by_pitch: dict[int, list] = {}
        for n in sorted(inst.notes, key=lambda n: n.start):
            by_pitch.setdefault(n.pitch, []).append(n)
        for pitch, group in by_pitch.items():
            for n, nxt in zip(group, group[1:] + [None]):
                end = max(n.end, pedal_up(n.end))
                if nxt is not None:
                    end = min(end, nxt.start)
                notes.append((pitch, n.velocity, n.start, end))
    notes.sort(key=lambda n: (n[2], n[0]))
    return notes


def _pedal_releases(control_changes):
    """Return f(t) -> time the pedal held at t is released, or t if the pedal is up."""
    spans, down = [], None
    for cc in sorted((c for c in control_changes if c.number == 64), key=lambda c: c.time):
        if cc.value >= 64 and down is None:
            down = cc.time
        elif cc.value < 64 and down is not None:
            spans.append((down, cc.time))
            down = None

    def release(t):
        for start, end in spans:
            if start <= t < end:
                return end
        return t

    return release


def notes_to_midi(notes: list[Note], path: str | Path | None = None) -> pretty_midi.PrettyMIDI:
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0, name="piano")
    piano.notes = [pretty_midi.Note(max(1, v), p, s, e) for p, v, s, e in notes]
    midi.instruments.append(piano)
    if path is not None:
        midi.write(str(path))
    return midi


def encode_midi(path: str | Path) -> list[int]:
    return encode_notes(midi_to_notes(path))


def decode_midi(tokens, path: str | Path | None = None) -> pretty_midi.PrettyMIDI:
    return notes_to_midi(decode_tokens(tokens), path)
