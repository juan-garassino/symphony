"""A small additive synth: notes / tokens / MIDI -> waveform, in numpy.

It is not a piano. It exists so generated tokens can be heard as WAV without a soundfont and so
tests and smoke runs have paired (audio, MIDI) data offline.
"""
from pathlib import Path

import numpy as np

from ..tokenizer import Note, decode_tokens, midi_to_notes

ATTACK = 0.004  # seconds
RELEASE = 0.05  # e-folding time after note-off
N_HARMONICS = 8


def render_notes(notes: list[Note], sample_rate: int = 16000, duration: float | None = None) -> np.ndarray:
    """Mono float32 waveform in [-1, 1] of `duration` seconds (default: last note end + release tail).

    Each note is a sum of harmonics with amplitude 1/k^1.5 under an exponential decay that is faster
    for higher harmonics and higher pitches, a short linear attack and an exponential release.
    """
    notes = [n for n in notes if n[3] > n[2]]
    if duration is None:
        duration = max((n[3] for n in notes), default=0.0) + 6 * RELEASE
    out = np.zeros(max(1, round(duration * sample_rate)), dtype=np.float64)
    for pitch, velocity, start, end in notes:
        first = round(start * sample_rate)
        n = min(round((end - start + 6 * RELEASE) * sample_rate), len(out) - first)
        if n <= 0:
            continue
        f0 = 440.0 * 2.0 ** ((pitch - 69) / 12)
        t = np.arange(n) / sample_rate
        k = np.arange(1, N_HARMONICS + 1)[:, None]
        k = k[(k * f0 < 0.45 * sample_rate).ravel()]
        if len(k) == 0:
            continue
        tau = 1.2 * 2.0 ** (-(pitch - 60) / 24)  # middle C rings for about a second
        partials = np.sin(2 * np.pi * f0 * k * t) * np.exp(-t * (1 + 0.4 * (k - 1)) / tau) / k**1.5
        envelope = np.minimum(1.0, t / ATTACK) * np.exp(-np.maximum(0.0, t - (end - start)) / RELEASE)
        out[first : first + n] += (velocity / 127) ** 1.5 * 0.25 * partials.sum(0) * envelope
    return np.tanh(out).astype(np.float32)  # soft limit dense chords


def render_tokens(tokens, sample_rate: int = 16000, duration: float | None = None) -> np.ndarray:
    return render_notes(decode_tokens(tokens), sample_rate, duration)


def render_midi(path: str | Path, sample_rate: int = 16000, duration: float | None = None) -> np.ndarray:
    return render_notes(midi_to_notes(path), sample_rate, duration)


def write_wav(path: str | Path, wav, sample_rate: int) -> Path:
    """Write a mono waveform (numpy or torch, any shape with one non-trivial axis) as 16-bit PCM."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav.detach().cpu() if hasattr(wav, "detach") else wav, dtype=np.float32).reshape(-1)
    sf.write(path, np.clip(wav, -1.0, 1.0), sample_rate, subtype="PCM_16")
    return path
