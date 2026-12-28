"""Audio loading, codec-latent caching, piano-roll conditioning and batching.

Three sources, each a list of `Source(key, audio, midi)`:

- `folder`:   any folder of wav / flac / mp3 / ogg files. No MIDI, so the model trains unconditionally.
- `maestro`:  MAESTRO v3 with audio; the metadata CSV pairs every recording with its MIDI.
- `rendered`: MAESTRO MIDI played by the additive synth in `render.py`. Paired data with no audio
              download, for tests and smoke runs.

A piece is encoded once with the codec and cached as float16 latents (frames, latent_dim); training
draws random windows from the pieces, with the piano-roll of the same time span as conditioning.
"""
import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data import MAESTRO_DIR, SPLITS
from ..tokenizer import midi_to_notes
from .codec import Codec
from .render import render_notes

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")
SOURCES = ("rendered", "maestro", "folder")
MAESTRO_AUDIO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"

LOW_PITCH, N_KEYS = 21, 88  # the piano: A0 .. C8
COND_DIM = 2 * N_KEYS  # per frame: 88 held-note velocities + 88 onset velocities


# ----------------------------------------------------------------------------- audio files


def resample(wav: np.ndarray, src: int, dst: int, width: int = 6) -> np.ndarray:
    """Band-limited resampling of a mono waveform with a Hann-windowed sinc filter bank."""
    if src == dst:
        return wav
    g = math.gcd(src, dst)
    src, dst = src // g, dst // g
    cutoff = 0.99 * min(src, dst)
    half = math.ceil(width * src / cutoff)
    # one filter per output phase; t is in periods of the cutoff frequency
    t = torch.arange(-half, half + src, dtype=torch.float64)[None] / src - torch.arange(dst, dtype=torch.float64)[:, None] / dst
    t = (t * cutoff).clamp(-width, width)
    window = torch.cos(t * math.pi / width / 2) ** 2
    kernel = (torch.sinc(t) * window * cutoff / src).float()
    x = F.pad(torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None, None], (half, half + src))
    out = F.conv1d(x, kernel[:, None], stride=src).transpose(1, 2).reshape(-1)
    return out[: math.ceil(len(wav) * dst / src)].numpy()


def load_audio(path: str | Path, sample_rate: int, max_seconds: float = 0.0) -> np.ndarray:
    """Mono float32 waveform at `sample_rate`; channels are averaged. Reads only the first max_seconds if set."""
    import soundfile as sf

    with sf.SoundFile(str(path)) as f:
        frames = round(max_seconds * f.samplerate) if max_seconds else -1
        wav = f.read(frames, dtype="float32", always_2d=True).mean(axis=1)
        return resample(wav, f.samplerate, sample_rate)


def audio_files(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXTS)


# ----------------------------------------------------------------------------- sources


@dataclass
class Source:
    key: str  # identifies the piece in the latent cache
    audio: Path | None  # None: render the MIDI with the synth
    midi: Path | None  # None: no conditioning


def maestro_pairs(data_dir: str | Path, split: str) -> list[tuple[Path, Path]]:
    """(audio path, MIDI path) of one official MAESTRO split, in metadata order."""
    assert split in SPLITS, split
    root = Path(data_dir) / MAESTRO_DIR
    with open(root / f"{MAESTRO_DIR}.csv", newline="") as f:
        return [(root / row["audio_filename"], root / row["midi_filename"]) for row in csv.DictReader(f) if row["split"] == split]


def list_sources(source: str, split: str, data_dir: str | Path = "data", audio_dir: str | Path = "", max_files: int | None = None) -> list[Source]:
    """Pieces of a split. A folder has no official split: its last tenth (at least one file) is held out."""
    assert source in SOURCES, source
    if source == "folder":
        files = audio_files(audio_dir)
        if not files:
            raise FileNotFoundError(f"no {'/'.join(AUDIO_EXTS)} files under {audio_dir!r}")
        held = max(1, len(files) // 10) if len(files) > 1 else 0
        files = files[: len(files) - held] if split == "train" else files[len(files) - held :] or files
        return [Source(str(p.resolve()), p, None) for p in files[:max_files]]
    pairs = maestro_pairs(data_dir, split)[:max_files]
    if source == "rendered":
        return [Source(f"rendered:{midi.resolve()}", None, midi) for _, midi in pairs]
    missing = [audio for audio, _ in pairs if not audio.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} MAESTRO recordings missing, e.g. {missing[0]}; the MIDI-only zip has no audio, download {MAESTRO_AUDIO_URL}")
    return [Source(str(audio.resolve()), audio, midi) for audio, midi in pairs]


def source_notes(src: Source, max_seconds: float = 0.0) -> np.ndarray | None:
    """(n, 4) float32 rows of (pitch, velocity, start, end), pedal folded into durations; None without MIDI."""
    if src.midi is None:
        return None
    notes = np.array(midi_to_notes(src.midi), dtype=np.float32).reshape(-1, 4)
    if max_seconds:
        notes = notes[notes[:, 2] < max_seconds]
        notes[:, 3] = np.minimum(notes[:, 3], max_seconds)
    return notes


def source_wave(src: Source, sample_rate: int, max_seconds: float = 0.0, notes: np.ndarray | None = None) -> np.ndarray:
    if src.audio is not None:
        return load_audio(src.audio, sample_rate, max_seconds)
    notes = source_notes(src, max_seconds) if notes is None else notes
    return render_notes(notes.tolist(), sample_rate, max_seconds or None)


def load_waves(source: str, split: str, sample_rate: int, data_dir="data", audio_dir="", max_files=None, max_seconds: float = 0.0) -> list[np.ndarray]:
    """Waveforms of a split, in memory: for codec training, so keep max_files / max_seconds modest."""
    return [source_wave(s, sample_rate, max_seconds) for s in list_sources(source, split, data_dir, audio_dir, max_files)]


# ----------------------------------------------------------------------------- latents


@dataclass
class AudioPiece:
    latents: np.ndarray  # (frames, latent_dim), float16, usually memory-mapped
    notes: np.ndarray | None  # (n, 4) float32, or None for unconditional data


@torch.no_grad()
def encode_wave(codec: Codec, wav: np.ndarray, chunk_seconds: float = 10.0, batch_size: int = 8) -> np.ndarray:
    """(frames, latent_dim) float16 latents of a whole waveform, encoded in independent chunks.

    The tail is zero-padded to a whole chunk and the padding frames are dropped again.
    """
    device = next(codec.parameters()).device
    chunk = max(1, round(chunk_seconds * codec.frame_rate)) * codec.hop
    frames = math.ceil(len(wav) / codec.hop)
    n_chunks = max(1, math.ceil(len(wav) / chunk))
    padded = np.zeros(n_chunks * chunk, dtype=np.float32)
    padded[: len(wav)] = wav
    chunks = torch.from_numpy(padded).view(n_chunks, 1, chunk)
    out = [codec.encode(chunks[i : i + batch_size].to(device)).cpu() for i in range(0, n_chunks, batch_size)]
    latents = torch.cat(out).transpose(1, 2).flatten(0, 1)  # (n_chunks * frames_per_chunk, latent_dim)
    return latents[:frames].numpy().astype(np.float16)


def load_pieces(codec: Codec, sources: list[Source], cache_dir: str | Path, max_seconds: float = 0.0, verbose: bool = True) -> list[AudioPiece]:
    """Encode each source with the codec, or reuse its cache under cache_dir/<codec name>/."""
    root = Path(cache_dir) / codec.name.replace("/", "--")
    root.mkdir(parents=True, exist_ok=True)
    pieces = []
    for i, src in enumerate(sources):
        stem = root / hashlib.sha1(f"{src.key}|{max_seconds:g}".encode()).hexdigest()[:20]
        lat_path, notes_path = stem.with_suffix(".npy"), stem.with_suffix(".notes.npy")
        if not lat_path.exists() or (src.midi is not None and not notes_path.exists()):
            notes = source_notes(src, max_seconds)
            latents = encode_wave(codec, source_wave(src, codec.sample_rate, max_seconds, notes))
            if notes is not None:
                np.save(notes_path, notes)
            tmp = stem.with_suffix(".part.npy")
            np.save(tmp, latents)
            tmp.rename(lat_path)
            if verbose:
                print(f"\rencoding with {codec.name}: {i + 1}/{len(sources)}", end="", flush=True)
        pieces.append(AudioPiece(np.load(lat_path, mmap_mode="r"), np.load(notes_path) if src.midi is not None else None))
    if verbose:
        print()
    return pieces


def latent_stats(pieces: list[AudioPiece], max_frames: int = 200_000) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean and std over (up to max_frames evenly spread frames of) the pieces."""
    per_piece = max(1, max_frames // len(pieces))
    rows = np.concatenate([p.latents[:: max(1, len(p.latents) // per_piece)] for p in pieces]).astype(np.float32)
    return torch.from_numpy(rows.mean(0)), torch.from_numpy(rows.std(0)).clamp_min(1e-4)


# ----------------------------------------------------------------------------- conditioning and batches


def piano_roll(notes: np.ndarray, start: float, n_frames: int, frame_seconds: float) -> np.ndarray:
    """(n_frames, 176) float32 conditioning for the window starting at `start` seconds.

    Frame i covers [start + i * frame_seconds, start + (i + 1) * frame_seconds), the same span as latent
    frame i. Columns 0..87 hold velocity / 127 of each key while it sounds; columns 88..175 hold it only
    in the frame where the note starts.
    """
    roll = np.zeros((n_frames, COND_DIM), dtype=np.float32)
    end = start + n_frames * frame_seconds
    for pitch, velocity, on, off in notes[(notes[:, 2] < end) & (notes[:, 3] > start)]:
        key = int(pitch) - LOW_PITCH
        if not 0 <= key < N_KEYS:
            continue
        # the epsilon keeps a note that starts exactly on a frame boundary in that frame despite float error
        a = math.floor((on - start) / frame_seconds + 1e-4)
        b = max(a + 1, math.ceil((off - start) / frame_seconds - 1e-4))
        roll[max(a, 0) : b, key] = velocity / 127
        if 0 <= a < n_frames:
            roll[a, N_KEYS + key] = velocity / 127
    return roll


def _window(piece: AudioPiece, first: int, frames: int, frame_seconds: float):
    latents = np.zeros((frames, piece.latents.shape[1]), dtype=np.float32)
    chunk = piece.latents[first : first + frames]
    latents[: len(chunk)] = chunk
    roll = None if piece.notes is None else piano_roll(piece.notes, first * frame_seconds, frames, frame_seconds)
    return latents, roll


def _collate(rows):
    latents = torch.from_numpy(np.stack([r[0] for r in rows]))
    cond = None if rows[0][1] is None else torch.from_numpy(np.stack([r[1] for r in rows]))
    return latents, cond


def random_batch(pieces: list[AudioPiece], batch_size: int, frames: int, frame_seconds: float, rng: np.random.Generator):
    """(latents (batch, frames, latent_dim), piano-roll (batch, frames, 176) or None): random aligned windows."""
    sizes = np.array([len(p.latents) for p in pieces], dtype=np.float64)
    rows = []
    for i in rng.choice(len(pieces), size=batch_size, p=sizes / sizes.sum()):
        first = rng.integers(0, max(1, len(pieces[i].latents) - frames + 1))
        rows.append(_window(pieces[i], int(first), frames, frame_seconds))
    return _collate(rows)


def eval_batches(pieces: list[AudioPiece], batch_size: int, frames: int, frame_seconds: float, max_batches: int | None = None):
    """Deterministic non-overlapping full windows, taken round-robin so a few batches still span the pieces."""
    per_piece = [list(range(0, len(p.latents) - frames + 1, frames)) for p in pieces]
    spans = [(p, per_piece[i][k]) for k in range(max(map(len, per_piece), default=0)) for i, p in enumerate(pieces) if k < len(per_piece[i])]
    if max_batches is not None:
        spans = spans[: max_batches * batch_size]
    for i in range(0, len(spans), batch_size):
        yield _collate([_window(p, first, frames, frame_seconds) for p, first in spans[i : i + batch_size]])
