"""MAESTRO v3 download, official splits, token cache and batching."""
import csv
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from .tokenizer import END, PAD, encode_midi

MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
MAESTRO_DIR = "maestro-v3.0.0"
SPLITS = ("train", "validation", "test")


def download_maestro(data_dir: str | Path = "data") -> Path:
    data_dir = Path(data_dir)
    root = data_dir / MAESTRO_DIR
    if (root / f"{MAESTRO_DIR}.csv").exists():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "maestro-v3.0.0-midi.zip"
    if not archive.exists():
        print(f"downloading {MAESTRO_URL}")
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(MAESTRO_URL, tmp)
        tmp.rename(archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(data_dir)
    return root


def split_files(data_dir: str | Path, split: str) -> list[Path]:
    """MIDI paths of one official MAESTRO split, in metadata order."""
    assert split in SPLITS, split
    root = Path(data_dir) / MAESTRO_DIR
    with open(root / f"{MAESTRO_DIR}.csv", newline="") as f:
        return [root / row["midi_filename"] for row in csv.DictReader(f) if row["split"] == split]


def load_split(data_dir: str | Path, split: str, max_files: int | None = None) -> list[np.ndarray]:
    """Token arrays (each ending in END) for a split, cached under data_dir/tokens."""
    files = split_files(data_dir, split)[:max_files]
    cache = Path(data_dir) / "tokens" / f"{split}-{len(files)}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return np.split(z["tokens"], z["ends"][:-1])
    pieces = []
    for i, path in enumerate(files):
        pieces.append(np.array(encode_midi(path) + [END], dtype=np.int16))
        print(f"\rtokenizing {split}: {i + 1}/{len(files)}", end="", flush=True)
    print()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, tokens=np.concatenate(pieces), ends=np.cumsum([len(p) for p in pieces]))
    return pieces


def _window(piece: np.ndarray, start: int, length: int) -> np.ndarray:
    out = np.full(length, PAD, dtype=np.int64)
    chunk = piece[start : start + length]
    out[: len(chunk)] = chunk
    return out


def random_batch(pieces: list[np.ndarray], batch_size: int, seq_len: int, rng: np.random.Generator) -> torch.Tensor:
    """(batch, seq_len + 1) random crops; pieces are drawn in proportion to their length."""
    sizes = np.array([len(p) for p in pieces], dtype=np.float64)
    rows = []
    for i in rng.choice(len(pieces), size=batch_size, p=sizes / sizes.sum()):
        start = rng.integers(0, max(1, len(pieces[i]) - seq_len))
        rows.append(_window(pieces[i], start, seq_len + 1))
    return torch.from_numpy(np.stack(rows))


def eval_batches(pieces: list[np.ndarray], batch_size: int, seq_len: int, max_batches: int | None = None):
    """Deterministic non-overlapping (batch, seq_len + 1) windows covering the pieces."""
    rows = [_window(p, s, seq_len + 1) for p in pieces for s in range(0, max(1, len(p) - 1), seq_len)]
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    for batch in batches[:max_batches]:
        yield torch.from_numpy(np.stack(batch))
