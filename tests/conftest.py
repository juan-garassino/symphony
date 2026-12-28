import random
from pathlib import Path

import numpy as np
import pytest
import torch

from symphony.data import MAESTRO_DIR, load_split
from symphony.tokenizer import END, encode_notes

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

torch.set_num_threads(2)


def synthetic_piece(seed: int, n_notes: int = 300) -> np.ndarray:
    """A C-major random walk with occasional thirds, on the 10 ms grid."""
    rng = random.Random(seed)
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76]
    notes, t, i = [], 0.0, rng.randrange(len(scale))
    for _ in range(n_notes):
        i = min(len(scale) - 1, max(0, i + rng.choice([-2, -1, -1, 1, 1, 2])))
        dur = rng.choice([0.12, 0.25, 0.5])
        vel = rng.choice([48, 64, 80])
        notes.append((scale[i], vel, round(t, 2), round(t + dur, 2)))
        if rng.random() < 0.2 and i >= 2:
            notes.append((scale[i - 2], vel, round(t, 2), round(t + dur, 2)))
        t += dur
    return np.array(encode_notes(notes) + [END], dtype=np.int16)


@pytest.fixture(scope="session")
def pieces() -> list[np.ndarray]:
    """A few real MAESTRO pieces when the dataset has been downloaded, synthetic ones otherwise."""
    if (DATA_DIR / MAESTRO_DIR).exists():
        return load_split(DATA_DIR, "train", max_files=3)
    return [synthetic_piece(s) for s in range(3)]
