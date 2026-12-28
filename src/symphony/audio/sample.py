"""Sampling waveforms from a trained flow model, and scoring them against held-out audio."""
import math

import numpy as np
import torch

from .codec import Codec
from .data import AudioPiece, eval_batches, piano_roll
from .metrics import noise_like, paired_distance, spectral_distance
from .model import FlowTransformer, sample_latents


@torch.no_grad()
def decode_latents(model: FlowTransformer, codec: Codec, x: torch.Tensor) -> torch.Tensor:
    """Normalised latents (batch, frames, latent_dim) -> waveforms (batch, frames * hop)."""
    return codec.decode(model.denormalize(x).transpose(1, 2)).squeeze(1)


@torch.no_grad()
def generate(model: FlowTransformer, codec: Codec, n_frames: int, cond: torch.Tensor | None = None, n: int = 1,
             steps: int = 32, cfg_scale: float = 1.0, seed: int = 0) -> torch.Tensor:
    """(n, n_frames * hop) waveforms. `cond` is a piano-roll (n, n_frames, 176), or None for unconditional samples."""
    device = next(model.parameters()).device
    n = n if cond is None else cond.shape[0]
    noise = torch.randn((n, n_frames, codec.latent_dim), generator=torch.Generator().manual_seed(seed)).to(device)
    cond = None if cond is None else cond.to(device)
    return decode_latents(model, codec, sample_latents(model, noise, cond, steps, cfg_scale)).cpu()


@torch.no_grad()
def perform(model: FlowTransformer, codec: Codec, notes, window: int, steps: int = 32, cfg_scale: float = 2.0,
            seed: int = 0, batch_size: int = 8) -> torch.Tensor:
    """Play notes (rows of pitch, velocity, start, end) of any length: a 1-D waveform.

    The piece is cut into windows of `window` latent frames, the training length, that overlap by an
    eighth. Each window is sampled on its own from its piano-roll and neighbours are cross-faded over
    the overlap, so the notes line up across the seam but the room and noise floor may not.
    """
    notes = np.asarray(notes, dtype=np.float32).reshape(-1, 4)
    frame_seconds = 1 / codec.frame_rate
    total = max(1, math.ceil((notes[:, 3].max() if len(notes) else 1.0) / frame_seconds))
    window = min(window, total)
    overlap = window // 8 if total > window else 0
    stride = window - overlap
    starts = list(range(0, max(1, total - overlap), stride))
    rolls = torch.from_numpy(np.stack([piano_roll(notes, s * frame_seconds, window, frame_seconds) for s in starts]))
    waves = torch.cat([generate(model, codec, window, rolls[i : i + batch_size], steps=steps, cfg_scale=cfg_scale, seed=seed + i)
                       for i in range(0, len(starts), batch_size)])

    hop = codec.hop
    out = torch.zeros((starts[-1] + window) * hop)
    fade = torch.linspace(0.0, 1.0, overlap * hop + 2)[1:-1]
    for s, wav in zip(starts, waves):
        wav = wav.clone()
        if s > 0:
            wav[: overlap * hop] *= fade
        if s != starts[-1]:
            wav[len(wav) - overlap * hop :] *= 1 - fade
        out[s * hop : (s + window) * hop] += wav
    return out[: total * hop]


@torch.no_grad()
def evaluate_audio(model: FlowTransformer, codec: Codec, held_out: list[AudioPiece], train: list[AudioPiece], frames: int,
                   clips: int = 16, steps: int = 32, cfg_scale: float = 2.0, seed: int = 0) -> dict:
    """Generated clips against held-out real clips, with the numbers needed to read the result.

    "Real" is the codec's reconstruction of real latents, so codec error is not counted against the
    flow model. `spectral_distance` (unpaired log-mel statistics, lower is better) is reported for
    generated, for white noise at the same loudness (the baseline to beat) and for training clips (the
    floor: real against real). With MIDI, `paired_distance` compares each generated clip with the real
    clip of the same piano-roll, and with the real clip of a different one: conditioning works only if
    the first is lower.
    """
    device = next(model.parameters()).device
    frame_seconds = 1 / codec.frame_rate
    latents, cond = next(eval_batches(held_out, clips, frames, frame_seconds))
    real = decode_latents(model, codec, model.normalize(latents.to(device))).cpu()
    reference, _ = next(eval_batches(train, clips, frames, frame_seconds))
    reference = decode_latents(model, codec, model.normalize(reference.to(device))).cpu()
    generated = generate(model, codec, frames, cond, len(latents), steps, cfg_scale, seed)
    sr = codec.sample_rate
    result = {
        "clips": len(latents),
        "seconds": frames * frame_seconds,
        "spectral_distance": {
            "generated": spectral_distance(generated, real, sr),
            "noise": spectral_distance(noise_like(real, seed), real, sr),
            "train_clips": spectral_distance(reference, real, sr),
        },
    }
    if cond is not None and len(latents) > 1:
        result["paired_distance"] = {
            "same_piano_roll": paired_distance(generated, real, sr),
            "other_piano_roll": paired_distance(generated, real.roll(1, dims=0), sr),
            "noise": paired_distance(noise_like(real, seed), real, sr),
        }
    return result
