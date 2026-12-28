"""Spectral distances between sets of audio clips. No learned embedding: log-mel statistics only."""
import math

import numpy as np
import torch


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> torch.Tensor:
    """(n_fft // 2 + 1, n_mels) triangular filters, evenly spaced on the mel scale from 0 to Nyquist."""
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    edges = 700.0 * (10.0 ** (np.linspace(0.0, mel(sample_rate / 2), n_mels + 2) / 2595.0) - 1.0)
    freqs = np.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)[:, None]
    lower, centre, upper = edges[:-2], edges[1:-1], edges[2:]
    bank = np.minimum((freqs - lower) / (centre - lower), (upper - freqs) / (upper - centre)).clip(min=0.0)
    return torch.from_numpy(bank.astype(np.float32))


def log_mel(wav: torch.Tensor, sample_rate: int, n_fft: int = 1024, hop: int = 256, n_mels: int = 64) -> torch.Tensor:
    """(batch, samples) -> (batch, time, n_mels) log-mel magnitudes."""
    wav = torch.as_tensor(wav, dtype=torch.float32)
    spec = torch.stft(wav, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs()
    return torch.log(spec.transpose(1, 2) @ mel_filterbank(sample_rate, n_fft, n_mels) + 1e-5)


def spectral_distance(a: torch.Tensor, b: torch.Tensor, sample_rate: int) -> float:
    """Distance between two sets of clips (batch, samples), which need not be paired or equally many.

    Every log-mel frame of a set is pooled; each band is summarised by its mean and standard deviation,
    and the result is the root-mean-square difference of those statistics over the bands: a Frechet
    distance between diagonal Gaussians, per band, in log-magnitude units. 0 for identical sets. It
    sees timbre and dynamics, not which notes are played.
    """
    fa, fb = (log_mel(x, sample_rate).flatten(0, 1) for x in (a, b))
    squared = (fa.mean(0) - fb.mean(0)) ** 2 + (fa.std(0) - fb.std(0)) ** 2
    return math.sqrt(squared.mean().item())


def paired_distance(a: torch.Tensor, b: torch.Tensor, sample_rate: int) -> float:
    """Mean absolute log-mel difference between clips paired row by row: low only if the same notes sound at the same times."""
    return (log_mel(a, sample_rate) - log_mel(b, sample_rate)).abs().mean().item()


def noise_like(wav: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """White noise with the RMS of each clip: the baseline a generator has to beat."""
    wav = torch.as_tensor(wav, dtype=torch.float32)
    noise = torch.randn(wav.shape, generator=torch.Generator().manual_seed(seed))
    return noise * wav.pow(2).mean(-1, keepdim=True).sqrt() / noise.pow(2).mean(-1, keepdim=True).sqrt()
