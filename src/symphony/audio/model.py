"""Flow-matching (rectified flow) Transformer over codec latents.

The model predicts the velocity that carries noise x0 to data x1 along the straight path
x_t = (1 - t) x0 + t x1, optionally conditioned on a piano-roll aligned frame by frame with the latents:

    v = model(x_t, t, cond)          # x_t (batch, frames, latent_dim), t (batch,), cond (batch, frames, 176) or None

Conditioning is dropped for a random share of the training rows so the same network also learns the
unconditional velocity, which sampling mixes in with a classifier-free-guidance scale.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..models import rotate
from .data import COND_DIM


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal features of t in [0, 1], (batch, dim)."""
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, device=t.device, dtype=torch.float32) / (dim // 2))
    angles = 1000.0 * t.to(torch.float32)[:, None] * freqs
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class FlowBlock(nn.Module):
    """Pre-norm block with bidirectional RoPE attention; the time embedding scales and shifts both norms."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.modulation = nn.Linear(d_model, 4 * d_model)
        self.dropout = dropout

    def forward(self, x, positions, time):
        b, t, d = x.shape
        scale1, shift1, scale2, shift2 = self.modulation(time)[:, None].chunk(4, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1
        q, k, v = self.qkv(h).view(b, t, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        drop = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(rotate(q, positions), rotate(k, positions), v, dropout_p=drop)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(b, t, d)), drop)
        return x + F.dropout(self.mlp(self.norm2(x) * (1 + scale2) + shift2), drop)


class FlowTransformer(nn.Module):
    """Velocity field over (batch, frames, latent_dim). Any number of frames: positions are relative (RoPE).

    `latent_mean` / `latent_std` are buffers holding the per-channel statistics of the training latents;
    the model works in the normalised space and `normalize` / `denormalize` convert.
    """

    def __init__(self, latent_dim: int, d_model: int = 512, n_layers: int = 8, n_heads: int = 8, dropout: float = 0.0, cond_dim: int = COND_DIM):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.d_model = d_model
        self.inp = nn.Linear(latent_dim, d_model)
        self.cond = nn.Linear(cond_dim, d_model)
        self.null = nn.Parameter(torch.zeros(d_model))  # stands in for the piano-roll when it is absent or dropped
        self.time = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList(FlowBlock(d_model, n_heads, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, latent_dim)
        self.register_buffer("latent_mean", torch.zeros(latent_dim))
        self.register_buffer("latent_std", torch.ones(latent_dim))
        self.apply(self._init)
        for block in self.blocks:
            nn.init.zeros_(block.modulation.weight)
        nn.init.zeros_(self.out.weight)  # start from zero velocity

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def normalize(self, latents):
        return (latents - self.latent_mean) / self.latent_std

    def denormalize(self, x):
        return x * self.latent_std + self.latent_mean

    def forward(self, x, t, cond=None, drop=None):
        """`drop` (batch,) bool marks rows whose conditioning is replaced by the null embedding."""
        b, n, _ = x.shape
        c = self.null.expand(b, 1, -1)
        if cond is not None:
            c = self.cond(cond)
            if drop is not None:
                c = torch.where(drop[:, None, None], self.null, c)
        h = self.inp(x) + c
        time = self.time(timestep_embedding(t, self.d_model))
        positions = torch.arange(n, device=x.device)
        for block in self.blocks:
            h = block(h, positions, time)
        return self.out(self.norm(h))


def flow_loss(model: FlowTransformer, x1: torch.Tensor, cond=None, cfg_dropout: float = 0.0, generator: torch.Generator | None = None) -> torch.Tensor:
    """Rectified-flow loss on normalised latents x1: MSE between predicted and true velocity x1 - x0.

    t is logit-normal, which spends more of the training on the middle of the path. A generator
    (on the CPU) makes the draw of t, noise and dropped rows reproducible, for evaluation.
    """
    b, device = x1.shape[0], x1.device
    t = torch.sigmoid(torch.randn(b, generator=generator)).to(device)
    x0 = torch.randn(x1.shape, generator=generator).to(device)
    drop = (torch.rand(b, generator=generator) < cfg_dropout).to(device) if cond is not None else None
    tt = t[:, None, None]
    v = model((1 - tt) * x0 + tt * x1, t, cond, drop)
    return F.mse_loss(v, x1 - x0)


@torch.no_grad()
def sample_latents(model: FlowTransformer, noise: torch.Tensor, cond=None, steps: int = 32, cfg_scale: float = 1.0) -> torch.Tensor:
    """Euler integration of the velocity field from `noise` (t = 0) to normalised latents (t = 1).

    With a piano-roll and cfg_scale != 1 the velocity is v_uncond + cfg_scale * (v_cond - v_uncond).
    """
    model.eval()
    x = noise
    for i in range(steps):
        t = torch.full((x.shape[0],), i / steps, device=x.device)
        v = model(x, t, cond)
        if cond is not None and cfg_scale != 1.0:
            v_uncond = model(x, t)
            v = v_uncond + cfg_scale * (v - v_uncond)
        x = x + v / steps
    return x
