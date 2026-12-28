"""Token-level language models. Both share one interface:

    logits, state = model(tokens, state=None)

`state` carries the recurrent state (LSTM) or the key/value cache (Transformer), so sampling
feeds one token at a time through the same call for either model.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .tokenizer import VOCAB_SIZE


class LSTMModel(nn.Module):
    def __init__(self, d_model: int = 512, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.lstm = nn.LSTM(d_model, d_model, n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, tokens, state=None):
        x, state = self.lstm(self.drop(self.embed(tokens)), state)
        return self.head(self.drop(x)), state


def rotate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding (RoPE) on (batch, heads, time, head_dim).

    Each consecutive pair of channels is rotated by position * frequency, so the dot product
    of a rotated query and key depends only on their relative offset.
    """
    half = x.shape[-1] // 2
    freqs = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = positions.to(torch.float32)[:, None] * freqs
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.dropout = dropout

    def forward(self, x, positions, cache, context):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, positions), rotate(k, positions)
        if cache is not None:
            k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
        # With a cache the queries are the newest positions, which may see everything cached.
        mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=x.device).tril(k.shape[2] - t)
        drop = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop)
        x = x + F.dropout(self.proj(a.transpose(1, 2).reshape(b, t, d)), drop)
        x = x + F.dropout(self.mlp(self.norm2(x)), drop)
        return x, (k[:, :, -context:], v[:, :, -context:])


class TransformerModel(nn.Module):
    """Decoder-only, pre-norm Transformer with rotary relative positions.

    `context` only bounds the sampling cache: the oldest keys/values are dropped once it is full,
    which RoPE allows because attention never sees absolute positions.
    """

    def __init__(self, d_model: int = 512, n_layers: int = 6, n_heads: int = 8, dropout: float = 0.1, context: int = 2048):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.context = context
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.head.weight = self.embed.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, tokens, state=None):
        offset, caches = state if state is not None else (0, [None] * len(self.blocks))
        t = tokens.shape[1]
        positions = torch.arange(offset, offset + t, device=tokens.device)
        x = self.drop(self.embed(tokens))
        new_caches = []
        for block, cache in zip(self.blocks, caches):
            x, cache = block(x, positions, cache, self.context)
            new_caches.append(cache)
        return self.head(self.norm(x)), (offset + t, new_caches)


def build_model(model: str, d_model: int, n_layers: int, n_heads: int, dropout: float, context: int) -> nn.Module:
    if model == "lstm":
        return LSTMModel(d_model, n_layers, dropout)
    if model == "transformer":
        return TransformerModel(d_model, n_layers, n_heads, dropout, context)
    raise ValueError(f"unknown model {model!r}")
