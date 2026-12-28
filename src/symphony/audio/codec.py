"""Audio codecs: waveform <-> continuous latents.

    latents = codec.encode(wav)      # wav (batch, 1, samples) -> (batch, latent_dim, samples // hop)
    wav = codec.decode(latents)      # and back; samples must be a multiple of codec.hop

`TinyCodec` is a small trainable conv autoencoder for CPU tests and smoke runs. `PretrainedCodec`
wraps a pretrained neural codec (EnCodec or DAC through `transformers`) and uses the encoder output
before quantisation as the latent. The flow model depends only on this interface.
"""
import contextlib
import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..train import lr_at, pick_device

DEFAULT_PRETRAINED = "facebook/encodec_24khz"


class Codec(nn.Module):
    """Interface. Subclasses set `sample_rate`, `latent_dim`, `hop` (samples per latent frame) and `name`."""

    sample_rate: int
    latent_dim: int
    hop: int
    name: str  # identifies the weights; latent caches are keyed on it

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop


# ----------------------------------------------------------------------------- tiny codec


@dataclass
class CodecConfig:
    sample_rate: int = 16000
    latent_dim: int = 32
    width: int = 32  # channels at full rate; doubles at each downsampling, capped at 8x
    strides: str = "4,4,4,5"  # hop = product = 320 samples = 20 ms at 16 kHz
    latent_noise: float = 0.05  # noise added to the tanh-bounded latents in training, so decoding tolerates flow error
    clip_seconds: float = 1.0
    batch_size: int = 16
    steps: int = 20_000
    lr: float = 5e-4
    warmup: int = 200
    grad_clip: float = 1.0
    eval_every: int = 1000
    source: str = "rendered"  # rendered | maestro | folder (see audio/data.py)
    audio_dir: str = ""  # folder source only
    data_dir: str = "data"
    max_files: int | None = None
    max_seconds: float = 0.0  # use only the first N seconds of each file; 0 = all
    out: str = "runs/codec"
    seed: int = 0
    device: str = "auto"
    threads: int = 0


class Snake(nn.Module):
    """x + sin^2(a x) / a: a periodic activation that suits waveforms (as in DAC / BigVGAN)."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return x + torch.sin(self.alpha * x).square() * (1 / (self.alpha + 1e-9))


class ResUnit(nn.Module):
    def __init__(self, channels: int, dilation: int, act=Snake):
        super().__init__()
        self.net = nn.Sequential(
            act(channels), nn.Conv1d(channels, channels, 7, dilation=dilation, padding=3 * dilation),
            act(channels), nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class TinyCodec(Codec):
    """Strided-conv autoencoder with tanh-bounded latents. Lengths are exact: samples = frames * hop.

    The encoder is light (ELU, one residual unit per stage); the decoder, which has to synthesise the
    waveform, gets Snake activations and two dilated residual units per stage.
    """

    def __init__(self, sample_rate: int = 16000, latent_dim: int = 32, width: int = 32, strides: str = "4,4,4,5", latent_noise: float = 0.05):
        super().__init__()
        self.sample_rate, self.latent_dim, self.latent_noise = sample_rate, latent_dim, latent_noise
        strides = [int(s) for s in strides.split(",")]
        self.hop = math.prod(strides)
        self.name = "tiny"
        chans = [min(width * 2**i, width * 8) for i in range(len(strides) + 1)]

        elu = lambda channels: nn.ELU()
        enc = [nn.Conv1d(1, chans[0], 7, padding=3)]
        for s, a, b in zip(strides, chans, chans[1:]):
            enc += [ResUnit(a, 1, elu), elu(a), nn.Conv1d(a, b, 2 * s, stride=s, padding=(s + 1) // 2)]
        enc += [elu(chans[-1]), nn.Conv1d(chans[-1], latent_dim, 3, padding=1)]
        self.encoder = nn.Sequential(*enc)

        dec = [nn.Conv1d(latent_dim, chans[-1], 3, padding=1)]
        for s, a, b in zip(reversed(strides), reversed(chans), reversed(chans[:-1])):
            dec += [Snake(a), nn.ConvTranspose1d(a, b, 2 * s, stride=s, padding=(s + 1) // 2, output_padding=s % 2), ResUnit(b, 1), ResUnit(b, 3)]
        dec += [Snake(chans[0]), nn.Conv1d(chans[0], 1, 7, padding=3)]
        self.decoder = nn.Sequential(*dec)

    def encode(self, wav):
        return torch.tanh(self.encoder(wav))

    def decode(self, latents):
        return self.decoder(latents)

    def forward(self, wav):
        z = self.encode(wav)
        if self.training and self.latent_noise:
            z = z + self.latent_noise * torch.randn_like(z)
        return self.decode(z)


def stft_loss(x: torch.Tensor, y: torch.Tensor, ffts=(1024, 512, 128)) -> torch.Tensor:
    """Multi-resolution STFT loss on (batch, samples): spectral convergence + L1 of log magnitudes."""
    total = 0.0
    for n_fft in ffts:
        window = torch.hann_window(n_fft, device=x.device)
        a, b = (torch.stft(w, n_fft, n_fft // 4, window=window, return_complex=True).abs().clamp_min(1e-5) for w in (x, y))
        total = total + torch.linalg.norm(a - b) / torch.linalg.norm(b) + F.l1_loss(a.log(), b.log())
    return total / len(ffts)


def reconstruction_loss(codec: Codec, wav: torch.Tensor) -> torch.Tensor:
    """wav (batch, 1, samples): multi-resolution STFT loss + L1 on the waveform."""
    out = codec(wav)
    return stft_loss(out.squeeze(1), wav.squeeze(1)) + F.l1_loss(out, wav)


def codec_from_config(cfg: CodecConfig) -> TinyCodec:
    return TinyCodec(cfg.sample_rate, cfg.latent_dim, cfg.width, cfg.strides, cfg.latent_noise)


def wave_batch(waves: list[np.ndarray], batch_size: int, length: int, rng: np.random.Generator) -> torch.Tensor:
    """(batch, 1, length) random crops; waveforms are drawn in proportion to their length."""
    sizes = np.array([len(w) for w in waves], dtype=np.float64)
    rows = []
    for i in rng.choice(len(waves), size=batch_size, p=sizes / sizes.sum()):
        start = rng.integers(0, max(1, len(waves[i]) - length))
        row = np.zeros(length, dtype=np.float32)
        chunk = waves[i][start : start + length]
        row[: len(chunk)] = chunk
        rows.append(row)
    return torch.from_numpy(np.stack(rows))[:, None]


@torch.no_grad()
def evaluate_codec(codec: Codec, waves: list[np.ndarray], length: int, max_clips: int = 16) -> float:
    """Mean reconstruction loss on the first non-overlapping clips of each waveform, without latent noise."""
    codec.eval()
    device = next(codec.parameters()).device
    clips = [w[s : s + length] for w in waves for s in range(0, len(w) - length + 1, length)][:max_clips]
    return reconstruction_loss(codec, torch.from_numpy(np.stack(clips))[:, None].to(device)).item()


def train_codec(cfg: CodecConfig, train_waves=None, val_waves=None) -> dict:
    """Train a TinyCodec and checkpoint to cfg.out/last.pt. Waves default to cfg.source."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    if train_waves is None:
        from .data import load_waves

        train_waves = load_waves(cfg.source, "train", cfg.sample_rate, cfg.data_dir, cfg.audio_dir, cfg.max_files, cfg.max_seconds)
        val_waves = load_waves(cfg.source, "validation", cfg.sample_rate, cfg.data_dir, cfg.audio_dir, cfg.max_files, cfg.max_seconds)

    codec = codec_from_config(cfg).to(device)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=cfg.lr, betas=(0.8, 0.99), weight_decay=0.0)
    length = round(cfg.clip_seconds * cfg.sample_rate) // codec.hop * codec.hop
    rng = np.random.default_rng(cfg.seed)
    out = Path(cfg.out)
    n_params = sum(p.numel() for p in codec.parameters())
    print(f"tiny codec: {n_params / 1e6:.2f}M parameters on {device}, hop {codec.hop}, {codec.frame_rate:g} frames/s x {cfg.latent_dim}")

    losses, history = [], []
    for step in range(cfg.steps):
        codec.train()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        loss = reconstruction_loss(codec, wave_batch(train_waves, cfg.batch_size, length, rng).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"codec": codec.state_dict(), "config": asdict(cfg), "step": step + 1}, out / "last.pt")
            if val_waves:
                val = evaluate_codec(codec, val_waves, length)
                history.append({"step": step + 1, "train_loss": float(np.mean(losses[-50:])), "val_loss": val})
                print(f"step {step + 1}: train {history[-1]['train_loss']:.4f}  val {val:.4f}", flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=1))
    return {"codec": codec.eval(), "losses": losses, "history": history}


# ----------------------------------------------------------------------------- pretrained codec


class PretrainedCodec(Codec):
    """EnCodec or DAC from `transformers`, used as a continuous autoencoder.

    Both `EncodecModel` and `DacModel` are `encoder -> residual vector quantiser -> decoder`. The latent
    here is the encoder output, before quantisation, and `decode` feeds it straight to the decoder,
    skipping the quantiser. Weights are frozen. Needs the `audio-pretrained` extra; `from_pretrained`
    downloads on first use unless the weights are already in the Hugging Face cache.
    """

    def __init__(self, name: str = DEFAULT_PRETRAINED, model: nn.Module | None = None):
        super().__init__()
        if model is None:
            try:
                from transformers import AutoModel
            except ImportError as e:
                raise ImportError("PretrainedCodec needs transformers: uv sync --extra audio-pretrained") from e
            model = AutoModel.from_pretrained(name)
        cfg = model.config
        if getattr(cfg, "audio_channels", 1) != 1 or getattr(cfg, "normalize", False) or getattr(cfg, "chunk_length_s", None):
            # e.g. facebook/encodec_48khz: stereo, per-chunk loudness scaling, overlapping chunks
            raise ValueError(f"{name}: only mono codecs without input normalisation or chunking are supported")
        self.model = model.eval().requires_grad_(False)
        self.name = name
        self.sample_rate = int(cfg.sampling_rate)
        self.latent_dim = int(cfg.hidden_size)
        self.hop = int(cfg.hop_length)

    def train(self, mode: bool = True):
        return super().train(False)  # always frozen, always eval

    @torch.no_grad()
    def encode(self, wav):
        with _without_onednn(wav):
            return self.model.encoder(wav)

    @torch.no_grad()
    def decode(self, latents):
        with _without_onednn(latents):
            return self.model.decoder(latents)


@contextlib.contextmanager
def _without_onednn(x: torch.Tensor):
    """EnCodec has an LSTM, and torch 2.16 on Apple silicon fails to build the oneDNN inference primitive for a
    time-major LSTM under no_grad ("could not create a primitive"). The native CPU path gives the same output
    at the same speed, so use it on the CPU."""
    if x.device.type != "cpu" or not torch.backends.mkldnn.is_available():
        yield
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.backends.mkldnn.flags(enabled=False):
            yield


def load_codec(spec: str | Path, device: torch.device | str = "cpu") -> Codec:
    """`spec` is a TinyCodec checkpoint path, or a Hugging Face model id such as facebook/encodec_24khz."""
    path = Path(spec)
    if path.exists():
        ckpt = torch.load(path, map_location=device, weights_only=True)
        codec = codec_from_config(CodecConfig(**ckpt["config"]))
        codec.load_state_dict(ckpt["codec"])
        codec.name = "tiny-" + hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        return codec.to(device).eval()
    if str(spec).endswith(".pt"):
        raise FileNotFoundError(f"codec checkpoint {spec} not found; train one with `symphony train-codec`")
    return PretrainedCodec(str(spec)).to(device)
