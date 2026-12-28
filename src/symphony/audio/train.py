"""Flow-matching training on codec latents."""
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..train import lr_at, pick_device
from .codec import DEFAULT_PRETRAINED, Codec, load_codec
from .data import AudioPiece, eval_batches, latent_stats, list_sources, load_pieces, random_batch
from .model import FlowTransformer, flow_loss


@dataclass
class AudioConfig:
    codec: str = DEFAULT_PRETRAINED  # Hugging Face id of a pretrained codec, or a TinyCodec checkpoint path
    source: str = "maestro"  # maestro | rendered | folder (see audio/data.py)
    audio_dir: str = ""  # folder source only
    data_dir: str = "data"
    max_files: int | None = None  # per split; None = all
    max_seconds: float = 0.0  # use only the first N seconds of each file; 0 = all
    seconds: float = 10.0  # training window
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    dropout: float = 0.0
    cfg_dropout: float = 0.1  # share of rows trained without their piano-roll
    batch_size: int = 16
    steps: int = 200_000
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup: int = 1000
    grad_clip: float = 1.0
    ema: float = 0.999  # decay of the weight average that is saved for sampling; 0 = off
    eval_every: int = 1000
    eval_batches: int = 20
    out: str = "runs/audio"
    resume: bool = False
    seed: int = 0
    device: str = "auto"
    threads: int = 0  # 0 = torch default


def window_frames(cfg: AudioConfig, codec: Codec) -> int:
    return max(1, round(cfg.seconds * codec.frame_rate))


@torch.no_grad()
def evaluate(model: FlowTransformer, pieces: list[AudioPiece], batch_size: int, frames: int, frame_seconds: float, max_batches: int | None = None) -> float:
    """Held-out flow loss with conditioning, on fixed windows and a fixed draw of t and noise."""
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(0)
    total, count = 0.0, 0
    for latents, cond in eval_batches(pieces, batch_size, frames, frame_seconds, max_batches):
        cond = None if cond is None else cond.to(device)
        total += flow_loss(model, model.normalize(latents.to(device)), cond, 0.0, generator).item() * len(latents)
        count += len(latents)
    return total / count if count else float("nan")  # no piece as long as one window


def model_from_config(cfg: AudioConfig, latent_dim: int) -> FlowTransformer:
    return FlowTransformer(latent_dim, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu", codec: Codec | None = None):
    """Returns (model with the averaged weights, codec, config, raw checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = AudioConfig(**ckpt["config"])
    model = model_from_config(cfg, ckpt["latent_dim"]).to(device)
    model.load_state_dict(ckpt["model"])
    if codec is None:
        codec = load_codec(cfg.codec, device)
    assert codec.latent_dim == ckpt["latent_dim"] and codec.hop == ckpt["hop"], "codec does not match the checkpoint"
    return model.eval(), codec, cfg, ckpt


def train_audio(cfg: AudioConfig, train_pieces=None, val_pieces=None, codec: Codec | None = None) -> dict:
    """Train and checkpoint to cfg.out/last.pt. Pieces default to cfg.source encoded with cfg.codec."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    if codec is None:
        codec = load_codec(cfg.codec, device)
    if train_pieces is None:
        cache = Path(cfg.data_dir) / "latents"
        train_pieces = load_pieces(codec, list_sources(cfg.source, "train", cfg.data_dir, cfg.audio_dir, cfg.max_files), cache, cfg.max_seconds)
        val_pieces = load_pieces(codec, list_sources(cfg.source, "validation", cfg.data_dir, cfg.audio_dir, cfg.max_files), cache, cfg.max_seconds)
    frames, frame_seconds = window_frames(cfg, codec), 1 / codec.frame_rate
    conditional = train_pieces[0].notes is not None

    model = model_from_config(cfg, codec.latent_dim).to(device)
    model.latent_mean, model.latent_std = (s.to(device) for s in latent_stats(train_pieces))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    average = copy.deepcopy(model).requires_grad_(False) if cfg.ema else None
    out = Path(cfg.out)
    ckpt_path = out / "last.pt"
    start, history = 0, []
    if cfg.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["raw_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if average is not None:
            average.load_state_dict(ckpt["model"])
        start = ckpt["step"]
        if (out / "history.json").exists():
            history = json.loads((out / "history.json").read_text())
        print(f"resumed from {ckpt_path} at step {start}")
    rng = np.random.default_rng(cfg.seed + start)
    n_params = sum(p.numel() for p in model.parameters())
    kind = "piano-roll conditioned" if conditional else "unconditional"
    print(f"flow transformer: {n_params / 1e6:.2f}M parameters on {device}, {kind}, "
          f"{frames} frames x {codec.latent_dim} per {cfg.seconds:g} s window ({codec.name})")

    losses = []
    for step in range(start, cfg.steps):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        latents, cond = random_batch(train_pieces, cfg.batch_size, frames, frame_seconds, rng)
        cond = None if cond is None else cond.to(device)
        loss = flow_loss(model, model.normalize(latents.to(device)), cond, cfg.cfg_dropout)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(loss.item())
        if average is not None:
            # warm up the decay so the average is not dominated by the random initialisation
            decay = min(cfg.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, p in zip(average.parameters(), model.parameters()):
                    a.lerp_(p, 1 - decay)
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            best = average if average is not None else model
            out.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model": best.state_dict(), "raw_model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "config": asdict(cfg), "step": step + 1, "conditional": conditional,
                "latent_dim": codec.latent_dim, "hop": codec.hop, "sample_rate": codec.sample_rate,
            }, ckpt_path)
            if val_pieces:
                val = evaluate(best, val_pieces, cfg.batch_size, frames, frame_seconds, cfg.eval_batches)
                history.append({"step": step + 1, "train_loss": float(np.mean(losses[-100:])), "val_loss": val})
                print(f"step {step + 1}: train {history[-1]['train_loss']:.4f}  val {val:.4f}", flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=1))
    return {"model": (average if average is not None else model).eval(), "codec": codec, "losses": losses, "history": history}
