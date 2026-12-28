"""Supervised next-token training, shared by the LSTM and the Transformer."""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import eval_batches, load_split, random_batch
from .models import build_model
from .tokenizer import PAD


@dataclass
class TrainConfig:
    model: str = "transformer"  # or "lstm"
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8  # transformer only
    dropout: float = 0.1
    seq_len: int = 1024
    batch_size: int = 16
    steps: int = 100_000
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 1000
    grad_clip: float = 1.0
    eval_every: int = 1000
    eval_batches: int = 50
    max_files: int | None = None  # per split; None = all
    data_dir: str = "data"
    out: str = "runs/transformer"
    resume: bool = False
    seed: int = 0
    device: str = "auto"
    threads: int = 0  # 0 = torch default


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def lm_loss(model, batch: torch.Tensor) -> torch.Tensor:
    logits, _ = model(batch[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), ignore_index=PAD)


@torch.no_grad()
def evaluate(model, pieces, batch_size: int, seq_len: int, max_batches: int | None = None) -> dict:
    """Token-weighted held-out cross-entropy (nats) and perplexity."""
    model.eval()
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for batch in eval_batches(pieces, batch_size, seq_len, max_batches):
        batch = batch.to(device)
        n = (batch[:, 1:] != PAD).sum().item()
        total += lm_loss(model, batch).item() * n
        count += n
    loss = total / count
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": count}


def save_checkpoint(path: Path, model, cfg: TrainConfig, step: int, optimizer=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "config": asdict(cfg), "step": step}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    """Returns (model, config, raw checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = TrainConfig(**ckpt["config"])
    model = model_from_config(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model, cfg, ckpt


def model_from_config(cfg: TrainConfig):
    return build_model(cfg.model, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.dropout, context=2 * cfg.seq_len)


def train(cfg: TrainConfig, train_pieces=None, val_pieces=None) -> dict:
    """Train and checkpoint to cfg.out/last.pt. Pieces default to the official MAESTRO splits."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    if train_pieces is None:
        train_pieces = load_split(cfg.data_dir, "train", cfg.max_files)
        val_pieces = load_split(cfg.data_dir, "validation", cfg.max_files)

    model = model_from_config(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    out = Path(cfg.out)
    ckpt_path = out / "last.pt"
    start, history = 0, []
    if cfg.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = ckpt["step"]
        if (out / "history.json").exists():
            history = json.loads((out / "history.json").read_text())
        print(f"resumed from {ckpt_path} at step {start}")
    # offset by the step so a resumed run does not replay the batches it already saw
    rng = np.random.default_rng(cfg.seed + start)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg.model}: {n_params / 1e6:.2f}M parameters on {device}")

    losses = []
    for step in range(start, cfg.steps):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg)
        loss = lm_loss(model, random_batch(train_pieces, cfg.batch_size, cfg.seq_len, rng).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            save_checkpoint(ckpt_path, model, cfg, step + 1, optimizer)
            if val_pieces:
                val = evaluate(model, val_pieces, cfg.batch_size, cfg.seq_len, cfg.eval_batches)
                history.append({"step": step + 1, "train_loss": loss.item(), "val_loss": val["loss"], "val_perplexity": val["perplexity"]})
                print(f"step {step + 1}: train {loss.item():.4f}  val {val['loss']:.4f}  ppl {val['perplexity']:.2f}", flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=1))
    return {"model": model, "losses": losses, "history": history}
