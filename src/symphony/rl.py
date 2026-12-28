"""RL fine-tuning: REINFORCE with a moving-average baseline and a KL leash to the frozen pretrained model.

Per update, for a batch of primers cut from real pieces:

    continuation ~ policy(. | primer)                    sample_len tokens, no gradient
    R            = rewards.total_reward(reward_terms(continuation, key estimated from the primer))
    loss         = -(R - baseline) * mean_t log pi(a_t) + kl_weight * mean_t KL(pi_t || prior_t)

Both terms are per-token means, so the objective is (R - kl_weight * KL(trajectory)) / sample_len:
kl_weight is the reward the policy must gain to justify one nat of drift over a whole sample.
"""
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .data import load_split, random_batch
from .rewards import RewardWeights, estimate_key, onset_pitches, reward_terms, total_reward
from .sample import sample
from .tokenizer import END, PAD
from .train import evaluate, load_checkpoint, pick_device, save_checkpoint

FORBID = (PAD, END)  # fixed-length rollouts: the policy may not stop or pad


@dataclass
class RLConfig:
    checkpoint: str = "runs/transformer/last.pt"
    out: str = "runs/rl"
    updates: int = 500
    batch_size: int = 16
    primer_len: int = 128
    sample_len: int = 512
    lr: float = 1e-5
    kl_weight: float = 0.5
    baseline_decay: float = 0.9
    grad_clip: float = 1.0
    eval_samples: int = 64  # rollouts for the before/after report
    eval_batches: int = 50  # held-out perplexity batches
    max_files: int | None = None
    data_dir: str = "data"
    seed: int = 0
    device: str = "auto"
    threads: int = 0


def _freeze_dropout(model) -> None:
    # The gradient pass must score the same distribution that was sampled, so dropout is zeroed
    # rather than relying on eval(): cuDNN LSTMs refuse to backpropagate in eval mode.
    for m in model.modules():
        if isinstance(getattr(m, "dropout", None), float):
            m.dropout = 0.0
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0


def _log_probs(model, seq: torch.Tensor, primer_len: int) -> torch.Tensor:
    """Log-probabilities at each continuation step over the ids below END, i.e. with FORBID excluded as in sampling."""
    logits = model(seq[:, :-1])[0][:, primer_len - 1 :]
    return logits[..., :END].log_softmax(-1)


def rollout(policy, prior, primer: torch.Tensor, sample_len: int):
    """Sample continuations; returns (sequences, log pi of the taken actions (B, T), KL(pi || prior) (B, T))."""
    seq = sample(policy, primer, sample_len, forbid=FORBID)
    policy.train()
    logp = _log_probs(policy, seq, primer.shape[1])
    with torch.no_grad():
        prior_logp = _log_probs(prior, seq, primer.shape[1])
    kl = (logp.exp() * (logp - prior_logp)).sum(-1)
    actions = seq[:, primer.shape[1] :]
    return seq, logp.gather(-1, actions[..., None]).squeeze(-1), kl


def score(seq: torch.Tensor, primer_len: int) -> list[dict]:
    """Reward terms of each continuation, judged in the key of its primer."""
    terms = []
    for row in seq.tolist():
        primer_pitches = onset_pitches(row[:primer_len])
        key = estimate_key(primer_pitches) if primer_pitches else None
        terms.append(reward_terms(row[primer_len:], key))
    return terms


def _primers(pieces, cfg: RLConfig, rng, device) -> torch.Tensor:
    return random_batch(pieces, cfg.batch_size, cfg.primer_len - 1, rng).to(device)


def finetune(policy, pieces, cfg: RLConfig, weights: RewardWeights = RewardWeights()) -> list[dict]:
    """Fine-tune `policy` in place against a frozen copy of itself. Returns per-update reward and KL."""
    device = next(policy.parameters()).device
    _freeze_dropout(policy)
    prior = copy.deepcopy(policy).requires_grad_(False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(cfg.seed)
    baseline, history = None, []
    for update in range(cfg.updates):
        primer = _primers(pieces, cfg, rng, device)
        seq, logp, kl = rollout(policy, prior, primer, cfg.sample_len)
        rewards = torch.tensor([total_reward(t, weights) for t in score(seq, cfg.primer_len)], device=device)
        mean_reward = rewards.mean().item()
        baseline = mean_reward if baseline is None else cfg.baseline_decay * baseline + (1 - cfg.baseline_decay) * mean_reward
        loss = -((rewards - baseline) * logp.mean(1)).mean() + cfg.kl_weight * kl.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        optimizer.step()
        history.append({"update": update + 1, "reward": mean_reward, "kl": kl.mean().item()})
        if (update + 1) % 10 == 0:
            print(f"update {update + 1}: reward {mean_reward:.3f}  kl/token {kl.mean().item():.4f}", flush=True)
    return history


@torch.no_grad()
def measure(policy, prior, pieces, cfg: RLConfig, weights: RewardWeights = RewardWeights()) -> dict:
    """Mean reward, its terms and per-token KL to the prior over cfg.eval_samples seeded rollouts."""
    device = next(policy.parameters()).device
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    kls, terms = [], []
    while len(terms) < cfg.eval_samples:
        primer = _primers(pieces, cfg, rng, device)
        seq, _, kl = rollout(policy, prior, primer, cfg.sample_len)
        terms += score(seq, cfg.primer_len)
        kls.append(kl.mean().item())
    rewards = [total_reward(t, weights) for t in terms]
    out = {"reward": float(np.mean(rewards)), "kl": float(np.mean(kls))}
    out.update({k: float(np.mean([t[k] for t in terms])) for k in terms[0]})
    return out


def run(cfg: RLConfig) -> dict:
    """Load a pretrained checkpoint, fine-tune it, and report reward / KL / held-out perplexity before and after."""
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    policy, train_cfg, _ = load_checkpoint(cfg.checkpoint, device)
    train_pieces = load_split(cfg.data_dir, "train", cfg.max_files)
    val_pieces = load_split(cfg.data_dir, "validation", cfg.max_files)
    _freeze_dropout(policy)
    prior = copy.deepcopy(policy).requires_grad_(False)

    def report(model):
        ppl = evaluate(model, val_pieces, train_cfg.batch_size, train_cfg.seq_len, cfg.eval_batches)
        return measure(model, prior, val_pieces, cfg) | {"val_loss": ppl["loss"], "val_perplexity": ppl["perplexity"]}

    before = report(policy)
    print("before:", json.dumps(before))
    history = finetune(policy, train_pieces, cfg)
    after = report(policy)
    print("after: ", json.dumps(after))

    out = Path(cfg.out)
    save_checkpoint(out / "last.pt", policy, train_cfg, cfg.updates)
    result = {"config": asdict(cfg), "before": before, "after": after, "history": history}
    (out / "rl.json").write_text(json.dumps(result, indent=1))
    return result
