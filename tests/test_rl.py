"""Mini RL fine-tune: reward must rise while the policy stays close to the pretrained prior."""
import copy

import numpy as np
import torch

from symphony.models import LSTMModel
from symphony.rl import RLConfig, finetune, measure, rollout
from symphony.train import TrainConfig, train


def test_mini_rl_reward_rises_and_kl_stays_bounded(pieces, tmp_path):
    pre = TrainConfig(model="transformer", d_model=64, n_layers=2, n_heads=4, dropout=0.0, seq_len=64,
                      batch_size=8, steps=30, lr=3e-3, warmup=5, eval_every=30, eval_batches=1, out=str(tmp_path), device="cpu")
    policy = train(pre, pieces, None)["model"]
    prior = copy.deepcopy(policy).requires_grad_(False)

    # a 30-step prior is weak, so the leash is loose and the learning rate high to see an effect in 50 updates
    cfg = RLConfig(updates=50, batch_size=32, primer_len=16, sample_len=48, lr=5e-3, kl_weight=0.03, eval_samples=128)
    before = measure(policy, prior, pieces, cfg)
    history = finetune(policy, pieces, cfg)
    after = measure(policy, prior, pieces, cfg)
    print(before, after, sep="\n")

    assert before["kl"] < 1e-6
    assert after["reward"] > before["reward"] + 0.03
    assert np.mean([h["reward"] for h in history[-10:]]) > np.mean([h["reward"] for h in history[:10]])
    assert 0 < after["kl"] < 2.0  # nats per token
    assert max(h["kl"] for h in history) < 2.0


def test_rollout_log_probs_and_kl():
    torch.manual_seed(0)
    policy = LSTMModel(32, 1, 0.0)
    primer = torch.randint(0, 388, (3, 8))
    seq, logp, kl = rollout(policy, copy.deepcopy(policy), primer, 12)
    assert seq.shape == (3, 20) and logp.shape == (3, 12) and kl.shape == (3, 12)
    assert (logp <= 0).all() and kl.abs().max() < 1e-6
    logp.sum().backward()
    assert policy.head.weight.grad.abs().sum() > 0
