"""Mini training runs: every supervised learner must reduce its loss in a few dozen CPU steps."""
import math

import numpy as np
import pytest

from symphony.data import eval_batches, random_batch
from symphony.tokenizer import PAD
from symphony.train import TrainConfig, evaluate, load_checkpoint, lr_at, train


def tiny(model, tmp_path, **kw):
    base = dict(model=model, d_model=64, n_layers=2, n_heads=4, dropout=0.0, seq_len=64, batch_size=8,
                steps=40, lr=3e-3, warmup=5, eval_every=20, eval_batches=2, out=str(tmp_path / model), device="cpu")
    return TrainConfig(**(base | kw))


@pytest.mark.parametrize("model", ["lstm", "transformer"])
def test_mini_training_loss_falls(model, pieces, tmp_path):
    result = train(tiny(model, tmp_path), pieces, pieces)
    losses = result["losses"]
    first, last = losses[0], np.mean(losses[-5:])
    assert last < first - 0.5, (first, last)
    assert result["history"][-1]["val_loss"] < result["history"][0]["val_loss"]

    restored, cfg, ckpt = load_checkpoint(tmp_path / model / "last.pt")
    assert ckpt["step"] == 40 and cfg.model == model
    val = evaluate(restored, pieces, 8, 64, 2)
    assert val["loss"] == pytest.approx(result["history"][-1]["val_loss"], rel=1e-4)
    assert val["perplexity"] == pytest.approx(math.exp(val["loss"]))


def test_resume_continues_from_checkpoint(pieces, tmp_path):
    train(tiny("transformer", tmp_path, steps=10, eval_every=10), pieces, pieces)
    result = train(tiny("transformer", tmp_path, steps=20, eval_every=10, resume=True), pieces, pieces)
    assert len(result["losses"]) == 10
    assert [h["step"] for h in result["history"]] == [10, 20]


def test_lr_schedule_warms_up_then_decays():
    cfg = TrainConfig(lr=1.0, warmup=10, steps=110)
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(60, cfg) < lr_at(10, cfg)
    assert lr_at(110, cfg) == pytest.approx(0.1)


def test_batching(pieces):
    batch = random_batch(pieces, 4, 32, np.random.default_rng(0))
    assert batch.shape == (4, 33)
    short = [np.arange(10, dtype=np.int16)]
    (only,) = list(eval_batches(short, 4, 32))
    assert only.shape == (1, 33) and (only[0, 10:] == PAD).all()
    assert sum(len(b) for b in eval_batches(pieces, 4, 32, max_batches=2)) == 8
