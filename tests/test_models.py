import pytest
import torch

from symphony.models import LSTMModel, TransformerModel, rotate
from symphony.sample import filter_logits, sample
from symphony.tokenizer import END, PAD, VOCAB_SIZE


@pytest.fixture
def transformer():
    torch.manual_seed(0)
    model = TransformerModel(d_model=32, n_layers=2, n_heads=2, dropout=0.0, context=64).eval()
    # default init is near-zero logits everywhere; scale up so position errors would show
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(5)
    return model


def test_shapes():
    tokens = torch.randint(0, END, (2, 10))
    for model in (LSTMModel(16, 1, 0.0), TransformerModel(16, 1, 2, 0.0)):
        logits, _ = model(tokens)
        assert logits.shape == (2, 10, VOCAB_SIZE)


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    score = lambda i, j: (rotate(q, torch.tensor([i])) * rotate(k, torch.tensor([j]))).sum()
    assert torch.allclose(score(3, 1), score(503, 501), atol=1e-4)
    assert not torch.allclose(score(3, 1), score(3, 2), atol=1e-4)


def test_transformer_is_causal(transformer):
    a = torch.randint(0, END, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % END
    la, lb = transformer(a)[0], transformer(b)[0]
    assert torch.allclose(la[:, :8], lb[:, :8], atol=1e-5)
    assert not torch.allclose(la[:, 8:], lb[:, 8:], atol=1e-5)


def test_transformer_uses_order(transformer):
    a = torch.tensor([[5, 9, 200, 300, 7]])
    b = torch.tensor([[9, 5, 300, 200, 7]])
    assert not torch.allclose(transformer(a)[0][:, -1], transformer(b)[0][:, -1], atol=1e-4)


def test_transformer_cache_matches_full_forward(transformer):
    tokens = torch.randint(0, END, (2, 20))
    full, _ = transformer(tokens)
    logits, state = transformer(tokens[:, :5])
    steps = [logits]
    for i in range(5, 20):
        logits, state = transformer(tokens[:, i : i + 1], state)
        steps.append(logits)
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-4)


def test_transformer_cache_is_bounded_by_context():
    model = TransformerModel(d_model=16, n_layers=1, n_heads=2, dropout=0.0, context=8).eval()
    out = sample(model, torch.randint(0, END, (1, 4)), 30)
    assert out.shape == (1, 34)
    _, (offset, caches) = model(out)
    assert offset == 34 and caches[0][0].shape[2] == 8


def test_filter_logits_top_p_and_forbidden():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    kept = filter_logits(logits.clone(), top_p=0.7, forbid=()).softmax(-1)
    assert kept[0, 2:].sum() == 0 and kept[0, 0] == pytest.approx(0.625)
    assert filter_logits(logits.clone(), top_p=0.1, forbid=()).softmax(-1)[0, 0] == 1.0
    assert filter_logits(logits.clone(), forbid=(0,)).softmax(-1)[0, 0] == 0.0
    sharp = filter_logits(logits.clone(), temperature=0.1, forbid=()).softmax(-1)
    assert sharp[0, 0] > 0.99


def test_sample_never_emits_pad_and_stops_at_end():
    model = LSTMModel(16, 1, 0.0)
    out = sample(model, torch.randint(0, END, (4, 3)), 50, forbid=(PAD, END))
    assert out.shape == (4, 53) and (out < END).all()
    with torch.no_grad():
        model.head.bias[END] = 50.0
    out = sample(model, torch.randint(0, END, (4, 3)), 50)
    assert out.shape == (4, 4) and (out[:, -1] == END).all()
