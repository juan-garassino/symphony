"""Autoregressive sampling with temperature and nucleus (top-p) filtering."""
import torch

from .tokenizer import END, PAD


def filter_logits(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0, forbid=(PAD,)) -> torch.Tensor:
    """Logits of the distribution actually sampled from: forbidden ids and the tail beyond top_p set to -inf."""
    logits = logits / temperature
    logits[..., list(forbid)] = float("-inf")
    if top_p < 1.0:
        ordered, index = logits.sort(dim=-1, descending=True)
        cumulative = ordered.softmax(-1).cumsum(-1)
        # drop a token when the mass before it already reaches top_p; the top token always stays
        ordered[cumulative - ordered.softmax(-1) >= top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, index, ordered)
    return logits


@torch.no_grad()
def sample(model, primer: torch.Tensor, n_tokens: int, temperature: float = 1.0, top_p: float = 1.0, forbid=(PAD,)) -> torch.Tensor:
    """Continue `primer` (batch, >=1) by n_tokens. Returns primer + continuation.

    If END is allowed, a finished row is padded with PAD from then on.
    """
    model.eval()
    logits, state = model(primer)
    tokens = [primer]
    done = torch.zeros(primer.shape[0], dtype=torch.bool, device=primer.device)
    for _ in range(n_tokens):
        probs = filter_logits(logits[:, -1], temperature, top_p, forbid).softmax(-1)
        nxt = torch.multinomial(probs, 1)
        nxt[done] = PAD
        done |= nxt.squeeze(1) == END
        tokens.append(nxt)
        if done.all():
            break
        logits, state = model(nxt, state)
    return torch.cat(tokens, dim=1)
