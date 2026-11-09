"""exact log-probabilities of given proofs by teacher forcing: the total, the per-line profile,
the mass of a set"""

from collections.abc import Sequence

import torch
from torch.nn import functional

from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.model.gpt import GPT


@torch.no_grad()
def logprob(model: GPT, text: str) -> tuple[float, list[float]]:
    # the tokens after START, qed included; one entry per line, then qed
    if model.training:
        raise ValueError("the model is in training mode")
    ids = encode(text)
    s = ids.index(IDS["START"])
    dev = next(model.parameters()).device
    x = torch.tensor([ids[:-1]], device=dev)
    y = torch.tensor([ids[1:]], device=dev)
    y[0, :s] = -1
    logits = model(x, y)[0][0, s:]
    lp = functional.log_softmax(logits.double(), dim=-1).gather(-1, y[0, s:, None])[:, 0]
    prof: list[float] = []
    acc = 0.0
    for t, v in zip(ids[s + 1 :], lp.tolist(), strict=True):
        acc += v
        if t == IDS["."]:
            prof.append(acc)
            acc = 0.0
    prof.append(acc)
    return float(lp.sum()), prof


def mass(model: GPT, texts: Sequence[str]) -> float:
    # log of the summed probability
    lps = torch.tensor([logprob(model, t)[0] for t in texts], dtype=torch.float64)
    return float(torch.logsumexp(lps, dim=0))
