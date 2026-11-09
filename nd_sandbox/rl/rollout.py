"""rollouts: a group of sampled proofs per prompt, each cut after its qed or at the length limit,
and the log-probability and entropy of every sampled token"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional

from nd_sandbox.data.splits import Row
from nd_sandbox.data.tokenizer import IDS, PAD, decode, encode
from nd_sandbox.model.gpt import GPT


class Batch(NamedTuple):
    ids: Tensor
    start: Tensor
    end: Tensor
    mask: Tensor
    texts: list[str]
    row: Tensor


def prompt(r: Row) -> str:
    # the head passk samples from
    return " ".join(["GOAL", r["goal"], "PREMS", *(f"{p} ;" for p in r["prems"]), "START"])


def pack(seqs: Sequence[list[int]], start: Sequence[int], row: Sequence[int], dev: str) -> Batch:
    # right-padded; targets from start to the last token
    t = max(map(len, seqs))
    ids = torch.tensor([x + [IDS[PAD]] * (t - len(x)) for x in seqs], device=dev)
    s = torch.tensor(start, device=dev)
    e = torch.tensor([len(x) for x in seqs], device=dev)
    j = torch.arange(t - 1, device=dev)
    mask = (j >= s[:, None]) & (j < e[:, None] - 1)
    texts = [decode(x) for x in seqs]
    return Batch(ids, s, e, mask, texts, torch.tensor(row, device=dev))


def rollout(
    model: GPT,
    rows: Sequence[Row],
    group: int,
    temperature: float,
    max_new: int,
    generator: torch.Generator | None = None,
) -> Batch:
    # group proofs per row, in row order; one generate call per prompt length, shortest first
    dev = str(next(model.parameters()).device)
    heads = [encode(prompt(r)) for r in rows]
    q = IDS["QED"]
    outs: dict[int, list[list[int]]] = {}
    for n in sorted({len(h) for h in heads}):
        ix = [i for i, h in enumerate(heads) if len(h) == n]
        x = torch.tensor([heads[i] for i in ix for _ in range(group)], device=dev)
        out = model.generate(x, max_new, temperature=temperature, stop=q, generator=generator)
        ids = out.tolist()
        for k, i in enumerate(ix):
            # cut after the first qed; none kept whole
            ys = ids[k * group : (k + 1) * group]
            outs[i] = [y[: y.index(q, n) + 1] if q in y[n:] else y for y in ys]
    row = [i for i in range(len(rows)) for _ in range(group)]
    seqs = [y for i in range(len(rows)) for y in outs[i]]
    return pack(seqs, [len(heads[i]) - 1 for i in row], row, dev)


def logps(model: GPT, b: Batch, temperature: float) -> tuple[Tensor, Tensor]:
    # per target position, zero off the mask; grad kept when enabled
    # the loss views the targets
    y = b.ids[:, 1:].contiguous()
    logits = model(b.ids[:, :-1], y)[0]
    ls = functional.log_softmax(logits.float() / temperature, dim=-1)
    lp = ls.gather(-1, y[..., None])[..., 0]
    ent = -(ls.exp() * ls).sum(-1)
    zero = torch.zeros((), device=lp.device)
    return torch.where(b.mask, lp, zero), torch.where(b.mask, ent, zero)
