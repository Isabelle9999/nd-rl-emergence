"""the policy-gradient step: reward from check alone, a halt on an accepted proof of an invalid
sequent, advantages centred on the group mean, a token sum over a constant, separate low and high
clip ranges, the reference penalty off by default"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from nd_sandbox.data.splits import Row, seq
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import check, header
from nd_sandbox.model.gpt import GPT
from nd_sandbox.rl.rollout import Batch, logps


def reward(b: Batch, rows: Sequence[Row]) -> Tensor:
    # 1 for an accepted proof of its own row's sequent; every acceptance against truth first
    out: list[float] = []
    for i, text in enumerate(b.texts):
        r = check(text)
        h = header(text.split()) if r.ok else None
        if h is not None and not valid(h[0].goal, h[0].prems):
            raise RuntimeError(f"accepted and invalid: {text}")
        ok = h is not None and (h[0].goal, h[0].prems) == seq(rows[int(b.row[i])])
        out.append(1.0 if ok else 0.0)
    return torch.tensor(out, device=b.ids.device)


def advantages(rew: Tensor, group: int, std: bool = False) -> Tensor:
    # one per rollout, minus its group's mean; with std, over the group's deviation too
    r = rew.view(-1, group)
    adv = r - r.mean(1, keepdim=True)
    if std:
        adv = adv / (r.std(1, keepdim=True) + 1e-8)
    return adv.view(-1)


def loss(
    lp: Tensor,
    old: Tensor,
    adv: Tensor,
    mask: Tensor,
    clip_low: float,
    clip_high: float,
    norm: float,
    ref: Tensor | None = None,
    kl: float = 0.0,
) -> Tensor:
    # per token the larger of the plain and the clipped term; per rollout the token sum over norm,
    # then the mean over rollouts
    ratio = torch.exp(lp - old)
    a = adv[:, None]
    pg = torch.max(-a * ratio, -a * ratio.clamp(1 - clip_low, 1 + clip_high))
    out = (pg * mask).sum(1) / norm
    if kl > 0:
        if ref is None:
            raise ValueError(f"kl {kl} without reference log-probabilities")
        x = (ref - lp).clamp(-40.0, 40.0)
        out = out + kl * ((torch.expm1(x) - x) * mask).sum(1) / norm
    return out.mean()


def update(
    model: GPT,
    opt: torch.optim.Optimizer,
    b: Batch,
    adv: Tensor,
    c: dict[str, Any],
    gen: torch.Generator,
    ref: GPT | None = None,
) -> float:
    # the old log-probabilities once, then one pass over equal minibatches in a seeded order
    n, m, t = len(b.texts), c["minibatches"], c["temperature"]
    if m < 1 or n % m:
        raise ValueError(f"{n} rollouts in {m} minibatches")
    with torch.no_grad():
        old = logps(model, b, t)[0]
        # no reference run at kl 0
        rp = logps(ref, b, t)[0] if c["kl"] > 0 and ref is not None else None
    order = torch.randperm(n, generator=gen).to(b.ids.device)
    total = 0.0
    for ix in order.chunk(m):
        texts = [b.texts[j] for j in ix.tolist()]
        mb = Batch(b.ids[ix], b.start[ix], b.end[ix], b.mask[ix], texts, b.row[ix])
        lp = logps(model, mb, t)[0]
        x = loss(
            lp,
            old[ix],
            adv[ix],
            mb.mask,
            c["clip_low"],
            c["clip_high"],
            c["max_new"],
            None if rp is None else rp[ix],
            c["kl"],
        )
        x.backward()
        if c["grad_clip"] != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        total += x.item()
    return total / m
