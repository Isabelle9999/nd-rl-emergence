"""the policy-gradient step: reward from check alone, a halt on an accepted proof of an invalid
sequent, advantages centred on the group mean, a token sum over a constant, separate low and high
clip ranges, the reference penalty off by default; what a step logs, and first successes"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from nd_sandbox.data.splits import Row, seq
from nd_sandbox.data.tokenizer import IDS
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check, header, step
from nd_sandbox.model.gpt import GPT
from nd_sandbox.rl.rollout import Batch, logps

# rule tokens past the premises and assumptions
RULES = [IDS[x] for x in REFS if x not in ("PREM", "ASSUME")]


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


def nesting(text: str) -> int:
    # an accepted proof only; the most subproofs open at once
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    top = 0
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        r = step(s, t[i:e])
        assert not isinstance(r, str)
        s, i = r, e + 1
        top = max(top, len(s.stack))
    return top


def mean(x: Tensor) -> float | None:
    return float(x.float().mean()) if x.numel() else None


def stats(b: Batch, rew: Tensor, ent: Tensor, rows: Sequence[Row]) -> dict[str, Any]:
    # reward per bucket, entropy at sampled rule and assume tokens, lengths
    bs = [rows[int(i)].get("bucket", "train") for i in b.row]
    y = b.ids[:, 1:]
    rule = b.mask & torch.isin(y, torch.tensor(RULES, device=y.device))
    assume = b.mask & (y == IDS["ASSUME"])
    ok = [i for i in range(len(bs)) if rew[i] > 0]
    by = {k: [i for i, x in enumerate(bs) if x == k] for k in dict.fromkeys(bs)}
    return {
        "reward": {k: mean(rew[ix]) for k, ix in by.items()},
        "entropy": {"rule": mean(ent[rule]), "ASSUME": mean(ent[assume])},
        "tokens": mean(b.mask.sum(1)),
        "lines": mean(torch.tensor([b.texts[i].split().count(".") for i in ok])),
        "rollouts": len(bs),
    }


def first(
    events: dict[str, dict[str, Any]],
    b: Batch,
    rew: Tensor,
    rows: Sequence[Row],
    step: int,
    spent: int,
) -> None:
    # the first rewarded rollout per key, in batch order; never overwritten
    for i, text in enumerate(b.texts):
        r = rows[int(b.row[i])]
        if rew[i] > 0 and r["key"] not in events:
            events[r["key"]] = {
                "step": step,
                "B": spent,
                "bucket": r.get("bucket", "train"),
                "rules": sorted({x for x in text.split() if x in REFS}),
                "nesting": nesting(text),
            }
