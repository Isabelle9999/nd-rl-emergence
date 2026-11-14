"""rollouts: a group of sampled proofs per prompt, each cut after its qed or at the length limit,
and the log-probability and entropy of every sampled token; the prompt mixture, which never draws
an rl-test theorem or a sequent that covers one"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional

from nd_sandbox.data.splits import Index, Row, seq
from nd_sandbox.data.tokenizer import IDS, PAD, decode, encode
from nd_sandbox.logic.formulas import key
from nd_sandbox.model.gpt import GPT

# the held-out buckets with an rl split
BUCKETS = ("long", "n2", "n2-long", "n3", "n3-long", "rule")


def heldout(data_dir: Path) -> tuple[dict[str, list[Row]], dict[str, str], dict[str, set[str]]]:
    # rows and sha-256 per bucket file, and the keys of its rl-test sequents, not their labels
    rows: dict[str, list[Row]] = {}
    sums: dict[str, str] = {}
    for name in BUCKETS:
        raw = (data_dir / f"{name}.jsonl").read_bytes()
        rows[name] = [json.loads(x) for x in raw.splitlines()]
        sums[name] = hashlib.sha256(raw).hexdigest()
    test = {k: {key(*seq(r)) for r in rs if r.get("split") == "rl-test"} for k, rs in rows.items()}
    return rows, sums, test


class Mixture:
    """frontier rows at ratio rho, the rest base rows, none of them banned or covering a theorem
    of an index"""

    def __init__(
        self,
        frontier: Sequence[Row],
        base: Sequence[Row],
        rho: float,
        banned: set[str],
        idx: Sequence[Index],
        seed: int,
    ) -> None:
        if not 0 <= rho <= 1:
            raise ValueError(f"rho {rho} outside 0 to 1")
        for r in frontier:
            if r.get("split") != "rl-train":
                raise RuntimeError(f"a frontier row not in rl-train: {r['key']}")
        self.frontier, self.base = list(frontier), list(base)
        self.rho, self.banned, self.idx = rho, banned, list(idx)
        self.gen = torch.Generator().manual_seed(seed)
        self.guard(self.frontier + self.base)

    def guard(self, rows: Sequence[Row]) -> None:
        # the prompted sequent, not its label, and what it covers; a raise, kept under python -O
        for r in rows:
            s = seq(r)
            k = key(*s)
            if k in self.banned or any(x.hit(*s) for x in self.idx):
                raise RuntimeError(f"an rl-test theorem in an rl prompt: {k}")

    def draw(self, n: int) -> list[Row]:
        # frontier rows then base rows, each without replacement
        k = round(self.rho * n)
        out: list[Row] = []
        for pool, m in ((self.frontier, k), (self.base, n - k)):
            if len(pool) < m:
                raise ValueError(f"{m} rows from a pool of {len(pool)}")
            out += [pool[i] for i in torch.randperm(len(pool), generator=self.gen)[:m].tolist()]
        self.guard(out)
        return out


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
