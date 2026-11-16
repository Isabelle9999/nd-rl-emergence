"""linear probes of scope at line boundaries: the residual states at the '.' that ends each line,
labelled by check's scope stack with the subproofs open and whether one is; a probe per layer fit
on frozen states of training theorems, scored on held-out ones beside a shuffled-label control and
the majority rate; a run file per checkpoint, from sft or a kept rl policy

python -m nd_sandbox.eval.scope <ckpt> <rows.jsonl> --out_dir=<dir>
    [--take= --split= --seed= --held= --steps= --lr=]
"""

import argparse
import hashlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

from nd_sandbox.data.splits import Row, seq
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.eval.likelihood import checked
from nd_sandbox.eval.passk import begin, parser
from nd_sandbox.logic.verifier import header, step
from nd_sandbox.model.gpt import GPT
from nd_sandbox.model.sft import save


@torch.no_grad()
def states(model: GPT, ids: Sequence[int]) -> Tensor:
    # the embedding sum, then each block's output; no ln_f
    if model.training:
        raise ValueError("the model is in training mode")
    if len(ids) > model.config.block_size:
        raise ValueError(
            f"cannot forward {len(ids)} positions, block size is {model.config.block_size}"
        )
    dev = next(model.parameters()).device
    x = model.wte(torch.tensor([ids], device=dev)) + model.wpe(torch.arange(len(ids), device=dev))
    out = [x[0]]
    for block in model.h:
        x = block(x)
        out.append(x[0])
    return torch.stack(out)


def labels(text: str) -> list[tuple[int, int]]:
    # an accepted proof only; each line's '.' and the subproofs open once it is read
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    out: list[tuple[int, int]] = []
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        r = step(s, t[i:e])
        assert not isinstance(r, str)
        s, i = r, e + 1
        out.append((e, len(s.stack)))
    return out


def fit(x: Tensor, y: Tensor, k: int, steps: int, lr: float) -> nn.Linear:
    # zero init, full batch; the training rows' standardization folded into the layer
    mu, sd = x.mean(0), x.std(0, correction=0).clamp_min(1e-6)
    z = (x - mu) / sd
    p = nn.Linear(x.size(1), k)
    nn.init.zeros_(p.weight)
    nn.init.zeros_(p.bias)
    opt = torch.optim.AdamW(p.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        loss = functional.cross_entropy(p(z), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p.weight.div_(sd)
        p.bias.sub_(p.weight @ mu)
    return p


@torch.no_grad()
def score(p: nn.Linear, x: Tensor, y: Tensor) -> Tensor:
    # per row, whether the argmax is the label
    return p(x).argmax(1) == y


def shuffled(y: Tensor, seed: int) -> Tensor:
    # the control's labels
    return y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]


def side(k: str, held: int) -> str:
    # by the sha-256 of the key, so renamings go together
    return "held" if int(hashlib.sha256(k.encode()).hexdigest(), 16) % held == 0 else "train"


def task(
    xt: Tensor,
    vt: Sequence[int],
    xh: Tensor,
    vh: Sequence[int],
    classes: Sequence[int],
    a: argparse.Namespace,
) -> dict[str, Any]:
    # a held-out value absent from training: label -1, never predicted
    yt = torch.tensor([classes.index(v) for v in vt])
    yh = torch.tensor([classes.index(v) if v in classes else -1 for v in vh])
    h = score(fit(xt, yt, len(classes), a.steps, a.lr), xh, yh).float()
    c = score(fit(xt, shuffled(yt, a.seed), len(classes), a.steps, a.lr), xh, yh).float()
    m = int(torch.bincount(yt).argmax())
    per: dict[str, Any] = {}
    for v in sorted(set(vh)):
        i = torch.tensor([u == v for u in vh])
        per[str(v)] = {
            "n": int(i.sum()),
            "held": float(h[i].mean()),
            "control": float(c[i].mean()),
        }
    return {
        "held": float(h.mean()),
        "control": float(c.mean()),
        "majority": float((yh == m).float().mean()),
        "class": per,
    }


def probe(model: GPT, rows: Sequence[Row], a: argparse.Namespace) -> dict[str, Any]:
    if a.held < 1:
        raise ValueError(f"--held {a.held} is below 1")
    kept = [r for r in rows if r.get("proof", "")]
    # every proof checked before any forward
    for r in kept:
        checked(r["key"], seq(r), r["proof"])
    keys: dict[str, set[str]] = {"train": set(), "held": set()}
    for r in kept:
        keys[side(r["key"], a.held)].add(r["key"])
    for n, ks in keys.items():
        if not ks:
            raise ValueError(f"--held {a.held}: no {n} theorem")
    xs: dict[str, list[Tensor]] = {"train": [], "held": []}
    ds: dict[str, list[int]] = {"train": [], "held": []}
    for r in kept:
        n = side(r["key"], a.held)
        ls = labels(r["proof"])
        st = states(model, encode(r["proof"])[: ls[-1][0] + 1])
        xs[n].append(st[:, [p for p, _ in ls]].float().cpu())
        ds[n] += [d for _, d in ls]
    # layer, line, feature
    xt, xh = torch.cat(xs["train"], 1), torch.cat(xs["held"], 1)
    dt, dh = ds["train"], ds["held"]
    bt, bh = [d > 0 for d in dt], [d > 0 for d in dh]
    layer = [
        {
            "depth": task(xt[i], dt, xh[i], dh, sorted(set(dt)), a),
            "open": task(xt[i], bt, xh[i], bh, [False, True], a),
        }
        for i in range(model.config.n_layer + 1)
    ]
    return {
        "layer": layer,
        "lines": {n: len(d) for n, d in ds.items()},
        "theorems": {n: len(ks) for n, ks in keys.items()},
        "depths": {n: {str(v): c for v, c in sorted(Counter(d).items())} for n, d in ds.items()},
        "skipped": len(rows) - len(kept),
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = parser("python -m nd_sandbox.eval.scope")
    a.add_argument("--seed", type=int, default=0, help="the control's permutation")
    a.add_argument("--held", type=int, default=5, help="one theorem in held out, by key hash")
    a.add_argument("--steps", type=int, default=500, help="full-batch steps per probe")
    a.add_argument("--lr", type=float, default=0.01)
    args = a.parse_args(argv)
    model, rows, run = begin(args)
    save(args.out_dir / "run.json", run)
    run["result"] = {"probe": probe(model, rows, args)}
    save(args.out_dir / "run.json", run)
    return run


if __name__ == "__main__":
    main()
