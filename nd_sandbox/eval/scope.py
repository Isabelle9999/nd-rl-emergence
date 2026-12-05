"""linear probes of scope at line boundaries: the residual states at the '.' that ends each line,
labelled by check's scope stack with the subproofs open and whether one is; a probe per layer fit
on frozen states of training theorems, scored on held-out ones beside shuffled-label controls
and probes of fresh inits, per class the largest of each, and the majority rate; per head, the
attention from the position before each subproof a scope rule cites to its assumption line, beside
the uniform share, by depth; a run file per checkpoint, from sft or a kept rl policy

python -m nd_sandbox.eval.scope <ckpt> <rows.jsonl> --out_dir=<dir>
    [--take= --split= --seed= --controls= --held= --steps= --lr=]
"""

import argparse
import hashlib
import math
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
from nd_sandbox.logic.verifier import header, split, step
from nd_sandbox.model.gpt import GPT, Block
from nd_sandbox.model.sft import save

# the subproofs a scope rule cites, by reference
CITES = {"IMPI": (0,), "NEGI": (0,), "NEGE": (0,), "ORE": (1, 2), "IFFI": (0, 1)}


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


@torch.no_grad()
def weights(model: GPT, ids: Sequence[int]) -> Tensor:
    # layer, head, query, key: each block's softmax from its input
    xs = states(model, ids)
    t = len(ids)
    mask = torch.ones(t, t, dtype=torch.bool, device=xs.device).tril(0)
    out: list[Tensor] = []
    for i, block in enumerate(model.h):
        assert isinstance(block, Block)
        a = block.attn
        c = a.n_embd
        q, k, _ = a.c_attn(block.ln_1(xs[i][None])).split(c, dim=2)
        k = k.view(1, t, a.n_head, c // a.n_head).transpose(1, 2)
        q = q.view(1, t, a.n_head, c // a.n_head).transpose(1, 2)
        w = (q @ k.transpose(-2, -1)) / math.sqrt(c // a.n_head)
        out.append(functional.softmax(w.masked_fill(~mask, -math.inf), dim=-1)[0])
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


def pairs(text: str) -> list[tuple[int, int, int, int]]:
    # an accepted proof only; per subproof a scope rule cites, the position before the reference,
    # the span of its assumption line through the '.', and the subproofs open before the rule
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    spans: list[tuple[int, int]] = []
    out: list[tuple[int, int, int, int]] = []
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        p = split(t[i:e], len(s.lines) + 1)
        assert p is not None
        _, rule, refs = p
        # the references end at the '.'
        q = e - len(refs) - 1
        out.extend((q + j, *spans[refs[j] - 1], len(s.stack)) for j in CITES.get(rule, ()))
        r = step(s, t[i:e])
        assert not isinstance(r, str)
        spans.append((i, e))
        s, i = r, e + 1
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
    untrained: Sequence[Tensor],
) -> dict[str, Any]:
    # a held-out value absent from training: label -1, never predicted
    yt = torch.tensor([classes.index(v) for v in vt])
    yh = torch.tensor([classes.index(v) if v in classes else -1 for v in vh])
    # the probe, a control per permutation from the seed, then each fresh init's predictions
    ys = [yt, *(shuffled(yt, a.seed + j) for j in range(a.controls))]
    ps = [fit(xt, y, len(classes), a.steps, a.lr) for y in ys]
    with torch.no_grad():
        r = [p(xh).argmax(1) for p in ps] + list(untrained)
    # overall, the first control alone
    acc = [float(score(p, xh, yh).float().mean()) for p in ps[:2]]
    m = int(torch.bincount(yt).argmax())
    per: dict[str, Any] = {}
    for v in sorted(set(vh)):
        i = torch.tensor([u == v for u in vh])
        k = int(yh[i][0])
        c: dict[str, Any] = {"n": int(i.sum()), "held": None, "control": None, "untrained": None}
        # one-vs-rest: its recall and the others' rejection, the largest of each control kept, so
        # a probe above both beats every one; none without others
        if not i.all():
            b = [float((p[i] == k).float().mean() + (p[~i] != k).float().mean()) / 2 for p in r]
            c |= {"held": b[0], "control": max(b[1 : len(ps)]), "untrained": max(b[len(ps) :])}
        per[str(v)] = c
    return {
        "held": acc[0],
        "control": acc[1],
        "majority": float((yh == m).float().mean()),
        "class": per,
    }


def accepted(rows: Sequence[Row]) -> list[Row]:
    # the rows with a proof, every proof checked before any forward
    kept = [r for r in rows if r.get("proof", "")]
    for r in kept:
        checked(r["key"], seq(r), r["proof"])
    return kept


def probe(model: GPT, rows: Sequence[Row], a: argparse.Namespace) -> dict[str, Any]:
    if a.held < 1:
        raise ValueError(f"--held {a.held} is below 1")
    if a.controls < 1:
        raise ValueError(f"--controls {a.controls} is below 1")
    kept = accepted(rows)
    keys: dict[str, set[str]] = {"train": set(), "held": set()}
    for r in kept:
        keys[side(r["key"], a.held)].add(r["key"])
    for n, ks in keys.items():
        if not ks:
            raise ValueError(f"--held {a.held}: no {n} theorem")
    ds: dict[str, list[int]] = {"train": [], "held": []}
    for r in kept:
        ds[side(r["key"], a.held)] += [d for _, d in labels(r["proof"])]

    def at(m: GPT) -> tuple[Tensor, Tensor]:
        # layer, line, feature; training then held-out lines
        xs: dict[str, list[Tensor]] = {"train": [], "held": []}
        for r in kept:
            ls = labels(r["proof"])
            st = states(m, encode(r["proof"])[: ls[-1][0] + 1])
            xs[side(r["key"], a.held)].append(st[:, [p for p, _ in ls]].float().cpu())
        return torch.cat(xs["train"], 1), torch.cat(xs["held"], 1)

    xt, xh = at(model)
    dt, dh = ds["train"], ds["held"]
    bt, bh = [d > 0 for d in dt], [d > 0 for d in dh]
    ts: dict[str, tuple[Sequence[int], Sequence[int]]] = {
        "depth": (dt, sorted(set(dt))),
        "open": (bt, [False, True]),
    }
    nl = model.config.n_layer + 1
    # a fresh init of the model's shape per control, fit on the true labels; only its held-out
    # predictions kept
    un: list[dict[str, list[Tensor]]] = [{t: [] for t in ts} for _ in range(nl)]
    for j in range(a.controls):
        torch.manual_seed(a.seed + 1000 + j)
        ut, uh = at(GPT(model.config).to(next(model.parameters()).device).eval())
        for i in range(nl):
            for t, (v, cs) in ts.items():
                p = fit(ut[i], torch.tensor([cs.index(x) for x in v]), len(cs), a.steps, a.lr)
                with torch.no_grad():
                    un[i][t].append(p(uh[i]).argmax(1))
        # one network's states at a time
        del ut, uh
    layer = [
        {
            "depth": task(xt[i], dt, xh[i], dh, ts["depth"][1], a, un[i]["depth"]),
            "open": task(xt[i], bt, xh[i], bh, ts["open"][1], a, un[i]["open"]),
        }
        for i in range(nl)
    ]
    return {
        "layer": layer,
        "lines": {n: len(d) for n, d in ds.items()},
        "theorems": {n: len(ks) for n, ks in keys.items()},
        "depths": {n: {str(v): c for v, c in sorted(Counter(d).items())} for n, d in ds.items()},
        "skipped": len(rows) - len(kept),
    }


def attention(model: GPT, rows: Sequence[Row]) -> dict[str, Any]:
    # per pair, each head's mass on the span and the span's share of the keys it sees
    mass: dict[int, list[Tensor]] = {}
    share: dict[int, list[float]] = {}
    for r in accepted(rows):
        ps = pairs(r["proof"])
        if not ps:
            continue
        w = weights(model, encode(r["proof"])[: max(q for q, *_ in ps) + 1])
        for q, a, b, d in ps:
            mass.setdefault(d, []).append(w[:, :, q, a : b + 1].sum(-1).float().cpu())
            share.setdefault(d, []).append((b - a + 1) / (q + 1))

    def entry(ms: list[Tensor], us: list[float]) -> dict[str, Any]:
        u = sum(us) / len(us)
        m: list[list[float]] = torch.stack(ms).mean(0).tolist()
        return {"pairs": len(ms), "layer": [[{"mass": v, "uniform": u} for v in x] for x in m]}

    depth = {str(d): entry(mass[d], share[d]) for d in sorted(mass)}
    if mass:
        depth["all"] = entry(
            [m for d in mass for m in mass[d]], [u for d in share for u in share[d]]
        )
    return {"pairs": sum(len(m) for m in mass.values()), "depth": depth}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = parser("python -m nd_sandbox.eval.scope")
    a.add_argument("--seed", type=int, default=0, help="the first control's permutation")
    a.add_argument("--controls", type=int, default=19, help="shuffled-label controls")
    a.add_argument("--held", type=int, default=5, help="one theorem in held out, by key hash")
    a.add_argument("--steps", type=int, default=500, help="full-batch steps per probe")
    a.add_argument("--lr", type=float, default=0.01)
    args = a.parse_args(argv)
    model, rows, run = begin(args)
    save(args.out_dir / "run.json", run)
    run["result"] = {"probe": probe(model, rows, args), "attention": attention(model, rows)}
    save(args.out_dir / "run.json", run)
    return run


if __name__ == "__main__":
    main()
