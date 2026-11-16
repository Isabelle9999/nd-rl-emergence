"""the local learning coefficient by localized sgld: chains from w* on the tempered, localized
posterior of a minibatch loss, n beta times the mean loss after burn-in above the loss at w*,
the mean over chains and its standard error; generic over a module, and a run file per checkpoint
on the completion-only loss of the rows' texts, its minibatch unbiased for the loss over them

python -m nd_sandbox.eval.llc <ckpt> <rows.jsonl> --out_dir=<dir> --eps= --gamma= --steps=
    --burn= --chains= --batch_size= [--seed= --take= --split=]
"""

import hashlib
import math
import statistics
from array import array
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.splits import Row
from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.eval.passk import begin, parser
from nd_sandbox.model.sft import Rows, batch, save

Loss = Callable[[nn.Module, Any], Tensor]
Draw = Callable[[torch.Generator], Any]


def chain(
    model: nn.Module, loss: Loss, draw: Draw, n: int, h: dict[str, Any], k: int
) -> list[float]:
    # the minibatch loss at each step from w*; the parameters back at w* after
    ps = list(model.parameters())
    w0 = [p.detach().clone() for p in ps]
    nb = n / math.log(n)
    d = hashlib.sha256(f"{h['seed']} {k}".encode()).digest()
    gd = torch.Generator().manual_seed(int.from_bytes(d[:8], "big"))
    dev = ps[0].device
    gn = torch.Generator(device=dev).manual_seed(int.from_bytes(d[8:16], "big"))
    eps = h["eps"]
    out: list[float] = []
    try:
        for i in range(h["steps"]):
            v = loss(model, draw(gd))
            out.append(v.item())
            if not math.isfinite(out[-1]):
                raise ValueError(f"chain {k} step {i}: loss {out[-1]} is not finite at eps {eps}")
            gs = torch.autograd.grad(v, ps)
            with torch.no_grad():
                for p, g, w in zip(ps, gs, w0, strict=True):
                    p.sub_((eps / 2) * (nb * g + h["gamma"] * (p - w)))
                    p.add_(math.sqrt(eps) * torch.randn(p.shape, generator=gn, device=dev))
    finally:
        with torch.no_grad():
            for p, w in zip(ps, w0, strict=True):
                p.copy_(w)
    return out


def estimate(
    model: nn.Module, loss: Loss, draw: Draw, full: float, n: int, h: dict[str, Any]
) -> dict[str, Any]:
    # full: the loss at w* over every row
    if not 0 <= h["burn"] < h["steps"]:
        raise ValueError(f"burn {h['burn']} leaves no step of {h['steps']}")
    if h["chains"] < 1:
        raise ValueError(f"chains {h['chains']} is below 1")
    beta = 1 / math.log(n)
    cs = [
        n * beta * (statistics.fmean(chain(model, loss, draw, n, h, k)[h["burn"] :]) - full)
        for k in range(h["chains"])
    ]
    se = statistics.stdev(cs) / math.sqrt(len(cs)) if len(cs) > 1 else 0.0
    return {
        "llc": statistics.fmean(cs),
        "se": se,
        "chains": cs,
        "n": n,
        "beta": beta,
        "init_loss": full,
    }


def loss(model: nn.Module, xy: tuple[Tensor, Tensor]) -> Tensor:
    # the completion-only mean of a batch
    out = model(*xy)[1]
    assert out is not None
    return out


def pack(rows: Sequence[Row]) -> tuple[Rows, int]:
    # the rows' texts end to end and their offsets, as sft loads a file; the tokens after START
    toks = array("B")
    offs = array("q", [0])
    n = 0
    for r in rows:
        if "text" not in r:
            raise ValueError(f"{r['key']}: no text")
        ids = encode(r["text"])
        if len(ids) > BLOCK_SIZE:
            raise ValueError(f"{r['key']}: {len(ids)} tokens, block size is {BLOCK_SIZE}")
        if IDS["START"] not in ids:
            raise ValueError(f"{r['key']}: no START")
        toks.extend(ids)
        offs.append(len(toks))
        n += len(ids) - 1 - ids.index(IDS["START"])
    return (np.frombuffer(toks, dtype=np.uint8), np.frombuffer(offs, dtype=np.int64)), n


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = parser("python -m nd_sandbox.eval.llc")
    for f in ("eps", "gamma"):
        a.add_argument(f"--{f}", type=float, required=True)
    for f in ("steps", "burn", "chains", "batch_size"):
        a.add_argument(f"--{f}", type=int, required=True)
    a.add_argument("--seed", type=int, default=0, help="draws and noise, per chain")
    args = a.parse_args(argv)
    model, rows, run = begin(args)
    data, n = pack(rows)
    m = len(data[1]) - 1
    save(args.out_dir / "run.json", run)
    dev = args.device

    def draw(g: torch.Generator) -> tuple[Tensor, Tensor]:
        return batch(data, torch.randint(m, (args.batch_size,), generator=g), dev)

    def lm(model: nn.Module, xy: tuple[Tensor, Tensor]) -> Tensor:
        # the batch's summed loss over its expected targets, so its mean over draws is L_n
        return loss(model, xy) * int((xy[1] != -1).sum()) * m / (args.batch_size * n)

    # the exact mean at w*, weighted by targets
    full = 0.0
    with torch.no_grad():
        for i in range(0, m, args.batch_size):
            xy = batch(data, torch.arange(i, min(i + args.batch_size, m)), dev)
            full += loss(model, xy).item() * int((xy[1] != -1).sum()) / n
    h = {f: getattr(args, f) for f in ("eps", "gamma", "steps", "burn", "chains", "seed")}
    run["result"] = {"llc": estimate(model, lm, draw, full, n, h)}
    save(args.out_dir / "run.json", run)
    return run


if __name__ == "__main__":
    main()
