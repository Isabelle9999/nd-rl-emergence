"""exact log-probabilities of given proofs by teacher forcing: the total, the per-line profile,
the mass of a set; a run file of the oracle's proofs, each checked, per scored checkpoint, with
the mass of the oracle's proofs at l* and l* + 1 as a lower bound on P, beside a pass@k run's
upper bound

python -m nd_sandbox.eval.likelihood <ckpt> <rows.jsonl> --out_dir=<dir>
    [--take= --split= --upper=<pass@k run.json>]
"""

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.splits import Seq, seq
from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.eval.passk import begin, parser
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import check, header
from nd_sandbox.model.gpt import GPT
from nd_sandbox.model.sft import save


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


def checked(k: str, s: Seq, text: str) -> None:
    # accepted, of the row's sequent, valid
    if not check(text).ok:
        raise ValueError(f"{k}: check rejects its proof: {text}")
    h = header(text.split())
    if h is None or (h[0].goal, h[0].prems) != s:
        raise ValueError(f"{k}: its proof states another sequent: {text}")
    if not valid(h[0].goal, h[0].prems):
        raise RuntimeError(f"accepted and invalid: {text}")


def uppers(p: Path, run: dict[str, Any], keys: set[str]) -> dict[str, Any]:
    # per theorem, from a finished pass@k run of a clean tree, this checkpoint, rows, take, split
    u = json.loads(p.read_bytes())
    res = u.get("result")
    if "seed" not in u or not isinstance(res, dict) or "bucket" not in res:
        raise ValueError(f"{p}: not a finished pass@k run, no seed or result")
    if u.get("clean") is not True:
        raise ValueError(f"{p}: clean is not true")
    for f in ("checkpoint", "data"):
        if u[f]["sha256"] != run[f]["sha256"]:
            raise ValueError(f"{p}: its {f} sha256 is not this run's")
    for f in ("take", "split"):
        if u["args"][f] != run["args"][f]:
            raise ValueError(f"{p}: its {f} is not this run's")
    miss = sorted(keys - res["theorem"].keys())
    if miss:
        raise ValueError(f"{p}: theorem {miss[0]} not in its result")
    return res["theorem"]


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = parser("python -m nd_sandbox.eval.likelihood")
    a.add_argument("--upper", type=Path, default=None, help="a pass@k run.json of the same rows")
    args = a.parse_args(argv)
    model, rows, run = begin(args)
    up: dict[str, Any] | None = None
    run["upper"] = None
    if args.upper:
        up = uppers(args.upper, run, {r["key"] for r in rows})
        run["upper"] = {
            "path": str(args.upper),
            "sha256": hashlib.sha256(args.upper.read_bytes()).hexdigest(),
        }
    save(args.out_dir / "run.json", run)
    res: dict[str, Any] = {}
    for r in rows:
        text = r.get("proof", "")
        if not text:
            raise ValueError(f"{r['key']}: no proof")
        # every proof checked, each distinct key scored once
        checked(r["key"], seq(r), text)
        if r["key"] in res:
            continue
        total, prof = logprob(model, text)
        # the oracle's label must reproduce; its proofs at l* and l* + 1, each checked
        lab = search(*seq(r), longer=True)
        if not lab.known or lab.lines != r["lines"]:
            got = lab.lines if lab.known else "unknown"
            raise ValueError(f"{r['key']}: the oracle gives L* {got}, the row {r['lines']}")
        for t in lab.proofs + lab.longer:
            checked(r["key"], seq(r), t)
        # past the block: never sampled
        kept = [t for t in lab.proofs + lab.longer if len(encode(t)) <= BLOCK_SIZE]
        m = mass(model, kept) if kept else None
        res[r["key"]] = {
            "logprob": total,
            "profile": prof,
            "lines": lab.lines,
            "shortest": len(lab.proofs),
            "longer": len(lab.longer),
            "cut": lab.cut,
            "over": len(lab.proofs) + len(lab.longer) - len(kept),
            "mass": m,
            "lower": math.exp(m) if m is not None else 0.0,
        }
        if up is not None:
            v = up[r["key"]]
            res[r["key"]].update(upper=v["upper"], samples=v["n"], accepted=v["c"])
    run["result"] = {
        "theorem": res,
        "cut": sum(v["cut"] for v in res.values()),
        "over": sum(v["over"] for v in res.values()),
        "crossed": None if up is None else sum(v["lower"] > v["upper"] for v in res.values()),
    }
    save(args.out_dir / "run.json", run)
    return run


if __name__ == "__main__":
    main()
