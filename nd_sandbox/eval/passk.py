"""pass@k by check alone: per theorem, per rule, and failures by the checker's first failing line;
the seeded samples it scores, and a run file per scored checkpoint

python -m nd_sandbox.eval.passk <ckpt> <rows.jsonl> --out_dir=<dir> [--seed= --n= --chunk=]"""

import argparse
import hashlib
import json
import platform
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nd_sandbox.data.splits import Row, Seq, seq
from nd_sandbox.data.tokenizer import IDS, decode, encode
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check, header
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.model.sft import git, save

KS = (1, 8, 64)


@torch.no_grad()
def sample(model: GPT, r: Row, seed: int, n: int = P_SAMPLES, chunk: int = P_SAMPLES) -> list[str]:
    # n proofs of the row's sequent, chunk at a time, each cut after its qed; a row without one
    # kept whole
    head = " ".join(["GOAL", r["goal"], "PREMS", *(f"{p} ;" for p in r["prems"]), "START"])
    dev = next(model.parameters()).device
    # one stream on the model's device
    g = torch.Generator(device=dev).manual_seed(seed)
    s, q = len(encode(head)), IDS["QED"]
    texts: list[str] = []
    for i in range(0, n, chunk):
        x = torch.tensor([encode(head)] * min(chunk, n - i), device=dev)
        out = model.generate(
            x,
            model.config.block_size,
            temperature=P_TEMPERATURE,
            stop=q,
            generator=g,
        )
        for ids in out.tolist():
            if q in ids[s:]:
                ids = ids[: ids.index(q, s) + 1]
            texts.append(decode(ids))
    return texts


def estimate(n: int, c: int, k: int) -> float:
    # 1 - C(n - c, k) / C(n, k) as a running product
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"pass@{k} of {c} accepted in {n}")
    if n - c < k:
        return 1.0
    q = 1.0
    for i in range(n - c + 1, n + 1):
        q *= 1 - k / i
    return 1 - q


def rule_at(text: str, line: int) -> str:
    # the rule token of a numbered line, none past the last
    if line < 1:
        return "none"
    t = text.split()
    ls: list[list[str]] = [[]]
    for x in t[t.index("START") + 1 :]:
        if x == ".":
            ls.append([])
        else:
            ls[-1].append(x)
    if line > len(ls):
        return "none"
    return next((x for x in ls[line - 1] if x in REFS or x == "CLOSE"), "none")


def score(rows: Sequence[Row], samples: Mapping[str, Iterable[str]]) -> dict[str, Any]:
    # each distinct key once, its samples read once; a proof must state one of its key's sequents
    seqs: dict[str, set[Seq]] = {}
    for r in rows:
        seqs.setdefault(r["key"], set()).add(seq(r))
    per: dict[str, dict[str, Any]] = {}
    used: Counter[str] = Counter()
    good: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    lines: Counter[str] = Counter()
    for k, want in seqs.items():
        n = c = 0
        for text in samples[k]:
            n += 1
            r = check(text)
            h = header(text.split()) if r.ok else None
            if h is not None and not valid(h[0].goal, h[0].prems):
                raise RuntimeError(f"accepted and invalid: {text}")
            ok = h is not None and (h[0].goal, h[0].prems) in want
            rs = {x for x in text.split() if x in REFS}
            used.update(rs)
            if ok:
                c += 1
                good.update(rs)
            else:
                # accepted for another sequent
                reasons[r.reason if not r.ok else "header"] += 1
                lines[rule_at(text, r.line)] += 1
        per[k] = {"n": n, "c": c, "p": c / n}
        per[k].update({f"pass@{j}": estimate(n, c, j) for j in KS if j <= n})
    # the mean over theorems, for each k every theorem reaches
    js = [j for j in KS if per and all(j <= v["n"] for v in per.values())]
    return {
        "items": len(rows),
        "theorems": len(seqs),
        "pass": {f"pass@{j}": sum(v[f"pass@{j}"] for v in per.values()) / len(per) for j in js},
        "theorem": per,
        "rule": {x: {"n": used[x], "c": good[x], "acc": good[x] / used[x]} for x in used},
        "failures": {"reason": dict(reasons), "rule": dict(lines)},
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.passk")
    a.add_argument("ckpt", type=Path, help="a checkpoint from sft")
    a.add_argument("rows", type=Path, help="jsonl rows: key, goal, prems")
    a.add_argument("--out_dir", type=Path, required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--n", type=int, default=P_SAMPLES, help="samples per theorem")
    a.add_argument("--chunk", type=int, default=P_SAMPLES, help="rows per generate call")
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = a.parse_args(argv)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    # one run per directory
    if (out / "run.json").exists():
        raise ValueError(f"{out}: run.json exists")
    ck = torch.load(args.ckpt, map_location=args.device)
    model = GPT(GPTConfig(**ck["model_args"]))
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()
    raw = args.rows.read_bytes()
    rows: list[Row] = [json.loads(x) for x in raw.splitlines()]
    run: dict[str, Any] = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "commit": git("rev-parse", "HEAD"),
        "clean": git("status", "--porcelain") == "",
        "checkpoint": {
            "path": str(args.ckpt),
            "sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        },
        "data": {
            "path": str(args.rows),
            "rows": len(rows),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "seed": args.seed,
        "device": args.device,
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "result": None,
    }
    save(out / "run.json", run)
    first: dict[str, Row] = {}
    for r in rows:
        first.setdefault(r["key"], r)

    def texts(r: Row) -> Iterator[str]:
        # a seed per theorem, sampled only when scored
        h = hashlib.sha256(f"{args.seed} {r['key']}".encode()).digest()
        yield from sample(model, r, int.from_bytes(h[:8], "big"), args.n, args.chunk)

    run["result"] = score(rows, {k: texts(r) for k, r in first.items()})
    save(out / "run.json", run)
    return run


if __name__ == "__main__":
    main()
