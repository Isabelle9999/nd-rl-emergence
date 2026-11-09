"""pass@k by check alone: per theorem, per rule, and failures by the checker's first failing line;
the seeded samples it scores"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from nd_sandbox.data.splits import Row, Seq, seq
from nd_sandbox.data.tokenizer import IDS, decode, encode
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check, header
from nd_sandbox.model.gpt import GPT

KS = (1, 8, 64)


@torch.no_grad()
def sample(model: GPT, r: Row, generator: torch.Generator, n: int = P_SAMPLES) -> list[str]:
    # n proofs of the row's sequent, each cut after its qed; a row without one kept whole
    head = " ".join(["GOAL", r["goal"], "PREMS", *(f"{p} ;" for p in r["prems"]), "START"])
    x = torch.tensor([encode(head)] * n, device=next(model.parameters()).device)
    out = model.generate(
        x,
        model.config.block_size,
        temperature=P_TEMPERATURE,
        stop=IDS["QED"],
        generator=generator,
    )
    s, q = x.size(1), IDS["QED"]
    texts: list[str] = []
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


def score(rows: Sequence[Row], samples: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    # each distinct key once; a proof must state one of its key's sequents
    seqs: dict[str, set[Seq]] = {}
    for r in rows:
        seqs.setdefault(r["key"], set()).add(seq(r))
    per: dict[str, dict[str, Any]] = {}
    used: Counter[str] = Counter()
    good: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    lines: Counter[str] = Counter()
    for k, want in seqs.items():
        c = 0
        for text in samples[k]:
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
        n = len(samples[k])
        per[k] = {"n": n, "c": c, "p": c / n}
        per[k].update({f"pass@{j}": estimate(n, c, j) for j in KS if j <= n})
    return {
        "items": len(rows),
        "theorems": len(seqs),
        "theorem": per,
        "rule": {x: {"n": used[x], "c": good[x], "acc": good[x] / used[x]} for x in used},
        "failures": {"reason": dict(reasons), "rule": dict(lines)},
    }
