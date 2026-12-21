"""the textbook's exercise statements: parsed, bounded, labelled by the oracle, marked against d"""

import argparse
import hashlib
import json
import os
import re
import textwrap
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from nd_sandbox.bounds import ATOMS, MAX_DEPTH
from nd_sandbox.data.splits import SHARD, SIZES, Index, Row, Seq, run, seq
from nd_sandbox.logic.formulas import Formula, covers, depth, key, show
from nd_sandbox.logic.minimal import needs_negelim
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import derived

FILE = Path("data/halbach/exercises.jsonl")
OR = "\u2228"
OPS = {"∧": "A", OR: "O", "→": "I", "↔": "B"}


def parse(text: str) -> tuple[Formula, tuple[Formula, ...], list[str]]:
    # the textbook's binding: negation, then and and or, then the conditionals; no chains
    left, right = text.split("⊢")
    letters: list[str] = []

    def one(s: str) -> Formula:
        t = [*re.findall(r"[A-Z]\d*|\S", s.replace(" ", "")), "$"]
        i = 0

        def atom() -> Formula:
            nonlocal i
            x = t[i]
            i += 1
            if x == "¬":
                return ("N", *atom())
            if x == "(":
                f = low()
                if t[i] != ")":
                    raise ValueError(text)
                i += 1
                return f
            if not re.fullmatch(r"[A-Z]\d*", x) or x in ("N", *OPS.values()):
                raise ValueError(text)
            if x not in letters:
                letters.append(x)
            return (x,)

        def level(sub: Any, ops: str) -> Formula:
            nonlocal i
            a = sub()
            if t[i] in ops:
                op = t[i]
                i += 1
                return (OPS[op], *a, *sub())
            return a

        def mid() -> Formula:
            return level(atom, "∧" + OR)

        def low() -> Formula:
            return level(mid, "→↔")

        f = low()
        if t[i] != "$":
            raise ValueError(text)
        return f

    prems = tuple(one(x) for x in left.split(",")) if left.strip() else ()
    return one(right), prems, letters


def atoms(letters: Sequence[str]) -> dict[str, str] | None:
    # p q r s for P Q R S, the rest in order of appearance; None past four letters
    if len(letters) > len(ATOMS):
        return None
    m = {x: x.lower() for x in letters if x.lower() in ATOMS}
    free = iter(a for a in ATOMS if a not in m.values())
    return {x: m.get(x) or next(free) for x in letters}


def rows(path: Path = FILE) -> list[Row]:
    out: list[Row] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        g, ps, letters = parse(r["text"])
        m = atoms(letters)
        if m is None:
            out.append({**r, "bounds": f"{len(letters)} letters"})
            continue
        g, ps = tuple(m.get(t, t) for t in g), tuple(tuple(m.get(t, t) for t in q) for q in ps)
        d = max(depth(f) for f in (g, *ps))
        r = {**r, "goal": show(g), "prems": [show(q) for q in ps]}
        out.append({**r, "bounds": f"depth {d}"} if d > MAX_DEPTH else r)
    return out


def label(r: Row) -> Row:
    if "bounds" in r:
        return r
    g, ps = seq(r)
    if not valid(g, ps):
        raise RuntimeError(f"an exercise is not valid: {r['item']}")
    lab = search(g, ps)
    return {
        **r,
        "lines": lab.lines if lab.known else None,
        "nesting": lab.nesting,
        "negelim": needs_negelim(g, ps),
    }


def mark_shard(job: tuple[int, list[str], list[Seq]]) -> dict[int, int]:
    # the first line of the shard covering each exercise it covers
    start, texts, ex = job
    idx = Index(ex)
    out: dict[int, int] = {}
    for n, text in enumerate(texts, start):
        k = text.split().count(".")
        for g, ps in (d for a in range(1, k + 1) for d in derived(text, a)):
            if idx.hit(g, ps):
                for i, (tg, tps) in enumerate(ex):
                    if i not in out and covers(g, ps, tg, tps):
                        out[i] = n
    return out


def shards(train: Path, ex: list[Seq]) -> Iterator[tuple[int, list[str], list[Seq]]]:
    texts: list[str] = []
    start = 1
    with train.open(encoding="utf-8") as f:
        for line in f:
            texts.append(json.loads(line)["text"])
            if len(texts) == SHARD:
                yield start, texts, ex
                start, texts = start + SHARD, []
    if texts:
        yield start, texts, ex


def marks(rs: list[Row], train: Path, procs: int = 1) -> None:
    # each labelled exercise gets the first training line covering it, or none
    ls = [r for r in rs if "lines" in r]
    first: dict[int, int] = {}
    for got in run(mark_shard, shards(train, [seq(r) for r in ls]), procs):
        for i, n in got.items():
            first.setdefault(i, n)
    for i, r in enumerate(ls):
        r["covered"] = first.get(i)


def card(rs: list[Row], sizes: Sequence[int] = SIZES, path: Path = FILE) -> str:
    ls = [r for r in rs if "lines" in r]
    ks = [key(*seq(r)) for r in ls]
    out = [
        textwrap.fill(
            f"`{path.as_posix()}`, SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`: "
            f"{len(rs)} statements; {len(ls)} within the bounds, {len(set(ks))} distinct theorems; "
            f"{sum(r['lines'] is None for r in ls)} exercises with L\\* `unknown`.",
            80,
        ),
        "",
        "| item | source | L* | N* | needs_negelim | first covering line |",
        "|---|---|---|---|---|---|",
    ]
    for r in rs:
        if "lines" in r:
            lab = "unknown" if r["lines"] is None else r["lines"]
            out.append(
                f"| {r['item']} | {r['source']} | {lab} | {r['nesting']} | {r['negelim']} |"
                f" {r['covered'] or 'none'} |"
            )
        else:
            out.append(f"| {r['item']} | {r['source']} | out of bounds: {r['bounds']} | | | |")
    out += [
        "",
        "| training lines | " + " | ".join(map(str, sizes)) + " |",
        "|---" * (len(sizes) + 1) + "|",
        "| exercises covered | "
        + " | ".join(str(sum(0 < (r["covered"] or 0) <= s for r in ls)) for s in sizes)
        + " |",
        "| theorems covered | "
        + " | ".join(
            str(len({k for k, r in zip(ks, ls, strict=True) if 0 < (r["covered"] or 0) <= s}))
            for s in sizes
        )
        + " |",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    rs = [label(r) for r in rows()]
    marks(rs, a.train, a.procs)
    print(card(rs), end="")
