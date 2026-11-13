"""proof quality per augmentation: lines against the oracle's L*, lines the proof's tree never
reaches, skeleton diversity, and the tree edit distance to the nearest skeleton of the training
prefix; every input checked against the card first

python -m nd_sandbox.eval.quality --data=data --train_size=2000000 --out=<dir>"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from functools import cache
from itertools import islice
from pathlib import Path

from nd_sandbox.data.augment import FILES, Tree, draw, sound, tree
from nd_sandbox.data.splits import Row, Seq, seq
from nd_sandbox.logic.generator import table
from nd_sandbox.logic.search import search
from nd_sandbox.model import sft

TRAIN = "train.jsonl"
COLUMNS = (
    "rows",
    "theorems",
    "mean gap",
    "gap below 0",
    "unknown",
    "mean redundant",
    "with redundant",
    "skeletons",
    "diversity",
    "per theorem",
    "mean distance",
)


def post(t: Tree) -> tuple[list[str], list[int]]:
    # labels in postorder, each node's leftmost leaf
    ls: list[str] = []
    lm: list[int] = []

    def go(x: Tree) -> int:
        first = [] if isinstance(x, str) else [go(c) for c in x[1:]]
        lab = x if isinstance(x, str) else x[0]
        assert isinstance(lab, str)
        ls.append(lab)
        lm.append(first[0] if first else len(ls) - 1)
        return lm[-1]

    go(t)
    return ls, lm


def ted(a: Tree, b: Tree) -> int:
    """ordered tree edit distance, unit cost to insert, delete or relabel a node: nodes numbered in
    postorder with each one's leftmost leaf; a keyroot is a node no later node shares its leftmost
    leaf with; for each pair of keyroots, in increasing order, one table of the distances between
    the postorder prefixes of their subtrees, the forests from the leftmost leaf to a node; where
    both prefixes are whole subtrees the distance is kept, and read back by every larger pair"""
    la, ma = post(a)
    lb, mb = post(b)
    td = [[0] * len(lb) for _ in la]
    for i in sorted({m: k for k, m in enumerate(ma)}.values()):
        for j in sorted({m: k for k, m in enumerate(mb)}.values()):
            ai, bj = ma[i], mb[j]
            m, n = i - ai + 2, j - bj + 2
            fd = [[0] * n for _ in range(m)]
            for x in range(1, m):
                fd[x][0] = x
            for y in range(1, n):
                fd[0][y] = y
            for x in range(1, m):
                for y in range(1, n):
                    p, q = ai + x - 1, bj + y - 1
                    best = min(fd[x - 1][y], fd[x][y - 1]) + 1
                    if ma[p] == ai and mb[q] == bj:
                        fd[x][y] = min(best, fd[x - 1][y - 1] + (la[p] != lb[q]))
                        td[p][q] = fd[x][y]
                    else:
                        fd[x][y] = min(best, fd[ma[p] - ai][mb[q] - bj] + td[p][q])
    return td[-1][-1]


@cache
def bag(t: Tree) -> Counter[str]:
    # read only
    return Counter(post(t)[0])


def nearest(t: Tree, pool: dict[str, Tree]) -> int:
    # the least distance to a tree of pool, by skeleton; exact only while the bound is below the
    # best found
    if draw(t) in pool:
        return 0
    c = bag(t)
    lows: list[tuple[int, str]] = []
    for s, u in pool.items():
        d = bag(u)
        # a relabel moves two label counts, an insert or delete one
        l1 = ((c - d) + (d - c)).total()
        lows.append((max(abs(c.total() - d.total()), (l1 + 1) // 2), s))
    lows.sort()
    best = ted(t, pool[lows[0][1]])
    for lo, s in lows[1:]:
        if lo >= best:
            break
        best = min(best, ted(t, pool[s]))
    return best


def training(path: Path, n: int) -> tuple[dict[str, Tree], str]:
    # the distinct trees of the first n rows by skeleton; sha-256 of those rows' bytes, as sft.load
    h = hashlib.sha256()
    pool: dict[str, Tree] = {}
    k = 0
    with path.open("rb") as f:
        for line in islice(f, n):
            h.update(line)
            t = tree(json.loads(line)["text"])[0]
            pool.setdefault(draw(t), t)
            k += 1
    if n < 1 or k < n:
        raise ValueError(f"{path}: {k} rows, train_size {n}")
    return pool, h.hexdigest()


def measure(r: Row, memo: dict[Seq, int | None]) -> Row:
    # lines, the oracle's l* by sequent, since premise order can change it, their gap, and the
    # lines neither a premise nor reached by the tree
    text = r["text"]
    s = seq(r)
    sound(text, s)
    if s not in memo:
        lab = search(*s)
        memo[s] = lab.lines if lab.known else None
    t = text.split()
    n = 0
    prem: set[int] = set()
    for x in t[t.index("START") + 1 :]:
        if x == ".":
            n += 1
        elif x == "PREM":
            prem.add(n + 1)
    ls = memo[s]
    used = tree(text)[1]
    return {
        "lines": n,
        "lstar": ls,
        "gap": None if ls is None else n - ls,
        "redundant": n - len(used | prem),
    }


def mean(xs: Sequence[int]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def hist(xs: Sequence[int]) -> dict[str, int]:
    c = Counter(xs)
    return {str(k): c[k] for k in sorted(c)}


def arm(rows: Sequence[Row], pool: dict[str, Tree], memo: dict[Seq, int | None]) -> Row:
    xs = [measure(r, memo) for r in rows]
    gaps: list[int] = [x["gap"] for x in xs if x["gap"] is not None]
    by: dict[str, set[str]] = {}
    near: dict[str, int] = {}
    ds: list[int] = []
    for r in rows:
        t = tree(r["text"])[0]
        s = draw(t)
        by.setdefault(r["key"], set()).add(s)
        if s not in near:
            near[s] = nearest(t, pool)
        ds.append(near[s])
    sks = {s for v in by.values() for s in v}
    return {
        "rows": len(rows),
        "theorems": len(by),
        "mean gap": mean(gaps),
        "gap below 0": sum(g < 0 for g in gaps),
        "unknown": len(xs) - len(gaps),
        "mean redundant": mean([x["redundant"] for x in xs]),
        "with redundant": sum(x["redundant"] > 0 for x in xs),
        "skeletons": len(sks),
        "diversity": len(sks) / len(rows) if rows else None,
        "per theorem": mean([len(v) for v in by.values()]),
        "mean distance": mean(ds),
        "gaps": hist(gaps),
        "distances": hist(ds),
    }


def quality(data: Path, n: int) -> Row:
    # every arm file carded whole, the training prefix at n rows, before any statistic
    cards = sft.card(sft.CARD)
    inputs: dict[str, Row] = {}
    rows: dict[str, list[Row]] = {}
    for a, f in FILES.items():
        p = data / f
        b = p.read_bytes()
        d = hashlib.sha256(b).hexdigest()
        rows[a] = [json.loads(x) for x in b.splitlines()]
        sft.carded(p, len(rows[a]), d, cards)
        inputs[f] = {"rows": len(rows[a]), "sha256": d}
    pool, d = training(data / TRAIN, n)
    sft.carded(data / TRAIN, n, d, cards)
    inputs[TRAIN] = {"rows": n, "sha256": d}
    memo: dict[Seq, int | None] = {}
    return {
        "inputs": inputs,
        "training skeletons": len(pool),
        "arms": {a: arm(rs, pool, memo) for a, rs in rows.items()},
    }


def cell(v: float | None) -> str:
    return "missing" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)


def md(q: Row) -> str:
    n = q["inputs"][TRAIN]["rows"]
    out = [
        f"the first {n} rows of {TRAIN}, {q['training skeletons']} skeletons",
        "",
        "| arm | " + " | ".join(COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for a, x in q["arms"].items():
        out.append(f"| {a} | " + " | ".join(cell(x[c]) for c in COLUMNS) + " |")
    out.append("")
    for a, x in q["arms"].items():
        out += table(f"{a} gap", "rows", x["gaps"]) + table(f"{a} distance", "rows", x["distances"])
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> Row:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.quality")
    a.add_argument("--data", type=Path, default=Path("data"))
    a.add_argument("--train_size", type=int, default=sft.train_size)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args(argv)
    q = quality(args.data, args.train_size)
    files = {"quality.md": md(q), "quality.json": json.dumps(q, indent=2) + "\n"}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return q


if __name__ == "__main__":
    main()
