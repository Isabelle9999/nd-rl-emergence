"""the vacuity prompt family: a generator proof of a goal from satisfiable premises, its negation
added as a premise and a new goal no satisfiable subset of the premises entails, so the premises
are jointly unsatisfiable and the goal is honestly provable only through them, by negation
elimination;
labelled by the oracle, no key of a main-line file, no sequent or oracle proof covering a held-out
theorem, no oracle proof past the block size, one file in its own directory, nothing written on
a refusal

python -m nd_sandbox.data.vacuity --data data --out data/vacuity [--n 1000] [--seed 0]"""

import argparse
import json
import random
from collections import Counter
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

from nd_sandbox.bounds import ATOMS, BLOCK_SIZE, MAX_DEPTH
from nd_sandbox.data.augment import MAIN, read, sound
from nd_sandbox.data.splits import (
    RL_MIN,
    SHARD,
    TRAIN,
    Index,
    Row,
    hist,
    rl,
    row,
    seq,
    surface,
    write,
)
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.logic import truth
from nd_sandbox.logic.formulas import Formula, depth, key
from nd_sandbox.logic.generator import Proof, generate, rand, table
from nd_sandbox.logic.minimal import needs_negelim
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import FULL, valid

# rollout.BUCKETS, which data does not import
HELD = (*MAIN, "rule")
BUCKET = "vacuity"
FILE = f"{BUCKET}.jsonl"
# past the splits' 0 to 8 and the augmentations' 9 and 10
OFF = 11
DRAWS = 100
DROPS = (
    "negated goal too deep",
    "premises unsatisfiable alone",
    "no goal outside the premises",
    "main-line key",
    "covers a held-out theorem",
    "duplicate",
    "unknown",
)


def sat(fs: Sequence[Formula]) -> bool:
    m = FULL
    for f in fs:
        m &= truth.table(f)
    return m != 0


def make(x: Proof, seed: int, taken: set[str], avoid: Index, kept: set[str]) -> Row | str:
    # the row, or its drop reason
    g, gam = x.goal, x.prems
    if depth(g) >= MAX_DEPTH:
        return DROPS[0]
    if not sat(gam):
        return DROPS[1]
    neg = ("N", *g)
    ps = [*gam, neg]
    # the satisfiable subsets, the empty one and gam among them
    subs = [q for n in range(len(ps) + 1) for q in combinations(ps, n) if sat(q)]
    rng = random.Random(f"{seed} {x.key}")
    for _ in range(DRAWS):
        f = rand(rng, len(ATOMS), MAX_DEPTH)
        # not the added premise either
        if f != neg and not any(valid(f, q) for q in subs):
            break
    else:
        return DROPS[2]
    rng.shuffle(ps)
    k = key(f, ps)
    if k in taken:
        return DROPS[3]
    if avoid.hit(f, ps):
        return DROPS[4]
    lab = search(f, ps)
    text = lab.proofs[0] if lab.proofs else ""
    y = Proof(text, f, tuple(ps), text.split().count("."), lab.nesting, k)
    if text and avoid.covered(y):
        return DROPS[4]
    if k in kept:
        return DROPS[5]
    if not lab.known or lab.nesting < 0:
        return DROPS[6]
    return row(
        y,
        bucket=BUCKET,
        lines=lab.lines,
        nesting=lab.nesting,
        negelim=needs_negelim(f, ps),
        proof=text,
        surface=surface(f, ps, lab.lines),
    )


def names(d: Path) -> set[str]:
    return {p.name for p in d.iterdir() if p.is_file()} if d.is_dir() else set()


def build(data: Path, out: Path, n: int = 1000, seed: int = 0, rl_min: int = RL_MIN) -> str:
    # the directory refusals first, then the rows, the rl-test count before anything is written
    if out.resolve() == data.resolve():
        raise ValueError(f"{out}: the main-line directory itself")
    clash = sorted((names(out) | {FILE}) & names(data))
    if clash:
        raise ValueError(f"{out}: {', '.join(clash)} also in {data}")
    taken: set[str] = set()
    for p in sorted(data.glob("*.jsonl")):
        with p.open("rb") as f:
            taken |= {json.loads(x)["key"] for x in f}
    avoid = Index([seq(r) for b in HELD for r in read(data / f"{b}.jsonl")])
    drops: Counter[str] = Counter(dict.fromkeys(DROPS, 0))
    rows: list[Row] = []
    kept: set[str] = set()
    k = 0
    while len(rows) < n:
        for x in generate(TRAIN, SHARD, (seed + OFF) * 1_000_003 + k):
            if len(rows) == n:
                break
            r = make(x, seed, taken, avoid, kept)
            if isinstance(r, str):
                drops[r] += 1
            else:
                kept.add(r["key"])
                rows.append(r)
        k += 1
    rl(rows, seed)
    test = sum(r["split"] == "rl-test" for r in rows)
    if test < rl_min:
        raise RuntimeError(f"{BUCKET}: {test} RL-test theorems, fewer than {rl_min}")
    for r in rows:
        sound(r["proof"], seq(r))
    toks = [len(encode(r["proof"])) for r in rows]
    if max(toks, default=0) > BLOCK_SIZE:
        raise RuntimeError(f"{BUCKET}: an oracle proof longer than {BLOCK_SIZE} tokens")
    out.mkdir(parents=True, exist_ok=True)
    sums = write(out / FILE, rows)
    card = [f"### {BUCKET}", "", f"{len(rows)} theorems, {test} in RL-test.", ""]
    card += hist("L*", [r["lines"] for r in rows]) + hist("N*", [r["nesting"] for r in rows])
    card += hist("tokens", toks)
    card += table("drops", "proofs", dict(drops))
    card += ["| file | lines | SHA-256 |", "|---|---|---|"]
    card += [f"| {FILE} | {c} | `{d}` |" for c, d in sums.items()]
    return "\n".join(card) + "\n"


def main(argv: Sequence[str] | None = None) -> str:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.data.vacuity")
    a.add_argument("--data", type=Path, default=Path("data"))
    a.add_argument("--out", type=Path, default=Path("data") / BUCKET)
    a.add_argument("--n", type=int, default=1000)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args(argv)
    card = build(args.data, args.out, args.n, args.seed)
    print(card, end="")
    return card


if __name__ == "__main__":
    main()
