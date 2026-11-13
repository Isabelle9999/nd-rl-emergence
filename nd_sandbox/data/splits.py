"""leak-checked splits: held-out buckets, their size-matched controls, the training streams"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import count, product
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from nd_sandbox.bounds import BLOCK_SIZE, K_TRAIN
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.logic.formulas import Formula, covers, depth, parts, show
from nd_sandbox.logic.generator import WEIGHTS, Params, Proof, generate, table
from nd_sandbox.logic.minimal import needs_negelim
from nd_sandbox.logic.search import nesting, search
from nd_sandbox.logic.verifier import derived

SEED = 0
SHARD = 10_000
SIZES = (100_000, 500_000, 2_000_000, 10_000_000)
RULE_SIZE = 2_000_000
VAL = 10_000
SAMPLES = 5_000_000
CONTROLS = 2_000_000
RL_MIN = 200
TOL = 0.1
TRAIN = Params()
LADDER = Params(max_nesting=3, max_lines=16)
RULE = Params(weights={**WEIGHTS, "NEGE": 0.0})
SIZE = ("L*", "premises", "atoms", "goal depth", "premise depth", "tokens")
SHARES = ("N", "A", "O", "I", "B")

Row = dict[str, Any]
Seq = tuple[Formula, tuple[Formula, ...]]


def surface(goal: Formula, prems: Sequence[Formula], lines: int) -> list[float]:
    fs = [goal, *prems]
    ts = [t for f in fs for t in f]
    c = Counter(t for t in ts if t in SHARES)
    n = sum(c.values()) or 1
    return [
        lines,
        len(prems),
        len({t for t in ts if t not in SHARES}),
        depth(goal),
        max([depth(p) for p in prems], default=0),
        3 + len(goal) + sum(len(p) + 1 for p in prems),
        *(c[k] / n for k in SHARES),
    ]


def smd(a: Sequence[float], b: Sequence[float]) -> float:
    # standardized mean difference
    def mv(x: Sequence[float]) -> tuple[float, float]:
        m = sum(x) / len(x)
        return m, sum((y - m) ** 2 for y in x) / max(len(x) - 1, 1)

    (ma, va), (mb, vb) = mv(a), mv(b)
    s = math.sqrt((va + vb) / 2)
    return abs(ma - mb) / s if s else (0.0 if ma == mb else math.inf)


def hashed(key: str) -> int:
    # 0 validation, else training
    return int.from_bytes(hashlib.sha256(f"split {key}".encode()).digest()[:4], "big") % 100


def cuts(f: Formula) -> Iterator[tuple[list[str], list[Formula]]]:
    # f with a set of subterms covering every leaf cut out
    yield ["?"], [f]
    if len(f) > 1:
        for ch in product(*[list(cuts(p)) for p in parts(f)]):
            yield [f[0], *(t for x, _ in ch for t in x)], [s for _, x in ch for s in x]


def pats(f: Formula) -> set[str]:
    # every pattern f is an instance of, variables named by first occurrence
    out: set[str] = set()
    for toks, subs in cuts(f):

        def go(
            i: int,
            names: list[int],
            vs: list[Formula],
            toks: list[str] = toks,
            subs: list[Formula] = subs,
        ) -> None:
            if i == len(subs):
                it = iter(names)
                out.add(" ".join(f"v{next(it)}" if t == "?" else t for t in toks))
                return
            for k, v in enumerate(vs):
                if v == subs[i]:
                    go(i + 1, [*names, k], vs)
            go(i + 1, [*names, len(vs)], [*vs, subs[i]])

        go(0, [], [])
    return out


def pat(f: Formula) -> str:
    names: dict[str, int] = {}
    return " ".join(t if t in SHARES else f"v{names.setdefault(t, len(names))}" for t in f)


class Index:
    """held-out sequents, retrieved by the patterns of their goals and premises"""

    def __init__(self, seqs: Sequence[Seq]) -> None:
        self.seqs = list(seqs)
        self.goals: dict[str, set[int]] = {}
        self.prems: dict[str, set[int]] = {}
        for i, (g, ps) in enumerate(self.seqs):
            for p in pats(g):
                self.goals.setdefault(p, set()).add(i)
            for q in ps:
                for p in pats(q):
                    self.prems.setdefault(p, set()).add(i)
        self.memo: dict[str, bool] = {}

    def hit(self, goal: Formula, prems: Sequence[Formula]) -> bool:
        m = show(goal) + " | " + " ; ".join(sorted(map(show, prems)))
        if m not in self.memo:
            if len(self.memo) > 2_000_000:
                self.memo.clear()
            cand = None if len(goal) == 1 else self.goals.get(pat(goal), set())
            big = [q for q in prems if len(q) > 1]
            if big:
                c = self.prems.get(pat(max(big, key=len)), set())
                cand = c if cand is None else cand & c
            ids = range(len(self.seqs)) if cand is None else sorted(cand)
            self.memo[m] = any(covers(goal, prems, *self.seqs[i]) for i in ids)
        return self.memo[m]

    def covered(self, x: Proof) -> bool:
        return any(self.hit(g, ps) for a in range(1, x.lines + 1) for g, ps in derived(x.text, a))


def seq(r: Row) -> Seq:
    return tuple(r["goal"].split()), tuple(tuple(q.split()) for q in r["prems"])


def row(x: Proof, **kw: Any) -> Row:
    return {"key": x.key, "goal": show(x.goal), "prems": [show(q) for q in x.prems], **kw}


def run(fn: Callable[[Any], Any], jobs: Iterable[Any], procs: int) -> Iterator[Any]:
    # in order, over processes when there are several
    if procs <= 1:
        yield from map(fn, jobs)
        return
    with Pool(procs) as p:
        yield from p.imap(fn, jobs)


def label(x: Proof, rule: bool) -> Row | None:
    lab = search(x.goal, x.prems)
    neg = needs_negelim(x.goal, x.prems) if rule else False
    n, ln = lab.nesting, lab.lines
    if not lab.known or n < 0:
        name = "unknown"
    elif rule:
        name = "rule" if neg and n <= 1 and ln <= K_TRAIN else ""
    elif n >= 2:
        name = f"n{n}" if ln <= K_TRAIN else f"n{n}-long"
    else:
        name = "long" if ln > K_TRAIN else ""
    if not name:
        return None
    return row(
        x,
        bucket=name,
        lines=ln if lab.known else None,
        nesting=n,
        negelim=neg,
        proof=lab.proofs[0] if lab.proofs else "",
        surface=surface(x.goal, x.prems, ln),
    )


def held_shard(job: tuple[int, int, bool]) -> list[Row]:
    seed, k, rule = job
    out: list[Row] = []
    for x in generate(TRAIN if rule else LADDER, SHARD, seed * 1_000_003 + k):
        if (rule and "NEGE" not in x.text) or (not rule and x.nesting < 2 and x.lines <= K_TRAIN):
            continue
        r = label(x, rule)
        if r:
            out.append(r)
    return out


def control_shard(job: tuple[Params, int, int]) -> list[Row]:
    p, seed, k = job
    out: list[Row] = []
    for x in generate(p, SHARD, seed * 1_000_003 + k):
        if hashed(x.key):
            lab = search(x.goal, x.prems)
            if lab.known:
                out.append(
                    row(
                        x,
                        lines=lab.lines,
                        nesting=lab.nesting,
                        text=x.text,
                        surface=surface(x.goal, x.prems, lab.lines),
                    )
                )
    return out


def heldout(samples: int, seed: int, procs: int) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = {}
    seen: set[str] = set()
    n = -(-samples // SHARD)
    for rule in (False, True):
        for rows in run(held_shard, [(seed + rule, k, rule) for k in range(n)], procs):
            for r in rows:
                if r["key"] not in seen:
                    seen.add(r["key"])
                    out.setdefault(r["bucket"], []).append(r)
    return out


def controls(
    held: dict[str, list[Row]], samples: int, seed: int, procs: int
) -> dict[str, list[Row]]:
    # one unused control per theorem, equal on every size statistic
    pools: dict[bool, dict[tuple[float, ...], list[Row]]] = {False: {}, True: {}}
    n = -(-samples // SHARD)
    for rule, p in ((False, TRAIN), (True, RULE)):
        seen: set[str] = set()
        for rows in run(control_shard, [(p, seed + 7 + rule, k) for k in range(n)], procs):
            for r in rows:
                if r["key"] not in seen:
                    seen.add(r["key"])
                    pools[rule].setdefault(tuple(r["surface"][:6]), []).append(r)
    out: dict[str, list[Row]] = {}
    for name in ("n2", "n3", "rule"):
        pool = pools[name == "rule"]
        for r in held.get(name, []):
            got = pool.get(tuple(r["surface"][:6]))
            if got:
                c = got.pop()
                out.setdefault(name, []).append({**c, "for": r["key"]})
                r["control"] = c["key"]
    return out


def rl(rows: list[Row], seed: int) -> None:
    for r in rows:
        h = hashlib.sha256(f"{seed} {r['key']}".encode()).digest()
        r["split"] = "rl-test" if h[0] & 1 else "rl-train"


AVOID: Index | None = None
SKIP: set[str] = set()


def init(avoid: Index, skip: set[str]) -> None:
    global AVOID, SKIP
    AVOID, SKIP = avoid, skip


def train_shard(job: tuple[Params, int, int]) -> list[Row | str]:
    # rows, and drop reasons in order
    p, seed, k = job
    assert AVOID is not None
    out: list[Row | str] = []
    for x in generate(p, SHARD, seed * 1_000_003 + k):
        if not 0 <= nesting(x.goal, x.prems) <= x.nesting:
            raise RuntimeError(f"a proof nests less than its sequent's N*: {x.text}")
        if not hashed(x.key):
            out.append("validation key")
        elif x.key in SKIP:
            out.append("control key")
        elif AVOID.covered(x):
            out.append("covers a held-out theorem")
        else:
            out.append(row(x, text=x.text))
    return out


def stream(
    p: Params, seed: int, n: int, avoid: Index, skip: set[str], drops: Counter[str], procs: int
) -> Iterator[Row]:
    init(avoid, skip)
    if procs <= 1:
        shards = map(train_shard, ((p, seed, k) for k in count()))
        pool = None
    else:
        pool = Pool(procs, init, (avoid, skip))
        shards = pool.imap(train_shard, ((p, seed, k) for k in count()))
    try:
        for xs in shards:
            for x in xs:
                if n == 0:
                    return
                if isinstance(x, str):
                    drops[x] += 1
                else:
                    n -= 1
                    yield x
    finally:
        if pool:
            pool.terminate()


def write(path: Path, rows: Iterable[Row], marks: Sequence[int] = ()) -> dict[str, str]:
    # sha256 of the file and of each marked prefix
    h = hashlib.sha256()
    out: dict[str, str] = {}
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for n, r in enumerate(rows, 1):
            line = json.dumps(r, separators=(",", ":")) + "\n"
            f.write(line)
            h.update(line.encode())
            if n in marks:
                out[str(n)] = h.hexdigest()
    out[str(n)] = h.hexdigest()
    return out


def hist(name: str, xs: Sequence[Any]) -> list[str]:
    c = Counter(xs)
    ks = sorted(c, key=lambda k: (k is None, k or 0))
    return table(name, "count", {"unknown" if k is None else str(k): c[k] for k in ks}) if c else []


def build(
    out: Path,
    samples: int = SAMPLES,
    sizes: Sequence[int] = SIZES,
    rule_size: int = RULE_SIZE,
    val: int = VAL,
    ctrl: int = CONTROLS,
    seed: int = SEED,
    procs: int = 0,
    rl_min: int = RL_MIN,
) -> str:
    procs = procs or os.cpu_count() or 1
    out.mkdir(parents=True, exist_ok=True)
    held = heldout(samples, seed, procs)
    for name in held:
        if name != "unknown":
            rl(held[name], seed)
    ctl = controls(held, ctrl, seed, procs)
    for name in ("n2", "n3", "rule"):
        got = sum(r.get("split") == "rl-test" for r in held.get(name, []))
        if got < rl_min:
            raise RuntimeError(f"{name}: {got} RL-test theorems, fewer than {rl_min}")
    main = Index([seq(r) for k, rs in held.items() if k not in ("rule", "unknown") for r in rs])
    rule = Index([seq(r) for r in held.get("rule", [])])
    sums: dict[str, dict[str, str]] = {}
    vdrops: Counter[str] = Counter({"covers a held-out theorem": 0})

    def vals() -> Iterator[Proof]:
        for k in count():
            for x in generate(TRAIN, SHARD, (seed + 4) * 1_000_003 + k):
                if hashed(x.key) == 0:
                    if main.covered(x):
                        vdrops["covers a held-out theorem"] += 1
                    else:
                        yield x

    vs = [x for _, x in zip(range(val), vals(), strict=False)]
    sums["val"] = write(out / "val.jsonl", (row(x, text=x.text) for x in vs))
    # the rule split's validation: the same rows without NEGE
    rvdrops: Counter[str] = Counter({"uses NEGE": 0, "covers a held-out theorem": 0})

    def rvals() -> Iterator[Row]:
        for x in vs:
            if "NEGE" in x.text:
                rvdrops["uses NEGE"] += 1
            elif rule.covered(x):
                rvdrops["covers a held-out theorem"] += 1
            else:
                yield row(x, text=x.text)

    sums["rule-val"] = write(out / "rule-val.jsonl", rvals())
    drops: Counter[str] = Counter()
    rdrops: Counter[str] = Counter()
    keys = {c["key"] for cs in ctl.values() for c in cs}
    sums["train"] = write(
        out / "train.jsonl", stream(TRAIN, seed + 5, max(sizes), main, keys, drops, procs), sizes
    )
    sums["rule-train"] = write(
        out / "rule-train.jsonl", stream(RULE, seed + 6, rule_size, rule, keys, rdrops, procs)
    )
    card: list[str] = []
    for name in sorted(held):
        rs = held[name]
        sums[name] = write(out / f"{name}.jsonl", rs)
        card += [
            f"### {name}",
            "",
            f"{len(rs)} theorems, {sum(r.get('split') == 'rl-test' for r in rs)} in RL-test.",
            "",
        ]
        card += hist("L*", [r["lines"] for r in rs]) + hist("N*", [r["nesting"] for r in rs])
        toks = [len(encode(r["proof"])) for r in rs if r["proof"]]
        card += hist("tokens", toks)
        if max(toks, default=0) > BLOCK_SIZE:
            raise RuntimeError(f"{name}: an oracle proof longer than {BLOCK_SIZE} tokens")
        if name in ctl:
            cs = ctl[name]
            sums[f"{name}-control"] = write(out / f"{name}-control.jsonl", cs)
            mine = [r for r in rs if "control" in r]
            card += [f"{len(cs)} matched controls; {len(rs) - len(cs)} theorems without one.", ""]
            b = [
                smd([r["surface"][i] for r in mine], [c["surface"][i] for c in cs])
                for i in range(len(SIZE) + len(SHARES))
            ]
            card += [
                "| statistic | " + " | ".join((*SIZE, *SHARES)) + " |",
                "|---" * (len(b) + 1) + "|",
                "| SMD | " + " | ".join(f"{v:.3f}" for v in b) + " |",
                "",
            ]
            if any(v >= TOL for v in b[: len(SIZE)]):
                raise RuntimeError(f"{name}: controls not within {TOL} on size")
    card += [
        "### drops",
        "",
        *table("validation", "proofs", dict(vdrops)),
        *table("rule validation", "proofs", dict(rvdrops)),
        *table("training", "proofs", dict(drops)),
        *table("rule training", "proofs", dict(rdrops)),
    ]
    card += ["### SHA-256", "", "| file | lines | SHA-256 |", "|---|---|---|"]
    card += [f"| {f}.jsonl | {n} | `{d}` |" for f, s in sums.items() for n, d in s.items()]
    return "\n".join(card) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    print(build(ap.parse_args().out))
