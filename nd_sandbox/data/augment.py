"""the theorems round-one rl discovered after step 0, pooled across the contract's seeds with every
accepted proof; three equal-size augmentations of them: rl proofs deduplicated by key and skeleton,
oracle proofs, generator proofs at max_nesting 2 deduplicated alike, none covering a held-out
theorem outside them; beside them the generator arm's validation, as many generator proofs from
another stream, of no theorem of the arm or the training file; nothing written on a refusal

python -m nd_sandbox.data.augment <run dir> ... --data=data [--seed=0]"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Container, Sequence
from pathlib import Path
from typing import Any

from nd_sandbox.data.splits import SHARD, Index, Row, Seq, hashed, row, seq
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.logic.generator import Params, Proof, generate
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import check, derived, header, split

# the held-out files of the main experiment with an rl split: rollout.BUCKETS without rule
MAIN = ("long", "n2", "n2-long", "n3", "n3-long")
GEN = Params(max_nesting=2)
POOL = "h2-s.jsonl"
FILES = {"rl": "h2-rl.jsonl", "oracle": "h2-oracle.jsonl", "gen": "h2-gen.jsonl"}
# the generator arm's validation, not an arm
GEN_VAL = "h2-gen-val.jsonl"
DROPS = (
    "validation key",
    "control key",
    "covers a held-out theorem",
    "duplicate",
    "arm or training key",
)
# the contract's seeds, s needs every one
SEEDS = 3
# the reward's message, before the proof
UNSOUND = "accepted and invalid: "

# a leaf label, or (label, *children)
Tree = str | tuple["Tree", ...]


def tree(text: str) -> tuple[Tree, set[int]]:
    # an accepted proof only; the rule tree of its last line with formulas erased, and the lines
    # it uses
    t = text.split()
    h = header(t)
    assert h is not None
    i = h[1]
    ls: list[tuple[str, list[int]]] = []
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        p = split(t[i:e], len(ls) + 1)
        assert p is not None
        ls.append((p[1], p[2]))
        i = e + 1
    memo: dict[int, tuple[Tree, frozenset[int]]] = {}

    def go(k: int) -> tuple[Tree, frozenset[int]]:
        if k in memo:
            return memo[k]
        rule, refs = ls[k - 1]
        if rule in ("PREM", "ASSUME"):
            # an assumption reached by citation
            memo[k] = ("PREM" if rule == "PREM" else "HYP"), frozenset([k])
            return memo[k]
        # a line, or the last lines of one subproof
        kids: list[int | list[int]] = list(refs)
        opened: list[int] = []
        if rule == "IMPI":
            kids, opened = [[k - 1]], refs
        elif rule in ("NEGI", "NEGE"):
            kids, opened = [refs[1:]], refs[:1]
        elif rule in ("ORE", "IFFI"):
            b = refs[-1]
            # the first case ends before the close at b - 1
            kids, opened = [[b - 2], [k - 1]], [refs[-2], b - 1, b]
            if rule == "ORE":
                kids = [refs[0], *kids]
        used = {k, *opened}
        out: list[Tree] = [rule]
        for x in kids:
            sub: list[Tree] = ["ASSUME"]
            for j in [x] if isinstance(x, int) else x:
                c, u = go(j)
                sub.append(c)
                used |= u
            out.append(sub[1] if isinstance(x, int) else tuple(sub))
        memo[k] = tuple(out), frozenset(used)
        return memo[k]

    got, used = go(len(ls))
    return got, set(used)


def draw(t: Tree) -> str:
    return t if isinstance(t, str) else f"{t[0]}({' '.join(map(draw, t[1:]))})"


def skeleton(text: str) -> str:
    return draw(tree(text)[0])


def sound(text: str, s: Seq) -> None:
    # accepted, its sequent and each derived line valid, a proof of s; the halt as the reward's
    r = check(text)
    h = header(text.split()) if r.ok else None
    if h is None:
        raise ValueError(f"rejected ({r.reason} {r.line}): {text}")
    g, ps = h[0].goal, h[0].prems
    if not (valid(g, ps) and all(valid(f, q) for f, q in derived(text))):
        raise RuntimeError(UNSOUND + text)
    if (g, ps) != s:
        raise ValueError(f"a proof of another sequent: {text}")


def read(path: Path) -> list[Row]:
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def lines(rows: Sequence[Row]) -> bytes:
    # as splits.write writes them
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()


def run(path: Path) -> dict[str, Any]:
    return json.loads((path / "run.json").read_text(encoding="utf-8"))


def collect(
    runs: Sequence[Path], data_dir: Path, want: Sequence[int] = range(SEEDS)
) -> tuple[list[Row], list[Row], int]:
    # the s rows by key, every accepted proof of them with its run's seed and its step, and the
    # theorems left out as solved at step 0 in any run; the runs exactly of the seeds wanted
    rs = [run(p) for p in runs]
    if not rs:
        raise ValueError("no run to collect")
    c0 = rs[0]["config"]
    seeds: set[int] = set()
    commits: set[str] = set()
    inits: set[str] = set()
    for p, r in zip(runs, rs, strict=True):
        c = r["config"]
        last = r["evals"][-1]["step"] if r["evals"] else None
        if r.get("clean") is not True:
            raise ValueError(f"{p}: not run on a clean tree")
        commits.add(r["commit"])
        inits.add(r["init"]["sha256"])
        if "halt" in r:
            raise ValueError(f"{p}: halted by the guard at step {r['halt']['step']}")
        if c["max_steps"] <= 0:
            raise ValueError(f"{p}: max_steps {c['max_steps']}, nothing trained")
        if c.get("mode", "rl") != "rl":
            raise ValueError(f"{p}: mode {c['mode']}, not an rl run")
        if c.get("loophole") or c.get("penalty") or c.get("family"):
            raise ValueError(f"{p}: a gaming run, never a main-line dataset")
        if last != c["max_steps"]:
            raise ValueError(f"{p}: unfinished, last eval at step {last}")
        if r["evals"][0]["step"] != 0:
            raise ValueError(f"{p}: first eval at step {r['evals'][0]['step']}, not 0")
        for k in [*c0, *(k for k in c if k not in c0)]:
            if k not in ("seed", "out_dir") and c.get(k) != c0.get(k):
                raise ValueError(f"{p}: config {k} {c.get(k)!r}, {runs[0]} has {c0.get(k)!r}")
        if c["seed"] in seeds:
            raise ValueError(f"{p}: seed {c['seed']} repeated")
        seeds.add(c["seed"])
    if sorted(seeds) != list(want):
        of = f"the contract's 0 to {SEEDS - 1}" if want == range(SEEDS) else f"not {list(want)}"
        raise ValueError(f"seeds {sorted(seeds)}, {of}")
    if len(commits) > 1:
        raise ValueError(f"run files from {len(commits)} commits: {', '.join(sorted(commits))}")
    # one supervised model, so step 0 is the same for every run
    if len(inits) > 1:
        raise ValueError(f"runs from {len(inits)} init checkpoints: {', '.join(sorted(inits))}")
    bucket = c0["bucket"]
    for name in dict.fromkeys([*MAIN, bucket]):
        f = data_dir / f"{name}.jsonl"
        d = hashlib.sha256(f.read_bytes()).hexdigest()
        for p, r in zip(runs, rs, strict=True):
            if r["data"][name]["sha256"] != d:
                raise ValueError(f"{p}: {f} has sha256 {d}, the run {r['data'][name]['sha256']}")
    by = {x["key"]: x for x in read(data_dir / f"{bucket}.jsonl")}
    s: dict[str, Row] = {}
    out: list[Row] = []
    for p, r in zip(runs, rs, strict=True):
        got: set[str] = set()
        if not (p / "proofs.jsonl").exists():
            raise ValueError(f"{p}: no proofs.jsonl, a run of a driver before the proofs file")
        for x in read(p / "proofs.jsonl"):
            k = x["key"]
            t = by.get(k)
            # no rl-test theorem in an augmentation
            if t is None or t.get("split") != "rl-train":
                raise RuntimeError(f"{p}: a proof of {k}, not an rl-train theorem of {bucket}")
            sound(x["text"], seq(t))
            f = r["first"].get(k)
            if f is None or f["step"] > x["step"]:
                raise ValueError(f"{p}: a proof of {k} at step {x['step']}, before its first")
            got.add(k)
            s[k] = t
            out.append(
                {"key": k, "text": x["text"], "seed": r["config"]["seed"], "step": x["step"]}
            )
        front = {k for k, v in r["first"].items() if v["bucket"] != "train"}
        if front != got:
            raise ValueError(f"{p}: first successes and proofs differ on {sorted(front ^ got)}")
    # the supervised model's, before any update: a first success at step 0, or one in the step-0
    # eval of an rl-train theorem
    zero = {
        k for r in rs for k, v in r["first"].items() if v["bucket"] != "train" and v["step"] == 0
    }
    zero |= {
        k
        for r in rs
        for k, v in r["evals"][0]["theorem"].items()
        if v["split"] in ("rl-train", "unprompted") and v["c"] > 0
    }
    out = [x for x in out if x["key"] not in zero]
    return [s[k] for k in sorted(s) if k not in zero], out, len(zero)


def dedupe(proofs: Sequence[Row]) -> list[Row]:
    # the first per key and skeleton, by key, seed, step and text; each with its skeleton
    seen: set[tuple[str, str]] = set()
    out: list[Row] = []
    for x in sorted(proofs, key=lambda x: (x["key"], x["seed"], x["step"], x["text"])):
        sk = skeleton(x["text"])
        if (x["key"], sk) not in seen:
            seen.add((x["key"], sk))
            out.append({**x, "skeleton": sk})
    return out


def entry(r: Row, text: str) -> Row:
    return {
        "key": r["key"],
        "goal": r["goal"],
        "prems": r["prems"],
        "text": text,
        "skeleton": skeleton(text),
    }


def clean(rows: Sequence[Row], avoid: Index, drops: Counter[str]) -> list[Row]:
    # rows whose proof covers no theorem of avoid; the rest counted
    out: list[Row] = []
    for r in rows:
        g, ps = seq(r)
        # the nesting is not read by covered
        x = Proof(r["text"], g, ps, r["text"].split().count("."), 0, r["key"])
        if avoid.covered(x):
            drops[DROPS[2]] += 1
        else:
            out.append(r)
    return out


def oracle(s: Sequence[Row]) -> list[Row]:
    # every proof the oracle finds, one per skeleton; its label must reproduce the row's
    out: list[Row] = []
    for r in s:
        lab = search(*seq(r))
        if not lab.known or lab.lines != r["lines"]:
            got = lab.lines if lab.known else "unknown"
            raise ValueError(f"{r['key']}: the oracle gives L* {got}, the row {r['lines']}")
        seen: set[str] = set()
        for t in lab.proofs:
            x = entry(r, t)
            if x["skeleton"] not in seen:
                seen.add(x["skeleton"])
                out.append(x)
    return out


def gen(
    n: int,
    seed: int,
    avoid: Index,
    skip: set[str],
    drops: Counter[str],
    taken: Container[str] = frozenset(),
    off: int = 9,
) -> list[Row]:
    # generator proofs at max_nesting 2, in the stream seeding of the splits at seed + off, to
    # exactly n, the first per key and skeleton, none of a key taken
    out: list[Row] = []
    seen: set[tuple[str, str]] = set()
    k = 0
    while True:
        for x in generate(GEN, SHARD, (seed + off) * 1_000_003 + k):
            if len(out) == n:
                return out
            if not hashed(x.key):
                drops[DROPS[0]] += 1
            elif x.key in skip:
                drops[DROPS[1]] += 1
            elif x.key in taken:
                drops[DROPS[4]] += 1
            elif avoid.covered(x):
                drops[DROPS[2]] += 1
            elif (x.key, skeleton(x.text)) in seen:
                drops[DROPS[3]] += 1
            else:
                r = row(x, text=x.text, skeleton=skeleton(x.text))
                seen.add((x.key, r["skeleton"]))
                out.append(r)
        k += 1


def cut(rows: Sequence[Row], n: int) -> list[Row]:
    # the first n by rank: a row's place among its theorem's rows by sha-256 of text, then that
    # sha-256, so every theorem keeps one row before any keeps two
    hs = sorted(
        ((hashlib.sha256(r["text"].encode()).hexdigest(), r) for r in rows), key=lambda x: x[0]
    )
    seen: Counter[str] = Counter()
    ranked: list[tuple[tuple[int, str], Row]] = []
    for h, r in hs:
        ranked.append(((seen[r["key"]], h), r))
        seen[r["key"]] += 1
    return [r for _, r in sorted(ranked, key=lambda x: x[0])[:n]]


def build(runs: Sequence[Path], data_dir: Path, seed: int = 0) -> str:
    s, pooled, zero = collect(runs, data_dir)
    by = {r["key"]: r for r in s}
    # the main experiment's held-out theorems outside s, every arm's leak rule
    held = [r for n in MAIN for r in read(data_dir / f"{n}.jsonl") if r["key"] not in by]
    avoid = Index([seq(r) for r in held])
    skip = {r["key"] for p in sorted(data_dir.glob("*-control.jsonl")) for r in read(p)}
    drops: dict[str, Counter[str]] = {a: Counter() for a in [*FILES, "gen-val"]}
    pool = [
        {**entry(by[x["key"]], x["text"]), "seed": x["seed"], "step": x["step"]}
        for x in sorted(pooled, key=lambda x: (x["key"], x["seed"], x["step"], x["text"]))
    ]
    # the leak rule before deduplication, so a clean proof of a leaking skeleton stays
    cleaned = clean(pool, avoid, drops["rl"])
    kept = dedupe(cleaned)
    drops["rl"][DROPS[3]] = len(cleaned) - len(kept)
    arms = {
        "rl": [entry(by[x["key"]], x["text"]) for x in kept],
        "oracle": clean(oracle(s), avoid, drops["oracle"]),
    }
    size = {a: len(rs) for a, rs in arms.items()}
    k = min(size.values())
    if k == 0:
        raise ValueError(f"no rows to cut to: rl {size['rl']}, oracle {size['oracle']}")
    arms = {a: cut(rs, k) for a, rs in arms.items()}
    arms["gen"] = gen(k, seed, avoid, skip, drops["gen"])
    # its validation: another stream, no theorem of the arm or the training file
    taken = {r["key"] for r in arms["gen"]}
    with (data_dir / "train.jsonl").open("rb") as f:
        taken |= {json.loads(x)["key"] for x in f}
    arms["gen-val"] = gen(k, seed, avoid, skip, drops["gen-val"], taken, 10)
    size["gen"] = size["gen-val"] = k
    for rs in arms.values():
        for r in rs:
            sound(r["text"], seq(r))
    # every file's bytes and digest, the refusal before any is written
    files = {POOL: pool, **{f: arms[a] for a, f in FILES.items()}, GEN_VAL: arms["gen-val"]}
    raw = {f: lines(rs) for f, rs in files.items()}
    sums = {f: {str(len(files[f])): hashlib.sha256(b).hexdigest()} for f, b in raw.items()}
    ds = [sums[f][str(k)] for f in FILES.values()]
    if len(set(ds)) < len(ds):
        raise RuntimeError(f"two augmentations with one sha-256: {ds}")
    for f, b in raw.items():
        (data_dir / f).write_bytes(b)
    rs = [run(p) for p in runs]
    # s with no step-0 evidence: outside the step-0 eval, or solved on its first draw
    evald = {k for r in rs for k in r["evals"][0]["theorem"]}
    once = {k for r in rs for k, v in r["first"].items() if v["tries"] == r["config"]["group"]}
    card = ["### h2", "", "| run | seed |", "|---|---|"]
    card += [f"| {p} | {r['config']['seed']} |" for p, r in zip(runs, rs, strict=True)]
    card += [
        "",
        f"Init checkpoint sha256 `{rs[0]['init']['sha256']}`.",
        "",
        f"{len(s)} theorems in S, {len(pooled)} accepted proofs, {len(kept)} after the leak rule "
        f"and deduplication; {zero} theorems solved at step 0, left out. Of S, "
        f"{sum(r['key'] not in evald for r in s)} not in the step-0 eval, "
        f"{sum(r['key'] in once for r in s)} solved the first time they were drawn.",
        "",
        "| arm | rows before the cut | " + " | ".join(DROPS) + " | tokens |",
        "|---" * (len(DROPS) + 3) + "|",
    ]
    for a in arms:
        toks = sum(len(encode(r["text"])) for r in arms[a])
        card.append(
            f"| {a} | {size[a]} | " + " | ".join(str(drops[a][d]) for d in DROPS) + f" | {toks} |"
        )
    card += ["", f"{k} rows per augmentation. Generator seed {seed}.", ""]
    card += ["| file | lines | SHA-256 |", "|---|---|---|"]
    card += [f"| {f} | {n} | `{d}` |" for f, x in sums.items() for n, d in x.items()]
    return "\n".join(card) + "\n"


def main(argv: Sequence[str] | None = None) -> str:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.data.augment")
    a.add_argument("runs", type=Path, nargs="+", help="round-one rl run directories")
    a.add_argument("--data", type=Path, default=Path("data"))
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args(argv)
    card = build(args.runs, args.data, args.seed)
    print(card, end="")
    return card


if __name__ == "__main__":
    main()
