"""the h3 round driver: round t fine-tunes the size m model on the discoveries of every earlier
round (accumulate) or of the last one (replace), collected as s is, then samples its start as the
rung's baseline, runs rl at the contract's seeds and samples the next rungs from each final policy;
the discoveries written and carded before the round trains, a round file per round naming the runs
it read; rounds 1 and 2 shared

python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=1
python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=2 --collect=True
python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=2 [--key=value ...]"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from nd_sandbox.data import augment
from nd_sandbox.data.splits import Index, Row, seq
from nd_sandbox.model import sft
from nd_sandbox.model.sft import git, save
from nd_sandbox.rl import grpo

VARIANTS = ("accumulate", "replace")
# rounds that read round 1 alone, one run for both variants
SHARED = 2

# lowercase globals are the config
out_dir = "runs/h3"
variant = "accumulate"
t = 1
# write the round's discoveries and print their card, nothing else
collect = False
data_dir = "data"
init = "runs/sft-m/ckpt.pt"
sft_config = "configs/sft_m.py"
rl_config = "configs/rl_n2.py"
# config paths, space-separated
next_rungs = "configs/rl_n3.py configs/h3_n2_long.py"
baseline = "configs/baseline.py"
# samples per rl-test theorem on a next rung
p_next = 16_384
# system, no cuda probe on import
device = "cuda"

CONFIG = {
    k: v
    for k, v in globals().items()
    if k.islower() and not k.startswith("_") and isinstance(v, int | float | bool | str)
}


def known(variant: str, t: int) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}, not one of {', '.join(VARIANTS)}")
    if t < 1:
        raise ValueError(f"round {t}, rounds start at 1")


def where(root: Path, variant: str, t: int) -> Path:
    known(variant, t)
    return root / (f"round-{t}" if t <= SHARED else f"{variant}-{t}")


def earlier(variant: str, t: int) -> list[int]:
    # the rounds whose discoveries round t reads
    known(variant, t)
    if t == 1:
        return []
    return list(range(1, t)) if variant == "accumulate" else [t - 1]


def name(variant: str, t: int) -> str:
    known(variant, t)
    return f"h3-{t}.jsonl" if t <= SHARED else f"h3-{variant}-{t}.jsonl"


def state(d: Path) -> dict[str, Any]:
    return json.loads((d / "round.json").read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discoveries(c: dict[str, Any]) -> tuple[list[Row], str]:
    # every earlier round's runs collected as s is, the leak rule against the main experiment's
    # held-out theorems outside the rounds' s, the earliest round kept per key and skeleton
    root, data, v, t = Path(c["out_dir"]), Path(c["data_dir"]), c["variant"], c["t"]
    runs: list[tuple[int, Path, int]] = []
    pools: dict[int, list[Row]] = {}
    counts: dict[int, dict[str, int]] = {}
    found: set[str] = set()
    for s in earlier(v, t):
        d = where(root, v, s)
        r = state(d)
        if r.get("finished") is not True:
            raise ValueError(f"{d}: round {s} unfinished")
        ps = [Path(p) for p in r["rl"]]
        got, pooled, zero = augment.collect(ps, data)
        for p in ps:
            x = augment.run(p)
            if x["init"]["sha256"] != r["start"]["sha256"]:
                raise ValueError(
                    f"{p}: init sha256 {x['init']['sha256']}, round {s} started from "
                    f"{r['start']['sha256']}"
                )
            runs.append((s, p, x["config"]["seed"]))
        by = {x["key"]: x for x in got}
        found |= set(by)
        pools[s] = [
            {
                **augment.entry(by[x["key"]], x["text"]),
                "round": s,
                "seed": x["seed"],
                "step": x["step"],
            }
            for x in sorted(pooled, key=lambda x: (x["key"], x["seed"], x["step"], x["text"]))
        ]
        counts[s] = {"s": len(got), "pooled": len(pooled), "zero": zero}
    held = [x for n in augment.MAIN for x in augment.read(data / f"{n}.jsonl")]
    avoid = Index([seq(x) for x in held if x["key"] not in found])
    rows: list[Row] = []
    seen: set[tuple[str, str]] = set()
    for s, pool in pools.items():
        drops: Counter[str] = Counter()
        # the leak rule before deduplication, so a clean proof of a leaking skeleton stays
        cleaned = augment.clean(pool, avoid, drops)
        kept = augment.dedupe(cleaned)
        n = 0
        for x in kept:
            if (x["key"], x["skeleton"]) not in seen:
                seen.add((x["key"], x["skeleton"]))
                rows.append(x)
                n += 1
        counts[s] |= {"leak": drops[augment.DROPS[2]], "clean": len(cleaned), "dedupe": len(kept)}
        counts[s]["kept"] = n
    for x in rows:
        augment.sound(x["text"], seq(x))
    if not rows:
        raise ValueError(f"round {t}: no discoveries")
    f = name(v, t)
    card = [f"### h3 {Path(f).stem}", "", "| round | run | seed |", "|---|---|---|"]
    card += [f"| {s} | {p} | {k} |" for s, p, k in runs]
    head = (
        "theorems in S",
        "pooled proofs",
        augment.DROPS[2],
        "after the leak rule",
        "after deduplication",
        "solved at step 0, left out",
        "rows kept",
    )
    card += ["", "| round | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    keys = ("s", "pooled", "leak", "clean", "dedupe", "zero", "kept")
    card += [f"| {s} | " + " | ".join(str(x[k]) for k in keys) + " |" for s, x in counts.items()]
    digest = hashlib.sha256(augment.lines(rows)).hexdigest()
    card += [
        "",
        "| file | lines | SHA-256 |",
        "|---|---|---|",
        f"| {f} | {len(rows)} | `{digest}` |",
    ]
    return rows, "\n".join(card) + "\n"


def gather(c: dict[str, Any]) -> str:
    # the discoveries file and its card; no round directory
    known(c["variant"], c["t"])
    if c["t"] == 1:
        raise ValueError("round 1 has no discoveries")
    rows, card = discoveries(c)
    raw = augment.lines(rows)
    f = Path(c["data_dir"]) / name(c["variant"], c["t"])
    if f.exists() and f.read_bytes() != raw:
        raise ValueError(f"{f}: exists with other bytes")
    f.write_bytes(raw)
    print(card, end="")
    return card


def train(c: dict[str, Any]) -> dict[str, Any]:
    v, t, dev, dd = c["variant"], c["t"], c["device"], c["data_dir"]
    root = Path(c["out_dir"])
    d = where(root, v, t)
    # one round per directory, no resume
    if (d / "round.json").exists():
        raise ValueError(f"{d}: round.json exists")
    # the discoveries as collected and carded, and no change since the last round but the card,
    # before anything is written
    info: dict[str, Any] | None = None
    changed: list[str] = []
    read: list[dict[str, Any]] = []
    if t >= 2:
        rows = discoveries(c)[0]
        f = Path(dd) / name(v, t)
        raw = augment.lines(rows)
        if not f.exists() or f.read_bytes() != raw:
            raise ValueError(f"{f}: not the collection, run with --collect=True")
        digest = hashlib.sha256(raw).hexdigest()
        sft.carded(f, len(rows), digest, sft.card(sft.CARD))
        # finished, as discoveries reads it
        prev = state(where(root, v, t - 1))
        changed = git("diff", "--name-only", prev["commit"], "HEAD").split()
        bad = [x for x in changed if x != "docs/data.md"]
        if bad:
            raise ValueError(f"changed since round {t - 1} at {prev['commit']}: {', '.join(bad)}")
        for s in earlier(v, t):
            for p in map(Path, state(where(root, v, s))["rl"]):
                x = {"run": sha(p / "run.json"), "proofs": sha(p / "proofs.jsonl")}
                read.append({"round": s, "path": str(p), **x})
        info = {"path": str(f), "rows": len(rows), "sha256": digest}
    run: dict[str, Any] = {
        "t": t,
        "variant": "shared" if t <= SHARED else v,
        "config": c,
        "commit": git("rev-parse", "HEAD"),
        "clean": git("status", "--porcelain") == "",
        "changed": changed,
        "read": read,
        "data": info,
        "init": {"path": c["init"], "sha256": sha(Path(c["init"]))},
        "sft": None,
        "start": None,
        "base": None,
        "rl": [],
        "next": [],
        "finished": False,
    }
    d.mkdir(parents=True, exist_ok=True)
    save(d / "round.json", run)
    start = Path(c["init"])
    if t >= 2:
        # h2's recipe: the init's optimizer, aug_share of every batch for aug_passes passes, the
        # learning rate decayed to 0
        o = d / "sft"
        args = [c["sft_config"], f"--init={c['init']}", f"--aug_file={name(v, t)}"]
        sft.train(sft.configure([*args, f"--data_dir={dd}", f"--out_dir={o}", f"--device={dev}"]))
        run["sft"], start = str(o), o / "ckpt.pt"
    run["start"] = {"path": str(start), "sha256": sha(start)}
    save(d / "round.json", run)
    # the start sampled on the rung's rl-test theorems with no update, so reach is per round
    o = d / "base-n2"
    args = [c["rl_config"], c["baseline"], f"--init={start}", "--seed=0", f"--out_dir={o}"]
    grpo.train(sft.configure([*args, f"--data_dir={dd}", f"--device={dev}"], grpo.CONFIG))
    run["base"] = str(o)
    save(d / "round.json", run)
    # the rung's config but for these keys, so b is the same in every round
    steps: list[int] = []
    for k in range(augment.SEEDS):
        o = d / f"rl-{k}"
        args = [c["rl_config"], f"--init={start}", f"--seed={k}", f"--out_dir={o}"]
        rc = sft.configure([*args, f"--data_dir={dd}", f"--device={dev}"], grpo.CONFIG)
        grpo.train(rc)
        steps.append(rc["max_steps"])
        run["rl"].append(str(o))
        save(d / "round.json", run)
    # the policy kept at the last eval, sampled on each next rung with no update
    for k in range(augment.SEEDS):
        pol = Path(run["rl"][k]) / f"ckpt-{steps[k]}.pt"
        for n in c["next_rungs"].split():
            args = [n, c["baseline"], f"--p_samples={c['p_next']}", f"--init={pol}"]
            pc = sft.configure(
                [*args, f"--seed={k}", f"--data_dir={dd}", f"--device={dev}"], grpo.CONFIG
            )
            # the composed config's bucket
            o = d / f"next-{pc['bucket']}-{k}"
            grpo.train(sft.configure([f"--out_dir={o}"], pc))
            run["next"].append(str(o))
            save(d / "round.json", run)
    run["finished"] = True
    save(d / "round.json", run)
    return run


def main(argv: list[str]) -> str | dict[str, Any]:
    c = sft.configure(argv, CONFIG)
    return gather(c) if c["collect"] else train(c)


if __name__ == "__main__":
    main(sys.argv[1:])
