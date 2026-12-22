"""the h2 table from the run files of the rl driver: per rung and arm, supervised runs fine-tuned
from one checkpoint at one commit on one training and one validation file, of one config but their
arm and augmentation, at the contract's share and passes, the none arm first and on no
augmentation, one size of augmentation for every other arm and one digest per arm, each in the
current card; each rl run read with the supervised run file
beside its checkpoint and the base run behind that, its checkpoint the one the fine-tune
recorded and the one the base run file left, from a clean tree and at the end of its schedule;
per seed the rl-test fraction solved at the last eval, with every theorem
and without those a rewarded rollout covered, and reached at step 0, and the first eval whose
rl-train solved count reaches the last one's, the rl seed its supervised seed; per arm the mean
and a 95% t interval across seeds, none unless the seeds are exactly the contract's 0 to SEEDS - 1;
every fine-tune at one ft_peak, the peak sweep's choice, from the sweep's init, of its recipe but
arm, files, steps and none_rows, of its system and code, on its training and validation files

python -m nd_sandbox.eval.h2 <runs dir> --ft_sweep <choice file> --out=<dir>"""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev

from nd_sandbox.data.augment import FILES
from nd_sandbox.eval import figures, sweep
from nd_sandbox.eval.contract import AUG_PASSES, AUG_SHARE, RL_TEST_MIN, SEEDS
from nd_sandbox.eval.figures import Run
from nd_sandbox.model import sft

# the reference first, on no augmentation
ARMS = ("none", *FILES)
NONE = {"rows": 0, "tokens": 0, "sha256": None}
# two-sided 0.975 quantiles of t, for 1 to 10 degrees of freedom
T = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228)
# config keys a run may differ in from the others of its rung
FREE = ("seed", "out_dir", "init", "arm", "aug_file")
COLUMNS = (
    "arm",
    "seeds",
    "augmentation rows",
    "augmentation tokens",
    "solved",
    "start",
    "converge B",
    "solved, uncovered",
)
PER = ("arm", "seed", "solved", "start", "converge step", "converge B", "solved, uncovered")


def supervised(name: str, r: Run) -> Run:
    # beside the checkpoint the rl run started from, that checkpoint unchanged since
    ck = Path(r["config"]["init"])
    h = hashlib.sha256(ck.read_bytes()).hexdigest()
    if h != r["init"]["sha256"]:
        raise ValueError(f"{name}: {ck} has sha256 {h}, the run {r['init']['sha256']}")
    s: Run = json.loads((ck.parent / "run.json").read_text(encoding="utf-8"))
    if s.get("clean") is not True or s.get("stopped") != "max_iters":
        raise ValueError(f"{name}: its supervised run is unfinished or not from a clean tree")
    return s


def measures(r: Run) -> Run:
    # at the last eval and at step 0, on one set of rl-test theorems
    ev = r["evals"]
    if ev[0]["step"] != 0:
        raise ValueError(f"first eval at step {ev[0]['step']}, not 0")
    last, zero = figures.tests(ev[-1], "rl-test"), figures.tests(ev[0], "rl-test")
    if len(last) < RL_TEST_MIN:
        raise ValueError(f"{len(last)} rl-test theorems evaluated, the contract asks {RL_TEST_MIN}")
    if set(zero) != set(last):
        raise ValueError("other rl-test theorems at step 0 than at the last eval")
    n = [sum(figures.solved(v) for v in figures.tests(e, "rl-train").values()) for e in ev]
    at = next(e for e, k in zip(ev, n, strict=True) if k >= n[-1])
    # without the theorems a rewarded rollout covered, none when it covered every one
    keep = set(last) - set(r["covered"])
    return {
        "solved": sum(figures.solved(v) for v in last.values()) / len(last),
        "start": sum(v["c"] > 0 for v in zero.values()) / len(zero),
        "converge": {"step": at["step"], "B": at["B"]} if n[-1] else None,
        "uncovered": sum(figures.solved(last[k]) for k in keep) / len(keep) if keep else None,
    }


def interval(xs: Sequence[float]) -> Run:
    # mean plus or minus t s over root n; no interval from one seed
    m = mean(xs)
    if len(xs) == 1:
        return {"mean": m, "low": None, "high": None}
    if len(xs) - 1 > len(T):
        raise ValueError(f"{len(xs)} seeds, the t table ends at {len(T) + 1}")
    w = T[len(xs) - 2] * stdev(xs) / math.sqrt(len(xs))
    return {"mean": m, "low": m - w, "high": m + w}


def h2(
    root: Path, peak: float | None = None, init: str | None = None, recipe: Run | None = None
) -> Run:
    # peak, init and recipe: the sweep's, every fine-tune's ft_peak, init sha256 and recipe when
    # given
    runs, skipped = figures.load(root)
    rows: dict[tuple[str, str, int], Run] = {}
    sizes: set[int] = set()
    peaks: set[float | None] = set()
    sums: dict[str, set[str]] = {}
    augs: dict[str, Run] = {}
    inits: set[str] = set()
    # the supervised runs' commits, training and validation digests
    commits: set[str] = set()
    trains: set[str] = set()
    vals: set[str] = set()
    cfgs: dict[str, tuple[Run, Run]] = {}
    for name, r in runs:
        c = r["config"]
        if c["max_steps"] == 0:
            skipped.append(name)
            continue
        if c.get("mode", "rl") != "rl":
            raise ValueError(f"{name}: mode {c['mode']}, not an rl run")
        s = supervised(name, r)
        a = s["config"].get("arm", "")
        if not a:
            skipped.append(name)
            continue
        if a not in ARMS:
            raise ValueError(f"{name}: arm {a}, not one of {', '.join(ARMS)}")
        f, want = s["config"]["aug_file"], FILES.get(a, "")
        if f != want:
            no = "no augmentation"
            raise ValueError(f"{name}: arm {a} on {f or no}, not {want or no}")
        if r["seed"] != s["seed"]:
            raise ValueError(f"{name}: seed {r['seed']}, its supervised run's {s['seed']}")
        if s.get("init") is None:
            raise ValueError(f"{name}: its supervised run is not fine-tuned")
        fp = s["config"].get("ft_peak")
        if peak is not None and fp != peak:
            raise ValueError(f"{name}: its supervised run at ft_peak {fp}, the sweep's {peak}")
        if recipe is not None:
            sweep.tied(name, s, recipe)
        peaks.add(fp)
        # the base run behind it, its checkpoint unchanged since, clean, its whole schedule
        bk = Path(s["config"]["init"])
        h, rec = hashlib.sha256(bk.read_bytes()).hexdigest(), s["init"]["sha256"]
        if h != rec:
            raise ValueError(f"{name}: base checkpoint {bk} has sha256 {h}, the fine-tune {rec}")
        p = bk.parent / "run.json"
        # the run file of that checkpoint
        bs = sweep.left(name, bk, rec)
        if init is not None and rec != init:
            raise ValueError(f"{name}: its supervised run from init {rec}, the sweep's {init}")
        ep, top = bs["epochs"], bs["config"]["max_epochs"]
        ld, mx = bs["config"]["lr_decay_iters"], bs["config"]["max_iters"]
        if bs.get("clean") is not True:
            raise ValueError(f"{name}: its base run {p} is not from a clean tree")
        if bs["stopped"] != "max_iters":
            raise ValueError(f"{name}: its base run {p} did not finish at max_iters")
        if ep < top:
            raise ValueError(f"{name}: its base run {p} has {ep} epochs, max_epochs {top}")
        if ld != mx:
            raise ValueError(f"{name}: its base run {p} has lr_decay_iters {ld}, max_iters {mx}")
        inits.add(s["init"]["sha256"])
        commits.add(s["commit"])
        trains.add(s["data"]["train"]["sha256"])
        vals.add(s["data"]["val"]["sha256"])
        got, want = (s["config"]["aug_share"], s["config"]["aug_passes"]), (AUG_SHARE, AUG_PASSES)
        if got != want:
            raise ValueError(f"{name}: share and passes {got}, the contract's {want}")
        x = s["data"]["aug"] if f else NONE
        # one rl and one supervised config per rung, but seed, output, init, arm and augmentation
        same = (
            {k: v for k, v in c.items() if k not in FREE},
            {k: v for k, v in s["config"].items() if k not in FREE},
        )
        if cfgs.setdefault(c["bucket"], same) != same:
            raise ValueError(f"{name}: other config than its rung's")
        if f:
            sizes.add(x["rows"])
            sums.setdefault(a, set()).add(x["sha256"])
            augs.setdefault(a, x)
        k = (c["bucket"], a, s["seed"])
        if k in rows:
            raise ValueError(f"{name}: a second run of bucket {k[0]}, arm {k[1]}, seed {k[2]}")
        keep = {"seed": s["seed"], **{v: x[v] for v in ("rows", "tokens", "sha256")}}
        rows[k] = {**keep, **measures(r)}
    if len(inits) > 1:
        raise ValueError(f"supervised runs from {len(inits)} init checkpoints")
    if len(peaks) > 1:
        raise ValueError(f"supervised runs at {len(peaks)} ft_peaks")
    # only the augmentation differs
    for what, xs in (("commits", commits), ("training files", trains), ("validation files", vals)):
        if len(xs) > 1:
            raise ValueError(f"supervised runs from {len(xs)} {what}: {', '.join(sorted(xs))}")
    if len(sizes) > 1:
        raise ValueError(f"augmentations of unequal size: {sorted(sizes)} rows")
    for a, ds in sums.items():
        if len(ds) > 1:
            raise ValueError(f"arm {a}: {len(ds)} augmentation digests")
    ds = [d for x in sums.values() for d in x]
    if len(set(ds)) < len(ds):
        raise ValueError("two arms on one augmentation")
    # each arm's augmentation in the current card
    cards = sft.card(sft.CARD)
    for x in augs.values():
        sft.carded(Path(x["path"]), x["rows"], x["sha256"], cards)
    out: list[Run] = []
    for b in sorted({k[0] for k in rows}):
        for a in ARMS:
            g = [rows[k] for k in sorted(rows) if k[:2] == (b, a)]
            if not g:
                continue
            cs = [x["converge"] for x in g]
            us = [x["uncovered"] for x in g]
            # none unless the seeds are the contract's
            ok = sorted(x["seed"] for x in g) == list(range(SEEDS))
            out.append(
                {
                    "bucket": b,
                    "arm": a,
                    "seeds": len(g),
                    "required": SEEDS,
                    "rows": g[0]["rows"],
                    "tokens": g[0]["tokens"],
                    "sha256": g[0]["sha256"],
                    "solved": interval([x["solved"] for x in g]) if ok else None,
                    "start": interval([x["start"] for x in g]) if ok else None,
                    # unmeasured unless every seed converged
                    "converge": interval([x["B"] for x in cs if x])
                    if ok and None not in cs
                    else None,
                    # unmeasured unless every seed left one uncovered
                    "uncovered": interval([u for u in us if u is not None])
                    if ok and None not in us
                    else None,
                    "runs": g,
                }
            )
    return {"skipped": sorted(skipped), "h2": out}


def cell(x: Run | None, digits: int) -> str:
    if x is None:
        return "not measured"
    m = f"{x['mean']:.{digits}f}"
    return m if x["low"] is None else f"{m} [{x['low']:.{digits}f}, {x['high']:.{digits}f}]"


def md(f: Run) -> str:
    out: list[str] = []
    for b in dict.fromkeys(x["bucket"] for x in f["h2"]):
        xs = [x for x in f["h2"] if x["bucket"] == b]
        out += [f"## {b}", "", "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        for x in xs:
            out.append(
                f"| {x['arm']} | {x['seeds']} of {x['required']} | {x['rows']} | {x['tokens']} | "
                f"{cell(x['solved'], 3)} | {cell(x['start'], 3)} | {cell(x['converge'], 0)} | "
                f"{cell(x['uncovered'], 3)} |"
            )
        out += ["", "| " + " | ".join(PER) + " |", "|" + "---|" * len(PER)]
        for x in xs:
            for r in x["runs"]:
                cv, u = r["converge"], r["uncovered"]
                at = ("missing", "missing") if cv is None else (cv["step"], cv["B"])
                out.append(
                    f"| {x['arm']} | {r['seed']} | {r['solved']:.3f} | {r['start']:.3f} | "
                    f"{at[0]} | {at[1]} | {'missing' if u is None else f'{u:.3f}'} |"
                )
        out.append("")
    if f["skipped"]:
        out += ["skipped: " + ", ".join(f["skipped"]), ""]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.h2")
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--ft_sweep", type=Path, required=True, help="the peak sweep's ft.json")
    args = a.parse_args(argv)
    f = h2(args.runs, *sweep.peak(args.ft_sweep))
    files = {"h2.md": md(f), "h2.json": json.dumps(f, indent=2) + "\n"}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
