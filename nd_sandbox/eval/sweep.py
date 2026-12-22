"""the learning-rate sweep, from the run files of the rl driver: runs of one config but for the
learning rate and output directory, from one checkpoint, on n2 at seed 0 for the steps of
configs/lr_sweep.py, evaluated on the prompted rl-train theorems alone; per
run the rl-train theorems solved at each eval and at the last, and p, the mean accepted fraction at
the last; the chosen rate solves the most at the last eval, ties to the larger p, then to the
smaller rate, none unless the rates run are exactly RATES and it solves more than at step 0; or
the fine-tune peak sweep, from the supervised run files of configs/ft_sweep.py at the contract's
share and passes, on one system: per peak of PEAKS the mean over the contract's seeds of the mean
of the last validation loss and the generator arm's held-out validation loss, each over its value
at iter 0; the chosen peak has
the lowest, ties to the smaller, none unless every peak ran at every seed, beside it the recipe,
the runs' config but what a fine-tune may change, their training and validation files, commit and
system, a fine-tune at another commit tied only where nothing it runs changed since, its choice
file read back only while a sweep of its directory gives it again

python -m nd_sandbox.eval.sweep <runs dir> --out=<dir>
python -m nd_sandbox.eval.sweep <runs dir> --ft --out=<dir>"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from nd_sandbox.data.augment import FILES, GEN_VAL
from nd_sandbox.eval.contract import AUG_PASSES, AUG_SHARE, SEEDS
from nd_sandbox.eval.figures import Run, load, solved, tests
from nd_sandbox.model import sft
from nd_sandbox.rl.grpo import SYSTEM

RATES = (3e-6, 1e-5, 3e-5, 1e-4)
CONFIG = Path("configs/lr_sweep.py")
# what a run may change
FREE = ("learning_rate", "out_dir")
# a fine-tune's peak lr as a multiple of its init run's
PEAKS = (0.1, 0.5, 1.0, 2.0)
# what a fine-tune of the peak sweep may change, its learning_rate checked against its peak
FT_FREE = ("ft_peak", "seed", "out_dir", "learning_rate")
# what an h2 or h3 fine-tune may change from the sweep's recipe: those, its arm and files, the
# steps they set and a none arm's rows
RECIPE = (
    *FT_FREE,
    "arm",
    "aug_file",
    "aug_val_file",
    "max_iters",
    "lr_decay_iters",
    "warmup_iters",
    "none_rows",
)
# what a fine-tune runs: sft, what it imports and its config file
CODE = (
    "nd_sandbox/bounds.py",
    "nd_sandbox/logic/",
    "nd_sandbox/data/",
    "nd_sandbox/model/",
    "configs/sft_m.py",
)
FT_COLUMNS = ("peak", "seed", "steps", "val at 0", "val", "aug_val at 0", "aug_val", "loss")
FT_PEAK = ("peak", "seeds", "mean loss", "chosen")
COLUMNS = (
    "rate",
    "seed",
    "steps",
    "B",
    "rl-train theorems",
    "solved at each eval",
    "solved",
    "p",
    "chosen",
)


def sweep(root: Path) -> Run:
    ns: dict[str, Any] = {}
    exec(CONFIG.read_text(encoding="utf-8"), ns)
    steps = ns["max_steps"]
    runs, skipped = load(root)
    rows: list[Run] = []
    for name, r in runs:
        c = r["config"]
        if c["eval_split"] != "rl-train":
            raise ValueError(f"{name}: eval_split {c['eval_split']!r}, the sweep is on 'rl-train'")
        # against the first run
        n0, r0 = runs[0]
        c0 = r0["config"]
        for k in dict.fromkeys([*c0, *c]):
            if k not in FREE and c0.get(k) != c.get(k):
                raise ValueError(f"{name}: {k} {c.get(k)!r}, {n0} has {c0.get(k)!r}")
        # the sweep's own settings
        if c["bucket"] != "n2":
            raise ValueError(f"{name}: bucket {c['bucket']!r}, the sweep is on 'n2'")
        if c["seed"] != 0:
            raise ValueError(f"{name}: seed {c['seed']}, the sweep is at seed 0")
        if c["max_steps"] != steps:
            raise ValueError(f"{name}: max_steps {c['max_steps']}, {CONFIG.as_posix()} has {steps}")
        h, h0 = r["init"]["sha256"], r0["init"]["sha256"]
        if h != h0:
            raise ValueError(f"{name}: init sha256 {h}, {n0} has {h0}")
        x = c["learning_rate"]
        if any(y["rate"] == x for y in rows):
            raise ValueError(f"{name}: a second run at learning rate {x}")
        last = tests(r["evals"][-1], "rl-train")
        at = [
            [e["step"], sum(solved(v) for v in tests(e, "rl-train").values())] for e in r["evals"]
        ]
        rows.append(
            {
                "rate": x,
                "seed": r["seed"],
                "steps": c["max_steps"],
                "B": r["B"],
                "theorems": len(last),
                "evals": at,
                "solved": at[-1][1],
                "p": sum(v["c"] / v["n"] for v in last.values()) / len(last),
            }
        )
    rows.sort(key=lambda y: y["rate"])
    chosen = None
    if [y["rate"] for y in rows] == list(RATES):
        # most solved, then larger p, then smaller rate
        best = max(rows, key=lambda y: (y["solved"], y["p"], -y["rate"]))
        # only if it solves more than at step 0
        chosen = best["rate"] if best["solved"] > best["evals"][0][1] else None
    return {"skipped": skipped, "runs": rows, "chosen": chosen}


def md(f: Run) -> str:
    out = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for y in f["runs"]:
        cells = (
            str(y["rate"]),
            str(y["seed"]),
            str(y["steps"]),
            str(y["B"]),
            str(y["theorems"]),
            ", ".join(f"{s}: {n}" for s, n in y["evals"]),
            str(y["solved"]),
            f"{y['p']:.4f}",
            "yes" if y["rate"] == f["chosen"] else "",
        )
        out.append("| " + " | ".join(cells) + " |")
    want = ", ".join(map(str, RATES))
    if f["chosen"] is not None:
        note = f"chosen: {f['chosen']}, of {want}"
    elif [y["rate"] for y in f["runs"]] == list(RATES):
        note = "no rate chosen: no run solves more at its last eval than at step 0"
    else:
        got = ", ".join(str(y["rate"]) for y in f["runs"]) or "none"
        note = f"no rate chosen: the rates run are {got}, the sweep asks {want}"
    return "\n".join([*out, "", note, ""])


def ft(root: Path) -> Run:
    # every supervised run file under root, by relative path, with its sha256; rl run files
    # skipped
    if not root.is_dir():
        raise ValueError(f"{root}: not a directory")
    cards = sft.card(sft.CARD)
    runs: list[tuple[str, Run]] = []
    skipped: list[str] = []
    sums: dict[str, str] = {}
    for p in sorted(root.rglob("run.json"), key=lambda p: p.relative_to(root).as_posix()):
        name = p.parent.relative_to(root).as_posix()
        raw = p.read_bytes()
        r = json.loads(raw)
        if "first" in r:
            skipped.append(name)
            continue
        runs.append((name, r))
        sums[p.as_posix()] = hashlib.sha256(raw).hexdigest()
    rows: list[Run] = []
    commits: set[str] = set()
    for name, r in runs:
        c = r["config"]
        if r.get("clean") is not True or r.get("stopped") != "max_iters":
            raise ValueError(f"{name}: unfinished or not from a clean tree")
        commits.add(r["commit"])
        if r["init"] is None:
            raise ValueError(f"{name}: not a fine-tune")
        # against the first run
        n0, r0 = runs[0]
        c0 = r0["config"]
        for k in dict.fromkeys([*c0, *c]):
            if k not in FT_FREE and c0.get(k) != c.get(k):
                raise ValueError(f"{name}: {k} {c.get(k)!r}, {n0} has {c0.get(k)!r}")
        got = (c.get("arm"), c.get("aug_file"), c.get("aug_val_file"))
        if got != ("gen", FILES["gen"], GEN_VAL):
            raise ValueError(f"{name}: arm, file and validation file {got}, not the generator's")
        h, h0 = r["init"]["sha256"], r0["init"]["sha256"]
        if h != h0:
            raise ValueError(f"{name}: init sha256 {h}, {n0} has {h0}")
        # one system for every peak and seed
        for y in SYSTEM:
            if r.get(y) != r0.get(y):
                raise ValueError(f"{name}: {y} {r.get(y)}, {n0} has {r0.get(y)}")
        ds = {k: v["sha256"] for k, v in r["data"].items()}
        if ds != {k: v["sha256"] for k, v in r0["data"].items()}:
            raise ValueError(f"{name}: other data than {n0}")
        if not {"train", "val"} <= ds.keys():
            raise ValueError(f"{name}: no training or validation file recorded")
        for v in r["data"].values():
            sft.carded(Path(v["path"]), v["rows"], v["sha256"], cards)
        got, want = (c.get("aug_share"), c.get("aug_passes")), (AUG_SHARE, AUG_PASSES)
        if got != want:
            raise ValueError(f"{name}: share and passes {got}, the contract's {want}")
        # the peak against the base run file beside the init, that checkpoint's
        b = left(name, Path(c["init"]), h)
        x, s, lr = c["ft_peak"], c["seed"], b["config"]["learning_rate"]
        if c["learning_rate"] != x * lr:
            raise ValueError(f"{name}: learning_rate {c['learning_rate']}, not {x} times {lr}")
        if x not in PEAKS or s not in range(SEEDS):
            raise ValueError(
                f"{name}: peak {x}, seed {s}, not of {PEAKS} at seeds 0 to {SEEDS - 1}"
            )
        if any((y["peak"], y["seed"]) == (x, s) for y in rows):
            raise ValueError(f"{name}: a second run at peak {x}, seed {s}")
        e0, e = r["evals"][0], r["evals"][-1]
        if e0["iter"] != 0:
            raise ValueError(f"{name}: first eval at iter {e0['iter']}, not 0")
        rows.append(
            {
                "peak": x,
                "seed": s,
                "steps": c["max_iters"],
                "val0": e0["val"],
                "val": e["val"],
                "aug_val0": e0["aug_val"],
                "aug_val": e["aug_val"],
                # the mean of the two losses, each over its start, so neither scale dominates
                "loss": (e["val"] / e0["val"] + e["aug_val"] / e0["aug_val"]) / 2,
            }
        )
    if len(commits) > 1:
        raise ValueError(f"run files from {len(commits)} commits: {', '.join(sorted(commits))}")
    rows.sort(key=lambda y: (y["peak"], y["seed"]))
    # a mean only over every seed
    peaks: list[Run] = []
    for x in PEAKS:
        g = [y["loss"] for y in rows if y["peak"] == x]
        peaks.append({"peak": x, "seeds": len(g), "mean": mean(g) if len(g) == SEEDS else None})
    chosen = None
    if all(y["mean"] is not None for y in peaks):
        # the lowest, then the smaller peak
        chosen = min(peaks, key=lambda y: (y["mean"], y["peak"]))["peak"]
    h0 = runs[0][1]["init"]["sha256"] if runs else None
    # the first run's config but RECIPE, its files, commit and system, every run's by the checks
    # above
    recipe = None
    if runs:
        r0 = runs[0][1]
        recipe = {"config": {k: v for k, v in r0["config"].items() if k not in RECIPE}}
        recipe |= {k: r0["data"][k]["sha256"] for k in ("train", "val")}
        recipe |= {"commit": r0["commit"], "system": {y: r0.get(y) for y in SYSTEM}}
    return {
        "root": root.as_posix(),
        "skipped": skipped,
        "runs": rows,
        "peaks": peaks,
        "chosen": chosen,
        "init_sha256": h0,
        "recipe": recipe,
        "sha256": sums,
    }


def ft_md(f: Run) -> str:
    out = ["| " + " | ".join(FT_COLUMNS) + " |", "|" + "---|" * len(FT_COLUMNS)]
    out += [
        f"| {y['peak']} | {y['seed']} | {y['steps']} | {y['val0']:.4f} | {y['val']:.4f} | "
        f"{y['aug_val0']:.4f} | {y['aug_val']:.4f} | {y['loss']:.4f} |"
        for y in f["runs"]
    ]
    out += ["", "| " + " | ".join(FT_PEAK) + " |", "|" + "---|" * len(FT_PEAK)]
    for y in f["peaks"]:
        m = "not measured" if y["mean"] is None else f"{y['mean']:.4f}"
        mark = "yes" if y["peak"] == f["chosen"] else ""
        out.append(f"| {y['peak']} | {y['seeds']} of {SEEDS} | {m} | {mark} |")
    want = ", ".join(map(str, PEAKS))
    if f["chosen"] is not None:
        note = f"chosen: {f['chosen']}, of {want}"
        if f["chosen"] in (PEAKS[0], PEAKS[-1]):
            note += ", at the grid's edge"
    else:
        note = f"no peak chosen: the sweep asks every peak of {want} at seeds 0 to {SEEDS - 1}"
    return "\n".join([*out, "", note, ""])


def left(name: str, ck: Path, h: str) -> Run:
    # the run file beside ck, which left the checkpoint of sha256 h: by its checkpoint_sha256, or
    # from before that key by the checkpoint's own iter, best loss and config
    p = ck.parent / "run.json"
    b: Run = json.loads(p.read_text(encoding="utf-8"))
    if "checkpoint_sha256" in b:
        if b["checkpoint_sha256"] != h:
            raise ValueError(
                f"{name}: its base run {p} left checkpoint sha256 {b['checkpoint_sha256']}, the "
                f"fine-tune {h}"
            )
        return b
    got = hashlib.sha256(ck.read_bytes()).hexdigest()
    if got != h:
        raise ValueError(f"{name}: {ck} has sha256 {got}, the fine-tune {h}")
    k = torch.load(ck, map_location="cpu")
    if (k["iter_num"], k["best_val_loss"], k["config"]) != (
        b["best_iter"],
        b["best_val_loss"],
        b["config"],
    ):
        raise ValueError(f"{name}: {ck} not the best eval and config of its base run {p}")
    return b


def tied(name: str, s: Run, recipe: Run) -> None:
    # a fine-tune of the sweep's recipe: its config but RECIPE, its training and validation files,
    # its system, and at another commit than the sweep's only with no file of CODE changed
    c, want = {k: v for k, v in s["config"].items() if k not in RECIPE}, recipe["config"]
    ks = sorted(k for k in c.keys() | want.keys() if c.get(k) != want.get(k))
    ks += [k for k in ("train", "val") if s["data"][k]["sha256"] != recipe[k]]
    ks += [y for y in SYSTEM if s.get(y) != recipe["system"][y]]
    if s["commit"] != recipe["commit"]:
        ks += [
            f
            for f in sft.git("diff", "--name-only", recipe["commit"], s["commit"]).split()
            if f.startswith(CODE)
        ]
    if ks:
        raise ValueError(f"{name}: of other recipe than the peak sweep's: {', '.join(ks)}")


def peak(path: Path) -> tuple[float, str, Run]:
    # a choice file's peak, init and recipe, its run files unchanged since and the sweep over them
    # its own
    f = json.loads(path.read_text(encoding="utf-8"))
    if not f["sha256"]:
        raise ValueError(f"{path}: no run files")
    for p, h in f["sha256"].items():
        q = Path(p)
        got = hashlib.sha256(q.read_bytes()).hexdigest() if q.is_file() else None
        if got != h:
            raise ValueError(f"{path}: {p} has sha256 {got}, the choice {h}")
    if ft(Path(f["root"])) != f:
        raise ValueError(f"{path}: not the sweep of {f['root']}")
    if f["chosen"] is None:
        raise ValueError(f"{path}: no peak chosen")
    return f["chosen"], f["init_sha256"], f["recipe"]


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.sweep")
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--ft", action="store_true", help="the fine-tune peak sweep")
    args = a.parse_args(argv)
    if args.ft:
        f = ft(args.runs)
        files = {"ft.md": ft_md(f), "ft.json": json.dumps(f, indent=2) + "\n"}
    else:
        f = sweep(args.runs)
        files = {"sweep.md": md(f), "sweep.json": json.dumps(f, indent=2) + "\n"}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
