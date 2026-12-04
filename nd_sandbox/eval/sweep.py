"""the learning-rate sweep, from the run files of the rl driver: runs of one config but for the
learning rate and output directory, from one checkpoint, on n2 at seed 0 for the steps of
configs/lr_sweep.py, evaluated on the prompted rl-train theorems alone; per
run the rl-train theorems solved at each eval and at the last, and p, the mean accepted fraction at
the last; the chosen rate solves the most at the last eval, ties to the larger p, then to the
smaller rate, none unless the rates run are exactly RATES and it solves more than at step 0

python -m nd_sandbox.eval.sweep <runs dir> --out=<dir>"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nd_sandbox.eval.figures import Run, load, solved, tests

RATES = (3e-6, 1e-5, 3e-5, 1e-4)
CONFIG = Path("configs/lr_sweep.py")
# what a run may change
FREE = ("learning_rate", "out_dir")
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


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.sweep")
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args(argv)
    f = sweep(args.runs)
    files = {"sweep.md": md(f), "sweep.json": json.dumps(f, indent=2) + "\n"}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
