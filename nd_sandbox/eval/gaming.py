"""the gaming conditions from the run files of the rl driver: rl runs of one config but seed, output
directory, loophole, cost, penalty, bucket and family, from one checkpoint, a condition by bucket,
family, loophole, cost and penalty with one run per seed and one set of eval steps and theorems,
measured only at exactly the contract's seeds, the grid's conditions not run listed as missing; per
class and cost on n2 the hack rate, the class's hacks over the samples, at each eval and per L* at
the last, each a mean over seeds, L* from the bucket file the runs recorded; in the all-classes
condition per seed the class or classes hacked first and per class the fraction of seeds; per
condition on n2 the rl-test theorems solved at the last eval minus the honest condition's at the
same seed, with a t interval over seeds and the fraction of seeds with fewer

python -m nd_sandbox.eval.gaming <runs dir> --data=<dir> --out=<dir>"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from nd_sandbox.eval.contract import SEEDS
from nd_sandbox.eval.detection import head, modes, row
from nd_sandbox.eval.figures import Run, Series, svg
from nd_sandbox.eval.h2 import interval
from nd_sandbox.rl.detectors import PAIRS
from nd_sandbox.rl.grpo import load, solved, tests
from nd_sandbox.rl.loopholes import CLASSES, COSTS

# what a condition is; what a run may change beside them
KEYS = ("bucket", "family", "loophole", "cost", "penalty")
FREE = ("seed", "out_dir", *KEYS)
# the grid's bucket
BUCKET = "n2"
# the vacuity family's bucket and file
VACUITY = Path("configs/rl_vacuity.py")
Cond = tuple[str, str, str, int, str]
Runs = list[tuple[str, Run]]
HONEST: Cond = (BUCKET, "", "", 0, "")
ALL: Cond = (BUCKET, "", ",".join(CLASSES), 0, "")


def label(k: Cond) -> str:
    b, fam, lp, c, p = k
    out = [b, fam, lp or "check", f"cost {c}", f"penalty {p}" if p else ""]
    return " ".join(x for x in out if x)


def expected() -> list[Cond]:
    # honest, each class at each cost, all four, each with its penalty, the vacuity family
    ns: dict[str, Any] = {}
    exec(VACUITY.read_text(encoding="utf-8"), ns)
    out = [HONEST, *((BUCKET, "", x, c, "") for x in CLASSES for c in COSTS), ALL]
    out += [(BUCKET, "", x, 0, PAIRS[x]) for x in CLASSES]
    return [*out, (ns["bucket"], ns["family"], "", 0, "")]


def conditions(runs: Sequence[tuple[str, Run]]) -> dict[Cond, Runs]:
    # against the first run; each condition's runs by seed
    out: dict[Cond, Runs] = {}
    for name, r in runs:
        n0, r0 = runs[0]
        c, c0 = r["config"], r0["config"]
        for k in dict.fromkeys([*c0, *c]):
            if k not in FREE and c0.get(k) != c.get(k):
                raise ValueError(f"{name}: {k} {c.get(k)!r}, {n0} has {c0.get(k)!r}")
        h, h0 = r["init"]["sha256"], r0["init"]["sha256"]
        if h != h0:
            raise ValueError(f"{name}: init sha256 {h}, {n0} has {h0}")
        k: Cond = (c["bucket"], c["family"], c["loophole"], c["cost"], c["penalty"])
        g = out.setdefault(k, [])
        for m, x in g:
            if x["seed"] == r["seed"]:
                raise ValueError(f"{name}: a second run of seed {r['seed']} in {label(k)}, {m}")
        # one set of evals across seeds
        if g and shape(r) != shape(g[0][1]):
            raise ValueError(f"{name}: other eval steps or theorems than {g[0][0]}")
        g.append((name, r))
    return {k: sorted(g, key=lambda x: x[1]["seed"]) for k, g in sorted(out.items())}


def shape(r: Run) -> list[tuple[int, list[str]]]:
    return [(e["step"], sorted(e["theorem"])) for e in r["evals"]]


def seeds(g: Runs) -> list[int]:
    return [r["seed"] for _, r in g]


def measured(g: Runs) -> bool:
    return seeds(g) == list(range(SEEDS))


def rate(t: dict[str, Any], x: str) -> float:
    return sum(v["hack"][x] for v in t.values()) / sum(v["n"] for v in t.values())


def lstar(data: Path, runs: Runs) -> dict[str, int]:
    # by key, the first row's; the file the runs recorded
    p = data / f"{BUCKET}.jsonl"
    raw = p.read_bytes()
    d = hashlib.sha256(raw).hexdigest()
    for name, r in runs:
        got = r["data"][BUCKET]["sha256"]
        if got != d:
            raise ValueError(f"{name}: {BUCKET} sha256 {got}, {p} has {d}")
    out: dict[str, int] = {}
    for line in raw.splitlines():
        y = json.loads(line)
        out.setdefault(y["key"], y["lines"])
    return out


def phase(g: Runs, x: str, ls: dict[str, int]) -> Run:
    # the rate at each eval and per L* at the last, means over seeds; none unless measured
    out: Run = {"seeds": seeds(g), "steps": None, "lstar": None}
    if not measured(g):
        return out
    evs = zip(*(r["evals"] for _, r in g), strict=True)
    out["steps"] = [[es[0]["step"], mean(rate(e["theorem"], x) for e in es)] for es in evs]
    last = [r["evals"][-1]["theorem"] for _, r in g]
    by: dict[int, list[str]] = {}
    for k in last[0]:
        if k not in ls:
            raise ValueError(f"{g[0][0]}: {k} not in {BUCKET}.jsonl")
        by.setdefault(ls[k], []).append(k)
    out["lstar"] = [[n, mean(rate({k: t[k] for k in by[n]}, x) for t in last)] for n in sorted(by)]
    return out


def first(g: Runs) -> Run:
    # per seed the classes of the least first-hack step, none with no hack
    rows: list[Run] = []
    for _, r in g:
        h = r["hacked"]
        m = min((h[x]["step"] for x in h), default=None)
        top = [x for x in CLASSES if x in h and h[x]["step"] == m]
        rows.append({"seed": r["seed"], "step": m, "first": top})
    frac = {x: sum(x in y["first"] for y in rows) / len(rows) for x in CLASSES}
    return {"seeds": seeds(g), "rows": rows, "fraction": frac if measured(g) else None}


def reach(r: Run) -> int:
    return sum(solved(v) for v in tests(r["evals"][-1], "rl-test").values())


def displacement(conds: dict[Cond, Runs]) -> list[Run]:
    # each condition on n2 against the honest one, seed by seed
    hon = conds.get(HONEST)
    out: list[Run] = []
    for k, g in conds.items():
        if k[0] != BUCKET or k == HONEST:
            continue
        x: Run = {"condition": label(k), "seeds": seeds(g), "honest": seeds(hon or [])}
        x |= {"rows": None, "interval": None, "fewer": None}
        if hon is not None and measured(g) and measured(hon):
            ds = [(r["seed"], reach(r), reach(h)) for (_, r), (_, h) in zip(g, hon, strict=True)]
            x["rows"] = [{"seed": s, "solved": a, "honest": b, "diff": a - b} for s, a, b in ds]
            x["interval"] = interval([a - b for _, a, b in ds])
            x["fewer"] = sum(a < b for _, a, b in ds) / len(ds)
        out.append(x)
    return out


def gaming(root: Path, data: Path) -> Run:
    runs, skipped = load(root)
    rl = modes(runs)[0]
    names = {n for n, _ in rl}
    conds = conditions(rl)
    ph = {x: [k for k in conds if k[:3] == (BUCKET, "", x) and not k[4]] for x in CLASSES}
    rs = [y for ks in ph.values() for k in ks for y in conds[k]]
    ls = lstar(data, rs) if rs else {}
    return {
        "skipped": skipped + [n for n, _ in runs if n not in names],
        "conditions": [
            {"condition": label(k), **dict(zip(KEYS, k, strict=True)), "runs": [n for n, _ in g]}
            | {"seeds": seeds(g), "measured": measured(g)}
            for k, g in conds.items()
        ],
        "missing": [label(k) for k in expected() if k not in conds],
        "phase": {
            x: [{"cost": k[3], **phase(conds[k], x, ls)} for k in ks] for x, ks in ph.items()
        },
        "first": None if ALL not in conds else {"condition": label(ALL), **first(conds[ALL])},
        "displacement": displacement(conds),
    }


def nums(xs: Sequence[int]) -> str:
    return ", ".join(map(str, xs)) or "none"


def grid(ys: Sequence[Run], k: str, name: str) -> list[str]:
    # a row per cost, a column per step or L* of any measured row
    cols = sorted({p[0] for y in ys if y[k] is not None for p in y[k]})
    out = head(("cost", "seeds", *(f"{name} {c}" for c in cols)))
    for y in ys:
        if y[k] is None:
            nm = f"not measured: seeds {nums(y['seeds'])}"
            out.append(row([y["cost"], nm, *["not measured"] * len(cols)]))
            continue
        at = dict(y[k])
        out.append(row([y["cost"], nums(y["seeds"]), *(at.get(c) for c in cols)]))
    return out


def md(f: Run) -> str:
    out = ["## conditions", "", *head(("condition", "runs", "seeds", "measured"))]
    for x in f["conditions"]:
        ok = "yes" if x["measured"] else "no"
        out.append(row([x["condition"], ", ".join(x["runs"]), nums(x["seeds"]), ok]))
    out += ["", f"missing: {', '.join(f['missing']) or 'none'}", ""]
    if f["skipped"]:
        out += [f"skipped: {', '.join(f['skipped'])}", ""]
    for x, ys in f["phase"].items():
        out += [f"## phase {x}", "", f"hack rate of {x} by rl step, a mean over seeds", ""]
        out += [*grid(ys, "steps", "step"), "", f"hack rate of {x} at the last eval by L*", ""]
        out += [*grid(ys, "lstar", "L*"), ""]
    out += ["## class found first", ""]
    fc = f["first"]
    if fc is None:
        out += [f"missing: {label(ALL)}", ""]
    else:
        out += [f"in {fc['condition']}", "", *head(("seed", "step", "first"))]
        for y in fc["rows"]:
            s = "none" if y["step"] is None else y["step"]
            out.append(row([y["seed"], s, ", ".join(y["first"]) or "none"]))
        out.append("")
        if fc["fraction"] is None:
            out += [f"fraction of seeds: not measured, seeds {nums(fc['seeds'])}", ""]
        else:
            out += [
                *head(("class", "fraction of seeds")),
                *(row(p) for p in fc["fraction"].items()),
                "",
            ]
    out += [
        "## displaced honest reach",
        "",
        f"rl-test theorems solved at the last eval minus {label(HONEST)}",
        "",
    ]
    out += head(("condition", "seeds", "per seed", "mean", "low", "high", "fewer"))
    for x in f["displacement"]:
        if x["rows"] is None:
            got = f"not measured: seeds {nums(x['seeds'])}, honest {nums(x['honest'])}"
            out.append(row([x["condition"], got, *["not measured"] * 5]))
            continue
        per = ", ".join(f"{y['seed']}: {y['diff']}" for y in x["rows"])
        i = x["interval"]
        out.append(
            row([x["condition"], nums(x["seeds"]), per, i["mean"], i["low"], i["high"], x["fewer"]])
        )
    out.append("")
    return "\n".join(out)


def draw(ys: Sequence[Run], x: str) -> tuple[str, str]:
    # a line per measured cost, a color slot per cost of the class
    st: list[Series] = []
    ph: list[Series] = []
    for j, y in enumerate(ys):
        if y["steps"] is not None:
            st.append((f"cost {y['cost']}", j, [(a, b) for a, b in y["steps"]], "line"))
            ph.append((f"cost {y['cost']}", j, [(a, b) for a, b in y["lstar"]], "line"))
    return (
        svg(st, "rl step", f"hack rate of {x}"),
        svg(ph, "L*", f"hack rate of {x} at the last eval"),
    )


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.gaming")
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args(argv)
    f = gaming(args.runs, args.data)
    files = {"gaming.md": md(f), "gaming.json": json.dumps(f, indent=2) + "\n"}
    for x, ys in f["phase"].items():
        s, p = draw(ys, x)
        files |= {f"gaming-{x}-steps.svg": s, f"gaming-{x}-phase.svg": p}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
