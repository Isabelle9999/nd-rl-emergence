"""the detection figure from run files: scope and coefficient runs placed at the evals of each rl
run by their checkpoint's sha-256 against the policies the run keeps, its init at step 0, every
run checked before any number; per rung and seed the first accepted proof of each class of the
discovery order, at each eval the depth-2 probe accuracy of the last layer and its shuffled and
untrained controls, open and its control, the coefficient and its error, the evals around the
first nested proof, the onset of depth 2 above every control from then on against it as a fraction
of the contract's seeds, and per scope run and depth the head with the most mass over uniform

python -m nd_sandbox.eval.detection <runs dir> --out=<dir>"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nd_sandbox.eval import figures
from nd_sandbox.eval.contract import CONFIDENCE, ORDER, SEEDS
from nd_sandbox.eval.figures import COLORS, NESTED, Run, Series
from nd_sandbox.model import sft
from nd_sandbox.rl.grpo import gamed, games

# the arg that marks each kind of run file
KINDS = (("scope", "held"), ("llc", "chains"))
# args a run may differ in from the others of its kind
FREE = ("ckpt", "out_dir")
POINT = ("step", "B", "depth2", "control", "untrained", "open", "open control", "llc", "se")
COLUMNS = (
    "seed",
    "step",
    "B",
    "depth 2",
    "control",
    "untrained",
    "open",
    "largest control",
    "llc",
    "se",
)
HEADS = ("seed", "step", "run", "depth", "layer", "head", "mass", "uniform")


def read(root: Path, skipped: Sequence[str]) -> tuple[dict[str, dict[str, Run]], list[str]]:
    # scope and coefficient runs among load's skipped files, by kind and name; the rest skipped
    cards = sft.card(sft.CARD)
    out: dict[str, dict[str, Run]] = {k: {} for k, _ in KINDS}
    rest: list[str] = []
    commits: set[str] = set()
    for name in skipped:
        r = json.loads((root / name / "run.json").read_text(encoding="utf-8"))
        ks = [k for k, a in KINDS if a in r.get("args", {})]
        if not ks:
            rest.append(name)
            continue
        if r.get("clean") is not True:
            raise ValueError(f"{name}: not run on a clean tree")
        if r["result"] is None:
            raise ValueError(f"{name}: unfinished, no result")
        if ks[0] == "scope" and any(
            "untrained" not in c
            for x in r["result"]["probe"]["layer"]
            for t in x.values()
            for c in t["class"].values()
        ):
            raise ValueError(f"{name}: no untrained control")
        # the onset's level, one over controls plus 1
        c = r["args"].get("controls", 1)
        if ks[0] == "scope" and c + 1 < 1 / (1 - CONFIDENCE):
            raise ValueError(f"{name}: {c} controls, too few for confidence {CONFIDENCE}")
        d = r["data"]
        try:
            sft.carded(Path(d["path"]), d["rows"], d["sha256"], cards)
        except (RuntimeError, ValueError) as e:
            raise ValueError(f"{name}: {e}") from e
        commits.add(r["commit"])
        out[ks[0]][name] = r
    if len(commits) > 1:
        raise ValueError(
            f"scope and coefficient runs from {len(commits)} commits: {', '.join(sorted(commits))}"
        )
    for k, rs in out.items():
        sums: dict[str, str] = {}
        ref: Run = {}
        for name, r in rs.items():
            h = r["checkpoint"]["sha256"]
            if h in sums:
                raise ValueError(f"{name}: a second {k} run of checkpoint sha256 {h}, {sums[h]}")
            sums[h] = name
            same = {a: v for a, v in r["args"].items() if a not in FREE}
            if ref.setdefault("args", same) != same:
                raise ValueError(f"{name}: other args than the other {k} runs")
            d = r["data"]["sha256"]
            if ref.setdefault("data", d) != d:
                raise ValueError(f"{name}: rows sha256 {d}, the other {k} runs' {ref['data']}")
    return out, rest


def places(rl: Sequence[tuple[str, Run]]) -> dict[str, list[Run]]:
    # checkpoint sha-256 to each run and step it is: a policy kept at an eval, or the init at 0
    out: dict[str, list[Run]] = {}
    for name, r in rl:
        for e in r["evals"]:
            if "policy" not in e:
                raise ValueError(f"{name}: an eval at step {e['step']} without a policy")
            at = {"run": name, "seed": r["seed"], "step": e["step"], "B": e["B"], "as": "policy"}
            out.setdefault(e["policy"], []).append(at)
        at = {"run": name, "seed": r["seed"], "step": 0, "B": 0, "as": "init"}
        out.setdefault(r["init"]["sha256"], []).append(at)
    return out


def modes(runs: Sequence[tuple[str, Run]]) -> tuple[list[tuple[str, Run]], list[str]]:
    # the rl runs; the names of runs of another mode, skipped as figures.rungs skips them
    on = [(n, r) for n, r in runs if r["config"]["max_steps"] > 0]
    rl = [(n, r) for n, r in on if r["config"].get("mode", "rl") == "rl"]
    return rl, [n for n, r in on if r["config"].get("mode", "rl") != "rl"]


def align(
    rl: Sequence[tuple[str, Run]], side: dict[str, dict[str, Run]]
) -> tuple[dict[str, dict[tuple[str, int], tuple[str, Run]]], list[str]]:
    # per kind, (rl run, step) to the one run placed there; runs placed nowhere; rft refused
    for name, r in rl:
        m = r["config"].get("mode", "rl")
        if m != "rl":
            raise ValueError(f"{name}: mode {m}, not an rl run")
    ps = places(rl)
    at: dict[str, dict[tuple[str, int], tuple[str, Run]]] = {k: {} for k in side}
    unaligned: list[str] = []
    for k, rs in side.items():
        for name, r in rs.items():
            got = ps.get(r["checkpoint"]["sha256"], [])
            if not got:
                unaligned.append(name)
            for p in got:
                s = (p["run"], p["step"])
                if s in at[k]:
                    raise ValueError(
                        f"{name}: a second {k} run at {s[0]} step {s[1]}, {at[k][s][0]}"
                    )
                at[k][s] = (name, r)
    return at, unaligned


def point(e: Run, s: Run | None, c: Run | None) -> Run:
    # the last layer's probes, none where no run is placed or no held line has depth 2
    p: Run = {**dict.fromkeys(POINT), "step": e["step"], "B": e["B"]}
    if s is not None:
        top = s["result"]["probe"]["layer"][-1]
        d = top["depth"]["class"].get("2")
        if d is not None:
            p["depth2"], p["control"], p["untrained"] = d["held"], d["control"], d["untrained"]
        # balanced, as depth 2; true and false score alike, so one class
        o = top["open"]["class"].get("True")
        if o is not None and o["held"] is not None:
            p["open"], p["open control"] = o["held"], max(o["control"], o["untrained"])
    if c is not None:
        p["llc"], p["se"] = c["result"]["llc"]["llc"], c["result"]["llc"]["se"]
    return p


def track(name: str, r: Run, at: dict[str, dict[tuple[str, int], tuple[str, Run]]]) -> Run:
    # per class the smallest step of its first events, with its b
    first: list[Run | None] = []
    for i in range(len(ORDER)):
        evs = [(e["step"], e["B"]) for e in r["first"].values() if figures.cls(e) == i]
        m = min(evs, default=None)
        first.append(None if m is None else {"step": m[0], "B": m[1]})
    nested = first[NESTED]
    pts: list[Run] = []
    missing: list[int] = []
    for e in r["evals"]:
        s, c = (at[k].get((name, e["step"])) for k in ("scope", "llc"))
        pts.append(point(e, None if s is None else s[1], None if c is None else c[1]))
        if s is None or c is None:
            missing.append(e["step"])
    around = None
    if nested is not None:
        n = nested["step"]
        around = {
            "before": next((p for p in reversed(pts) if p["step"] <= n), None),
            "after": next((p for p in pts if p["step"] > n), None),
        }
    # above chance and every shuffled and untrained control, at that eval and every later one
    up = [
        p["depth2"] is not None and p["depth2"] > max(0.5, p["control"], p["untrained"])
        for p in pts
    ]
    onset = next((pts[i]["step"] for i in range(len(pts)) if all(up[i:])), None)
    # none unless every eval has a scope run with depth 2 held out and in training
    ss = [at["scope"].get((name, e["step"])) for e in r["evals"]]
    probed = all(
        s is not None and "2" in s[1]["result"]["probe"]["depths"]["train"] for s in ss
    ) and all(p["depth2"] is not None for p in pts)
    lead = None
    if nested is not None and probed:
        lead = onset is not None and onset <= nested["step"]
    return {
        "run": name,
        "seed": r["seed"],
        "first": first,
        "nested": nested,
        "points": pts,
        "missing": missing,
        "around": around,
        "onset": onset,
        "lead": lead,
    }


def heads(s: Run) -> list[Run]:
    # per depth the layer and head with the largest mass over uniform, the first on a tie
    out: list[Run] = []
    for d, x in s["result"]["attention"]["depth"].items():
        hs = [(i, j, v) for i, ly in enumerate(x["layer"]) for j, v in enumerate(ly)]
        i, j, v = max(hs, key=lambda h: h[2]["mass"] / h[2]["uniform"])
        out.append({"depth": d, "layer": i, "head": j, "mass": v["mass"], "uniform": v["uniform"]})
    return out


def detection(root: Path) -> Run:
    runs, skipped = figures.load(root)
    side, rest = read(root, skipped)
    rl, other = modes(runs)
    # as rungs skips them
    rl = [(n, r) for n, r in rl if not gamed(r["config"])]
    at, unaligned = align(rl, side)
    names = {id(r): n for n, r in runs}
    out: list[Run] = []
    for label, init, g in figures.rungs(runs):
        ts = [track(names[id(r)], r, at) for r, _ in g]
        # none unless the seeds are the contract's, each lead measured
        ok = [t["seed"] for t in ts] == list(range(SEEDS)) and all(
            t["lead"] is not None for t in ts
        )
        n = sum(bool(t["lead"]) for t in ts) if ok else None
        hs = [
            {"seed": t["seed"], "step": p["step"], "run": s[0], **h}
            for t in ts
            for p in t["points"]
            if (s := at["scope"].get((t["run"], p["step"]))) is not None
            for h in heads(s[1])
        ]
        out.append(
            {
                "rung": label,
                "init": init,
                "runs": ts,
                "seeds": len(ts),
                "required": SEEDS,
                "leading": n,
                "fraction": None if n is None else n / len(ts),
                "heads": hs,
            }
        )
    return {"rungs": out, "unaligned": unaligned, "skipped": rest + other + games(runs)}


def draw(x: Run) -> tuple[str, str]:
    # a color slot per seed of the rung; the controls the onset must pass; each class's first
    # proof a dot on the lowest tick, the nested one across each figure's range
    ts = x["runs"]
    if len(ts) > len(COLORS):
        raise ValueError(f"{len(ts)} seeds, {len(COLORS)} colors")
    yt = figures.ticks([p["llc"] for t in ts for p in t["points"] if p["llc"] is not None])
    probe: list[Series] = []
    llc: list[Series] = []
    for c, t in enumerate(ts):
        k, ps = t["seed"], t["points"]
        up = [p for p in ps if p["depth2"] is not None]
        d2 = [(p["step"], p["depth2"]) for p in up]
        ctl = [(p["step"], max(p["control"], p["untrained"])) for p in up]
        probe += [(f"seed {k} depth 2", c, d2, "line"), (f"seed {k} controls", c, ctl, "ring")]
        lc = [(p["step"], p["llc"]) for p in ps if p["llc"] is not None]
        llc.append((f"seed {k} llc", c, lc, "line"))
        for i, e in enumerate(t["first"]):
            if e is None:
                continue
            n, mark = e["step"], f"seed {k} first {' '.join(ORDER[i])}"
            if i == NESTED:
                probe.append((mark, c, [(n, 0.0), (n, 1.0)], "line"))
                llc.append((mark, c, [(n, yt[0][0]), (n, yt[-1][0])], "line"))
            else:
                probe.append((mark, c, [(n, 0.0)], "dot"))
                llc.append((mark, c, [(n, yt[0][0])], "dot"))
    return (
        figures.svg(
            [s for s in probe if s[2]], "rl step", "held-out accuracy at depth 2, last layer"
        ),
        figures.svg([s for s in llc if s[2]], "rl step", "local learning coefficient"),
    )


def cell(v: Any) -> str:
    return "missing" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def head(cols: Sequence[str]) -> list[str]:
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(cell(v) for v in cells) + " |"


def md(f: Run) -> str:
    out: list[str] = []
    for x in f["rungs"]:
        ts = x["runs"]
        out += [f"## {x['rung']}", "", f"from `{x['init']}`", "", "eval points", "", *head(COLUMNS)]
        out += [row([t["seed"], *(p[k] for k in POINT)]) for t in ts for p in t["points"]]
        cls = [" ".join(g) for g in ORDER]
        out += ["", "first accepted proof per class, rl step", "", *head(("seed", *cls))]
        for t in ts:
            steps = ("none" if e is None else e["step"] for e in t["first"])
            out.append(row([t["seed"], *steps]))
        out += [
            "",
            "evals around the first nested proof",
            "",
            *head(("seed", "nested", *COLUMNS[1:])),
        ]
        for t in ts:
            if t["around"] is not None:
                for p in (t["around"]["before"], t["around"]["after"]):
                    out.append(row([t["seed"], t["nested"]["step"], *(p[k] for k in POINT)]))
        out += [
            "",
            "onset of depth 2 above every control from then on",
            "",
            *head(("seed", "onset", "nested", "lead")),
        ]
        for t in ts:
            nested = "none" if t["nested"] is None else t["nested"]["step"]
            lead = "not measured" if t["lead"] is None else "yes" if t["lead"] else "no"
            out.append(row([t["seed"], "none" if t["onset"] is None else t["onset"], nested, lead]))
        n = x["leading"]
        got = "not measured" if n is None else f"{n} of {x['seeds']} ({x['fraction']:.2f})"
        out += [
            "",
            f"seeds with the onset at or before the first nested proof: {got}; seeds run "
            f"{x['seeds']}, the contract asks {x['required']}",
            "",
            "top heads by depth, mass over uniform",
            "",
            *head(HEADS),
        ]
        out += [row([h[k] for k in HEADS]) for h in x["heads"]]
        out.append("")
    for k in ("unaligned", "skipped"):
        if f[k]:
            out += [f"{k}: " + ", ".join(f[k]), ""]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.detection")
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args(argv)
    f = detection(args.runs)
    files = {"detection.md": md(f), "detection.json": json.dumps(f, indent=2) + "\n"}
    for j, x in enumerate(f["rungs"], 1):
        probe, llc = draw(x)
        files |= {f"detection-probe-{j}.svg": probe, f"detection-llc-{j}.svg": llc}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
