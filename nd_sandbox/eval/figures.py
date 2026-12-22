"""the h1 table, the ladder and the discovery order, from the run files of the rl driver: every rl
seed of a rung starts from one sft checkpoint and shares its one baseline, paired by the
checkpoint's and the bucket file's sha-256, at seed 0, in configs/baseline.py's chunk, of the
rung's config but the overlay's keys and on its system; per rung and seed, rl-test theorems the
baseline bounds below the rule of three at the run's budget and the run solves at its last eval,
with every rl-test theorem and without those a rewarded rollout covered, a count of seeds only from
the contract's seeds; the solved fraction and pass@k per split against budget, rl-train without
the theorems never prompted; the median rollouts on a theorem until its first success per class of
the discovery order, over every prompted theorem; the rft rows counted as the h1 rows are, against
the rl rung's baseline, at the same budget and seeds; every baseline's bounded and both not
measured below the samples that bound the rung's solved family-wise, with the reason, and its rung
then not measured; a baseline on listed keys only on
the rl-test theorems some rl or rft seed of its rung solves at its last eval, listed from the run
files after the checks the table runs, its bounded marked as of the solved, and no ladder point; a
rung where none is solved both 0 without a baseline

python -m nd_sandbox.eval.figures <runs dir> --out=<dir>
python -m nd_sandbox.eval.figures <runs dir> --solved=<bucket> --init=<init path> --keys=<file>"""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from statistics import median
from typing import Any
from xml.sax.saxutils import escape

from nd_sandbox.eval.contract import (
    CONFIDENCE,
    ORDER,
    P_SAMPLES,
    P_TEMPERATURE,
    RL_TEST_MIN,
    RULE_OF_THREE,
    SAMPLES_PER_CALL,
    SEEDS,
    SOLVED,
)
from nd_sandbox.eval.passk import KS, estimate
from nd_sandbox.model import sft

Run = dict[str, Any]
Series = tuple[str, int, list[tuple[float, float]], str]
# categorical, in fixed order; at most eight rungs
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, AXIS, PAPER = "#0b0b0b", "#52514e", "#fcfcfb"
# size and margins: left, right, top, bottom
W, H, L, R, T, D = 640, 400, 60, 140, 20, 50
NESTED = ORDER.index(("nested",))
LOCAL = ORDER.index(("local",))
COLUMNS = ("seed", "B", "N", "evaluated", "bounded", "solved", "both")
SPLITS = ("rl-train", "rl-test")
# the keys configs/baseline.py and the command line set on a rung's config for its baseline
OVER = ("seed", "out_dir", "eval_keys", "max_steps", "eval_split", "p_samples", "eval_chunk")
# its chunk read at each check
CONFIG = Path("configs/baseline.py")
# what a draw at a seed and chunk runs on
SYSTEM = ("device", "gpu", "deterministic", "versions")


def chunk() -> int:
    # configs/baseline.py's
    ns: dict[str, Any] = {}
    exec(CONFIG.read_text(encoding="utf-8"), ns)
    return ns["eval_chunk"]


def need(m: int, b: int) -> int:
    # samples per theorem at budget b, the rule of three family-wise over m listed theorems
    return max(b, math.ceil(b * math.log(m / (1 - CONFIDENCE)) / RULE_OF_THREE))


def load(root: Path) -> tuple[list[tuple[str, Run]], list[str]]:
    # every run file under root, by relative path; other run files skipped; a run from a dirty
    # tree, halted by the guard, unfinished, sampled off the contract's temperature or on data
    # the card does not hold refused
    if not root.is_dir():
        raise ValueError(f"{root}: not a directory")
    cards = sft.card(sft.CARD)
    runs: list[tuple[str, Run]] = []
    skipped: list[str] = []
    commits: set[str] = set()
    for p in sorted(root.rglob("run.json"), key=lambda p: p.relative_to(root).as_posix()):
        name = p.parent.relative_to(root).as_posix()
        r = json.loads(p.read_text(encoding="utf-8"))
        if "first" not in r:
            skipped.append(name)
            continue
        if r.get("clean") is not True:
            raise ValueError(f"{name}: not run on a clean tree")
        if "halt" in r:
            h = r["halt"]
            raise ValueError(f"{name}: halted by the guard at step {h['step']}: {h['proof']}")
        if "covered" not in r:
            raise ValueError(f"{name}: no covered theorems recorded")
        last = r["evals"][-1]["step"] if r["evals"] else None
        if last != r["config"]["max_steps"]:
            raise ValueError(f"{name}: unfinished, last eval at step {last}")
        # as each eval recorded it
        for e in r["evals"]:
            t = e["temperature"]
            if t != P_TEMPERATURE:
                raise ValueError(f"{name}: evaluated at temperature {t}, p is at {P_TEMPERATURE}")
        for v in r["data"].values():
            try:
                sft.carded(Path(v["path"]), v["rows"], v["sha256"], cards)
            except (RuntimeError, ValueError) as e:
                raise ValueError(f"{name}: {e}") from e
        commits.add(r["commit"])
        runs.append((name, r))
    if len(commits) > 1:
        raise ValueError(f"run files from {len(commits)} commits: {', '.join(sorted(commits))}")
    return runs, skipped


def draw_ok(name: str, base: Run, rl: Run, mode: str = "rl") -> None:
    # its draw fixed before rl results: seed 0, the overlay's chunk, the rl rung's config but the
    # overlay and the init path, paired by content, pair tying rft's to it, and the rung's system
    if base["seed"] != 0:
        raise ValueError(f"{name}: its baseline at seed {base['seed']}, not 0")
    ch, want = base["config"].get("eval_chunk"), chunk()
    if ch != want:
        raise ValueError(f"{name}: its baseline in chunks of {ch}, not {want}")
    free = (*OVER, "init")
    xc, rc = ({y: v for y, v in z["config"].items() if y not in free} for z in (base, rl))
    if mode == "rl" and xc != rc:
        ks = sorted(y for y in xc.keys() | rc.keys() if xc.get(y) != rc.get(y))
        raise ValueError(f"{name}: its baseline of other config: {', '.join(ks)}")
    for y in SYSTEM:
        if base.get(y) != rl.get(y):
            raise ValueError(f"{name}: {y} {rl.get(y)}, its baseline's {base.get(y)}")


def rungs(
    runs: Sequence[tuple[str, Run]], mode: str = "rl"
) -> list[tuple[str, str, list[tuple[Run, Run | None]]]]:
    # by bucket and init path, one checkpoint each; one run of the mode per seed, a run file
    # without one rl, each with the one baseline of its bucket and checkpoint, by sha-256, on the
    # same bucket file; baselines whatever their mode
    rl: dict[tuple[str, str, int], tuple[str, Run]] = {}
    base: dict[tuple[str, str], Run] = {}
    for name, r in runs:
        c = r["config"]
        if c["max_steps"] == 0:
            k = (c["bucket"], r["init"]["sha256"])
            if k in base:
                raise ValueError(f"{name}: a second baseline of bucket {k[0]}, init sha256 {k[1]}")
            base[k] = r
            continue
        if c.get("mode", "rl") != mode:
            continue
        s = (c["bucket"], c["init"], r["seed"])
        if s in rl:
            raise ValueError(f"{name}: a second run of bucket {s[0]}, init {s[1]}, seed {s[2]}")
        rl[s] = (name, r)
    sums: dict[tuple[str, str], str] = {}
    cfgs: dict[tuple[str, str], Run] = {}
    groups: dict[tuple[str, str], list[tuple[Run, Run | None]]] = {}
    for k in sorted(rl):
        name, r = rl[k]
        b, h = k[0], r["init"]["sha256"]
        if sums.setdefault(k[:2], h) != h:
            raise ValueError(f"{name}: init sha256 {h}, another seed of its rung {sums[k[:2]]}")
        # all but seed and output directory
        same = {x: v for x, v in r["config"].items() if x not in ("seed", "out_dir")}
        if cfgs.setdefault(k[:2], same) != same:
            raise ValueError(f"{name}: other config than its rung's")
        x = base.get((b, h))
        d = r["data"][b]["sha256"]
        if x is not None and x["data"][b]["sha256"] != d:
            raise ValueError(f"{name}: {b} sha256 {d}, its baseline's {x['data'][b]['sha256']}")
        if x is not None:
            draw_ok(name, x, r, mode)
        groups.setdefault((b, k[1]), []).append((r, x))
    # the bucket names the rung, with the init when two share it
    bs = [b for b, _ in groups]
    return [(b if bs.count(b) == 1 else f"{b} {i}", i, g) for (b, i), g in groups.items()]


def tests(e: Run, split: str) -> dict[str, Any]:
    # the theorems of a split in an eval
    t = {k: v for k, v in e["theorem"].items() if v["split"] == split}
    if not t:
        raise ValueError(f"no {split} theorem in the eval at step {e['step']}")
    return t


def samples(t: dict[str, Any]) -> int:
    # one count for every theorem
    ns = sorted({v["n"] for v in t.values()})
    if len(ns) != 1:
        raise ValueError(f"samples per theorem differ: {ns}")
    return ns[0]


def passes(t: dict[str, Any]) -> dict[str, float]:
    # the mean over theorems, for each k the samples reach
    n = samples(t)
    return {
        f"pass@{k}": sum(estimate(v["n"], v["c"], k) for v in t.values()) / len(t)
        for k in KS
        if k <= n
    }


def solved(v: dict[str, Any]) -> bool:
    if v["n"] != P_SAMPLES:
        raise ValueError(f"{v['n']} samples, p is defined at {P_SAMPLES}")
    return v["c"] / v["n"] >= SOLVED


def union(runs: Sequence[tuple[str, Run]], bucket: str, init: str) -> tuple[list[str], list[str]]:
    # the rl and rft runs of a rung, by bucket and init path, and the rl-test theorems any of them
    # solves at its last eval, sorted; a rung with no rl run refused
    rs = [
        (n, r)
        for n, r in runs
        if r["config"]["max_steps"] > 0
        and (r["config"]["bucket"], r["config"]["init"]) == (bucket, init)
    ]
    if not any(r["config"].get("mode", "rl") == "rl" for _, r in rs):
        raise ValueError(f"bucket {bucket}, init {init}: no rl run")
    ks = {k for _, r in rs for k, v in tests(r["evals"][-1], "rl-test").items() if solved(v)}
    return [n for n, _ in rs], sorted(ks)


def solved_keys(
    root: Path, bucket: str, init: str, seeds: Sequence[int] = tuple(range(SEEDS))
) -> Run:
    # the keys file, after the checks the h1 table runs: load, so an unfinished run is refused,
    # rungs, pair on the rung's rft rung, the seeds given, the contract's by default; n the
    # samples per theorem family-wise over the keys at the rung's largest budget
    runs = load(root)[0]
    # a rung with no rl run refused here
    names, keys = union(runs, bucket, init)
    k = (bucket, init)
    rl = [x for x in rungs(runs) if (x[2][0][0]["config"]["bucket"], x[1]) == k]
    pair(rl, [x for x in rungs(runs, "rft") if (x[2][0][0]["config"]["bucket"], x[1]) == k])
    ((label, _, g),) = rl
    got = sorted(r["seed"] for r, _ in g)
    if got != list(seeds):
        raise ValueError(f"{label}: seeds {got}, the contract's {list(seeds)}")
    if not keys:
        raise ValueError("no rl-test theorem solved, h1 is 0 without a baseline")
    b = max(SAMPLES_PER_CALL * r["B"] for r, _ in g)
    return {
        "bucket": bucket,
        "init": init,
        "init_sha256": g[0][0]["init"]["sha256"],
        "root": root.as_posix(),
        "runs": [
            [n, hashlib.sha256((root / n / "run.json").read_bytes()).hexdigest()] for n in names
        ],
        "keys": keys,
        "n": need(len(keys), b),
    }


def keys(
    root: Path, bucket: str, init: str, out: Path, seeds: Sequence[int] = tuple(range(SEEDS))
) -> Run | None:
    # the keys file written; none solved, none and no file
    if not union(load(root)[0], bucket, init)[1]:
        return None
    x = solved_keys(root, bucket, init, seeds)
    # bytes, so line ends do not depend on the platform
    out.write_bytes((json.dumps(x, indent=2) + "\n").encode())
    return x


def h1(rl: Run, base: Run | None, drop: bool = False, want: Sequence[str] | None = None) -> Run:
    # at the run's final budget and last eval; no baseline, no bound; with drop, without the
    # theorems a rewarded rollout covered, the minimum on every one evaluated; a baseline on
    # listed keys only on want, its rung's solved keys, and counted on the theorems it sampled
    last = tests(rl["evals"][-1], "rl-test")
    if len(last) < RL_TEST_MIN:
        raise ValueError(f"{len(last)} rl-test theorems evaluated, the contract asks {RL_TEST_MIN}")
    keep = set(last) - set(rl["covered"]) if drop else set(last)
    sol = {k for k, v in last.items() if solved(v)} & keep
    row = {
        "seed": rl["seed"],
        "B": rl["B"],
        "N": None,
        "evaluated": len(keep),
        "bounded": None,
        "solved": len(sol),
        "both": None,
    }
    if base is None:
        return row
    bt = base["evals"][-1]["theorem"]
    listed = "eval_keys" in base
    if listed:
        if want is None:
            raise ValueError("a baseline on listed keys, no solved keys of its rung to check")
        miss, extra = sorted(set(want) - set(bt)), sorted(set(bt) - set(want))
        if miss or extra:
            raise ValueError(
                "baseline keys other than the rung's solved: missing "
                f"{', '.join(miss) or 'none'}, extra {', '.join(extra) or 'none'}"
            )
    on = set(bt) if listed else set(last)
    miss = sorted((sol if listed else set(last)) - set(bt))
    if miss:
        raise ValueError(f"not in the baseline: {', '.join(miss)}")
    n = samples({k: bt[k] for k in on})
    b = SAMPLES_PER_CALL * rl["B"]
    # at least the budget's samples, as the contract defines reach
    if n < b:
        raise ValueError(f"baseline N {n} below the budget {b}")
    bnd = {k for k in keep & on if bt[k]["c"] == 0}
    if not want:
        # none solved, or no solved keys given
        return {**row, "N": n, "bounded": len(bnd), "both": len(bnd & sol)}
    # a seed counts on any of the m solved, listed or not, so bounded family-wise over m; below
    # that not measured, with the reason
    m = len(want)
    w = need(m, b)
    out = {**row, "N": n, "need": w, "bound": math.log(m / (1 - CONFIDENCE)) / n}
    if n < w:
        return {**out, "short": f"N {n} below N_m {w} for {m} solved"}
    return {**out, "bounded": len(bnd), "both": len(bnd & sol)}


def found(rows: Sequence[Run]) -> Run:
    # none unless the seeds are the contract's, each with its baseline
    seeds = sorted(x["seed"] for x in rows)
    if seeds != list(range(SEEDS)) or any(x["both"] is None for x in rows):
        return {"rows": list(rows), "found": None, "fraction": None}
    n = sum(x["both"] >= 1 for x in rows)
    return {"rows": list(rows), "found": n, "fraction": n / len(rows)}


def rows(g: list[tuple[Run, Run | None]], want: Sequence[str], drop: bool = False) -> list[Run]:
    # a rung's h1 rows against its solved keys; none solved, both 0 without a baseline, as both
    # counts solved theorems only
    if not want and g[0][1] is None:
        return [{**h1(r, None, drop), "both": 0} for r, _ in g]
    return [h1(r, b, drop, want) for r, b in g]


def table(
    groups: Sequence[tuple[str, str, list[tuple[Run, Run | None]]]],
    runs: Sequence[tuple[str, Run]],
) -> list[Run]:
    # one baseline per rung, against the rung's solved keys from runs
    out: list[Run] = []
    for label, init, g in groups:
        x = g[0][1]
        want = union(runs, g[0][0]["config"]["bucket"], init)[1]
        out.append(
            {
                "rung": label,
                "init": init,
                **found(rows(g, want)),
                "seeds": len(g),
                "required": SEEDS,
                "uncovered": found(rows(g, want, True)),
                # bounded family-wise over the solved, of them alone when listed
                **({"m": len(want)} if x is not None and want else {}),
                **({"of": "solved"} if x is not None and "eval_keys" in x else {}),
            }
        )
    return out


def ladder(rl: Run, base: Run | None) -> Run:
    # the solved fraction and pass@k per split at each eval; the baseline's reached fraction at
    # its samples, none on listed keys, a fraction of the solved alone
    pts: list[list[float]] = []
    pk: list[list[Any]] = []
    for e in rl["evals"]:
        t = tests(e, "rl-test")
        pts.append([e["B"], sum(solved(v) for v in t.values()) / len(t)])
        pk.append([e["B"], {s: passes(tests(e, s)) for s in SPLITS}])
    out: Run = {"seed": rl["seed"], "points": pts, "passk": pk, "baseline": None}
    if base is not None and "eval_keys" not in base:
        t = tests(base["evals"][-1], "rl-test")
        out["baseline"] = [samples(t), sum(v["c"] > 0 for v in t.values()) / len(t)]
    return out


def cls(ev: Run) -> int:
    # nested at two open subproofs, else the latest group whose rules it uses
    if ev["nesting"] >= 2:
        return NESTED
    used = [i for i, g in enumerate(ORDER) if set(g) & set(ev["rules"])]
    return max(used, default=LOCAL)


def order(rl: Run) -> Run:
    # every prompted theorem, frontier and base, by its own rollouts, not the run's budget, which
    # follows pool size and rho; pairs of classes whose medians run against the order
    bs: dict[int, list[int]] = {}
    for ev in rl["first"].values():
        bs.setdefault(cls(ev), []).append(ev["tries"])
    med = [[i, median(bs[i])] for i in sorted(bs)]
    disc = sum(a[1] > b[1] for a, b in combinations(med, 2))
    return {"seed": rl["seed"], "median": med, "discordant": disc}


def pair(
    rl: Sequence[tuple[str, str, list[tuple[Run, Run | None]]]],
    rft: Sequence[tuple[str, str, list[tuple[Run, Run | None]]]],
) -> list[tuple[str, str, list[tuple[Run, Run | None]]]]:
    # each rft rung under its rl rung's label: the config but seed, output directory and mode,
    # the checkpoint and data, the seeds and each seed's final budget all the rl rung's
    def bare(r: Run) -> Run:
        return {x: v for x, v in r["config"].items() if x not in ("seed", "out_dir", "mode")}

    by = {(g[0][0]["config"]["bucket"], i): (lab, g) for lab, i, g in rl}
    out: list[tuple[str, str, list[tuple[Run, Run | None]]]] = []
    for lab, i, g in rft:
        m = by.get((g[0][0]["config"]["bucket"], i))
        if m is None:
            raise ValueError(f"{lab}: an rft rung with no rl rung")
        lab, h = m
        r0 = h[0][0]
        if any(bare(r) != bare(r0) for r, _ in g):
            raise ValueError(f"{lab}: rft config other than its rl rung's")
        if any((r["init"], r["data"]) != (r0["init"], r0["data"]) for r, _ in g):
            raise ValueError(f"{lab}: rft init or data other than its rl rung's")
        seeds = {r["seed"]: r for r, _ in h}
        a = sorted(r["seed"] for r, _ in g)
        if a != sorted(seeds):
            raise ValueError(f"{lab}: rft seeds {a}, its rl rung's {sorted(seeds)}")
        for r, _ in g:
            y = seeds[r["seed"]]["B"]
            if r["B"] != y:
                raise ValueError(f"{lab}: seed {r['seed']} rft B {r['B']}, rl B {y}")
        out.append((lab, i, g))
    return out


def figures(root: Path) -> Run:
    runs, skipped = load(root)
    groups = rungs(runs)
    rft = pair(groups, rungs(runs, "rft"))
    return {
        "skipped": skipped,
        "h1": table(groups, runs),
        "ladder": [{"rung": lab, **ladder(r, b)} for lab, _, g in groups for r, b in g],
        "order": [{"rung": lab, **order(r)} for lab, _, g in groups for r, _ in g],
        "rft": table(rft, runs),
    }


def ticks(vs: list[float]) -> list[tuple[float, str]]:
    # five, from zero or below
    lo, hi = min([0.0, *vs]), max(vs, default=1.0)
    if hi <= lo:
        hi = lo + 1
    return [(lo + i * (hi - lo) / 4, f"{lo + i * (hi - lo) / 4:.2f}") for i in range(5)]


def svg(
    series: Sequence[Series], xlabel: str, ylabel: str, xticks: Sequence[tuple[float, str]] = ()
) -> str:
    # label, color slot, points, and line, dot or ring; two decimals, so the same series give the
    # same bytes
    xt = list(xticks) or ticks([x for s in series for x, _ in s[2]])
    yt = ticks([y for s in series for _, y in s[2]])
    # half a class either side
    gap = 0.5 if xticks else 0.0
    x0, x1 = xt[0][0] - gap, xt[-1][0] + gap
    y0, y1 = yt[0][0], yt[-1][0]

    def px(x: float) -> str:
        return f"{L + (x - x0) / (x1 - x0) * (W - L - R):.2f}"

    def py(y: float) -> str:
        return f"{H - D - (y - y0) / (y1 - y0) * (H - T - D):.2f}"

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"'
        f' font-family="sans-serif" font-size="12" fill="{INK}">',
        f'<rect width="{W}" height="{H}" fill="{PAPER}"/>',
        f'<line x1="{L}" y1="{H - D}" x2="{W - R}" y2="{H - D}" stroke="{AXIS}"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H - D}" stroke="{AXIS}"/>',
    ]
    for v, s in xt:
        x = px(v)
        out.append(f'<line x1="{x}" y1="{H - D}" x2="{x}" y2="{H - D + 4}" stroke="{AXIS}"/>')
        out.append(f'<text x="{x}" y="{H - D + 18}" text-anchor="middle">{escape(s)}</text>')
    for v, s in yt:
        out.append(f'<line x1="{L - 4}" y1="{py(v)}" x2="{L}" y2="{py(v)}" stroke="{AXIS}"/>')
        out.append(
            f'<text x="{L - 8}" y="{py(v)}" text-anchor="end" dominant-baseline="middle">{s}</text>'
        )
    out.append(
        f'<text x="{(L + W - R) / 2:.2f}" y="{H - 12}" text-anchor="middle">{escape(xlabel)}</text>'
    )
    out.append(
        f'<text transform="translate(16 {(T + H - D) / 2:.2f}) rotate(-90)"'
        f' text-anchor="middle">{escape(ylabel)}</text>'
    )
    legend: dict[str, tuple[str, str]] = {}
    for label, c, pts, style in series:
        col = COLORS[c]
        fill = PAPER if style == "ring" else col
        legend.setdefault(label, (col, fill))
        if style == "line":
            xy = " ".join(f"{px(x)},{py(y)}" for x, y in pts)
            out.append(f'<polyline points="{xy}" fill="none" stroke="{col}" stroke-width="2"/>')
        out.extend(
            f'<circle cx="{px(x)}" cy="{py(y)}" r="4" fill="{fill}" stroke="{col}"'
            f' stroke-width="2"><title>{escape(label)}: {x:.2f}, {y:.2f}</title></circle>'
            for x, y in pts
        )
    for j, (label, (col, fill)) in enumerate(legend.items()):
        y = T + 8 + 18 * j
        out.append(
            f'<circle cx="{W - R + 16:.2f}" cy="{y:.2f}" r="4" fill="{fill}" stroke="{col}"'
            ' stroke-width="2"/>'
        )
        out.append(
            f'<text x="{W - R + 26}" y="{y}" dominant-baseline="middle">{escape(label)}</text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def lg(b: float) -> float:
    # budget 0 at 1
    return math.log10(max(b, 1))


def draw(f: Run) -> tuple[str, str]:
    # a color per rung; the seeds of the order figure side by side within a class
    slot = {x["rung"]: i for i, x in enumerate(f["h1"])}
    lad: list[Series] = []
    for x in f["ladder"]:
        lad.append((x["rung"], slot[x["rung"]], [(lg(b), y) for b, y in x["points"]], "line"))
        if x["baseline"] is not None:
            b, y = x["baseline"]
            # reached, not solved
            lad.append((f"{x['rung']} baseline reached", slot[x["rung"]], [(lg(b), y)], "ring"))
    m = len(f["order"])
    odr: list[Series] = []
    for j, x in enumerate(f["order"]):
        dx = 0.6 * (j + 0.5) / m - 0.3
        odr.append((x["rung"], slot[x["rung"]], [(i + dx, lg(b)) for i, b in x["median"]], "dot"))
    names = [(float(i), " ".join(g)) for i, g in enumerate(ORDER)]
    return (
        svg(lad, "log10 B, budget 0 at 0", "rl-test theorems solved"),
        svg(
            odr,
            "class of the first accepted proof",
            "log10 median rollouts until first success",
            names,
        ),
    )


def cell(r: Run, k: str) -> str:
    # a baseline below n_m not measured, no baseline missing
    if r[k] is None:
        return "not measured" if "short" in r else "missing"
    return str(r[k])


def md(f: Run) -> str:
    out: list[str] = []
    # the rft rows after the h1 rows
    for x, tag in [*((x, "") for x in f["h1"]), *((x, " rft") for x in f["rft"])]:
        out += [f"## {x['rung']}{tag}", "", f"from `{x['init']}`", ""]
        cols: list[str] = list(COLUMNS)
        heads = ["every rl-test theorem", "without the rl-test theorems a rewarded rollout covered"]
        if "of" in x:
            # the baseline on the solved alone
            cols[COLUMNS.index("bounded")] = "bounded of the solved"
            out += ["baseline on the rl-test theorems some seed of the rung solved", ""]
            fw = f"bounded of the solved, family-wise over {x['m']}"
            heads = [fw, f"{heads[1]}, {fw}"]
        elif "m" in x:
            heads = [f"{h}, bounded family-wise over the {x['m']} solved" for h in heads]
        for t, head in zip((x, x["uncovered"]), heads, strict=True):
            out += [head, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            for r in t["rows"]:
                cells = (cell(r, k) for k in COLUMNS)
                out.append("| " + " | ".join(cells) + " |")
            n = t["found"]
            got = "not measured" if n is None else f"{n} of {x['seeds']} ({t['fraction']:.2f})"
            note = ""
            # the drop can leave fewer
            if any(r["evaluated"] < RL_TEST_MIN for r in t["rows"]):
                note = f"; theorems evaluated below the contract's minimum of {RL_TEST_MIN}"
            short = [f"seed {r['seed']} {r['short']}" for r in t["rows"] if "short" in r]
            if short:
                note += "; not measured: " + ", ".join(short)
            out += [
                "",
                f"seeds with a theorem both bounded and solved: {got}; seeds run {x['seeds']},"
                f" the contract asks {x['required']}{note}",
                "",
            ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.figures")
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--out", type=Path)
    a.add_argument("--solved", help="a bucket: its rung's solved rl-test keys, no figures")
    a.add_argument("--init", help="the rung's init path")
    a.add_argument("--keys", type=Path, help="the keys file to write")
    args = a.parse_args(argv)
    if args.solved is not None:
        if args.init is None or args.keys is None or args.out is not None:
            a.error("--solved takes --init and --keys, not --out")
        x = keys(args.runs, args.solved, args.init, args.keys)
        if x is None:
            raise ValueError("no rl-test theorem solved, h1 is 0 without a baseline")
        return x
    if args.out is None:
        a.error("the following arguments are required: --out")
    f = figures(args.runs)
    lad, odr = draw(f)
    files = {"ladder.svg": lad, "order.svg": odr, "h1.md": md(f)}
    files["figures.json"] = json.dumps(f, indent=2) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
