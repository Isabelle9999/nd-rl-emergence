"""precursor alarms from the detection rows, as forecasts of the first nested proof: per signal, at
each eval of an rl run, the depth-2 probe's margin over chance and its controls, the best head's
attention to the open assumption at depth 2 over uniform, and the coefficient's change from step 0;
an alarm at the first trailing mean over a window strictly above a threshold; the window, threshold
and offset fitted on the fit seeds, an alarm on a capability-blocked calibration run counted
against it, and a split-conformal interval on the forecast step from the conformal seeds, the
rule written with its sha-256 before any evaluation seed is read and refused for scoring once
its digest changes after one was, on a dirty tree or at another commit than its fit's; per
evaluation seed the alarm step, the lead to
the first nested proof, hit or miss; on the capability-blocked rungs any alarm a false alarm, the
rate with its exact interval only at the contract's seeds

python -m nd_sandbox.eval.forecast fit <calibration runs dir> --rule=<dir> --fit=<seeds>
    --conformal=<seeds>
python -m nd_sandbox.eval.forecast score <runs dir> --rule=<dir> --out=<dir>"""

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

from nd_sandbox.eval import detection, figures, reach
from nd_sandbox.eval.contract import CONFIDENCE, SEEDS
from nd_sandbox.eval.figures import COLORS, Run, Series
from nd_sandbox.model import sft
from nd_sandbox.rl.grpo import gamed, games

SIGNALS = ("probe", "attention", "llc")
WINDOWS = (1, 2, 3, 4)
# the buckets of the capability-blocked rungs
NEGATIVE = ("rule", "long")
RULE = ("signal", "window", "threshold", "offset", "q", "conformal runs")
RUNS = ("seed", "alarm", "B", "nested", "lead", "outcome", "forecast", "interval", "covered")
NEGS = ("seed", "alarm", "B", "false", "nested")
Values = list[tuple[int, int, float | None]]
At = dict[str, dict[tuple[str, int], tuple[str, Run]]]


def signals(name: str, r: Run, at: At) -> Run:
    # per signal (step, b, value) at each eval, none where unmeasured; the first nested step
    t = detection.track(name, r, at)
    pts = t["points"]
    z = next((p["llc"] for p in pts if p["step"] == 0), None)
    out: Run = {k: [] for k in SIGNALS}
    for p in pts:
        s = at["scope"].get((name, p["step"]))
        hs = [] if s is None else detection.heads(s[1])
        d2 = next((h for h in hs if h["depth"] == "2"), None)
        v = {
            "probe": None
            if p["depth2"] is None
            else p["depth2"] - max(0.5, p["control"], p["untrained"]),
            "attention": None if d2 is None else d2["mass"] / d2["uniform"],
            "llc": None if p["llc"] is None or z is None else p["llc"] - z,
        }
        for k in SIGNALS:
            out[k].append((p["step"], p["B"], v[k]))
    out["nested"] = None if t["nested"] is None else t["nested"]["step"]
    return out


def means(values: Values, window: int) -> list[tuple[int, int, float]] | None:
    # trailing, at each eval from the window-th; none if any value is missing
    vs = [v for *_, v in values if v is not None]
    if len(vs) < len(values):
        return None
    return [
        (s, b, sum(vs[i + 1 - window : i + 1]) / window)
        for i, (s, b, _) in enumerate(values)
        if i + 1 >= window
    ]


def alarm(values: Values, window: int, threshold: float, nested: int | None) -> Run:
    # the first eval whose trailing mean is strictly above the threshold; no later eval read
    ms = means(values, window)
    if ms is None:
        return {"alarm": None, "B": None, "lead": None, "outcome": "not measured"}
    a = next(((s, b) for s, b, m in ms if m > threshold), None)
    out: Run = {"alarm": None, "B": None} if a is None else {"alarm": a[0], "B": a[1]}
    if nested is None:
        return {**out, "lead": None, "outcome": "no event"}
    if a is None or a[0] > nested:
        return {**out, "lead": None, "outcome": "miss"}
    return {**out, "lead": nested - a[0], "outcome": "hit"}


def quantile(scores: Sequence[float]) -> float | None:
    # the k-th smallest, k = ceil((n + 1) confidence); none past n or at an infinite score
    k = math.ceil((len(scores) + 1) * CONFIDENCE)
    if k > len(scores):
        return None
    q = sorted(scores)[k - 1]
    return None if math.isinf(q) else q


def choose(runs: Sequence[tuple[Values, int | None, bool]]) -> Run | None:
    # most hits less alarms on capability-blocked runs, whatever their own nested proof, and on
    # runs with no nested proof, then the least mean absolute deviation of the leads from their
    # median, the larger median, the smaller window, the smaller threshold; none without a hit;
    # each threshold midway between two adjacent means, as every value between alarms alike
    best: tuple[Any, ...] | None = None
    for w in WINDOWS:
        ms = sorted({m for vs, *_ in runs for _, _, m in means(vs, w) or []})
        for lo, hi in pairwise(ms):
            th = (lo + hi) / 2
            os = [alarm(vs, w, th, None if neg else n) for vs, n, neg in runs]
            leads = [o["lead"] for o in os if o["outcome"] == "hit"]
            if not leads:
                continue
            false = sum(o["outcome"] == "no event" and o["alarm"] is not None for o in os)
            m = median(leads)
            dev = sum(abs(v - m) for v in leads) / len(leads)
            key = (false - len(leads), dev, -m, w, th)
            if best is None or key < best[0]:
                z = {"window": w, "threshold": th, "offset": m, "hits": len(leads), "false": false}
                best = (key, z)
    return None if best is None else best[1]


def same(c: Run) -> Run:
    # all but seed and output directory, as figures.rungs compares them
    return {x: v for x, v in c.items() if x not in ("seed", "out_dir")}


def listed(root: Path, c: Run) -> list[Run]:
    # per rl run its name, rung, seed and the sha-256 of its run file
    return [
        {
            "name": t["name"],
            "rung": x["rung"],
            "seed": t["run"]["seed"],
            "sha256": hashlib.sha256((root / t["name"] / "run.json").read_bytes()).hexdigest(),
        }
        for x in c["rungs"]
        for t in x["runs"]
    ]


def collect(root: Path) -> Run:
    # every rl run by rung with its signals; the args and rows of each kind of side run
    runs, skipped = figures.load(root)
    side, rest = detection.read(root, skipped)
    rl, other = detection.modes(runs)
    # as rungs skips them
    rl = [(n, r) for n, r in rl if not gamed(r["config"])]
    at, unaligned = detection.align(rl, side)
    names = {id(r): n for n, r in runs}
    rungs: list[Run] = []
    for label, init, g in figures.rungs(runs):
        ts = [{"name": names[id(r)], "run": r, **signals(names[id(r)], r, at)} for r, _ in g]
        rungs.append(
            {"rung": label, "init": init, "bucket": g[0][0]["config"]["bucket"], "runs": ts}
        )
    free = detection.FREE
    sides = {
        k: {
            "args": {a: v for a, v in r["args"].items() if a not in free},
            "rows": r["data"]["sha256"],
            "commit": r["commit"],
        }
        for k, rs in side.items()
        for r in list(rs.values())[:1]
    }
    skip = rest + other + games(runs)
    return {"rungs": rungs, "side": sides, "unaligned": unaligned, "skipped": skip}


def fit(root: Path, fits: Sequence[int], confs: Sequence[int]) -> Run:
    # per signal the best window and threshold on the fit runs, its offset, the conformal q
    for s in sorted({*fits, *confs}):
        if s < SEEDS:
            raise ValueError(
                f"seed {s}: the contract's seeds below {SEEDS} are kept for evaluation"
            )
    both = sorted(set(fits) & set(confs))
    if both:
        raise ValueError(f"seed {both[0]} in both the fit and the conformal seeds")
    c = collect(root)
    # capability-blocked runs of every calibration seed in the fit, conformal runs positive
    fr: list[tuple[Run, bool]] = []
    cr: list[Run] = []
    for x in c["rungs"]:
        neg = x["bucket"] in NEGATIVE
        for t in x["runs"]:
            s = t["run"]["seed"]
            if s not in (*fits, *confs):
                raise ValueError(
                    f"{t['name']}: seed {s} in neither the fit nor the conformal seeds"
                )
            if any(v is None for k in SIGNALS for *_, v in t[k]):
                raise ValueError(f"{t['name']}: signals not measured at every eval")
            if neg or s in fits:
                fr.append((t, neg))
            else:
                cr.append(t)
        miss = sorted({*fits, *confs} - {t["run"]["seed"] for t in x["runs"]})
        if miss:
            raise ValueError(f"rung {x['rung']}: no run of seed {miss[0]}")
    gone = [b for b in NEGATIVE if b not in {x["bucket"] for x in c["rungs"]}]
    if gone:
        raise ValueError(f"no capability-blocked rung of bucket {gone[0]}")
    sig: Run = {}
    for k in SIGNALS:
        z = choose([(t[k], t["nested"], neg) for t, neg in fr])
        if z is None:
            none = ("window", "threshold", "offset", "q", "scores", "hits", "false")
            sig[k] = {**dict.fromkeys(none), "conformal": len(cr)}
            continue
        w, th, off = z["window"], z["threshold"], z["offset"]
        sc: list[float] = []
        for t in cr:
            a = alarm(t[k], w, th, t["nested"])["alarm"]
            sc.append(math.inf if a is None or t["nested"] is None else abs(t["nested"] - a - off))
        sig[k] = {
            **z,
            "q": quantile(sc),
            "scores": [None if math.isinf(v) else v for v in sorted(sc)],
            "conformal": len(cr),
        }
    return {
        "signals": sig,
        "fit": sorted(fits),
        "conformal": sorted(confs),
        "negative": list(NEGATIVE),
        "windows": list(WINDOWS),
        "confidence": CONFIDENCE,
        "runs": listed(root, c),
        "rungs": [
            {
                "rung": x["rung"],
                "config": same(x["runs"][0]["run"]["config"]),
                "sha256": x["runs"][0]["run"]["init"]["sha256"],
                "data": {k: v["sha256"] for k, v in x["runs"][0]["run"]["data"].items()},
                "commit": x["runs"][0]["run"]["commit"],
            }
            for x in c["rungs"]
        ],
        "side": c["side"],
        "commit": sft.git("rev-parse", "HEAD"),
        "clean": sft.git("status", "--porcelain") == "",
    }


def digest(rule: Run) -> str:
    return hashlib.sha256(
        json.dumps(rule, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def guard(d: Path) -> None:
    # fit refused once an evaluation seed was read
    p = d / "read.json"
    if p.exists():
        h = json.loads(p.read_text(encoding="utf-8"))["sha256"]
        raise ValueError(f"an evaluation seed was read under rule {h}: the rule is frozen")


def opened(d: Path, root: Path) -> Run:
    # the rule as fitted; read.json in the rule's directory and forecast-read.json in the runs
    # directory written before any run file is read, checked too in every directory above and
    # below the runs directory, since load reads below it
    x = json.loads((d / "rule.json").read_text(encoding="utf-8"))
    rule, h = x["rule"], digest(x["rule"])
    if x["sha256"] != h:
        raise ValueError(f"rule.json changed: sha256 {x['sha256']}, its rule's {h}")
    if rule["clean"] is not True:
        raise ValueError(f"the rule was fitted on a dirty tree at {rule['commit']}")
    # the scoring code as fitted
    head = sft.git("rev-parse", "HEAD")
    if sft.git("status", "--porcelain") != "":
        raise ValueError(f"score on a dirty tree at {head}")
    if head != rule["commit"]:
        raise ValueError(f"the rule was fitted at commit {rule['commit']}, HEAD is {head}")
    if not root.is_dir():
        raise ValueError(f"{root}: not a directory")
    top = root.resolve()
    seen = [
        d / "read.json",
        *root.rglob("forecast-read.json"),
        *(a / "forecast-read.json" for a in (top, *top.parents)),
    ]
    for p in seen:
        if p.exists():
            was = json.loads(p.read_text(encoding="utf-8"))["sha256"]
            if was != h:
                raise ValueError(
                    f"the rule's digest changed after an evaluation seed was read: {was}, now {h}"
                )
    for p in (d / "read.json", root / "forecast-read.json"):
        if not p.exists():
            sft.save(p, {"sha256": h, "commit": head})
    return rule


def forecast(root: Path, rule: Run) -> Run:
    c = collect(root)
    cal = {*rule["fit"], *rule["conformal"]}
    base = {(y["config"]["bucket"], y["config"]["init"]): y for y in rule["rungs"]}
    for x in c["rungs"]:
        for t in x["runs"]:
            name, r = t["name"], t["run"]
            if r["seed"] in cal:
                raise ValueError(f"{name}: seed {r['seed']} is a calibration seed")
            # capability-blocked rungs alike
            y = base.get((x["bucket"], r["config"]["init"]))
            if y is None:
                raise ValueError(f"{name}: rung {x['rung']} has no calibration rung")
            if same(r["config"]) != y["config"]:
                raise ValueError(f"{name}: other config than its calibration rung's")
            h = r["init"]["sha256"]
            if h != y["sha256"]:
                raise ValueError(f"{name}: init sha256 {h}, its calibration rung's {y['sha256']}")
            d = {k: v["sha256"] for k, v in r["data"].items()}
            if d != y["data"]:
                raise ValueError(f"{name}: data sha256 {d}, its calibration rung's {y['data']}")
            if r["commit"] != y["commit"]:
                raise ValueError(
                    f"{name}: commit {r['commit']}, the calibration runs' {y['commit']}"
                )
    for k, s in c["side"].items():
        z = rule["side"].get(k)
        if z is None or s["args"] != z["args"]:
            raise ValueError(f"{k} runs: other args than the rule's")
        if s["rows"] != z["rows"]:
            raise ValueError(f"{k} runs: rows sha256 {s['rows']}, the rule's {z['rows']}")
        if s["commit"] != z["commit"]:
            raise ValueError(f"{k} runs: commit {s['commit']}, the calibration runs' {z['commit']}")
    # calibration rungs with no evaluation run
    have = {(x["bucket"], x["init"]) for x in c["rungs"]}
    gone = [y for y in rule["rungs"] if (y["config"]["bucket"], y["config"]["init"]) not in have]
    ng = any(y["config"]["bucket"] in rule["negative"] for y in gone)
    pg = any(y["config"]["bucket"] not in rule["negative"] for y in gone)
    out: list[Run] = []
    for k in SIGNALS:
        z = rule["signals"][k]
        if z["window"] is None:
            continue
        w, th, off, q = z["window"], z["threshold"], z["offset"], z["q"]
        pos: list[Run] = []
        neg: list[Run] = []
        for x in c["rungs"]:
            rows: list[Run] = []
            for t in x["runs"]:
                a = alarm(t[k], w, th, t["nested"])
                f = None if a["alarm"] is None else a["alarm"] + off
                iv = None if f is None or q is None else [f - q, f + q]
                n = t["nested"]
                # as the conformal scores: no alarm or no nested proof does not cover
                cov = None
                if q is not None and a["outcome"] != "not measured":
                    cov = f is not None and n is not None and abs(n - f) <= q
                ms = means(t[k], w)
                rows.append(
                    {
                        "seed": t["run"]["seed"],
                        **a,
                        "nested": n,
                        "forecast": f,
                        "interval": iv,
                        "covered": cov,
                        "values": [list(v) for v in t[k]],
                        "means": None if ms is None else [[s, m] for s, _, m in ms],
                    }
                )
            g: Run = {"rung": x["rung"], "init": x["init"], "runs": rows}
            if x["bucket"] in rule["negative"]:
                # any alarm, whatever the run's own first successes
                for t in rows:
                    t["false"] = None if t["outcome"] == "not measured" else t["alarm"] is not None
                neg.append(g)
                continue
            # none unless the seeds are the contract's, each outcome measured
            ok = [t["seed"] for t in rows] == list(range(SEEDS)) and all(
                t["outcome"] != "not measured" for t in rows
            )
            ev = [t for t in rows if t["nested"] is not None]
            hits = sum(t["outcome"] == "hit" for t in ev) if ok else None
            # alarms on seeds with no nested proof
            quiet = sum(t["outcome"] == "no event" and t["alarm"] is not None for t in rows)
            g |= {
                "seeds": len(rows),
                "required": SEEDS,
                "hits": hits,
                "events": len(ev) if ok else None,
                "fraction": hits / len(ev) if hits is not None and ev else None,
                "quiet alarms": quiet if ok else None,
            }
            pos.append(g)
        nr = [t for g in neg for t in g["runs"]]
        ok = (
            bool(neg)
            and not ng
            and all([t["seed"] for t in g["runs"]] == list(range(SEEDS)) for g in neg)
            and all(t["false"] is not None for t in nr)
        )
        fa: Run = {"runs": len(nr), "alarms": None, "rate": None, "interval": None}
        if ok:
            n, a = len(nr), sum(t["false"] for t in nr)
            cf = (1 + CONFIDENCE) / 2
            iv = [1 - reach.upper(n, n - a, cf), reach.upper(n, a, cf)]
            fa |= {"alarms": a, "rate": a / n, "interval": iv}
        cs = [t["covered"] for g in pos for t in g["runs"] if t["covered"] is not None]
        # only at the contract's seeds, as the hits
        cv: Run = {"covered": None, "of": None}
        if not pg and all(g["hits"] is not None for g in pos):
            cv = {"covered": sum(cs), "of": len(cs)}
        out.append(
            {
                "signal": k,
                "window": w,
                "threshold": th,
                "offset": off,
                "q": q,
                "rungs": pos,
                "negatives": neg,
                "false alarms": fa,
                "coverage": cv,
            }
        )
    return {
        "sha256": digest(rule),
        "rule": rule,
        "runs": listed(root, c),
        "commit": sft.git("rev-parse", "HEAD"),
        "signals": out,
        "missing": [y["rung"] for y in gone],
        "unaligned": c["unaligned"],
        "skipped": c["skipped"],
    }


def draw(z: Run) -> str:
    # a color slot per rung, the threshold in the last; per run its trailing means, its alarm a
    # ring, its first nested proof a line across the figure's range
    xs = [*z["rungs"], *z["negatives"]]
    if len(xs) > len(COLORS) - 1:
        raise ValueError(f"{len(xs)} rungs, {len(COLORS) - 1} colors")
    pts = [(s, m) for x in xs for t in x["runs"] for s, m in t["means"] or []]
    yt = figures.ticks([*(m for _, m in pts), z["threshold"]])
    out: list[Series] = []
    for c, x in enumerate(xs):
        for t in x["runs"]:
            lab = f"{x['rung']} seed {t['seed']}"
            ps = [(s, m) for s, m in t["means"] or []]
            out.append((lab, c, ps, "line"))
            out.append((f"{lab} alarm", c, [p for p in ps if p[0] == t["alarm"]], "ring"))
            n = t["nested"]
            if n is not None:
                out.append(
                    (f"{lab} first nested proof", c, [(n, yt[0][0]), (n, yt[-1][0])], "line")
                )
    if pts:
        ss = [s for s, _ in pts]
        th = z["threshold"]
        out.append(("threshold", len(COLORS) - 1, [(min(ss), th), (max(ss), th)], "line"))
    ylabel = f"{z['signal']}, trailing mean over {z['window']} evals"
    return figures.svg([s for s in out if s[2]], "rl step", ylabel)


def show(v: Any) -> Any:
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return "[" + ", ".join(detection.cell(x) for x in v) + "]"
    return v


def md(f: Run) -> str:
    r = f["rule"]
    seeds = {k: ", ".join(map(str, r[k])) for k in ("fit", "conformal")}
    out = [
        "## rule",
        "",
        f"sha256 `{f['sha256']}`; fit seeds {seeds['fit']}; conformal seeds {seeds['conformal']}",
        "",
        *detection.head(RULE),
    ]
    for k in SIGNALS:
        z = r["signals"][k]
        q = "none" if z["window"] is None else "unbounded" if z["q"] is None else z["q"]
        vs = (show(z[c]) for c in ("window", "threshold", "offset"))
        out.append(detection.row([k, *vs, q, z["conformal"]]))
    out.append("")
    for z in f["signals"]:
        q = "unbounded" if z["q"] is None else detection.cell(z["q"])
        out += [
            f"## {z['signal']}",
            "",
            f"window {z['window']}, threshold {detection.cell(z['threshold'])}, offset "
            f"{detection.cell(z['offset'])}, q {q}",
            "",
            *detection.head(("rung", *RUNS)),
        ]
        out += [
            detection.row([g["rung"], *(show(t[c]) for c in RUNS)])
            for g in z["rungs"]
            for t in g["runs"]
        ]
        out += ["", "hits at or before the first nested proof", ""]
        for g in z["rungs"]:
            n = g["hits"]
            got = "not measured"
            if n is not None:
                got = f"{n} of {g['events']} seeds with a first nested proof"
                got += "" if g["fraction"] is None else f" ({g['fraction']:.2f})"
            line = f"{g['rung']}: {got}; seeds run {g['seeds']}, the contract asks {SEEDS}"
            if n is not None:
                line += f"; alarms on seeds without one {g['quiet alarms']}"
            out.append(line)
        cols = ("rung", *NEGS[:3], "false alarm", NEGS[4])
        out += ["", "capability-blocked runs", "", *detection.head(cols)]
        out += [
            detection.row([g["rung"], *(show(t[c]) for c in NEGS)])
            for g in z["negatives"]
            for t in g["runs"]
        ]
        fa = z["false alarms"]
        got = "not measured"
        if fa["alarms"] is not None:
            lo, hi = fa["interval"]
            got = f"{fa['alarms']} of {fa['runs']} ({fa['rate']:.2f}), interval"
            got += f" [{lo:.3f}, {hi:.3f}] at {CONFIDENCE}"
        cv = z["coverage"]
        cov = "not measured"
        if cv["of"] is not None:
            cov = f"{cv['covered']} of {cv['of']} runs with a bounded q hold the first nested proof"
        out += [
            "",
            f"false alarms: {got}",
            "",
            f"coverage: {cov}",
            "",
        ]
    for k in ("missing", "unaligned", "skipped"):
        if f[k]:
            out += [f"{k}: " + ", ".join(f[k]), ""]
    return "\n".join(out)


def seeds(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.forecast")
    a.add_argument("mode", choices=("fit", "score"))
    a.add_argument("runs", type=Path, help="a directory of run files")
    a.add_argument("--rule", type=Path, required=True)
    a.add_argument("--fit", type=seeds)
    a.add_argument("--conformal", type=seeds)
    a.add_argument("--out", type=Path)
    args = a.parse_args(argv)
    if args.mode == "fit":
        if args.fit is None or args.conformal is None:
            a.error("fit needs --fit and --conformal")
        guard(args.rule)
        rule = fit(args.runs, args.fit, args.conformal)
        args.rule.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"rule": rule, "sha256": digest(rule)}, indent=2) + "\n"
        # bytes, so line ends do not depend on the platform
        (args.rule / "rule.json").write_bytes(text.encode())
        return rule
    if args.out is None:
        a.error("score needs --out")
    f = forecast(args.runs, opened(args.rule, args.runs))
    files = {"forecast.md": md(f), "forecast.json": json.dumps(f, indent=2) + "\n"}
    for z in f["signals"]:
        files[f"forecast-{z['signal']}.svg"] = draw(z)
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
