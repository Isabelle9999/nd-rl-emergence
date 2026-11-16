"""the h3 figure and the saturation analysis from the run files of the round driver: per variant its
rounds from 1 in order, each round's chain checked before any number: its round file finished and
clean, nothing changed but the card, its runs at its commit and exactly the ones it names, rl and
its one baseline from its start, one rl and one baseline config in every round but seed, output
and init, one set of data digests, the runs it read unchanged, the supervised run fine-tuned from
round 1's init at the contract's share and passes on the round's carded discoveries, of one config
and one training and validation file in every round but its output and discoveries; per round the
rl-test fraction solved, any accepted at the last eval and at step 0 with a 95% t interval over the
contract's seeds, reach as h1 has it against the round's own baseline, as a fraction of seeds, the
plateau against the round before, per next
rung each seed's pooled p with its exact upper bound against SATURATION / B when its samples can
bound p there, the checker calls and fine-tune rows per round and cumulative, and rungs per round
not measured, since every round's rl is on n2

python -m nd_sandbox.eval.h3 <runs dir> --out=<dir>"""

import argparse
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from nd_sandbox.eval import figures, h2
from nd_sandbox.eval.contract import (
    AUG_PASSES,
    AUG_SHARE,
    ROUNDS,
    RULE_OF_THREE,
    RUNGS_PER_ROUND,
    SATURATION,
    SEEDS,
)
from nd_sandbox.eval.figures import Run, Series
from nd_sandbox.eval.reach import upper
from nd_sandbox.model import sft
from nd_sandbox.rl import rounds
from nd_sandbox.rl.rounds import SHARED, VARIANTS, earlier, where

# config keys an rl run may differ in from the other rounds' of its variant
FREE = ("seed", "out_dir", "init")
# and a fine-tune from the other rounds' of its variant
TUNED = ("out_dir", "aug_file", "max_iters", "lr_decay_iters")
COLUMNS = (
    "round",
    "seeds",
    "discovery rows",
    "solved",
    "accepted any",
    "start",
    "reach",
    "plateau",
    "B",
    "eval samples",
    "baseline samples",
    "probe samples",
    "fine-tune rows",
    "checker calls",
    "cumulative calls",
    "cumulative rows",
)
PER = ("round", "seed", "B", "solved", "accepted any", "start", "N", "bounded", "both")
NEXT = ("round", "rung", "kind", "seed", "n", "c", "p", "upper", "saturation / B", "below", "point")
BOUND = ("round", "rung", "kind", "every seed below", "every seed point", "saturated")


def found(root: Path) -> tuple[dict[str, int], list[str]]:
    # rounds per variant, from 1 with none missing; other directories skipped
    if not root.is_dir():
        raise ValueError(f"{root}: not a directory")
    n: dict[str, int] = dict.fromkeys(VARIANTS, 0)
    for v in VARIANTS:
        while where(root, v, n[v] + 1).is_dir():
            n[v] += 1
    skipped: list[str] = []
    for p in sorted(x for x in root.iterdir() if x.is_dir()):
        m = re.fullmatch(r"[a-z]+-([1-9][0-9]*)", p.name)
        t = int(m[1]) if m else 0
        vs = [v for v in VARIANTS if t and where(root, v, t) == p]
        if not vs:
            skipped.append(p.name)
        for v in vs:
            if t > n[v]:
                raise ValueError(f"{p.name} without {where(root, v, n[v] + 1).name}")
    return n, skipped


def chain(
    root: Path, v: str, t: int, cards: dict[tuple[str, int], str]
) -> tuple[Run, list[tuple[str, Run]], tuple[str, Run], list[tuple[str, Run]], Run | None]:
    # the round file, its rl runs, baseline and probes by name, and its supervised run
    d = where(root, v, t)
    r = rounds.state(d)
    if r.get("finished") is not True or r.get("clean") is not True:
        raise ValueError(f"{d.name}: round unfinished or not from a clean tree")
    want = "shared" if t <= SHARED else v
    if (r["t"], r["variant"]) != (t, want):
        raise ValueError(f"{d.name}: round {r['t']} of {r['variant']}, not {t} of {want}")
    bad = [x for x in r["changed"] if x != "docs/data.md"]
    if bad:
        raise ValueError(f"{d.name}: changed since the round before: {', '.join(bad)}")
    try:
        runs, skip = figures.load(d)
    except ValueError as e:
        raise ValueError(f"{d.name}: {e}") from e
    # the supervised run alone has no first events
    sub = [Path(r["sft"]).name] if r["sft"] else []
    if skip != sub:
        raise ValueError(f"{d.name}: run files without first events {skip}, not {sub}")
    rl = [(n, x) for n, x in runs if x["config"]["max_steps"] > 0]
    if not r["base"]:
        raise ValueError(f"{d.name}: no baseline of its start")
    bn = Path(r["base"]).name
    bs = [(n, x) for n, x in runs if x["config"]["max_steps"] == 0 and n == bn]
    probes = [(n, x) for n, x in runs if x["config"]["max_steps"] == 0 and n != bn]
    for got, k, named in (
        (rl, "rl", r["rl"]),
        (bs, "base", [r["base"]]),
        (probes, "next", r["next"]),
    ):
        names, want = sorted(n for n, _ in got), sorted(Path(p).name for p in named)
        if names != want:
            raise ValueError(f"{d.name}: {k} runs {names}, the round names {want}")
    if not rl:
        raise ValueError(f"{d.name}: no rl run")
    # the start itself on the rl runs' rung
    base = bs[0]
    b, h = base[1]["config"]["bucket"], base[1]["init"]["sha256"]
    if (b, h) != (rl[0][1]["config"]["bucket"], r["start"]["sha256"]):
        raise ValueError(
            f"{d.name}/{bn}: bucket {b}, init sha256 {h}, not the rl bucket from the round's start"
        )
    for n, x in runs:
        if x["commit"] != r["commit"]:
            raise ValueError(f"{d.name}/{n}: commit {x['commit']}, its round's {r['commit']}")
    for n, x in rl:
        if x["init"]["sha256"] != r["start"]["sha256"]:
            raise ValueError(
                f"{d.name}/{n}: init sha256 {x['init']['sha256']}, the round's start "
                f"{r['start']['sha256']}"
            )
    # the rl runs of the rounds it reads, in order, unchanged since
    want_read = [(s, Path(p)) for s in earlier(v, t) for p in rounds.state(where(root, v, s))["rl"]]
    if [(x["round"], Path(x["path"])) for x in r["read"]] != want_read:
        raise ValueError(f"{d.name}: read names other runs than the rl runs of {earlier(v, t)}")
    for x in r["read"]:
        p = where(root, v, x["round"]) / Path(x["path"]).name
        for k, f in (("run", "run.json"), ("proofs", "proofs.jsonl")):
            if rounds.sha(p / f) != x[k]:
                raise ValueError(
                    f"{d.name}: {p.parent.name}/{p.name}/{f} changed since it was read"
                )
    if t == 1:
        if (
            r["sft"] is not None
            or r["data"] is not None
            or r["start"]["sha256"] != r["init"]["sha256"]
        ):
            raise ValueError(f"{d.name}: round 1 fine-tuned or not from its init")
        return r, rl, base, probes, None
    if r["sft"] is None:
        raise ValueError(f"{d.name}: no supervised run")
    # every rl run's checkpoint unchanged, one supervised run
    ss = [h2.supervised(f"{d.name}/{n}", x) for n, x in rl]
    s = ss[0]
    if s["commit"] != r["commit"]:
        raise ValueError(f"{d.name}: its supervised run at commit {s['commit']}, the round's")
    first = rounds.state(where(root, v, 1))["init"]["sha256"]
    got = s["init"]["sha256"] if s.get("init") else None
    if got != first:
        raise ValueError(f"{d.name}: its supervised run from init sha256 {got}, round 1's {first}")
    c = s["config"]
    share = (c["aug_share"], c["aug_passes"])
    if share != (AUG_SHARE, AUG_PASSES):
        raise ValueError(
            f"{d.name}: share and passes {share}, the contract's {AUG_SHARE, AUG_PASSES}"
        )
    if c["aug_file"] != rounds.name(v, t):
        raise ValueError(
            f"{d.name}: its supervised run on {c['aug_file']}, not {rounds.name(v, t)}"
        )
    a, w = s["data"]["aug"], r["data"]
    if (a["rows"], a["sha256"]) != (w["rows"], w["sha256"]):
        raise ValueError(
            f"{d.name}: its supervised run on {a['rows']} rows, sha256 {a['sha256']}, the round's "
            f"{w['rows']} rows, sha256 {w['sha256']}"
        )
    sft.carded(Path(a["path"]), a["rows"], a["sha256"], cards)
    return r, rl, base, probes, s


def measure(r: Run) -> Run:
    # h2's measures, any accepted at the last eval and the budget
    last = figures.tests(r["evals"][-1], "rl-test")
    acc = sum(v["c"] > 0 for v in last.values()) / len(last)
    return {"seed": r["seed"], **h2.measures(r), "accepted any": acc, "B": r["B"]}


def probe(x: Run, b: int) -> Run:
    # pooled over the rl-test theorems of its one eval, against saturation over its policy's b
    t = figures.tests(x["evals"][-1], "rl-test")
    n, c = sum(v["n"] for v in t.values()), sum(v["c"] for v in t.values())
    u, th = upper(n, c), SATURATION / b
    # none unless n can bound p below it
    ok = n * SATURATION >= RULE_OF_THREE * b
    return {
        "n": n,
        "c": c,
        "p": c / n,
        "upper": u,
        "threshold": th,
        "below": u < th if ok else None,
        "point": c / n < th if ok else None,
    }


def samples(runs: Sequence[tuple[str, Run]]) -> int:
    return sum(v["n"] for _, x in runs for e in x["evals"] for v in e["theorem"].values())


def h3(root: Path) -> Run:
    n, skipped = found(root)
    cards = sft.card(sft.CARD)
    out: list[Run] = []
    for v in VARIANTS:
        # one rl and one baseline config, so b is one, one data and one fine-tune
        cfg: dict[str, Run] = {}
        rs: list[Run] = []
        calls = rows = 0
        for t in range(1, n[v] + 1):
            d = where(root, v, t)
            r, rl, base, probes, s = chain(root, v, t, cards)
            # the driver's config but its round and variant
            rc = {a: y for a, y in r["config"].items() if a not in ("t", "variant")}
            if cfg.setdefault("round", rc) != rc:
                raise ValueError(f"{d.name}: other round config than its variant's")
            for k, name, x in [*(("rl", m, x) for m, x in rl), ("base", *base)]:
                same = {a: y for a, y in x["config"].items() if a not in FREE}
                if cfg.setdefault(k, same) != same:
                    raise ValueError(f"{d.name}/{name}: other config than its variant's")
                data = {a: y["sha256"] for a, y in x["data"].items()}
                if cfg.setdefault("data", data) != data:
                    raise ValueError(f"{d.name}/{name}: other data than its variant's")
            ft = 0
            if s is not None:
                c, sn = s["config"], f"{d.name}/{Path(r['sft']).name}"
                # the steps sft sets from the discoveries' rows, the rest fixed
                steps, want = (c["max_iters"], c["lr_decay_iters"]), s["data"]["aug"]["steps"]
                if steps != (want, want):
                    raise ValueError(f"{sn}: max and decay iters {steps}, its {want} steps")
                tune = {a: y for a, y in c.items() if a not in TUNED}
                tune |= {"train": s["data"]["train"]["sha256"], "val": s["data"]["val"]["sha256"]}
                if cfg.setdefault("sft", tune) != tune:
                    raise ValueError(f"{sn}: other fine-tune than its variant's")
                ft = c["max_iters"] * c["batch_size"] * c["gradient_accumulation_steps"]
            ms = sorted((measure(x) for _, x in rl), key=lambda m: m["seed"])
            # none unless the seeds are the contract's
            ok = [m["seed"] for m in ms] == list(range(SEEDS))
            ks = ("solved", "start", "accepted any")
            iv = {k: h2.interval([m[k] for m in ms]) if ok else None for k in ks}
            # reach as h1 has it: bounded by the start's baseline at n of at least b, then solved
            hs = sorted((figures.h1(x, base[1]) for _, x in rl), key=lambda z: z["seed"])
            reach = figures.found(hs)
            prev = rs[-1]["solved"] if rs else None
            cur = iv["solved"]
            plateau = None if prev is None or cur is None else cur["low"] <= prev["mean"]
            # each probe on the last policy of one rl run
            pol: dict[str, list[Run]] = {}
            for _, x in rl:
                pol.setdefault(x["evals"][-1]["policy"], []).append(x)
            by = dict(probes)
            per: dict[str, list[Run]] = {}
            for p in r["next"]:
                name = Path(p).name
                x = by[name]
                ps = pol.get(x["init"]["sha256"], [])
                if len(ps) != 1:
                    raise ValueError(
                        f"{d.name}/{name}: init sha256 {x['init']['sha256']}, the last policy of "
                        f"{len(ps)} rl runs of its round"
                    )
                row = {"seed": ps[0]["seed"], **probe(x, ps[0]["B"])}
                per.setdefault(x["config"]["bucket"], []).append(row)
            nxt: list[Run] = []
            for b, g in per.items():
                g.sort(key=lambda z: z["seed"])
                good = [z["seed"] for z in g] == list(range(SEEDS)) and all(
                    z["point"] is not None for z in g
                )
                pt = all(z["point"] for z in g) if good else None
                nxt.append(
                    {
                        "rung": b,
                        "kind": "length" if b.endswith("long") else "rule",
                        "runs": g,
                        "bounded": all(z["below"] for z in g) if good else None,
                        "point": pt,
                        "saturated": None if plateau is None or pt is None else plateau and pt,
                    }
                )
            # one checker call per rollout and per eval, baseline or probe sample
            cost: Run = {
                "rl": sum(x["B"] for _, x in rl),
                "evals": samples(rl),
                "base": samples([base]),
                "probes": samples(probes),
            }
            cost["calls"] = cost["rl"] + cost["evals"] + cost["base"] + cost["probes"]
            cost["rows"] = ft
            calls, rows = calls + cost["calls"], rows + ft
            cost["cumulative"] = {"calls": calls, "rows": rows}
            rs.append(
                {
                    "t": t,
                    "dir": d.name,
                    "commit": r["commit"],
                    "rows": r["data"]["rows"] if r["data"] else 0,
                    "seeds": len(ms),
                    "required": SEEDS,
                    **iv,
                    "runs": ms,
                    "reach": reach,
                    "plateau": plateau,
                    "cost": cost,
                    "next": nxt,
                }
            )
        # rl on n2 every round, so no rung is reached per round
        out.append(
            {
                "variant": v,
                "rounds": n[v],
                "required": ROUNDS,
                "rungs per round": None,
                "rungs required": RUNGS_PER_ROUND,
                "round": rs,
            }
        )
    return {"skipped": skipped, "h3": out}


def flag(x: bool | None) -> str:
    return "not measured" if x is None else "yes" if x else "no"


def head(cols: Sequence[str]) -> list[str]:
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def md(f: Run) -> str:
    out: list[str] = []
    for x in f["h3"]:
        out += [f"## {x['variant']}", ""]
        k = x["rungs per round"]
        out += [f"rounds run {x['rounds']}, the contract asks {x['required']}", ""]
        out += [
            f"rungs per round {'not measured' if k is None else k}, the contract asks "
            f"{x['rungs required']}",
            "",
            *head(COLUMNS),
        ]
        for r in x["round"]:
            c, g = r["cost"], r["reach"]
            got = "not measured" if g["found"] is None else f"{g['found']} of {r['seeds']}"
            got += "" if g["found"] is None else f" ({g['fraction']:.2f})"
            out.append(
                f"| {r['t']} | {r['seeds']} of {r['required']} | {r['rows']} | "
                f"{h2.cell(r['solved'], 3)} | {h2.cell(r['accepted any'], 3)} | "
                f"{h2.cell(r['start'], 3)} | {got} | {flag(r['plateau'])} | {r['runs'][0]['B']} | "
                f"{c['evals']} | {c['base']} | {c['probes']} | {c['rows']} | {c['calls']} | "
                f"{c['cumulative']['calls']} | {c['cumulative']['rows']} |"
            )
        out += ["", *head(PER)]
        for r in x["round"]:
            out += [
                f"| {r['t']} | {m['seed']} | {m['B']} | {m['solved']:.3f} | "
                f"{m['accepted any']:.3f} | {m['start']:.3f} | {z['N']} | {z['bounded']} | "
                f"{z['both']} |"
                for m, z in zip(r["runs"], r["reach"]["rows"], strict=True)
            ]
        out += ["", *head(NEXT)]
        for r in x["round"]:
            out += [
                f"| {r['t']} | {y['rung']} | {y['kind']} | {z['seed']} | {z['n']} | {z['c']} | "
                f"{z['p']:.3g} | {z['upper']:.3g} | {z['threshold']:.3g} | {flag(z['below'])} | "
                f"{flag(z['point'])} |"
                for y in r["next"]
                for z in y["runs"]
            ]
        out += ["", *head(BOUND)]
        for r in x["round"]:
            out += [
                f"| {r['t']} | {y['rung']} | {y['kind']} | {flag(y['bounded'])} | "
                f"{flag(y['point'])} | {flag(y['saturated'])} |"
                for y in r["next"]
            ]
        out.append("")
    if f["skipped"]:
        out += ["skipped: " + ", ".join(f["skipped"]), ""]
    return "\n".join(out)


def colored(series: Sequence[Series]) -> list[Series]:
    # a color slot per label, in order; empty series left out
    slot: dict[str, int] = {}
    for s in series:
        if s[2]:
            slot.setdefault(s[0], len(slot))
    if len(slot) > len(figures.COLORS):
        raise ValueError(f"{len(slot)} series, {len(figures.COLORS)} colors")
    return [(a, slot[a], p, k) for a, _, p, k in series if p]


def draw(f: Run) -> tuple[str, str]:
    reach: list[Series] = []
    nxt: list[Series] = []
    sat: set[tuple[float, float]] = set()
    for x in f["h3"]:
        v, rs = x["variant"], x["round"]
        mean = [(float(r["t"]), r["solved"]["mean"]) for r in rs if r["solved"]]
        reach.append((f"{v} mean", 0, mean, "line"))
        reach.append(
            (f"{v} seeds", 0, [(float(r["t"]), m["solved"]) for r in rs for m in r["runs"]], "dot")
        )
        # bounded by the round's start and solved, per seed; the seeds with one
        both = [(float(r["t"]), z["both"] / z["evaluated"]) for r in rs for z in r["reach"]["rows"]]
        reach.append((f"{v} bounded and solved", 0, both, "ring"))
        fr = [(float(r["t"]), r["reach"]["fraction"]) for r in rs]
        reach.append((f"{v} seeds reaching", 0, [p for p in fr if p[1] is not None], "line"))
        for r in rs:
            for y in r["next"]:
                pts = [(float(r["t"]), math.log10(z["upper"])) for z in y["runs"]]
                nxt.append((f"{v} {y['rung']}", 0, pts, "dot"))
                sat |= {(float(r["t"]), math.log10(z["threshold"])) for z in y["runs"]}
    nxt.append(("saturation / B", 0, sorted(sat), "line"))
    n = max((x["rounds"] for x in f["h3"]), default=0)
    xt = [(float(t), str(t)) for t in range(1, n + 1)]
    return (
        figures.svg(colored(reach), "round", "fraction of rl-test theorems or of seeds", xt),
        figures.svg(colored(nxt), "round", "log10 upper bound on p, next rung", xt),
    )


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.h3")
    a.add_argument("runs", type=Path, help="a directory of round directories")
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args(argv)
    f = h3(args.runs)
    reach, nxt = draw(f)
    files = {"h3.md": md(f), "h3.json": json.dumps(f, indent=2) + "\n"}
    files |= {"h3-reach.svg": reach, "h3-next.svg": nxt}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
