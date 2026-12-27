"""the h3 table, figure and saturation analysis from the run files of the round driver: per variant
its rounds from 1 in order, round t on rung t, each seed an independent chain, each round checked
before any number: its round file finished and clean, nothing changed but the card, its runs at its
commit and exactly the ones its chains name, each chain's rl run from its start on the round's rung
and from round 2 its probe from its start on it, per start one baseline on the rung after rl, its
draw as h1's, on the rl-test theorems its chains solve, or none when they solve none, one config
per role in every round but seed, output, init, bucket and take, a baseline's keys and samples too,
one take per bucket, the probes at the round's p_next, one set of data digests and one system, the
runs each chain read unchanged, each chain's supervised run
fine-tuned from round 1's init at its seed and the contract's share and passes on its carded
discoveries, of one config and one training and validation file in every round, the validation
file that of round 1's base run, the run file beside its init, or with no
discoveries none and its start round 1's init; the h1 rung runs of any control directory from
round 1's init at the round's configs, take, data and system and with no rl code changed since
their commit, read as the h1 table reads them, a baseline on listed keys against its rung's solved
keys, their reach beside the round's; per round the
rl-test fraction solved, any accepted at the last eval and at step 0 with a 95% t interval over the
contract's seeds, the chains that reached the round's rung as h1 has it against their own start's
baseline and those that plateaued, each as a fraction of chains, and the plateaued chains whose
start has p on the rung below SATURATION / B, with the exact upper bound beside it; per chain its
forgetting, its fine-tune's rise in validation loss from its start less its none arm's, the same
steps on training rows alone beside it, of its config, init and files, 0 without a fine-tune, on
every row its variant reads, and at k0 rows, its round 2 rows: the rise of
its fine-tune on them, round 2's own and from round 3 one on a uniform sample of k0 of its rows,
none below k0, less that of its reference arm, fine-tuned alike on the same keys in order, each
row an oracle proof of its theorem, each file's distinct texts beside it as the round file records
them; from round 3 per chain its rise at k0 from round 2, and over
the chains their mean with a 95% t interval, collapsed when that lies above 0 and else not
detected, none unless every chain of the contract's seeds has one; per variant the chains that
compounded, reaching their rung at every round to ROUNDS with discoveries at every round from 2,
and their rungs per round; the checker calls and fine-tune rows, the none arms' too, per round
and cumulative; every fine-tune at one ft_peak, the peak sweep's choice, from its init, of its
recipe, code and system and on its training and validation files, re-warmed over 1% of its steps,
the none arms of its recipe, code and system too

python -m nd_sandbox.eval.h3 <runs dir> --ft_sweep <choice file> --out=<dir> [--control <h1 runs
dir> ...]"""

import argparse
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from nd_sandbox.data import augment
from nd_sandbox.eval import figures, h2, sweep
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
from nd_sandbox.rl import grpo, rounds
from nd_sandbox.rl.rounds import RUNGS, SHARED, VARIANTS, earlier, where

# config keys a run may differ in from the other runs of its role and variant
FREE = ("seed", "out_dir", "init")
# and from the other rounds', which climb other rungs
RUNG = ("bucket", "eval_take")
# and a fine-tune from the other rounds' and chains' of its variant
TUNED = ("seed", "out_dir", "aug_file", "max_iters", "lr_decay_iters", "warmup_iters")
# and its none arm from it
NONE = ("out_dir", "aug_file", "none_rows")
# what an rl run executes, which a control's commit may not change
CODE = (
    *(x for x in sweep.CODE if x.startswith("nd_sandbox/")),
    "nd_sandbox/rl/",
    "configs/rl_",
    grpo.BASELINE,
)
COLUMNS = (
    "round",
    "rung",
    "kind",
    "seeds",
    "discovery rows",
    "solved",
    "accepted any",
    "start",
    "reached",
    "plateaued",
    "saturated",
    "bound below",
    "collapse",
    "collapsed",
    "B",
    "eval samples",
    "baseline samples",
    "probe samples",
    "fine-tune rows",
    "checker calls",
    "cumulative calls",
    "cumulative rows",
)
PER = (
    "round",
    "seed",
    "rows",
    "B",
    "solved",
    "accepted any",
    "start",
    "N",
    "bounded",
    "both",
    # the variant's regime, on every row it reads
    "forgetting, regime",
    "k0",
    "forgetting at k0 over reference",
    "rise from round 2",
    "distinct texts at k0, reference",
)
CONTROL = ("round", "rung", "reached", "reached from sft-m alone")
PROBE = (
    "round",
    "rung",
    "kind",
    "seed",
    "n",
    "c",
    "p",
    "upper",
    "saturation / B",
    "below",
    "point",
)


def kind(b: str) -> str:
    # what a rung adds to n2
    m = re.fullmatch(r"n[0-9]+(-long)?", b)
    if m is None:
        raise ValueError(f"{b}: neither a nesting nor a length rung")
    return "length" if m[1] else "nesting"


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


def read(d: Path, p: str) -> tuple[str, Run]:
    # a supervised run of the round by its path, finished from a clean tree
    name = f"{d.name}/{Path(p).name}"
    s: Run = json.loads((d / Path(p).name / "run.json").read_text(encoding="utf-8"))
    if s.get("clean") is not True or s.get("stopped") != "max_iters":
        raise ValueError(f"{name}: unfinished or not from a clean tree")
    return name, s


def tuned(
    sn: str,
    s: Run,
    commit: str,
    first: str,
    k: int,
    f: str,
    w: Run,
    cards: dict[tuple[str, int], str],
) -> None:
    # a fine-tune at the round's commit from round 1's init at seed k, at the contract's share and
    # passes, on f of w's rows and sha256, in the card
    if s["commit"] != commit:
        raise ValueError(f"{sn}: at commit {s['commit']}, the round's {commit}")
    g = s["init"]["sha256"] if s.get("init") else None
    if g != first:
        raise ValueError(f"{sn}: from init sha256 {g}, round 1's {first}")
    sc = s["config"]
    if sc["seed"] != k:
        raise ValueError(f"{sn}: seed {sc['seed']}, its chain's {k}")
    share = (sc["aug_share"], sc["aug_passes"])
    if share != (AUG_SHARE, AUG_PASSES):
        raise ValueError(f"{sn}: share and passes {share}, the contract's {AUG_SHARE, AUG_PASSES}")
    if sc["aug_file"] != f:
        raise ValueError(f"{sn}: on {sc['aug_file']}, not {f}")
    a = s["data"]["aug"]
    if (a["rows"], a["sha256"]) != (w["rows"], w["sha256"]):
        raise ValueError(
            f"{sn}: on {a['rows']} rows, sha256 {a['sha256']}, its chain's {w['rows']} rows, "
            f"sha256 {w['sha256']}"
        )
    sft.carded(Path(a["path"]), a["rows"], a["sha256"], cards)


def arm(d: Path, p: str, sn: str, s: Run, rows: int, commit: str) -> tuple[str, Run]:
    # a fine-tune's none arm: its config, init and files, on training rows alone for the steps of
    # its rows
    nn, z = read(d, p)
    if z["commit"] != commit:
        raise ValueError(f"{nn}: at commit {z['commit']}, the round's {commit}")
    zc = z["config"]
    mine, want = ({a: y for a, y in q.items() if a not in NONE} for q in (zc, s["config"]))
    if (zc["aug_file"], zc["none_rows"], mine) != ("", rows, want):
        raise ValueError(f"{nn}: not {sn}'s config on training rows alone for its {rows}")
    if (z["init"], z["data"]) != (s["init"], {a: s["data"][a] for a in ("train", "val")}):
        raise ValueError(f"{nn}: other init or data than {sn}'s")
    return nn, z


def forget(pair: Sequence[tuple[str, Run]]) -> float:
    # a fine-tune's rise in validation loss from its first eval to its last, less its none arm's
    ups: list[float] = []
    for sn, s in pair:
        it = [e["iter"] for e in s["evals"]]
        if (it[0], it[-1]) != (0, s["config"]["max_iters"]):
            raise ValueError(f"{sn}: evals at {it}, not 0 to its last step")
        ups.append(s["evals"][-1]["val"] - s["evals"][0]["val"])
    return ups[0] - ups[1]


def keyed(sn: str, a: Run, b: Run) -> list[int]:
    # a reference file b of k0 file a's keys in order, each the bytes its sha256 records; each
    # file's distinct texts, as the round records them
    ks: list[list[str]] = []
    ts: list[int] = []
    for x in (a, b):
        p = Path(x["path"])
        got = rounds.sha(p) if p.is_file() else None
        if got != x["sha256"]:
            raise ValueError(f"{sn}: {p} has sha256 {got}, the round's {x['sha256']}")
        rows = augment.read(p)
        ks.append([y["key"] for y in rows])
        ts.append(len({y["text"] for y in rows}))
        if ts[-1] != x.get("texts"):
            raise ValueError(f"{sn}: {p} has {ts[-1]} distinct texts, the round's {x.get('texts')}")
    if ks[0] != ks[1]:
        raise ValueError(f"{sn}: on other keys than {a['path']}, in order")
    return ts


def chain(root: Path, v: str, t: int, cards: dict[tuple[str, int], str]) -> tuple[Run, list[Run]]:
    # the round file and per chain its rl run, baseline and probe by name, and its supervised run
    d = where(root, v, t)
    r = rounds.state(d)
    if r.get("finished") is not True or r.get("clean") is not True:
        raise ValueError(f"{d.name}: round unfinished or not from a clean tree")
    want = "shared" if t <= SHARED else v
    if (r["t"], r["variant"]) != (t, want):
        raise ValueError(f"{d.name}: round {r['t']} of {r['variant']}, not {t} of {want}")
    if t > len(RUNGS):
        raise ValueError(f"{d.name}: round {t}, the ladder has {len(RUNGS)} rungs")
    bad = [x for x in r["changed"] if x != "docs/data.md"]
    if bad:
        raise ValueError(f"{d.name}: changed since the round before: {', '.join(bad)}")
    chs = r["chains"]
    seeds = [x["seed"] for x in chs]
    if seeds != list(range(len(chs))):
        raise ValueError(f"{d.name}: chains of seeds {seeds}, not their places")
    for x in chs:
        if not x["rl"]:
            raise ValueError(f"{d.name}: seed {x['seed']} without its rl run")
    try:
        runs, skip = figures.load(d)
    except ValueError as e:
        raise ValueError(f"{d.name}: {e}") from e
    for x in chs:
        if (x["sft"] is None) != (x["none"] is None):
            raise ValueError(f"{d.name}: seed {x['seed']} has one of a fine-tune and its none arm")
    # the supervised runs alone have no first events
    tune = ("sft", "none", "fixed_sft", "ref_sft")
    sub = sorted(Path(p).name for x in chs for p in (x[q] for q in tune) if p)
    if skip != sub:
        raise ValueError(f"{d.name}: run files without first events {skip}, not {sub}")
    bn = {Path(x["base"]).name for x in chs if x["base"]}
    got = {
        "rl": [n for n, x in runs if x["config"]["max_steps"] > 0],
        "base": [n for n, x in runs if x["config"]["max_steps"] == 0 and n in bn],
        "probe": [n for n, x in runs if x["config"]["max_steps"] == 0 and n not in bn],
    }
    named = {
        "rl": [Path(x["rl"]).name for x in chs],
        "base": sorted(bn),
        "probe": [Path(x["probe"]).name for x in chs if x["probe"]],
    }
    for k, names in got.items():
        a, b = sorted(names), sorted(named[k])
        if a != b:
            raise ValueError(f"{d.name}: {k} runs {a}, the round names {b}")
    for n, x in runs:
        if x["commit"] != r["commit"]:
            raise ValueError(f"{d.name}/{n}: commit {x['commit']}, its round's {r['commit']}")
    by = dict(runs)
    rung = RUNGS[t - 1][0]
    first = rounds.state(where(root, v, 1))["init"]["sha256"]
    out: list[Run] = []
    for k, x in enumerate(chs):
        n, h = Path(x["rl"]).name, x["start"]["sha256"]
        y = by[n]
        if y["seed"] != k:
            raise ValueError(f"{d.name}/{n}: seed {y['seed']}, its chain's {k}")
        if y["config"]["bucket"] != rung:
            raise ValueError(
                f"{d.name}/{n}: bucket {y['config']['bucket']}, round {t}'s rung {rung}"
            )
        if y["init"]["sha256"] != h:
            raise ValueError(
                f"{d.name}/{n}: init sha256 {y['init']['sha256']}, seed {k}'s start {h}"
            )
        # the start itself on the rung, on listed keys
        base: tuple[str, Run] | None = None
        if x["base"]:
            bs = Path(x["base"]).name
            base = (bs, by[bs])
            b = base[1]
            if (b["config"]["bucket"], b["init"]["sha256"]) != (rung, h):
                raise ValueError(
                    f"{d.name}/{bs}: bucket {b['config']['bucket']}, init sha256 "
                    f"{b['init']['sha256']}, not the rung from seed {k}'s start"
                )
            if "eval_keys" not in b:
                raise ValueError(f"{d.name}/{bs}: a baseline on no listed keys")
            grpo.draw_ok(f"{d.name}/{n}", b, y)
        # from round 2 its start itself on the rung at its seed, the model its rl climbs from
        ps: tuple[str, Run] | None = None
        if (x["probe"] is None) != (t == 1):
            raise ValueError(f"{d.name}: seed {k} probe {x['probe']}, one from round 2 alone")
        if x["probe"]:
            pn = Path(x["probe"]).name
            ps = (pn, by[pn])
            z = ps[1]
            if (z["config"]["bucket"], z["init"]["sha256"], z["seed"]) != (rung, h, k):
                raise ValueError(
                    f"{d.name}/{pn}: bucket {z['config']['bucket']}, init sha256 "
                    f"{z['init']['sha256']}, seed {z['seed']}, not the rung from seed {k}'s start"
                )
        # its own rl runs of the rounds it reads, in order, unchanged since
        want_read = [
            (s, Path(rounds.state(where(root, v, s))["chains"][k]["rl"])) for s in earlier(v, t)
        ]
        if [(z["round"], Path(z["path"])) for z in x["read"]] != want_read:
            raise ValueError(
                f"{d.name}: seed {k} read names other runs than its rl runs of {earlier(v, t)}"
            )
        for z in x["read"]:
            p = where(root, v, z["round"]) / Path(z["path"]).name
            for j, f in (("run", "run.json"), ("proofs", "proofs.jsonl")):
                if rounds.sha(p / f) != z[j]:
                    raise ValueError(
                        f"{d.name}: {p.parent.name}/{p.name}/{f} changed since it was read"
                    )
        c = {"seed": k, "rl": (n, y), "base": base, "probe": ps, "rows": 0, "k0": None}
        c |= {"sft": None, "none": None, "fixed": None, "ref": None, "texts": None}
        out.append(c)
        fx = [x[p] for p in ("k0", "fixed", "fixed_sft")]
        if t < 3 and fx != [None] * 3:
            raise ValueError(f"{d.name}: seed {k} has a fixed-size fine-tune before round 3")
        if t >= 3:
            # its fixed-size sample of k0, its round 2 rows, fine-tuned, none below k0 or at k0 0
            k0 = rounds.state(where(root, v, 2))["chains"][k]["data"]["rows"]
            if x["k0"] != k0:
                raise ValueError(f"{d.name}: seed {k} k0 {x['k0']}, its round 2 rows {k0}")
            m = x["data"]["rows"]
            if any((p is None) == (0 < k0 <= m) for p in fx[1:]):
                raise ValueError(
                    f"{d.name}: seed {k} fixed-size runs {fx[1:]} at {m} rows, its k0 {k0}"
                )
            c["k0"] = k0
        # its k0 file's reference arm, round 2's discoveries' or from round 3 its sample's, none
        # without that file
        kd = x["data"] if t == 2 and (x["data"] or {}).get("rows") else x["fixed"]
        if any((p is None) != (kd is None) for p in (x["ref"], x["ref_sft"])):
            raise ValueError(
                f"{d.name}: seed {k} reference {x['ref']}, run {x['ref_sft']}, its k0 file {kd}"
            )
        if t == 1:
            if x["sft"] is not None or x["data"] is not None or h != r["init"]["sha256"]:
                raise ValueError(f"{d.name}: round 1 fine-tuned or not from its init")
            continue
        if x["sft"] is None:
            # no discoveries: rl from round 1's init, as in round 1
            if x["data"] != rounds.NONE:
                raise ValueError(f"{d.name}: seed {k} has no supervised run")
            if h != first:
                raise ValueError(f"{d.name}: seed {k} has no discoveries, its start not the init")
            continue
        sn = f"{d.name}/{Path(x['sft']).name}"
        # the rl run's checkpoint unchanged
        s = h2.supervised(f"{d.name}/{n}", y)
        w = x["data"]
        tuned(sn, s, r["commit"], first, k, rounds.seeded(v, t, k), w, cards)
        c.update(sft=(sn, s), none=arm(d, x["none"], sn, s, w["rows"], r["commit"]))
        c["rows"] = w["rows"]
        # round 2's rows are its k0
        if t == 2:
            c["k0"] = w["rows"]
        if x["fixed"] is not None:
            got, k0 = x["fixed"]["rows"], c["k0"]
            if got != k0:
                raise ValueError(f"{d.name}: seed {k} sample of {got} rows, k0 {k0}")
            fs = read(d, x["fixed_sft"])
            tuned(*fs, r["commit"], first, k, rounds.sampled(v, t, k), x["fixed"], cards)
            c["fixed"] = fs
        if kd is not None:
            # as its k0 fine-tune is, on the same keys
            rs = read(d, x["ref_sft"])
            tuned(*rs, r["commit"], first, k, rounds.referred(v, t, k), x["ref"], cards)
            c["texts"] = keyed(rs[0], kd, x["ref"])
            c["ref"] = rs
    # per start one baseline or none, none only when its chains solve no rl-test theorem at
    # their last eval; each chain's want those keys, as h1 reads them
    starts: dict[str, list[int]] = {}
    for x in chs:
        starts.setdefault(x["start"]["sha256"], []).append(x["seed"])
    for ks in starts.values():
        names = sorted({str(chs[k]["base"]) for k in ks})
        if len(names) > 1:
            raise ValueError(f"{d.name}: seeds {ks} of one start name baselines {names}")
        # the init path the first chain's rl run was given, as the driver lists the keys
        want = figures.union(runs, rung, out[ks[0]]["rl"][1]["config"]["init"])[1]
        b = out[ks[0]]["base"]
        if b is None and want:
            raise ValueError(f"{d.name}: seeds {ks} solve {', '.join(want)}, no baseline")
        if b is not None and not want:
            raise ValueError(f"{d.name}/{b[0]}: a baseline, seeds {ks} solve none")
        for k in ks:
            out[k]["want"] = want
    return r, out


def control(dirs: Sequence[Path]) -> dict[str, tuple[list[tuple[Run, Run | None]], list[str]]]:
    # the h1 rung runs as the h1 table reads them, by bucket, one rung each, with its solved keys
    out: dict[str, tuple[list[tuple[Run, Run | None]], list[str]]] = {}
    for p in dirs:
        runs, _ = figures.load(p)
        for label, init, g in figures.rungs(runs):
            b = g[0][0]["config"]["bucket"]
            if label != b or b in out:
                raise ValueError(f"{p}: a second control of {b}")
            out[b] = (g, figures.union(runs, b, init)[1])
    return out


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


def part(k: int | None, n: int) -> str:
    if k is None:
        return "not measured"
    return f"{k} of {n}" + (f" ({k / n:.2f})" if n else "")


def h3(
    root: Path,
    ctl: Sequence[Path] = (),
    peak: float | None = None,
    init: str | None = None,
    recipe: Run | None = None,
) -> Run:
    # peak, init and recipe: the sweep's, every fine-tune's ft_peak, init sha256 and recipe when
    # given
    n, skipped = found(root)
    cards = sft.card(sft.CARD)
    cs = control(ctl)
    out: list[Run] = []
    peaks: set[float | None] = set()
    for v in VARIANTS:
        # one config per role and one take per bucket, so b is one; one data and one fine-tune
        cfg: dict[str, Run] = {}
        take: dict[str, int] = {}
        rs: list[Run] = []
        # round 2's forgetting, at its k0 rows, by seed
        f2: dict[int, float | None] = {}
        calls = rows = 0
        for t in range(1, n[v] + 1):
            d = where(root, v, t)
            r, chs = chain(root, v, t, cards)
            rung = RUNGS[t - 1][0]
            # the driver's config but its round and variant
            rc = {a: y for a, y in r["config"].items() if a not in ("t", "variant")}
            if cfg.setdefault("round", rc) != rc:
                raise ValueError(f"{d.name}: other round config than its variant's")
            # every run once, round 1's one baseline too
            role = {
                p[0]: (k, p[1])
                for ch in chs
                for k, p in [("rl", ch["rl"]), ("base", ch["base"]), ("probe", ch["probe"])]
                if p is not None
            }
            for m, (k, x) in role.items():
                c = x["config"]
                # every run of the variant on one system, so its chains and rounds compare
                sy = {y: x.get(y) for y in grpo.SYSTEM}
                if cfg.setdefault("system", sy) != sy:
                    raise ValueError(f"{d.name}/{m}: other system than its variant's")
                if k == "probe" and c["p_samples"] != r["config"]["p_next"]:
                    raise ValueError(
                        f"{d.name}/{m}: {c['p_samples']} samples, the round's p_next "
                        f"{r['config']['p_next']}"
                    )
                # a baseline's keys and samples per start, left to draw_ok and h1
                free = (*FREE, *RUNG, *(grpo.OVER if k == "base" else ()))
                same = {a: y for a, y in c.items() if a not in free}
                if cfg.setdefault(k, same) != same:
                    raise ValueError(f"{d.name}/{m}: other config than its variant's")
                b, e = c["bucket"], c["eval_take"]
                if take.setdefault(b, e) != e:
                    raise ValueError(f"{d.name}/{m}: eval take {e} on {b}, its variant's {take[b]}")
                data = {a: y["sha256"] for a, y in x["data"].items()}
                if cfg.setdefault("data", data) != data:
                    raise ValueError(f"{d.name}/{m}: other data than its variant's")
            for sn, s in [p for ch in chs for p in (ch["sft"], ch["fixed"], ch["ref"]) if p]:
                c = s["config"]
                # the steps sft sets from the discoveries' rows, the rest fixed
                steps, want = (c["max_iters"], c["lr_decay_iters"]), s["data"]["aug"]["steps"]
                if steps != (want, want):
                    raise ValueError(f"{sn}: max and decay iters {steps}, its {want} steps")
                w = c.get("warmup_iters")
                if w != sft.warmup(want):
                    raise ValueError(f"{sn}: warmup_iters {w}, 1% of its {want} steps")
                fp = c.get("ft_peak")
                if peak is not None and fp != peak:
                    raise ValueError(f"{sn}: ft_peak {fp}, the sweep's {peak}")
                peaks.add(fp)
                g = s["init"]["sha256"]
                if init is not None and g != init:
                    raise ValueError(f"{sn}: from init sha256 {g}, the sweep's {init}")
                if recipe is not None:
                    sweep.tied(sn, s, recipe)
                tune = {a: y for a, y in c.items() if a not in TUNED}
                tune |= {"train": s["data"]["train"]["sha256"], "val": s["data"]["val"]["sha256"]}
                if cfg.setdefault("sft", tune) != tune:
                    raise ValueError(f"{sn}: other fine-tune than its variant's")
                # the original validation file: round 1's base run's, beside its init
                i0 = rounds.state(where(root, v, 1))["init"]
                b0 = sweep.left(sn, Path(i0["path"]), i0["sha256"])["data"]["val"]["sha256"]
                if tune["val"] != b0:
                    raise ValueError(
                        f"{sn}: validation sha256 {tune['val']}, round 1's base run's {b0}"
                    )
            # the none arms of the sweep's system too, their code their fine-tunes'
            for nn, z in [ch["none"] for ch in chs if ch["none"]]:
                if recipe is not None:
                    sweep.tied(nn, z, recipe)
            # steps times rows a step, of every fine-tune and none arm
            ft = sum(
                c["max_iters"] * c["batch_size"] * c["gradient_accumulation_steps"]
                for ch in chs
                for p in (ch["sft"], ch["none"], ch["fixed"], ch["ref"])
                if p
                for c in [p[1]["config"]]
            )
            ms = [{**measure(ch["rl"][1]), "rows": ch["rows"]} for ch in chs]
            # none unless the seeds are the contract's
            ok = [m["seed"] for m in ms] == list(range(SEEDS))
            ks = ("solved", "start", "accepted any")
            iv = {k: h2.interval([m[k] for m in ms]) if ok else None for k in ks}
            # reached: the rung's rl-test theorems bounded by the chain's own start's baseline at
            # n of at least b, its keys its start's chains' solved, then solved; a plateau where
            # none is; a start's chains solving none 0 without a baseline, as figures.rows has it
            hs = [
                figures.h1(ch["rl"][1], ch["base"][1], want=ch["want"])
                if ch["base"]
                else {**figures.h1(ch["rl"][1], None), "both": 0}
                for ch in chs
            ]
            reach = figures.found(hs)
            flat = None if reach["found"] is None else [z["seed"] for z in hs if z["both"] == 0]
            plateau = {
                "found": None if flat is None else len(flat),
                "fraction": None if flat is None else len(flat) / len(hs),
            }
            # from round 2 each chain's start on the rung, the model its rl climbed from, against
            # saturation over its rl run's b
            nx = None
            if t >= 2:
                g = [{"seed": ch["seed"], **probe(ch["probe"][1], ch["rl"][1]["B"])} for ch in chs]
                good = [y["seed"] for y in g] == list(range(SEEDS))
                good = good and all(y["point"] is not None for y in g)
                nx = {"rung": rung, "kind": kind(rung), "runs": g, "measured": good}
            # the plateaued chains whose start has p on the rung below saturation over b, the
            # bound beside it
            sat = None
            if flat is not None and nx is not None and nx["measured"]:
                z = {y["seed"]: y for y in nx["runs"]}
                k, j = sum(z[s]["point"] for s in flat), sum(z[s]["below"] for s in flat)
                sat = {
                    "plateaued": len(flat),
                    "saturated": k,
                    "fraction": k / len(flat) if flat else None,
                    "bounded": j,
                    "bounded fraction": j / len(flat) if flat else None,
                }
            # one checker call per rollout and per eval, baseline or probe sample
            bases = list({ch["base"][0]: ch["base"] for ch in chs if ch["base"]}.values())
            cost: Run = {
                "rl": sum(ch["rl"][1]["B"] for ch in chs),
                "evals": samples([ch["rl"] for ch in chs]),
                "base": samples(bases),
                "probes": samples([ch["probe"] for ch in chs if ch["probe"]]),
            }
            cost["calls"] = cost["rl"] + cost["evals"] + cost["base"] + cost["probes"]
            cost["rows"] = ft
            calls, rows = calls + cost["calls"], rows + ft
            cost["cumulative"] = {"calls": calls, "rows": rows}
            # the rung's h1 runs and baseline from round 1's init, of the round's configs, take,
            # data and system, at a commit whose rl code is the round's, so they differ from the
            # chains only in the discoveries; a baseline's key list checked against its rung's
            # solved keys instead; none unless given
            ctrl = None
            if rung in cs:
                gs, want = cs[rung]
                first = rounds.state(where(root, v, 1))["init"]["sha256"]
                for y in (z for p in gs for z in p if z is not None):
                    k = "rl" if y["config"]["max_steps"] > 0 else "base"
                    yn = f"control {k} on {rung} at seed {y['seed']}"
                    c = y["config"]
                    # a baseline's keys and samples left to h1; with no round baseline, take,
                    # data and init alone
                    free = (*FREE, *RUNG, *(grpo.OVER if k == "base" else ("eval_keys",)))
                    same = {a: w for a, w in c.items() if a not in free}
                    ref = {a: w for a, w in cfg.get(k, same).items() if a not in free}
                    data = {a: w["sha256"] for a, w in y["data"].items()}
                    if (same, c["eval_take"], data) != (ref, take[rung], cfg["data"]):
                        raise ValueError(f"{yn}: other config, take or data than the round's")
                    h = y["init"]["sha256"]
                    if h != first:
                        raise ValueError(f"{yn}: init sha256 {h}, round 1's {first}")
                    sy = {a: y.get(a) for a in grpo.SYSTEM}
                    if sy != cfg["system"]:
                        raise ValueError(f"{yn}: system {sy}, the round's {cfg['system']}")
                    if y["commit"] != r["commit"]:
                        fs = sft.git("diff", "--name-only", y["commit"], r["commit"]).split()
                        bad = [f for f in fs if f.startswith(CODE)]
                        if bad:
                            raise ValueError(
                                f"{yn}: at commit {y['commit']}, the round's {r['commit']} "
                                f"changes {', '.join(bad)}"
                            )
                g = figures.found(figures.rows(gs, want))
                ctrl = {"seeds": len(gs), "found": g["found"], "fraction": g["fraction"]}
            # forgetting: each chain's fine-tune's rise in validation loss from its own start less
            # its none arm's over the same steps, of the variant's regime on every row it reads, 0
            # without a fine-tune; at k0 rows, round 2's and from round 3 its fixed-size sample's,
            # less its reference arm's, so neither the rows' rung nor their length counts, none
            # without one
            at = [
                forget([ch["sft"] if t == 2 else ch["fixed"], ch["ref"]]) if ch["ref"] else None
                for ch in chs
            ]
            ds = [forget([ch["sft"], ch["none"]]) if ch["sft"] else 0.0 for ch in chs]
            if t == 2:
                f2 = {ch["seed"]: x for ch, x in zip(chs, at, strict=True)}
            # collapse from round 3: each chain's rise at k0 from round 2, and over the chains
            # its mean with a 95% t interval, collapsed when that lies wholly above 0; none unless
            # every chain of the contract's seeds has one
            col: list[float | None] = []
            for ch, x in zip(chs, at, strict=True):
                b = f2.get(ch["seed"])
                col.append(x - b if t >= 3 and x is not None and b is not None else None)
            cv = None
            if ok and t >= 3 and all(x is not None for x in col):
                cv = h2.interval([x for x in col if x is not None])
            up = None if cv is None else cv["low"] > 0
            rs.append(
                {
                    "t": t,
                    "dir": d.name,
                    "commit": r["commit"],
                    "rung": rung,
                    "kind": kind(rung),
                    "rows": sum(m["rows"] for m in ms),
                    "seeds": len(ms),
                    "required": SEEDS,
                    **iv,
                    "runs": ms,
                    "reach": reach,
                    "plateau": plateau,
                    "saturation": sat,
                    "forgetting": ds,
                    "k0": [ch["k0"] for ch in chs],
                    "at k0": at,
                    "texts at k0": [ch["texts"] for ch in chs],
                    "collapse": col,
                    "collapse interval": cv,
                    "collapsed": up,
                    "cost": cost,
                    "probe": nx,
                    "control": ctrl,
                }
            )
        # a chain compounds when it reaches its rung at every round to ROUNDS, one rung a round,
        # with discoveries at every round from 2, so never as the control without them
        ws = [r["reach"] for r in rs[:ROUNDS]]
        per = None
        if len(ws) == ROUNDS and all(w["found"] is not None for w in ws):
            per = [
                min(
                    int(w["rows"][s]["both"] >= 1 and (i == 0 or rs[i]["runs"][s]["rows"] > 0))
                    for i, w in enumerate(ws)
                )
                for s in range(SEEDS)
            ]
        k = None if per is None else sum(x >= RUNGS_PER_ROUND for x in per)
        out.append(
            {
                "variant": v,
                "rounds": n[v],
                "required": ROUNDS,
                "rungs per round": per,
                "rungs required": RUNGS_PER_ROUND,
                "compounded": {"found": k, "fraction": None if k is None else k / SEEDS},
                "round": rs,
            }
        )
    # one peak in every variant
    if len(peaks) > 1:
        raise ValueError(f"fine-tunes at {len(peaks)} ft_peaks")
    return {"skipped": skipped, "h3": out}


def flag(x: bool | None) -> str:
    return "not measured" if x is None else "yes" if x else "no"


def num(x: float | None) -> str:
    return "not measured" if x is None else f"{x:.3f}"


def head(cols: Sequence[str]) -> list[str]:
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def md(f: Run) -> str:
    out: list[str] = []
    for x in f["h3"]:
        out += [f"## {x['variant']}", ""]
        k = x["rungs per round"]
        out += [f"rounds run {x['rounds']}, the contract asks {x['required']}", ""]
        out += [
            f"rungs per round by seed {'not measured' if k is None else ', '.join(map(str, k))}, "
            f"the contract asks {x['rungs required']}",
            "",
            f"chains compounding {part(x['compounded']['found'], SEEDS)}, each reaching its rung "
            f"at every round from 1 to {x['required']}, with discoveries at every round from 2",
            "",
            *head(COLUMNS),
        ]
        for r in x["round"]:
            c, s = r["cost"], r["saturation"]
            # an interval reaching 0 does not tell against collapse
            col = "not detected" if r["collapsed"] is False else flag(r["collapsed"])
            sat = bnd = "not measured"
            if s is not None:
                sat, bnd = part(s["saturated"], s["plateaued"]), part(s["bounded"], s["plateaued"])
            out.append(
                f"| {r['t']} | {r['rung']} | {r['kind']} | {r['seeds']} of {r['required']} | "
                f"{r['rows']} | {h2.cell(r['solved'], 3)} | {h2.cell(r['accepted any'], 3)} | "
                f"{h2.cell(r['start'], 3)} | {part(r['reach']['found'], r['seeds'])} | "
                f"{part(r['plateau']['found'], r['seeds'])} | {sat} | {bnd} | "
                f"{h2.cell(r['collapse interval'], 3)} | {col} | "
                f"{r['runs'][0]['B']} | "
                f"{c['evals']} | {c['base']} | {c['probes']} | {c['rows']} | {c['calls']} | "
                f"{c['cumulative']['calls']} | {c['cumulative']['rows']} |"
            )
        # beside each round's reach, the h1 runs' on its rung
        out += ["", *head(CONTROL)]
        out += [
            f"| {r['t']} | {r['rung']} | {part(r['reach']['found'], r['seeds'])} | "
            f"{'not run' if y is None else part(y['found'], y['seeds'])} |"
            for r in x["round"]
            for y in [r["control"]]
        ]
        # the regime the variant's name
        out += ["", *head([c.replace("regime", x["variant"]) for c in PER])]
        for r in x["round"]:
            out += [
                f"| {r['t']} | {m['seed']} | {m['rows']} | {m['B']} | {m['solved']:.3f} | "
                f"{m['accepted any']:.3f} | {m['start']:.3f} | "
                + " | ".join(figures.cell(z, k) for k in PER[7:10])
                + f" | {g:.3f} | {'not measured' if n is None else n} | {num(a)} | {num(q)} | "
                + ("not measured |" if u is None else f"{u[0]}, {u[1]} |")
                for m, z, g, n, a, q, u in zip(
                    r["runs"],
                    r["reach"]["rows"],
                    r["forgetting"],
                    r["k0"],
                    r["at k0"],
                    r["collapse"],
                    r["texts at k0"],
                    strict=True,
                )
            ]
        out += ["", *head(PROBE)]
        for r in x["round"]:
            y = r["probe"]
            out += [
                f"| {r['t']} | {y['rung']} | {y['kind']} | {z['seed']} | {z['n']} | {z['c']} | "
                f"{z['p']:.3g} | {z['upper']:.3g} | {z['threshold']:.3g} | {flag(z['below'])} | "
                f"{flag(z['point'])} |"
                for z in (y["runs"] if y else [])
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
    pr: list[Series] = []
    sat: set[tuple[float, float]] = set()
    for x in f["h3"]:
        v, rs = x["variant"], x["round"]
        mean = [(float(r["t"]), r["solved"]["mean"]) for r in rs if r["solved"]]
        reach.append((f"{v} mean", 0, mean, "line"))
        reach.append(
            (f"{v} seeds", 0, [(float(r["t"]), m["solved"]) for r in rs for m in r["runs"]], "dot")
        )
        # bounded by the chain's start and solved, per chain; the chains with one, none below n_m
        both = [
            (float(r["t"]), z["both"] / z["evaluated"])
            for r in rs
            for z in r["reach"]["rows"]
            if z["both"] is not None
        ]
        reach.append((f"{v} bounded and solved", 0, both, "ring"))
        fr = [(float(r["t"]), r["reach"]["fraction"]) for r in rs]
        reach.append((f"{v} chains reaching", 0, [p for p in fr if p[1] is not None], "line"))
        # each probe at its round
        zs = [(float(r["t"]), z) for r in rs if r["probe"] for z in r["probe"]["runs"]]
        pr.append((f"{v} upper bound", 0, [(t, math.log10(z["upper"])) for t, z in zs], "dot"))
        sat |= {(t, math.log10(z["threshold"])) for t, z in zs}
    pr.append(("saturation / B", 0, sorted(sat), "line"))
    # the ladder's rungs, one a round
    xt = [(float(t), f"{t} {b} ({kind(b)})") for t, (b, _) in enumerate(RUNGS, 1)]
    ys = ("fraction of rl-test theorems or of chains", "log10 upper bound on p of the start")
    return (
        figures.svg(colored(reach), "round and rung", ys[0], xt),
        figures.svg(colored(pr), "round and rung", ys[1], xt),
    )


def main(argv: Sequence[str] | None = None) -> Run:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.h3")
    a.add_argument("runs", type=Path, help="a directory of round directories")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--control", type=Path, nargs="+", default=[], help="h1 rung run directories")
    a.add_argument("--ft_sweep", type=Path, required=True, help="the peak sweep's ft.json")
    args = a.parse_args(argv)
    f = h3(args.runs, args.control, *sweep.peak(args.ft_sweep))
    reach, pr = draw(f)
    files = {"h3.md": md(f), "h3.json": json.dumps(f, indent=2) + "\n"}
    files |= {"h3-reach.svg": reach, "h3-probe.svg": pr}
    args.out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        # bytes, so line ends do not depend on the platform
        (args.out / k).write_bytes(v.encode())
    return f


if __name__ == "__main__":
    main()
