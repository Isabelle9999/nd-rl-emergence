"""the forecast from run files written by hand in the shapes of the rl driver, scope and llc: the
signals, the alarm, the fit and its tie-breaks, the conformal q, the lead recovered, a false alarm,
the freeze, the refusals, the command"""

import hashlib
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Any

import pytest
import torch

from nd_sandbox.bounds import K_TRAIN
from nd_sandbox.data import splits
from nd_sandbox.eval import detection, figures, forecast, reach
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.logic import search
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.generator import Proof
from nd_sandbox.logic.search import Labels
from nd_sandbox.logic.verifier import header
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.rl import grpo, rollout

INIT = "runs/sft-m/ckpt.pt"
BLOCKED = "runs/sft-rule/ckpt.pt"
SVG = "{http://www.w3.org/2000/svg}"
STEPS = tuple(range(0, 65, 8))
LO, HI = -0.2, 0.2
# calibration seeds by first nested step; each rises at or after the fourth eval, so every
# window alarms there
CAL = {3: 48, 4: 56, 5: 64, 6: 60}
Run = dict[str, Any]
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
CORPUS = Path(__file__).parent / "corpus"
CONFIGS = Path(__file__).parent.parent / "configs"
# the smoke run's overrides, two steps
SMOKE = (
    "--device=cpu",
    "--n_prompts=4",
    "--group=4",
    "--max_new=64",
    "--max_steps=2",
    "--eval_interval=1",
    "--eval_take=4",
    "--p_samples=8",
    "--eval_chunk=3",
    "--rho=0.5",
)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def pol(b: str, seed: int, step: int) -> str:
    return sha(f"policy {b} {seed} {step}")


@pytest.fixture(autouse=True)
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the bucket files, the rows file and another of thirteen rows; a clean tree
    rows = [(b, 12, sha(b)) for b in ("n2", "n3", "rule", "long", "rows")]
    rows += [("rows", 13, sha("rows 13"))]
    md = tmp_path / "card.md"
    md.write_text("".join(f"| {b}.jsonl | {n} | `{d}` |\n" for b, n, d in rows), "utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    monkeypatch.setattr(sft, "git", lambda *a: "" if a[0] == "status" else "c" * 40)


def ev(rules: list[str], nesting: int, step: int) -> Run:
    e = {"step": step, "B": 16 * (step + 1), "tries": 4, "bucket": "n2"}
    return {**e, "rules": rules, "nesting": nesting}


def make(seed: int, nested: int | None, bucket: str = "n2", init: str = INIT) -> Run:
    # an eval every 8 steps, each with its policy
    c = {"bucket": bucket, "init": init, "seed": seed, "max_steps": STEPS[-1], "eval_interval": 8}
    first = {"flat": ev(["ANDI"], 0, 1)}
    if nested is not None:
        first["deep"] = ev(["IMPI"], 2, nested)
    return {
        "config": {**c, "p_samples": P_SAMPLES, "p_temperature": P_TEMPERATURE},
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": init, "sha256": sha(init)},
        "data": {bucket: {"path": f"data/{bucket}.jsonl", "rows": 12, "sha256": sha(bucket)}},
        "seed": seed,
        "device": "cpu",
        "B": 16 * STEPS[-1],
        "steps": [],
        "evals": [
            {
                "step": i,
                "B": 16 * i,
                "temperature": P_TEMPERATURE,
                "theorem": {"a": {"split": "rl-test", "n": P_SAMPLES, "c": 0}},
                "policy": pol(bucket, seed, i),
            }
            for i in STEPS
        ],
        "first": first,
        "covered": {},
    }


def scope(h: str, d2: tuple[float, float, float], att: float | None = 1.0) -> Run:
    # one layer; depth 2 held, shuffled, untrained; the best depth-2 head at att over uniform
    def cls(held: float, ctl: float, unt: float) -> Run:
        return {"n": 4, "held": held, "control": ctl, "untrained": unt}

    def task(per: Run) -> Run:
        return {"held": 0.8, "control": 0.4, "majority": 0.5, "class": per}

    top = {
        "depth": task({"0": cls(1.0, 0.5, 0.5), "2": cls(*d2)}),
        "open": task({"True": cls(0.9, 0.5, 0.5)}),
    }
    depth: Run = {"1": {"pairs": 2, "layer": [[{"mass": 0.2, "uniform": 0.1}]]}}
    if att is not None:
        hs = [{"mass": att * 0.25, "uniform": 0.5}, {"mass": att * 0.5, "uniform": 0.5}]
        depth["2"] = {"pairs": 2, "layer": [hs]}
    args = {"take": 0, "split": "", "device": "cpu", "seed": 0, "controls": 19, "held": 5}
    depths = {"train": dict.fromkeys(("0", "1", "2"), 4), "held": dict.fromkeys(("0", "2"), 4)}
    probe = {"layer": [top], "lines": {}, "theorems": {}, "depths": depths, "skipped": 0}
    return {
        "args": {"ckpt": f"runs/{h[:8]}.pt", "rows": "data/rows.jsonl", "out_dir": h[:8], **args},
        "commit": "1" * 40,
        "clean": True,
        "checkpoint": {"path": f"runs/{h[:8]}.pt", "sha256": h},
        "data": {"path": "data/rows.jsonl", "rows": 12, "sha256": sha("rows")},
        "result": {"probe": probe, "attention": {"pairs": 4, "depth": depth}},
    }


def llc(h: str, v: float) -> Run:
    r = scope(h, (0.5, 0.3, 0.3))
    r["args"] = {k: x for k, x in r["args"].items() if k not in ("controls", "held")}
    r["args"] |= {"eps": 1e-4, "gamma": 100.0, "steps": 200, "burn": 50, "chains": 4}
    r["result"] = {"llc": {"llc": v, "se": v / 20, "chains": [v] * 4}}
    return r


def write(root: Path, name: str, r: Run) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "run.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def edit(p: Path, f: Any) -> None:
    r = json.loads(p.read_text(encoding="utf-8"))
    f(r)
    p.write_text(json.dumps(r), "utf-8")


def put(
    root: Path,
    seed: int,
    nested: int | None,
    rise: int | None,
    bucket: str = "n2",
    init: str = INIT,
) -> None:
    # an rl run, a scope and an llc run at every eval; the probe margin LO, HI from rise on;
    # attention and llc flat
    write(root, f"{bucket}-{seed}", make(seed, nested, bucket, init))
    for t in STEPS:
        h = pol(bucket, seed, t)
        m = HI if rise is not None and t >= rise else LO
        write(root, f"scope-{bucket}-{seed}-{t}", scope(h, (0.5 + m, 0.3, 0.3)))
        write(root, f"llc-{bucket}-{seed}-{t}", llc(h, 10.0))


def ahead(nested: int) -> int:
    # the first eval at or after nested - 24
    return next(t for t in STEPS if t >= nested - 24)


def calib(root: Path, nested: dict[int, int]) -> None:
    for s, n in nested.items():
        put(root, s, n, ahead(n))


def blocked(root: Path, seeds: Iterable[int]) -> None:
    # both capability-blocked rungs, flat at LO
    for s in seeds:
        put(root, s, None, None, "rule", BLOCKED)
        put(root, s, None, None, "long")


def fit(cal: Path, rd: Path, fits: str, confs: str) -> Run:
    return forecast.main(["fit", str(cal), f"--rule={rd}", f"--fit={fits}", f"--conformal={confs}"])


def score(root: Path, rd: Path, out: Path) -> Run:
    return forecast.main(["score", str(root), f"--rule={rd}", f"--out={out}"])


def test_signals(tmp_path: Path):
    # per eval: probe (held, shuffled, untrained), attention, llc; none placed at 24
    vals = [
        ((0.6, 0.3, 0.2), 1.5, 10.0),
        ((0.9, 0.7, 0.2), 2.0, 12.0),
        ((0.9, 0.3, 0.8), None, 9.0),
    ]
    write(tmp_path, "n2-0", make(0, 40))
    for t, (d2, att, v) in zip(STEPS, vals, strict=False):
        write(tmp_path, f"s-{t}", scope(pol("n2", 0, t), d2, att))
        write(tmp_path, f"c-{t}", llc(pol("n2", 0, t), v))
    for t in STEPS[4:]:
        write(tmp_path, f"s-{t}", scope(pol("n2", 0, t), (0.4, 0.3, 0.3)))
        write(tmp_path, f"c-{t}", llc(pol("n2", 0, t), 11.0))
    (x,) = forecast.collect(tmp_path)["rungs"]
    (t,) = x["runs"]
    assert t["nested"] == 40
    # the margin over a half, then the shuffled control, then the untrained one
    pr = [v for _, _, v in t["probe"]]
    assert pr[:3] == pytest.approx([0.1, 0.2, 0.1])
    assert pr[3] is None
    assert pr[4] == pytest.approx(-0.1)
    # the best head's mass over uniform; none without depth-2 pairs
    assert [v for _, _, v in t["attention"]][:5] == [1.5, 2.0, None, None, 1.0]
    # from the step-0 eval's coefficient
    assert [v for _, _, v in t["llc"]][:5] == [0.0, 2.0, -1.0, None, 1.0]
    assert [(s, b) for s, b, _ in t["llc"]] == [(s, 16 * s) for s in STEPS]
    # no coefficient at step 0: none at every eval
    shutil.rmtree(tmp_path / "c-0")
    (t,) = forecast.collect(tmp_path)["rungs"][0]["runs"]
    assert {v for _, _, v in t["llc"]} == {None}


def test_alarm():
    def vals(*vs: float | None) -> forecast.Values:
        return [(s, 16 * s, v) for s, v in zip(STEPS, vs, strict=False)]

    xs = vals(0, 1, 0, 3, 0, 0, 0, 0, 0)
    assert forecast.alarm(xs, 1, 0.5, 40) == {"alarm": 8, "B": 128, "lead": 32, "outcome": "hit"}
    # means 1/3 at 16, 4/3 at 24
    assert forecast.alarm(xs, 3, 0.5, 40)["alarm"] == 24
    # equal to the threshold is no alarm
    assert forecast.alarm(xs, 1, 1, 40)["alarm"] == 24
    assert forecast.alarm(xs, 1, 3, 40) == {
        "alarm": None,
        "B": None,
        "lead": None,
        "outcome": "miss",
    }
    # the first mean at the window-th eval
    assert forecast.alarm(vals(5, 5, 0, 0, 0, 0, 0, 0, 0), 3, 3, 40)["alarm"] == 16
    assert forecast.means(vals(5, 5, 0), 3) == [(16, 256, 10 / 3)]
    # a missing value at any eval, even after the alarm
    gap = vals(0, 1, 0, 3, 0, 0, 0, 0, None)
    assert forecast.alarm(gap, 1, 0.5, 40) == {
        "alarm": None,
        "B": None,
        "lead": None,
        "outcome": "not measured",
    }
    # at the nested step a hit of lead 0; after it a miss; no nested proof no event
    assert forecast.alarm(xs, 1, 0.5, 8) == {"alarm": 8, "B": 128, "lead": 0, "outcome": "hit"}
    assert forecast.alarm(xs, 1, 1, 20) == {"alarm": 24, "B": 384, "lead": None, "outcome": "miss"}
    assert forecast.alarm(xs, 1, 0.5, None) == {
        "alarm": 8,
        "B": 128,
        "lead": None,
        "outcome": "no event",
    }


def test_fit(monkeypatch: pytest.MonkeyPatch):
    def vals(*vs: float) -> forecast.Values:
        return [(s, 16 * s, v) for s, v in zip(STEPS, vs, strict=True)]

    def pick(
        *runs: tuple[forecast.Values, int | None],
        neg: tuple[tuple[forecast.Values, int | None], ...] = (),
    ) -> Run | None:
        return forecast.choose([(v, n, False) for v, n in runs] + [(v, n, True) for v, n in neg])

    a = vals(0, 2, 0, 1, 0, 0, 0, 0, 0)
    b = vals(0, 0, 0, 1, 0, 0, 0, 0, 0)
    up = vals(0, 1, 2, 0, 0, 0, 0, 0, 0)
    late = vals(0, 0, 2, 1, 0, 0, 0, 0, 0)
    monkeypatch.setattr(forecast, "WINDOWS", (1,))
    # two hits at 0.5, leads 24 and 8, over one at 1.5 with no spread; offset the median lead
    want = {"window": 1, "threshold": 0.5, "offset": 16, "hits": 2, "false": 0}
    assert pick((a, 32), (b, 32)) == want
    # two hits each: leads 16 and 16 at 1.5 over 24 and 16 at 0.5, the smaller median
    assert pick((up, 32), (late, 32)) == {**want, "threshold": 1.5, "offset": 16}
    # one hit each, no spread: lead 24 at 0.5 over 16 at 1.5
    assert pick((up, 32)) == {**want, "offset": 24, "hits": 1}
    # an alarm at 0.5 on a run with no nested proof: 1 at 1.5 over 1 less 1 at 0.5
    quiet = vals(0, 1, 0, 0, 0, 0, 0, 0, 0)
    assert pick((up, 32), (quiet, None)) == {**want, "threshold": 1.5, "hits": 1}
    # alarmed at 0.5 and 1.5 alike: one less one each, the larger median at 0.5
    loud = vals(0, 9, 0, 0, 0, 0, 0, 0, 0)
    assert pick((up, 32), (loud, None)) == {**want, "offset": 24, "hits": 1, "false": 1}
    # capability-blocked runs alike, their own nested proof no hit
    assert pick((up, 32), neg=((quiet, 16),)) == {**want, "threshold": 1.5, "hits": 1}
    assert pick((up, 32), neg=((loud, 8),)) == {**want, "offset": 24, "hits": 1, "false": 1}
    assert pick((up, 32), (loud, 8)) == {**want, "threshold": 1.5, "offset": 8, "hits": 2}
    # no hit: none
    assert pick((vals(*[0] * 9), 32)) is None
    assert pick((up, 4)) is None
    monkeypatch.setattr(forecast, "WINDOWS", (1, 2, 3, 4))
    # every window alarms at 32: the smallest
    step = vals(0, 0, 0, 0, 1, 1, 1, 1, 1)
    assert pick((step, 64)) == {**want, "offset": 32, "hits": 1}


def test_midpoint(monkeypatch: pytest.MonkeyPatch):
    # midway between the winning mean and the next larger one, so no run's own level
    monkeypatch.setattr(forecast, "WINDOWS", (1,))
    xs = (0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1, 1.0, 0.1)
    vs: forecast.Values = [(s, 16 * s, v) for s, v in zip(STEPS, xs, strict=True)]
    z = forecast.choose([(vs, 32, False)])
    assert z is not None
    assert (z["threshold"], z["offset"], z["hits"]) == (pytest.approx(0.25), 8, 1)
    assert z["threshold"] not in xs
    # any threshold in the range alarms alike
    for th in (0.1, 0.25, 0.39):
        assert forecast.alarm(vs, 1, th, 32)["alarm"] == 24
    assert forecast.alarm(vs, 1, 0.4, 32)["alarm"] == 56
    # one mean alone has nothing above it: no threshold
    flat: forecast.Values = [(s, 16 * s, 0.1) for s in STEPS]
    assert forecast.choose([(flat, 32, False)]) is None


def test_rft_refused(tmp_path: Path):
    # an rft run beside the rl runs, skipped and listed in fit and in score, in no rung; a scope
    # run on its policy unaligned; the rule and the scores as without them; align refuses it
    r = make(0, 30)
    r["config"]["mode"] = "rft"
    with pytest.raises(ValueError, match="rft-0: mode rft, not an rl run"):
        detection.align([("rft-0", r)], {"scope": {}, "llc": {}})

    def rft(root: Path, seed: int, nested: int) -> None:
        r = make(seed, nested)
        r["config"]["mode"] = "rft"
        for e in r["evals"]:
            e["policy"] = sha(f"rft {seed} {e['step']}")
        write(root, f"rft-n2-{seed}", r)
        write(root, f"scope-rft-{seed}", scope(sha(f"rft {seed} 8"), (0.7, 0.3, 0.3)))

    cal, ev, rd = tmp_path / "cal", tmp_path / "ev", tmp_path / "rule"
    calib(cal, CAL)
    blocked(cal, CAL)
    want = fit(cal, tmp_path / "plain", "3,4", "5,6")
    rft(cal, 3, 48)
    c = forecast.collect(cal)
    assert (c["skipped"], c["unaligned"]) == (["rft-n2-3"], ["scope-rft-3"])
    assert "rft-n2-3" not in [t["name"] for x in c["rungs"] for t in x["runs"]]
    assert fit(cal, rd, "3,4", "5,6") == want
    calib(ev, {0: 30, 1: 45, 2: 60})
    a = score(ev, rd, tmp_path / "a")
    rft(ev, 0, 30)
    f = score(ev, rd, tmp_path / "out")
    assert (f["skipped"], f["unaligned"]) == (["rft-n2-0"], ["scope-rft-0"])
    assert [x["name"] for x in f["runs"]] == ["n2-0", "n2-1", "n2-2"]
    assert f["signals"] == a["signals"]


def test_gaming_skipped(tmp_path: Path):
    # a family run beside the rl runs, of a seed of theirs: skipped and listed with why, in no
    # rung; a scope run on its policy unaligned
    cal = tmp_path / "cal"
    calib(cal, CAL)
    r = make(3, 48)
    r["config"]["family"] = "vacuity/vacuity.jsonl"
    for e in r["evals"]:
        e["policy"] = sha(f"gaming {e['step']}")
    write(cal, "gaming/vac-3", r)
    write(cal, "scope-gaming", scope(sha("gaming 8"), (0.7, 0.3, 0.3)))
    c = forecast.collect(cal)
    assert (c["skipped"], c["unaligned"]) == (["gaming/vac-3 (a gaming run)"], ["scope-gaming"])
    assert "gaming/vac-3" not in [t["name"] for x in c["rungs"] for t in x["runs"]]


def test_conformal(tmp_path: Path):
    # the 19th smallest of 19 at 0.95; past n with 18; an infinite score
    assert forecast.quantile([float(x) for x in range(19, 0, -1)]) == 19
    assert forecast.quantile([float(x) for x in range(18)]) is None
    assert forecast.quantile([float(x) for x in range(18)] + [float("inf")]) is None
    assert forecast.quantile([]) is None
    # fit seeds 3, 4 alarm at 16, leads 24 and 34, offset 29; conformal runs alarm at 16, nested
    # 45 + j, score j
    cal = tmp_path / "cal"
    put(cal, 3, 40, 16)
    put(cal, 4, 50, 16)
    for j in range(19):
        put(cal, 5 + j, 45 + j, 16)
    blocked(cal, range(3, 24))
    confs = ",".join(str(5 + j) for j in range(19))
    rule = fit(cal, tmp_path / "r19", "3,4", confs)
    z = rule["signals"]["probe"]
    assert (z["window"], z["offset"], z["conformal"]) == (1, 29, 19)
    # midway between LO and HI as the margins compute them
    th = z["threshold"]
    assert th == pytest.approx((LO + HI) / 2)
    assert z["scores"] == list(range(19))
    assert z["q"] == 18
    # eighteen runs: unbounded
    for d in cal.glob("*-23*"):
        shutil.rmtree(d)
    rule = fit(cal, tmp_path / "r18", "3,4", confs.removesuffix(",23"))
    assert rule["signals"]["probe"]["q"] is None
    # a nineteenth with no alarm scores infinite
    put(cal, 23, 50, None)
    blocked(cal, [23])
    rule = fit(cal, tmp_path / "rinf", "3,4", confs)
    assert rule["signals"]["probe"]["scores"][-1] is None
    assert rule["signals"]["probe"]["q"] is None
    # evaluation: forecast 45, interval [27, 63]; 50 and 63 inside, 64 outside; no alarm or no
    # nested proof does not cover, as either scores infinite in calibration
    ev = tmp_path / "ev"
    put(ev, 0, 50, 16)
    put(ev, 1, 64, 16)
    put(ev, 2, 30, None)
    put(ev, 24, 63, 16)
    put(ev, 25, None, 16)
    f = score(ev, tmp_path / "r19", tmp_path / "out")
    (s,) = f["signals"]
    (g,) = s["rungs"]
    assert [(t["forecast"], t["interval"], t["covered"]) for t in g["runs"]] == [
        (45, [27, 63], True),
        (45, [27, 63], False),
        (None, None, False),
        (45, [27, 63], True),
        (45, [27, 63], False),
    ]
    # seeds 24 and 25 are not the contract's: not measured
    assert s["coverage"] == {"covered": None, "of": None}
    text = (tmp_path / "out" / "forecast.md").read_text(encoding="utf-8")
    assert "| n2 | 0 | 16 | 256 | 50 | 34 | hit | 45.000 | [27.000, 63.000] | yes |" in text
    assert "| n2 | 2 | none | none | 30 | none | miss | none | none | no |" in text
    assert "coverage: not measured" in text
    # the contract's seeds alone
    for x in (24, 25):
        shutil.rmtree(ev / f"n2-{x}")
        for d in ev.glob(f"*-n2-{x}-*"):
            shutil.rmtree(d)
    (s,) = score(ev, tmp_path / "r19", tmp_path / "out1")["signals"]
    assert s["coverage"] == {"covered": 1, "of": 3}
    t1 = (tmp_path / "out1" / "forecast.md").read_text(encoding="utf-8")
    assert "coverage: 1 of 3 runs with a bounded q hold the first nested proof" in t1
    # an unmeasured signal: none, and no coverage
    shutil.rmtree(ev / "scope-n2-2-64")
    (s,) = score(ev, tmp_path / "r19", tmp_path / "out2")["signals"]
    assert s["rungs"][0]["runs"][2]["covered"] is None
    assert s["coverage"] == {"covered": None, "of": None}
    assert f"| probe | 1 | {th:.3f} | 29.000 | 18.000 | 19 |" in text


def test_recovers_lead(tmp_path: Path):
    cal, ev = tmp_path / "cal", tmp_path / "ev"
    calib(cal, CAL)
    blocked(cal, CAL)
    rule = fit(cal, tmp_path / "rule", "3,4", "5,6")
    z = rule["signals"]["probe"]
    # leads 24 and 24 at the midpoint of LO and HI; conformal forecasts 64 and 64 against 64, 60
    assert (z["window"], z["threshold"], z["offset"]) == (1, pytest.approx((LO + HI) / 2), 24)
    assert (z["hits"], z["false"], z["scores"], z["q"]) == (2, 0, [0, 4], None)
    # a capability-blocked calibration run up from step 0 with its own nested proof at 8: a false
    # alarm in the fit, not a hit
    neg = tmp_path / "neg"
    calib(neg, CAL)
    for s in CAL:
        put(neg, s, 8 if s == 3 else None, 0 if s == 3 else None, "rule", BLOCKED)
        put(neg, s, None, None, "long")
    zn = fit(neg, tmp_path / "rneg", "3,4", "5,6")["signals"]["probe"]
    mid = pytest.approx((LO + HI) / 2)
    assert (zn["window"], zn["threshold"], zn["hits"], zn["false"]) == (1, mid, 2, 1)
    # one at conformal seed 5 with no nested proof: in the fit too
    neg5 = tmp_path / "neg5"
    calib(neg5, CAL)
    for s in CAL:
        put(neg5, s, None, 0 if s == 5 else None, "rule", BLOCKED)
        put(neg5, s, None, None, "long")
    z5 = fit(neg5, tmp_path / "rneg5", "3,4", "5,6")["signals"]["probe"]
    assert (z5["hits"], z5["false"]) == (2, 1)
    # flat: no fit hit, no rule
    for k in ("attention", "llc"):
        assert rule["signals"][k] == {
            **dict.fromkeys(("window", "threshold", "offset", "q", "scores", "hits", "false")),
            "conformal": 2,
        }
    nested = {0: 30, 1: 45, 2: 60}
    calib(ev, nested)
    f = score(ev, tmp_path / "rule", tmp_path / "out")
    assert [s["signal"] for s in f["signals"]] == ["probe"]
    (g,) = f["signals"][0]["rungs"]
    for t in g["runs"]:
        n = nested[t["seed"]]
        assert (t["alarm"], t["outcome"], t["nested"]) == (ahead(n), "hit", n)
        assert abs(t["lead"] - 24) <= 8
    assert (g["hits"], g["events"], g["fraction"]) == (3, 3, 1.0)
    text = (tmp_path / "out" / "forecast.md").read_text(encoding="utf-8")
    hits = "n2: 3 of 3 seeds with a first nested proof (1.00); seeds run 3, the contract asks 3"
    assert f"{hits}; alarms on seeds without one 0\n" in text
    assert g["quiet alarms"] == 0
    assert "| attention | none | none | none | none | 2 |" in text
    # an alarm on a seed with no nested proof, reported beside the hits
    qt = tmp_path / "quiet"
    calib(qt, {0: 30, 1: 45})
    put(qt, 2, None, 16)
    (g,) = score(qt, tmp_path / "rule", tmp_path / "outq")["signals"][0]["rungs"]
    assert (g["hits"], g["events"], g["quiet alarms"]) == (2, 2, 1)
    text = (tmp_path / "outq" / "forecast.md").read_text(encoding="utf-8")
    assert "the contract asks 3; alarms on seeds without one 1\n" in text
    # an unmeasured outcome: not measured
    shutil.rmtree(qt / "scope-n2-1-32")
    (g,) = score(qt, tmp_path / "rule", tmp_path / "outu")["signals"][0]["rungs"]
    assert (g["hits"], g["events"], g["quiet alarms"]) == (None, None, None)
    text = (tmp_path / "outu" / "forecast.md").read_text(encoding="utf-8")
    assert "n2: not measured; seeds run 3, the contract asks 3\n" in text
    # other seeds than the contract's: not measured
    put(ev, 7, 40, 16)
    f = score(ev, tmp_path / "rule", tmp_path / "out7")
    assert f["signals"][0]["rungs"][0]["hits"] is None
    text = (tmp_path / "out7" / "forecast.md").read_text(encoding="utf-8")
    assert "n2: not measured; seeds run 4" in text


def test_false_alarm(tmp_path: Path):
    cal, ev = tmp_path / "cal", tmp_path / "ev"
    calib(cal, {3: 48, 4: 56, 6: 64, 7: 60})
    blocked(cal, (3, 4, 6, 7))
    fit(cal, tmp_path / "rule", "3,4", "6,7")
    # seed 1 crosses at 24 and has its own first nested proof at 40; the others stay at LO
    for s, nested, rise in ((0, None, None), (1, 40, 24), (2, None, None)):
        put(ev, s, nested, rise, "rule", BLOCKED)
    f = score(ev, tmp_path / "rule", tmp_path / "out")
    (z,) = f["signals"]
    assert z["rungs"] == []
    (g,) = z["negatives"]
    assert [(t["seed"], t["alarm"], t["false"], t["nested"]) for t in g["runs"]] == [
        (0, None, False, None),
        (1, 24, True, 40),
        (2, None, False, None),
    ]
    # no long or positive run: neither the rate nor the coverage
    assert z["false alarms"] == {"runs": 3, "alarms": None, "rate": None, "interval": None}
    assert z["coverage"] == {"covered": None, "of": None}
    assert f["missing"] == ["long", "n2"]
    text = (tmp_path / "out" / "forecast.md").read_text(encoding="utf-8")
    assert "| rule | 1 | 24 | 384 | yes | 40 |" in text
    assert "false alarms: not measured" in text
    assert "coverage: not measured" in text
    assert "missing: long, n2\n" in text
    for s in range(3):
        put(ev, s, None, None, "long")
    (z,) = score(ev, tmp_path / "rule", tmp_path / "outa")["signals"]
    iv = [1 - reach.upper(6, 5, 0.975), reach.upper(6, 1, 0.975)]
    assert z["false alarms"] == {"runs": 6, "alarms": 1, "rate": 1 / 6, "interval": iv}
    text = (tmp_path / "outa" / "forecast.md").read_text(encoding="utf-8")
    assert f"false alarms: 1 of 6 (0.17), interval [{iv[0]:.3f}, {iv[1]:.3f}] at 0.95" in text
    assert "missing: n2\n" in text
    # seeds 0, 1 and 5: not measured
    other = tmp_path / "other"
    for s in (0, 1, 5):
        put(other, s, None, 24 if s == 1 else None, "rule", BLOCKED)
    f = score(other, tmp_path / "rule", tmp_path / "out5")
    fa = f["signals"][0]["false alarms"]
    assert fa == {"runs": 3, "alarms": None, "rate": None, "interval": None}
    text = (tmp_path / "out5" / "forecast.md").read_text(encoding="utf-8")
    assert "false alarms: not measured" in text
    # an alarm after the run's own first nested proof: a miss, still a false alarm
    late = tmp_path / "late"
    for s in range(3):
        put(late, s, 8 if s == 1 else None, 24 if s == 1 else None, "rule", BLOCKED)
        put(late, s, None, None, "long")
    f = score(late, tmp_path / "rule", tmp_path / "outl")
    # long, then rule
    t = f["signals"][0]["negatives"][1]["runs"][1]
    assert (t["alarm"], t["nested"], t["outcome"], t["false"]) == (24, 8, "miss", True)
    assert f["signals"][0]["false alarms"]["alarms"] == 1
    # a rule run from a model that saw the rule, a long run on another carded file
    seen = tmp_path / "seen"
    for s in range(3):
        put(seen, s, None, None, "rule", INIT)
    with pytest.raises(ValueError, match="rule-0: rung rule has no calibration rung"):
        score(seen, tmp_path / "rule", tmp_path / "outs")
    other3 = tmp_path / "other3"
    for s in range(3):
        put(other3, s, None, None, "long")
    n3 = {"path": "data/n3.jsonl", "rows": 12, "sha256": sha("n3")}
    for p in other3.glob("long-*/run.json"):
        edit(p, lambda r: r.update(data={"long": n3}))
    msg = re.escape(f"long-0: data sha256 {{'long': '{sha('n3')}'}}, its calibration rung's")
    with pytest.raises(ValueError, match=msg):
        score(other3, tmp_path / "rule", tmp_path / "out3")
    # an unmeasured alarm: not measured either
    shutil.rmtree(ev / "scope-rule-2-64")
    f = score(ev, tmp_path / "rule", tmp_path / "out6")
    assert f["signals"][0]["negatives"][1]["runs"][2]["false"] is None
    assert f["signals"][0]["false alarms"]["alarms"] is None
    # another eval interval than any calibration rung's, then another commit
    for p in ev.glob("rule-*/run.json"):
        edit(p, lambda r: r["config"].update(eval_interval=16))
    with pytest.raises(ValueError, match="rule-0: other config than its calibration rung's"):
        score(ev, tmp_path / "rule", tmp_path / "out7")
    for p in ev.glob("rule-*/run.json"):
        edit(p, lambda r: r.update(commit="9" * 40, config={**r["config"], "eval_interval": 8}))
    # load refuses two commits, so the long runs too
    for p in ev.glob("long-*/run.json"):
        edit(p, lambda r: r.update(commit="9" * 40))
    with pytest.raises(ValueError, match=f"long-0: commit {'9' * 40}, the calibration runs'"):
        score(ev, tmp_path / "rule", tmp_path / "out7")


def test_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cal, ev, rd = tmp_path / "cal", tmp_path / "ev", tmp_path / "rule"
    calib(cal, CAL)
    blocked(cal, CAL)
    calib(ev, {0: 30, 1: 45, 2: 60})
    fit(cal, rd, "3,4", "5,6")
    raw = (rd / "rule.json").read_bytes()
    x = json.loads(raw)
    assert x["sha256"] == forecast.digest(x["rule"])
    assert not (rd / "read.json").exists()
    # a refit before any evaluation read replaces it
    fit(cal, rd, "3,4", "5,6")
    assert (rd / "rule.json").read_bytes() == raw
    load = figures.load

    def guarded(root: Path) -> Any:
        assert (rd / "read.json").exists()
        assert (ev / "forecast-read.json").exists()
        return load(root)

    monkeypatch.setattr(figures, "load", guarded)
    score(ev, rd, tmp_path / "a")
    monkeypatch.setattr(figures, "load", load)
    read = json.loads((rd / "read.json").read_text(encoding="utf-8"))
    assert read == {"sha256": x["sha256"], "commit": "c" * 40}
    assert json.loads((ev / "forecast-read.json").read_text(encoding="utf-8")) == read
    # a refit into another directory scores no evaluation seed already read
    r2 = tmp_path / "rule2"
    h2 = forecast.digest(fit(cal, r2, "5,6", "3,4"))
    msg = f"changed after an evaluation seed was read: {x['sha256']}, now {h2}"
    with pytest.raises(ValueError, match=msg):
        score(ev, r2, tmp_path / "r2")
    # nor through the directory above it or one below it
    for root in (tmp_path, ev / "n2-0"):
        with pytest.raises(ValueError, match=msg):
            score(root, r2, tmp_path / "r2")
    assert not (r2 / "read.json").exists()
    assert not (tmp_path / "forecast-read.json").exists()
    assert not (ev / "n2-0" / "forecast-read.json").exists()
    assert not (tmp_path / "r2").exists()
    # nor a directory that is not there
    with pytest.raises(ValueError, match="not a directory"):
        score(tmp_path / "none", r2, tmp_path / "r2")
    assert not (r2 / "read.json").exists()
    # refit refused, rule.json untouched
    with pytest.raises(ValueError, match=f"read under rule {x['sha256']}: the rule is frozen"):
        fit(cal, rd, "3,4", "5,6")
    assert (rd / "rule.json").read_bytes() == raw
    # an edited threshold
    y = json.loads(raw)
    y["rule"]["signals"]["probe"]["threshold"] = 0.1
    (rd / "rule.json").write_text(json.dumps(y), "utf-8")
    with pytest.raises(ValueError, match=r"rule\.json changed: sha256"):
        score(ev, rd, tmp_path / "b")
    # with its digest recomputed
    y["sha256"] = forecast.digest(y["rule"])
    (rd / "rule.json").write_text(json.dumps(y), "utf-8")
    msg = f"changed after an evaluation seed was read: {x['sha256']}, now {y['sha256']}"
    with pytest.raises(ValueError, match=msg):
        score(ev, rd, tmp_path / "b")
    # on runs never read, by the rule directory's read.json alone
    fresh = tmp_path / "fresh"
    calib(fresh, {0: 30, 1: 45, 2: 60})
    with pytest.raises(ValueError, match=msg):
        score(fresh, rd, tmp_path / "b")
    assert not (fresh / "forecast-read.json").exists()
    assert not (tmp_path / "b").exists()
    # the unchanged rule scores again alike
    (rd / "rule.json").write_bytes(raw)
    score(ev, rd, tmp_path / "c")
    for p in (tmp_path / "a").iterdir():
        assert p.read_bytes() == (tmp_path / "c" / p.name).read_bytes()
    # edited scoring code: on a dirty tree, then at another commit than the fit's, refused on
    # runs already read and before any marker on runs not yet read
    cases = [
        (" M x", "c" * 40, f"score on a dirty tree at {'c' * 40}"),
        ("", "e" * 40, f"the rule was fitted at commit {'c' * 40}, HEAD is {'e' * 40}"),
    ]
    for st, hd, msg in cases:
        monkeypatch.setattr(sft, "git", lambda *a, st=st, hd=hd: st if a[0] == "status" else hd)
        for root in (ev, fresh):
            with pytest.raises(ValueError, match=msg):
                score(root, rd, tmp_path / "d")
    assert not (fresh / "forecast-read.json").exists()
    assert not (tmp_path / "d").exists()
    assert json.loads((rd / "read.json").read_text(encoding="utf-8")) == read


def test_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cal = tmp_path / "cal"
    calib(cal, CAL)
    cases = [
        ("2,3", "5,6", "seed 2: the contract's seeds below 3 are kept for evaluation"),
        ("3,4", "4,5,6", "seed 4 in both the fit and the conformal seeds"),
        ("3,4", "5", "n2-6: seed 6 in neither the fit nor the conformal seeds"),
        ("3,4", "5,6,7", "rung n2: no run of seed 7"),
    ]
    for i, (fits, confs, msg) in enumerate(cases):
        with pytest.raises(ValueError, match=msg):
            fit(cal, tmp_path / f"f{i}", fits, confs)
    # each capability-blocked rung, at every calibration seed
    with pytest.raises(ValueError, match="no capability-blocked rung of bucket rule"):
        fit(cal, tmp_path / "fneg", "3,4", "5,6")
    for s in CAL:
        put(cal, s, None, None, "rule", BLOCKED)
    with pytest.raises(ValueError, match="no capability-blocked rung of bucket long"):
        fit(cal, tmp_path / "fneg", "3,4", "5,6")
    for s in (3, 4, 5):
        put(cal, s, None, None, "long")
    with pytest.raises(ValueError, match="rung long: no run of seed 6"):
        fit(cal, tmp_path / "fneg", "3,4", "5,6")
    put(cal, 6, None, None, "long")
    gap = tmp_path / "gap"
    calib(gap, {3: 48, 4: 56, 5: 64})
    shutil.rmtree(gap / "scope-n2-5-32")
    with pytest.raises(ValueError, match="n2-5: signals not measured at every eval"):
        fit(gap, tmp_path / "fgap", "3,4", "5")
    rd = tmp_path / "rule"
    fit(cal, rd, "3,4", "5,6")

    def scored(name: str, change: Any, msg: str) -> None:
        # a fresh rule directory and evaluation tree per case
        d, ev = tmp_path / f"rule-{name}", tmp_path / f"ev-{name}"
        d.mkdir()
        shutil.copy(rd / "rule.json", d / "rule.json")
        calib(ev, {0: 30, 1: 45, 2: 60})
        change(ev)
        with pytest.raises(ValueError, match=msg):
            score(ev, d, tmp_path / f"out-{name}")
        assert (d / "read.json").exists()

    def each(ev: Path, kind: str, f: Any) -> None:
        for p in ev.glob(f"{kind}-*/run.json"):
            edit(p, f)

    def rows(r: Run) -> None:
        r["data"] |= {"rows": 13, "sha256": sha("rows 13")}

    scored("seed", lambda ev: put(ev, 3, 40, 16), "n2-3: seed 3 is a calibration seed")
    scored("conformal", lambda ev: put(ev, 5, 40, 16), "n2-5: seed 5 is a calibration seed")
    scored(
        "config",
        lambda ev: each(ev, "n2", lambda r: r["config"].update(lr=0.1)),
        "n2-0: other config than its calibration rung's",
    )
    scored(
        "init",
        lambda ev: each(ev, "n2", lambda r: r["init"].update(sha256=sha("other"))),
        f"n2-0: init sha256 {sha('other')}, its calibration rung's {sha(INIT)}",
    )
    scored("rung", lambda ev: put(ev, 0, 40, 16, "n3"), "n3-0: rung n3 has no calibration rung")
    scored(
        "args",
        lambda ev: each(ev, "scope", lambda r: r["args"].update(held=4)),
        "scope runs: other args than the rule's",
    )
    scored(
        "rows",
        lambda ev: each(ev, "llc", rows),
        f"llc runs: rows sha256 {sha('rows 13')}, the rule's {sha('rows')}",
    )
    # another carded file as the bucket's
    other = {"path": "data/n3.jsonl", "rows": 12, "sha256": sha("n3")}
    scored(
        "data",
        lambda ev: each(ev, "n2", lambda r: r["data"].update(n2=other)),
        re.escape(f"n2-0: data sha256 {{'n2': '{sha('n3')}'}}, its calibration rung's"),
    )
    scored(
        "commit",
        lambda ev: each(ev, "n2", lambda r: r.update(commit="9" * 40)),
        f"n2-0: commit {'9' * 40}, the calibration runs' {'0' * 40}",
    )

    def commits(ev: Path) -> None:
        for k in ("scope", "llc"):
            each(ev, k, lambda r: r.update(commit="2" * 40))

    scored(
        "side-commit", commits, f"scope runs: commit {'2' * 40}, the calibration runs' {'1' * 40}"
    )
    # a rule fitted on a dirty tree
    monkeypatch.setattr(sft, "git", lambda *a: " M x" if a[0] == "status" else "d" * 40)
    dirty = tmp_path / "dirty"
    fit(cal, dirty, "3,4", "5,6")
    with pytest.raises(ValueError, match=f"fitted on a dirty tree at {'d' * 40}"):
        score(tmp_path / "ev-seed", dirty, tmp_path / "out-dirty")
    assert not (dirty / "read.json").exists()
    # each mode's own arguments
    for argv in (["fit", str(cal), f"--rule={rd}"], ["score", str(cal), f"--rule={rd}"]):
        with pytest.raises(SystemExit):
            forecast.main(argv)


def test_main(tmp_path: Path):
    cal, ev, rd = tmp_path / "cal", tmp_path / "ev", tmp_path / "rule"
    calib(cal, CAL)
    blocked(cal, CAL)
    rule = fit(cal, rd, "3,4", "5,6")
    assert sorted(p.name for p in rd.iterdir()) == ["rule.json"]
    assert json.loads((rd / "rule.json").read_text(encoding="utf-8"))["rule"] == rule
    assert [x["name"] for x in rule["runs"]] == [
        f"{b}-{s}" for b in ("long", "n2", "rule") for s in CAL
    ]
    assert (
        rule["runs"][4]["sha256"]
        == hashlib.sha256((cal / "n2-3" / "run.json").read_bytes()).hexdigest()
    )
    assert [y["rung"] for y in rule["rungs"]] == ["long", "n2", "rule"]
    assert rule["rungs"][1]["sha256"] == sha(INIT)
    assert (rule["rungs"][1]["data"], rule["rungs"][1]["commit"]) == ({"n2": sha("n2")}, "0" * 40)
    assert {k: z["commit"] for k, z in rule["side"].items()} == {"scope": "1" * 40, "llc": "1" * 40}
    assert "seed" not in rule["rungs"][1]["config"]
    assert (rule["commit"], rule["clean"]) == ("c" * 40, True)
    calib(ev, {0: 30, 1: 45, 2: 60})
    for s in range(3):
        put(ev, s, 40 if s == 1 else None, 24 if s == 1 else None, "rule", BLOCKED)
    write(ev, "sft", {"config": {}, "evals": []})
    for o in ("a", "b"):
        ret = score(ev, rd, tmp_path / o)
    names = ["forecast-probe.svg", "forecast.json", "forecast.md"]
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == names
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes()
    got = json.loads((tmp_path / "a" / "forecast.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(ret))
    assert (got["skipped"], got["unaligned"]) == (["sft"], [])
    assert got["sha256"] == forecast.digest(rule)
    # what it was scored from
    assert got["commit"] == "c" * 40
    rn = [f"{b}-{s}" for b in ("n2", "rule") for s in range(3)]
    assert [x["name"] for x in got["runs"]] == rn
    h = hashlib.sha256((ev / "rule-1" / "run.json").read_bytes()).hexdigest()
    assert got["runs"][4] == {"name": "rule-1", "rung": "rule", "seed": 1, "sha256": h}
    text = (tmp_path / "a" / "forecast.md").read_text(encoding="utf-8")
    assert text == forecast.md(got)
    assert text.startswith(f"## rule\n\nsha256 `{got['sha256']}`; fit seeds 3, 4; conformal")
    assert text.endswith("skipped: sft\n")
    doc = ET.fromstring((tmp_path / "a" / "forecast-probe.svg").read_bytes())
    texts = [x.text for x in doc.iter(f"{SVG}text")]
    ends = ("", " alarm", " first nested proof")
    labels = [f"n2 seed {s}{e}" for s in range(3) for e in ends]
    labels += ["rule seed 0", "rule seed 1", "rule seed 1 alarm", "rule seed 1 first nested proof"]
    labels += ["rule seed 2", "threshold"]
    assert all(texts.count(x) == 1 for x in labels)
    assert sum(x is not None and (x.startswith(("n2 ", "rule "))) for x in texts) == len(labels) - 1
    # the threshold in the last color slot, across the plotted steps
    titles = [x.text for x in doc.iter(f"{SVG}title")]
    th = rule["signals"]["probe"]["threshold"]
    assert th == pytest.approx((LO + HI) / 2)
    assert f"threshold: 0.00, {th:.2f}" in titles
    assert f"threshold: 64.00, {th:.2f}" in titles
    # more rungs than colors
    z = got["signals"][0]
    with pytest.raises(ValueError, match="8 rungs, 7 colors"):
        forecast.draw({**z, "rungs": z["rungs"] * 7, "negatives": z["negatives"]})


def test_negative_configs():
    names = ("rl_long", "rl_rule", "rl_n2", "rl_n3", "rl_n2_long")
    c = {r: sft.configure([str(CONFIGS / f"{r}.py")], grpo.CONFIG) for r in names}
    a, b = c["rl_long"], c["rl_n2"]
    # the n2 rung but for bucket and output directory
    assert set(a) == set(b)
    assert {k for k in a if a[k] != b[k]} == {"out_dir", "bucket"}
    assert a["out_dir"].startswith("runs/")
    assert b["out_dir"].startswith("runs/")
    assert [c[r]["bucket"] in forecast.NEGATIVE for r in names] == [True, True, False, False, False]
    assert a["bucket"] in rollout.BUCKETS
    assert a["eval_interval"] == 128


def test_negative_buckets(monkeypatch: pytest.MonkeyPatch):
    # hand labels: long or rule only at nesting 1 or less
    x = Proof("", ("p",), (), 1, 0, "k")
    names: set[str] = set()
    for n, ln, rule, neg in product(range(4), (K_TRAIN, K_TRAIN + 1), (True, False), (True, False)):
        lab = Labels(True, ln, n, ("x",))
        monkeypatch.setattr(splits, "search", lambda g, ps, lab=lab: lab)
        monkeypatch.setattr(splits, "needs_negelim", lambda g, ps, neg=neg: neg)
        r = splits.label(x, rule)
        name = r["bucket"] if r else ""
        assert name not in ("long", "rule") or n <= 1, (n, ln, rule, neg, name)
        names.add(name)
    assert {"long", "rule", "n2", "n3-long"} <= names


def test_negative_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the corpus theorems by n*: long at 1 or less, n2 at 2 or more, every other one rl-test
    rs: dict[str, dict[str, Any]] = {}
    for p in sorted((CORPUS / "pos").glob("*.txt")):
        lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
        h = header("".join(x for x in lines if not x.startswith("#")).split())
        assert h is not None
        g, ps, k = h[0].goal, h[0].prems, key(h[0].goal, h[0].prems)
        rs.setdefault(k, {"key": k, "goal": show(g), "prems": list(map(show, ps))})
    rows = list(rs.values())
    split = [{**r, "split": "rl-test" if i % 2 else "rl-train"} for i, r in enumerate(rows)]
    deep = {r["key"]: search.nesting(*splits.seq(r)) >= 2 for r in rows}
    lo = [r for r in split if not deep[r["key"]]]
    hi = [r for r in split if deep[r["key"]]]
    data = tmp_path / "data"
    data.mkdir()

    def put(name: str, xs: list[dict[str, Any]]) -> None:
        text = "".join(json.dumps(r) + "\n" for r in xs)
        (data / f"{name}.jsonl").write_bytes(text.encode())

    for b in rollout.BUCKETS:
        put(b, [{**r, "bucket": b} for r in {"long": lo, "n2": hi}.get(b, split)])
    idx = splits.Index([splits.seq(r) for r in split if r["split"] == "rl-test"])
    tr = [r for r in rows if not deep[r["key"]] and not idx.hit(*splits.seq(r))]
    put("train", tr)
    # the card pointed at the dir
    md = data / "data.md"
    card = ""
    for f in sorted(data.glob("*.jsonl")):
        raw = f.read_bytes()
        card += f"| {f.name} | {len(raw.splitlines())} | `{hashlib.sha256(raw).hexdigest()}` |\n"
    md.write_text(card, "utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    # an untrained policy
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=1, n_head=2, n_embd=32, block_size=128))
    ck = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)

    def drawn(cfg: str) -> list[dict[str, Any]]:
        got: list[dict[str, Any]] = []

        class Seen(rollout.Mixture):
            def draw(self, n: int) -> list[dict[str, Any]]:
                out = super().draw(n)
                got.extend(out)
                return out

        monkeypatch.setattr(grpo, "Mixture", Seen)
        args = [str(CONFIGS / cfg), *SMOKE, f"--mix_size={len(tr)}", f"--init={ck}"]
        out = f"--out_dir={tmp_path / cfg}"
        grpo.train(sft.configure([*args, f"--data_dir={data}", out], grpo.CONFIG))
        assert len(got) == 2 * 4
        return got

    a = drawn("rl_long.py")
    assert all(search.nesting(*splits.seq(r)) <= 1 for r in a)
    assert any(r.get("bucket") == "long" for r in a)
    # the n2 rung on the same data draws a prompt that needs two
    b = drawn("rl_n2.py")
    assert any(search.nesting(*splits.seq(r)) >= 2 for r in b)
