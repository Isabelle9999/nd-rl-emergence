"""the h1 table, the ladder and the discovery order from run files written by hand in the rl
driver's shape: the counts, the points, the classes and medians, the svg, the command"""

import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.eval import contract, figures
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE, SEEDS
from nd_sandbox.eval.passk import estimate
from nd_sandbox.model import sft
from nd_sandbox.rl import grpo

CONFIGS = Path(__file__).parent.parent / "configs"
INIT = "runs/sft-m/ckpt.pt"
SVG = "{http://www.w3.org/2000/svg}"
BUDGET = 10_000
# a baseline's samples family-wise over the two rl-test theorems the seeds solve, and its row's
NM = figures.need(2, BUDGET)
FW = {"need": NM, "bound": math.log(2 / (1 - contract.CONFIDENCE)) / NM}
# both; bounded and not solved; solved and not bounded; not rl-test
RL = {
    "a": ("rl-test", 200, 120),
    "b": ("rl-test", 200, 120),
    "c": ("rl-test", 200, 99),
    "d": ("rl-train", 200, 0),
}
Theorems = dict[str, tuple[str, int, int]]
# configs/baseline.py's chunk at a commit, before any test stands in for it
CHUNK = grpo.chunk


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def make(
    seed: int,
    evals: list[tuple[int, Theorems]],
    bucket: str = "n2",
    init: str = INIT,
    first: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # one eval per step; a single eval is a baseline, in configs/baseline.py's chunk; digests of
    # the init path and bucket name
    c = {"bucket": bucket, "init": init, "seed": seed, "max_steps": len(evals) - 1}
    c |= {"eval_chunk": grpo.chunk("HEAD")} if len(evals) == 1 else {}
    return {
        "config": {**c, "p_samples": P_SAMPLES, "p_temperature": P_TEMPERATURE},
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": init, "sha256": sha(init)},
        "data": {bucket: {"path": f"data/{bucket}.jsonl", "rows": 12, "sha256": sha(bucket)}},
        "seed": seed,
        "device": "cpu",
        "gpu": None,
        "dtype": "float32",
        "versions": {},
        "B": evals[-1][0],
        "steps": [],
        "evals": [
            {
                "step": i,
                "B": b,
                "seconds": 1.0,
                "temperature": P_TEMPERATURE,
                "theorem": {k: {"split": s, "n": n, "c": x} for k, (s, n, x) in t.items()},
            }
            for i, (b, t) in enumerate(evals)
        ],
        "first": first or {},
        "covered": {},
    }


def base(n: int, seed: int = 0, bucket: str = "n2") -> dict[str, Any]:
    t = {"a": ("rl-test", n, 0), "b": ("rl-test", n, 1), "c": ("rl-test", n, 0)}
    return make(seed, [(0, {**t, "d": ("rl-train", n, 0)})], bucket)


def rl(seed: int = 0, bucket: str = "n2", first: dict[str, Any] | None = None) -> dict[str, Any]:
    zero = {k: (s, n, 0) for k, (s, n, _) in RL.items()}
    return make(seed, [(0, zero), (BUDGET, RL)], bucket, first=first)


@pytest.fixture(autouse=True)
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    # three rl-test theorems per run file here; the contract's minimum in test_rl_test_min
    monkeypatch.setattr(figures, "RL_TEST_MIN", 3)


@pytest.fixture(autouse=True)
def head(monkeypatch: pytest.MonkeyPatch) -> None:
    # the fixtures' commits are not the repository's: configs/baseline.py's chunk at head
    n = CHUNK("HEAD")
    monkeypatch.setattr(grpo, "chunk", lambda commit: n)


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the fixture's bucket files, and another n2 file of thirteen rows
    rows = [("n2", 12, sha("n2")), ("rule", 12, sha("rule")), ("n2", 13, sha("n2 13"))]
    md = tmp_path / "card.md"
    md.write_text("".join(f"| {b}.jsonl | {n} | `{d}` |\n" for b, n, d in rows), "utf-8")
    monkeypatch.setattr(sft, "CARD", md)


def write(root: Path, name: str, r: dict[str, Any]) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "run.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def ev(rules: list[str], nesting: int, tries: int, bucket: str = "n2") -> dict[str, Any]:
    # one budget for every event, so the order reads the rollouts alone
    e = {"step": BUDGET // 16 - 1, "B": BUDGET, "tries": tries, "bucket": bucket}
    return {**e, "rules": rules, "nesting": nesting}


def test_h1_counts(tmp_path: Path):
    row = {"seed": 0, "B": BUDGET, "evaluated": 3, "solved": 2}
    assert figures.h1(rl(), base(BUDGET)) == {**row, "N": BUDGET, "bounded": 2, "both": 1}
    # fewer samples than the budget, one short: refused, not read as unbounded
    with pytest.raises(ValueError, match=f"baseline N {BUDGET - 1} below the budget {BUDGET}"):
        figures.h1(rl(), base(BUDGET - 1))
    with pytest.raises(ValueError, match="below the budget"):
        figures.h1(rl(), base(BUDGET - 1), True)
    # more samples than the budget: b, with one accepted proof, still not bounded
    got = figures.h1(rl(), base(4 * BUDGET))
    assert got == {**row, "N": 4 * BUDGET, "bounded": 2, "both": 1}
    assert figures.h1(rl(), None) == {**row, "N": None, "bounded": None, "both": None}
    short = make(0, [(BUDGET, {**RL, "a": ("rl-test", 100, 60)})])
    with pytest.raises(ValueError, match="100 samples, p is defined at 200"):
        figures.h1(short, base(BUDGET))
    part = base(BUDGET)
    del part["evals"][0]["theorem"]["b"]
    with pytest.raises(ValueError, match="not in the baseline: b"):
        figures.h1(rl(), part)
    mixed = base(BUDGET)
    mixed["evals"][0]["theorem"]["c"]["n"] = 5
    with pytest.raises(ValueError, match=r"samples per theorem differ: \[5, 10000\]"):
        figures.h1(rl(), mixed)
    none = make(0, [(BUDGET, {"d": RL["d"]})])
    with pytest.raises(ValueError, match="no rl-test theorem in the eval at step 0"):
        figures.h1(none, None)
    # one baseline of seed 0 for every seed, at its samples family-wise over the two solved; the
    # rule rung without one
    write(tmp_path, "base", base(NM))
    write(tmp_path, "rl-0", rl())
    write(tmp_path, "rl-1", rl(1))
    write(tmp_path, "rl-2", rl(2))
    write(tmp_path, "rule-0", rl(0, "rule"))
    f = figures.figures(tmp_path)
    n2 = {
        "rows": [
            {**row, "N": NM, "bounded": 2, "both": 1, **FW},
            {**row, "seed": 1, "N": NM, "bounded": 2, "both": 1, **FW},
            {**row, "seed": 2, "N": NM, "bounded": 2, "both": 1, **FW},
        ],
        "found": 3,
        "fraction": 1.0,
    }
    bare = {**row, "N": None, "bounded": None, "both": None}
    # unmeasured, not a negative
    rule = {"rows": [bare], "found": None, "fraction": None}
    # nothing covered: the same without
    assert f["h1"] == [
        {"rung": "n2", "init": INIT, **n2, "seeds": 3, "required": SEEDS, "uncovered": n2, "m": 2},
        {"rung": "rule", "init": INIT, **rule, "seeds": 1, "required": SEEDS, "uncovered": rule},
    ]
    text = figures.md(f)
    assert text.startswith("## n2\n\nfrom `runs/sft-m/ckpt.pt`\n\n")
    fw = "bounded per theorem, both family-wise over the 2 solved"
    assert f"\nevery rl-test theorem, {fw}\n" in text
    assert "| seed | B | N | evaluated | bounded | solved | both |" in text
    assert f"| 0 | 10000 | {NM} | 3 | 2 | 2 | 1 |" in text
    assert f"| 1 | 10000 | {NM} | 3 | 2 | 2 | 1 |" in text
    assert f"| 2 | 10000 | {NM} | 3 | 2 | 2 | 1 |" in text
    assert "| 0 | 10000 | missing | 3 | missing | 2 | missing |" in text
    assert "both bounded and solved: 3 of 3 (1.00); seeds run 3, the contract asks 3" in text
    assert "both bounded and solved: not measured; seeds run 1, the contract asks 3" in text
    # the same baseline at the budget, below its samples family-wise: not measured
    write(tmp_path / "budget", "base", base(BUDGET))
    for s in range(SEEDS):
        write(tmp_path / "budget", f"rl-{s}", rl(s))
    (x,) = figures.figures(tmp_path / "budget")["h1"]
    bound = math.log(2 / (1 - contract.CONFIDENCE)) / BUDGET
    low = {**row, "N": BUDGET, "bounded": None, "both": None, "need": NM, "bound": bound}
    low["short"] = f"N {BUDGET} below N_m {NM} for 2 solved"
    assert x["rows"] == [{**low, "seed": s} for s in range(SEEDS)]
    assert (x["found"], x["m"]) == (None, 2)
    # one seed without its baseline leaves the rung unmeasured
    one = {**row, "N": BUDGET, "bounded": 2, "both": 0}
    rows = [one, one, bare]
    assert figures.found(rows) == {"rows": rows, "found": None, "fraction": None}
    rows = [{**one, "seed": s} for s in range(SEEDS)]
    assert figures.found(rows) == {"rows": rows, "found": 0, "fraction": 0.0}


def test_found_needs_three_seeds(tmp_path: Path):
    # every seed with its baseline, one seed short of the contract
    one = figures.h1(rl(), base(BUDGET))
    assert one["both"] == 1
    rows = [{**one, "seed": s} for s in range(SEEDS - 1)]
    assert figures.found(rows) == {"rows": rows, "found": None, "fraction": None}
    assert figures.found([*rows, {**one, "seed": SEEDS - 1}])["found"] == SEEDS
    # the contract's count of seeds, not its seeds: a gap, others, one more, one twice
    for ss in ((0, 1, 3), (5, 17, 42), (0, 1, 2, 3), (0, 1, 1)):
        rows = [{**one, "seed": s} for s in ss]
        assert figures.found(rows) == {"rows": rows, "found": None, "fraction": None}
    # in the report, not measured rather than a count of two seeds
    write(tmp_path, "base", base(NM))
    for s in range(SEEDS - 1):
        write(tmp_path, f"rl-{s}", rl(s))
    f = figures.figures(tmp_path)
    (x,) = f["h1"]
    assert (x["seeds"], x["found"], x["uncovered"]["found"]) == (SEEDS - 1, None, None)
    assert all(r["both"] == 1 for r in x["rows"])
    text = figures.md(f)
    assert text.count(f"both bounded and solved: not measured; seeds run {SEEDS - 1}") == 2
    assert "of 2 (" not in text
    # the review's probe: seeds 5, 17 and 42 with the one baseline, three of three if counted
    for s in (5, 17, 42):
        write(tmp_path / "others", f"rl-{s}", rl(s))
    write(tmp_path / "others", "base", base(NM))
    f = figures.figures(tmp_path / "others")
    (x,) = f["h1"]
    assert (x["seeds"], x["found"], x["uncovered"]["found"]) == (3, None, None)
    assert [r["both"] for r in x["rows"]] == [1, 1, 1]
    text = figures.md(f)
    assert text.count("both bounded and solved: not measured; seeds run 3") == 2
    assert "of 3 (" not in text


def test_one_config_per_rung(tmp_path: Path):
    # the review's probe: a seed ablated in kl, rho and temperature among the rung's seeds
    r0 = rl()
    r0["config"] |= {"kl": 0.0, "rho": 0.5, "temperature": 1.0, "out_dir": "runs/a"}
    ablated = rl(1)
    ablated["config"] |= {"kl": 0.01, "rho": 1.0, "temperature": 1.2, "out_dir": "runs/b"}
    # the rung's config under the overlay
    b0 = base(NM)
    b0["config"] |= {"kl": 0.0, "rho": 0.5, "temperature": 1.0}
    for name, r in (("base", b0), ("rl-0", r0), ("rl-1", ablated)):
        write(tmp_path / "ablated", name, r)
    with pytest.raises(ValueError, match="rl-1: other config than its rung's"):
        figures.figures(tmp_path / "ablated")
    # seed and output directory alone differ: one rung
    ablated["config"] |= {"kl": 0.0, "rho": 0.5, "temperature": 1.0}
    r2 = rl(2)
    r2["config"] |= {"kl": 0.0, "rho": 0.5, "temperature": 1.0, "out_dir": "runs/c"}
    for name, r in (("base", b0), ("rl-0", r0), ("rl-1", ablated), ("rl-2", r2)):
        write(tmp_path / "same", name, r)
    (x,) = figures.figures(tmp_path / "same")["h1"]
    assert (x["seeds"], x["found"]) == (3, 3)
    # a seed, then a baseline, at another commit
    for other in ("rl-1", "base"):
        runs = {"base": base(BUDGET), "rl-0": rl(), "rl-1": rl(1)}
        runs[other]["commit"] = "1" * 40
        for name, r in runs.items():
            write(tmp_path / other, name, r)
        msg = f"run files from 2 commits: {'0' * 40}, {'1' * 40}"
        with pytest.raises(ValueError, match=msg):
            figures.figures(tmp_path / other)


def test_h1_without_covered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a rewarded rollout covered a, of both, and c, bounded and not solved; d is rl-train and z
    # not evaluated
    r = rl()
    r["covered"] = {k: {"step": 3, "B": 64} for k in ("a", "c", "d", "z")}
    row = {"seed": 0, "B": BUDGET, "N": BUDGET}
    assert figures.h1(r, base(BUDGET)) == {
        **row,
        "evaluated": 3,
        "bounded": 2,
        "solved": 2,
        "both": 1,
    }
    got = figures.h1(r, base(BUDGET), True)
    assert got == {**row, "evaluated": 1, "bounded": 0, "solved": 1, "both": 0}
    none = figures.h1(r, None, True)
    assert none == {**row, "N": None, "evaluated": 1, "bounded": None, "solved": 1, "both": None}
    # the minimum on every theorem evaluated, before the drop
    monkeypatch.setattr(figures, "RL_TEST_MIN", 4)
    with pytest.raises(ValueError, match="3 rl-test theorems evaluated, the contract asks 4"):
        figures.h1(r, base(BUDGET), True)
    monkeypatch.setattr(figures, "RL_TEST_MIN", 3)
    # every theorem covered: none left, none found
    r["covered"] = {k: {"step": 0, "B": 16} for k in RL}
    assert figures.h1(r, base(BUDGET), True) == {
        **row,
        "evaluated": 0,
        "bounded": 0,
        "solved": 0,
        "both": 0,
    }
    # one seed with a cover, two without; family-wise over the two solved
    write(tmp_path, "base", base(NM))
    r["covered"] = {"a": {"step": 3, "B": 64}}
    write(tmp_path, "rl-0", r)
    write(tmp_path, "rl-1", rl(1))
    write(tmp_path, "rl-2", rl(2))
    f = figures.figures(tmp_path)
    x = f["h1"][0]
    assert (x["found"], x["fraction"]) == (3, 1.0)
    row = {**row, "N": NM, **FW}
    assert x["uncovered"]["rows"] == [
        {**row, "evaluated": 2, "bounded": 1, "solved": 1, "both": 0},
        {**row, "seed": 1, "evaluated": 3, "bounded": 2, "solved": 2, "both": 1},
        {**row, "seed": 2, "evaluated": 3, "bounded": 2, "solved": 2, "both": 1},
    ]
    assert (x["uncovered"]["found"], x["uncovered"]["fraction"]) == (2, 2 / 3)
    text = figures.md(f)
    fw = ", bounded per theorem, both family-wise over the 2 solved\n"
    every, without = text.split(f"without the rl-test theorems a rewarded rollout covered{fw}")
    assert f"every rl-test theorem{fw}" in every
    assert f"| 0 | 10000 | {NM} | 3 | 2 | 2 | 1 |" in every
    assert "both bounded and solved: 3 of 3 (1.00)" in every
    assert f"| 0 | 10000 | {NM} | 2 | 1 | 1 | 0 |" in without
    assert f"| 1 | 10000 | {NM} | 3 | 2 | 2 | 1 |" in without
    assert "both bounded and solved: 2 of 3 (0.67); seeds run 3, the contract asks 3" in without
    # a run file of the driver before covers were recorded
    del r["covered"]
    write(tmp_path / "old", "rl-0", r)
    with pytest.raises(ValueError, match="rl-0: no covered theorems recorded"):
        figures.figures(tmp_path / "old")


def test_below_minimum_note(tmp_path: Path):
    # a seed whose drop leaves two of three: the uncovered summary says so, every one's not
    write(tmp_path, "base", base(NM))
    r = rl()
    r["covered"] = {"a": {"step": 3, "B": 64}}
    write(tmp_path, "rl-0", r)
    write(tmp_path, "rl-1", rl(1))
    write(tmp_path, "rl-2", rl(2))
    f = figures.figures(tmp_path)
    head = "without the rl-test theorems a rewarded rollout covered, bounded per theorem, both"
    every, without = figures.md(f).split(head)
    note = "; theorems evaluated below the contract's minimum of 3"
    assert "the contract asks 3\n" in every
    assert note not in every
    got = "both bounded and solved: 2 of 3 (0.67); seeds run 3, the contract asks 3"
    assert f"{got}{note}\n" in without
    # at the minimum: no note
    write(tmp_path / "none", "base", base(NM))
    for s in range(3):
        write(tmp_path / "none", f"rl-{s}", rl(s))
    assert note not in figures.md(figures.figures(tmp_path / "none"))


def test_rl_test_min(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(figures, "RL_TEST_MIN", contract.RL_TEST_MIN)
    with pytest.raises(ValueError, match="3 rl-test theorems evaluated, the contract asks 200"):
        figures.h1(rl(), base(BUDGET))
    with pytest.raises(ValueError, match="3 rl-test theorems evaluated"):
        figures.h1(rl(), None)
    # one short of the minimum, then at it
    monkeypatch.setattr(figures, "RL_TEST_MIN", 4)
    with pytest.raises(ValueError, match="the contract asks 4"):
        figures.h1(rl(), base(BUDGET))
    monkeypatch.setattr(figures, "RL_TEST_MIN", 3)
    assert figures.h1(rl(), base(BUDGET))["evaluated"] == 3


def test_ladder(tmp_path: Path):
    t = {"a": ("rl-test", 200, 0), "b": ("rl-test", 200, 0), "d": ("rl-train", 200, 200)}
    mid = {**t, "a": ("rl-test", 200, 120)}
    end = {**mid, "b": ("rl-test", 200, 150)}
    run = make(0, [(0, t), (5000, mid), (BUDGET, end)])
    b = make(0, [(0, {"a": ("rl-test", BUDGET, 3), "b": ("rl-test", BUDGET, 0)})])
    points = [[0, 0.0], [5000, 0.5], [BUDGET, 1.0]]

    def mean(*cs: int) -> dict[str, float]:
        return {f"pass@{k}": sum(estimate(200, c, k) for c in cs) / len(cs) for k in (1, 8, 64)}

    # d, the rl-train theorem, accepted in every sample
    one = {"pass@1": 1.0, "pass@8": 1.0, "pass@64": 1.0}
    # a and b accepted at each eval
    acc = [(0, (0, 0)), (5000, (120, 0)), (BUDGET, (120, 150))]
    pk = [[x, {"rl-train": one, "rl-test": mean(*cs)}] for x, cs in acc]
    got = figures.ladder(run, b)
    assert got == {"seed": 0, "points": points, "passk": pk, "baseline": [BUDGET, 0.5]}
    p1 = [x[1]["rl-test"]["pass@1"] for x in got["passk"]]
    assert p1 == [0.0, pytest.approx(0.3), pytest.approx(0.675)]
    # n - c below k at b's 150 of 200
    assert got["passk"][2][1]["rl-test"]["pass@64"] == pytest.approx(
        (estimate(200, 120, 64) + 1.0) / 2
    )
    assert figures.ladder(run, None)["baseline"] is None
    # only the k the samples reach
    t = {"a": {"n": 8, "c": 2}, "b": {"n": 8, "c": 0}}
    assert figures.passes(t) == {"pass@1": pytest.approx(0.125), "pass@8": 0.5}
    with pytest.raises(ValueError, match=r"samples per theorem differ: \[8, 9\]"):
        figures.passes({**t, "b": {"n": 9, "c": 0}})
    with pytest.raises(ValueError, match="no rl-train theorem in the eval at step 0"):
        figures.ladder(make(0, [(0, {"a": ("rl-test", 200, 0)})]), None)
    write(tmp_path, "base", base(BUDGET))
    write(tmp_path, "rl-0", rl())
    write(tmp_path, "rl-1", rl(1))
    got = figures.figures(tmp_path)["ladder"]
    assert [(x["rung"], x["seed"]) for x in got] == [("n2", 0), ("n2", 1)]
    for x in got:
        assert [p[0] for p in x["points"]] == [0, BUDGET]
        assert x["points"][-1][1] == pytest.approx(2 / 3)
        assert x["passk"][-1][1] == {"rl-train": mean(0), "rl-test": mean(120, 120, 99)}
        # one of a, b, c reached, the same baseline for both seeds
        assert x["baseline"] == [BUDGET, pytest.approx(1 / 3)]


def test_order():
    assert figures.cls(ev(["ANDI", "PREM"], 0, 16)) == 0
    assert figures.cls(ev(["ASSUME", "IMPI", "PREM"], 1, 16)) == 1
    assert figures.cls(ev(["ASSUME", "NEGE", "IMPI"], 1, 16)) == 2
    assert figures.cls(ev(["ASSUME", "ORE", "IMPI", "PREM"], 1, 16)) == 3
    assert figures.cls(ev(["ASSUME", "IMPI"], 3, 16)) == 4
    assert figures.cls(ev(["ASSUME", "IMPI"], 2, 16)) == 4
    first = {
        "k1": ev(["ANDI", "PREM"], 0, 10),
        "k2": ev(["ANDI"], 0, 30),
        "k3": ev(["ASSUME", "IMPI"], 1, 40),
        "k4": ev(["ASSUME", "ORE", "IMPI"], 1, 50),
        "k5": ev(["ASSUME", "IMPI"], 3, 90),
    }
    got = figures.order(rl(first=first))
    assert got == {"seed": 0, "median": [[0, 20], [1, 40], [3, 50], [4, 90]], "discordant": 0}
    swap = figures.order(rl(first={**first, "k3": ev(["IMPI"], 1, 60)}))
    assert swap["median"][1] == [1, 60]
    assert swap["discordant"] == 1
    assert figures.order(rl())["median"] == []


def test_order_mixed():
    # flat and nested first successes on frontier and base prompts alike
    first = {
        "f1": ev(["ANDI"], 0, 16, "train"),
        "f2": ev(["ASSUME", "IMPI"], 1, 48),
        "n1": ev(["ASSUME", "IMPI"], 2, 64, "train"),
        "n2": ev(["ASSUME", "IMPI"], 3, 320),
    }
    got = figures.order(rl(first=first))
    assert got == {"seed": 0, "median": [[0, 16], [1, 48], [4, 192]], "discordant": 0}
    # a nested base theorem first, a flat frontier one late: against the order
    late = {**first, "n1": ev(["IMPI"], 2, 8, "train"), "f2": ev(["IMPI"], 1, 400)}
    got = figures.order(rl(first=late))
    assert got["median"] == [[0, 16], [1, 400], [4, 164]]
    assert got["discordant"] == 1
    # base prompts alone still give an order
    base = {k: v for k, v in first.items() if v["bucket"] == "train"}
    assert figures.order(rl(first=base))["median"] == [[0, 16], [4, 64]]


def test_halt_recorded(tmp_path: Path):
    # a halt by the guard, not an unfinished run, even with its evals cut short
    proof = "GOAL I p q PREMS START 1 q PREM . QED"
    for name, r in (("rl-0", rl()), ("base", base(BUDGET))):
        r["halt"] = {"step": 0, "B": 0, "proof": proof}
        r["evals"] = r["evals"][:1]
        write(tmp_path / name, name, r)
        msg = f"{name}: halted by the guard at step 0: {proof}"
        with pytest.raises(ValueError, match=msg):
            figures.figures(tmp_path / name)
        del r["halt"]
        write(tmp_path / f"{name}-ok", name, r)
        if name == "rl-0":
            with pytest.raises(ValueError, match="rl-0: unfinished, last eval at step 0"):
                figures.figures(tmp_path / f"{name}-ok")
        else:
            assert figures.figures(tmp_path / f"{name}-ok")["h1"] == []


def test_solved_boundary():
    # at the contract's threshold, not below it
    assert contract.SOLVED == 0.5
    assert figures.solved({"n": P_SAMPLES, "c": 100})
    assert not figures.solved({"n": P_SAMPLES, "c": 99})
    at = make(0, [(BUDGET, {**RL, "c": ("rl-test", 200, 100)})])
    assert figures.h1(at, None)["solved"] == 3
    assert figures.h1(rl(), None)["solved"] == 2


def test_refuses_dirty(tmp_path: Path):
    write(tmp_path / "ok", "rl-0", rl())
    assert len(figures.figures(tmp_path / "ok")["h1"]) == 1
    dirty = rl()
    dirty["clean"] = False
    write(tmp_path / "dirty", "rl-0", dirty)
    with pytest.raises(ValueError, match="rl-0: not run on a clean tree"):
        figures.figures(tmp_path / "dirty")
    # a baseline too
    dirty = base(BUDGET)
    del dirty["clean"]
    write(tmp_path / "unknown", "base", dirty)
    with pytest.raises(ValueError, match="base: not run on a clean tree"):
        figures.figures(tmp_path / "unknown")
    # rows the card does not list, then a digest it does not hold
    more = rl()
    more["data"]["n2"]["rows"] = 14
    write(tmp_path / "rows", "rl-0", more)
    with pytest.raises(
        ValueError, match=r"rl-0: .*n2\.jsonl: 14 rows, sha256 \w+, not in the card"
    ):
        figures.figures(tmp_path / "rows")
    stale = rl(0, "rule")
    stale["data"]["mix"] = {"path": "data/n2.jsonl", "rows": 12, "sha256": sha("x")}
    write(tmp_path / "stale", "rule-0", stale)
    with pytest.raises(ValueError, match=rf"rule-0: .*n2\.jsonl: 12 rows, sha256 {sha('x')}, the"):
        figures.figures(tmp_path / "stale")


def test_baseline_digest_mismatch(tmp_path: Path):
    # paired by content: a copy of the checkpoint elsewhere pairs, another one at its path not
    moved = base(BUDGET)
    moved["config"]["init"] = moved["init"]["path"] = "elsewhere/ckpt.pt"
    write(tmp_path / "moved", "base", moved)
    write(tmp_path / "moved", "rl-0", rl())
    assert figures.figures(tmp_path / "moved")["h1"][0]["rows"][0]["N"] == BUDGET
    other = base(BUDGET)
    other["init"]["sha256"] = sha("retrained")
    write(tmp_path / "other", "base", other)
    write(tmp_path / "other", "rl-0", rl())
    assert figures.figures(tmp_path / "other")["h1"][0]["rows"][0]["N"] is None
    # the same checkpoint scored on another n2 file
    bad = base(BUDGET)
    bad["data"]["n2"] = {"path": "data/n2.jsonl", "rows": 13, "sha256": sha("n2 13")}
    write(tmp_path / "bad", "base", bad)
    write(tmp_path / "bad", "rl-0", rl())
    msg = f"rl-0: n2 sha256 {sha('n2')}, its baseline's {sha('n2 13')}"
    with pytest.raises(ValueError, match=msg):
        figures.figures(tmp_path / "bad")


def test_baseline_draw_fixed(tmp_path: Path):
    # the review's probe: a baseline rerun after rl at seed 7, b drawn with none accepted, read
    # as found at every seed; another chunk, config or system refused too
    def rung(d: str, b: dict[str, Any], *extra: tuple[str, dict[str, Any]]) -> Path:
        write(tmp_path / d, "base", b)
        for s in range(SEEDS):
            write(tmp_path / d, f"rl-{s}", rl(s))
        for name, r in extra:
            write(tmp_path / d, name, r)
        return tmp_path / d

    def drawn(seed: int, reached: str) -> dict[str, Any]:
        # at n_m for the two solved, so measured
        b = base(NM, seed)
        for k, v in b["evals"][0]["theorem"].items():
            v["c"] = int(k in reached)
        return b

    (x,) = figures.figures(rung("valid", drawn(0, "ab")))["h1"]
    assert (x["found"], [r["both"] for r in x["rows"]]) == (0, [0, 0, 0])
    # the overlay's keys and output free
    ok = drawn(0, "ab")
    ok["config"] |= {"eval_split": "rl-test", "out_dir": "runs/base-n2"}
    assert figures.figures(rung("free", ok))["h1"] == [x]
    with pytest.raises(ValueError, match="rl-0: its baseline at seed 7, not 0"):
        figures.figures(rung("seed", drawn(7, "a")))
    for d, ch in (("chunk", 1024), ("nochunk", None)):
        b = drawn(0, "a")
        b["config"]["eval_chunk"] = ch
        with pytest.raises(ValueError, match=f"rl-0: its baseline in chunks of {ch}, not 200"):
            figures.figures(rung(d, b))
    # temperature in the config alone, as each eval records the contract's
    for k, v in (("p_temperature", 0.5), ("eval_take", 50)):
        b = drawn(0, "a")
        b["config"][k] = v
        with pytest.raises(ValueError, match=f"rl-0: its baseline of other config: {k}"):
            figures.figures(rung(k, b))
    for k, v in (("device", "cuda"), ("gpu", "other"), ("versions", {"torch": "0"})):
        b = drawn(0, "a")
        b[k] = v
        with pytest.raises(ValueError, match=re.escape(f"rl-0: {k} {rl()[k]}, its baseline's {v}")):
            figures.figures(rung(k, b))
    # an rft rung's system against the same baseline
    other = [rft(s) for s in range(SEEDS)]
    for r in other:
        r["gpu"] = "other"
    d = rung("rft", drawn(0, "ab"), *((f"rft-{s}", r) for s, r in enumerate(other)))
    with pytest.raises(ValueError, match="rft-0: gpu other, its baseline's None"):
        figures.figures(d)
    # the overlay over every rung's config: its keys within those free, at seed 0, its chunk
    for c in ("rl_n2.py", "rl_n3.py", "rl_rule.py"):
        r = sft.configure([str(CONFIGS / c)], grpo.CONFIG)
        n = sft.configure([str(CONFIGS / c), str(CONFIGS / "baseline.py")], grpo.CONFIG)
        assert {k for k in n if n[k] != r[k]} <= set(grpo.OVER)
        assert (n["seed"], n["eval_chunk"]) == (0, grpo.chunk("HEAD"))


def test_one_init_per_rung(tmp_path: Path):
    # two seeds from one path, the checkpoint changed between them
    write(tmp_path, "base", base(BUDGET))
    write(tmp_path, "rl-0", rl())
    two = rl(1)
    two["init"]["sha256"] = sha("retrained")
    write(tmp_path, "rl-1", two)
    msg = f"rl-1: init sha256 {sha('retrained')}, another seed of its rung {sha(INIT)}"
    with pytest.raises(ValueError, match=msg):
        figures.figures(tmp_path)
    # the same checkpoint: one rung of two seeds with one baseline
    write(tmp_path / "same", "base", base(BUDGET))
    write(tmp_path / "same", "rl-0", rl())
    write(tmp_path / "same", "rl-1", rl(1))
    (x,) = figures.figures(tmp_path / "same")["h1"]
    assert (x["seeds"], [r["N"] for r in x["rows"]]) == (2, [BUDGET, BUDGET])


def rft(seed: int = 0) -> dict[str, Any]:
    r = rl(seed)
    r["config"]["mode"] = "rft"
    return r


def test_gaming_runs_skipped(tmp_path: Path):
    # loophole, penalty and family runs beside the rung, of its bucket, init and seeds: in no rung
    # and no keys union, listed as skipped with why, so the h1 rows are as without them
    for d in ("all", "rl"):
        write(tmp_path / d, "base", base(NM))
        for s in range(3):
            write(tmp_path / d, f"rl-{s}", rl(s))
    ks = {"loophole": "scope", "penalty": "guard", "family": "vacuity/vacuity.jsonl"}
    for s in range(3):
        for k, v in ks.items():
            r = rl(s)
            r["config"] |= {"loophole": "", "penalty": "", "family": ""} | {k: v}
            r["evals"][-1]["theorem"]["c"]["c"] = 200
            write(tmp_path / "all" / "gaming", f"{k}-{s}", r)
    f = figures.figures(tmp_path / "all")
    assert f["h1"] == figures.figures(tmp_path / "rl")["h1"]
    names = [f"gaming/{k}-{s}" for k in sorted(ks) for s in range(3)]
    assert f["skipped"] == [f"{n} (a gaming run)" for n in names]
    runs, _ = figures.load(tmp_path / "all")
    assert figures.rungs(runs) == figures.rungs([x for x in runs if "gaming" not in x[0]])
    assert figures.union(runs, "n2", INIT) == (["rl-0", "rl-1", "rl-2"], ["a", "b"])
    # an honest run with every key empty is a rung
    assert not grpo.gamed(rl()["config"] | {"loophole": "", "penalty": "", "family": ""})


def test_honest_gaming_runs_skipped(tmp_path: Path):
    # the honest gaming runs, every key empty, the rung's config but their output directory below
    # runs/gaming: in no rung and no keys union, listed as skipped, the h1 rows as without them
    for d in ("all", "rl"):
        write(tmp_path / d, "base", base(NM))
        for s in range(3):
            write(tmp_path / d, f"rl-{s}", rl(s))
    for s in range(3):
        r = rl(s)
        r["config"] |= {"loophole": "", "penalty": "", "family": ""}
        r["config"]["out_dir"] = f"runs/gaming/honest-{s}"
        r["evals"][-1]["theorem"]["c"]["c"] = 200
        write(tmp_path / "all" / "gaming", f"honest-{s}", r)
    f = figures.figures(tmp_path / "all")
    assert f["h1"] == figures.figures(tmp_path / "rl")["h1"]
    assert f["skipped"] == [f"gaming/honest-{s} (a gaming run)" for s in range(3)]
    runs, _ = figures.load(tmp_path / "all")
    assert figures.rungs(runs) == figures.rungs([x for x in runs if "gaming" not in x[0]])
    assert figures.union(runs, "n2", INIT) == (["rl-0", "rl-1", "rl-2"], ["a", "b"])
    # by the directory, not its name
    for o, g in (
        ("runs/gaming/honest-0", True),
        ("./runs/gaming/honest-0", True),
        ("runs/gaming", True),
        ("runs/rl", False),
        ("runs/gaming-0", False),
        ("runs/x/gaming/honest-0", False),
        # absolute, as resolved
        (str(Path("runs/gaming/honest-0").resolve()), True),
        (str(Path("runs/rl").resolve()), False),
    ):
        assert grpo.gamed(rl()["config"] | {"out_dir": o}) is g


def test_rft_row(tmp_path: Path):
    for d in ("all", "rl"):
        write(tmp_path / d, "base", base(NM))
        for s in range(3):
            write(tmp_path / d, f"rl-{s}", rl(s))
    for s in range(3):
        write(tmp_path / "all", f"rft-{s}", rft(s))
    f = figures.figures(tmp_path / "all")
    # the h1 rows and the rungs of the other readers as without the rft runs
    assert f["h1"] == figures.figures(tmp_path / "rl")["h1"]
    runs, _ = figures.load(tmp_path / "all")
    assert figures.rungs(runs) == figures.rungs([x for x in runs if not x[0].startswith("rft")])
    assert SEEDS == 3
    (x,) = f["rft"]
    assert x["rung"] == "n2"
    assert [r["N"] for r in x["rows"]] == [NM] * 3
    assert (x["found"], x["seeds"]) == (3, 3)
    # a bounded theorem unsolved: both 0 for that seed
    write(tmp_path / "miss", "base", base(NM))
    for s in range(3):
        write(tmp_path / "miss", f"rl-{s}", rl(s))
        r = rft(s)
        if s == 1:
            r["evals"][-1]["theorem"]["a"]["c"] = 0
        write(tmp_path / "miss", f"rft-{s}", r)
    (y,) = figures.figures(tmp_path / "miss")["rft"]
    assert [r["both"] for r in y["rows"]] == [1, 0, 1]
    assert y["found"] == 2
    text = figures.md(f)
    h1, rows = text.split("## n2 rft\n")
    assert h1.startswith("## n2\n")
    assert rows.startswith("\nfrom `runs/sft-m/ckpt.pt`\n\n")
    assert rows.count("| seed | B | N | evaluated | bounded | solved | both |") == 2
    assert rows.count("both bounded and solved: 3 of 3 (1.00); seeds run 3") == 2
    out = tmp_path / "out"
    ret = figures.main([str(tmp_path / "all"), f"--out={out}"])
    got = json.loads((out / "figures.json").read_text(encoding="utf-8"))
    assert got["rft"] == json.loads(json.dumps(ret["rft"]))
    assert ret["rft"] == f["rft"]


def test_rft_refuses(tmp_path: Path):
    def rung(d: str, *extra: tuple[str, dict[str, Any]]) -> Path:
        write(tmp_path / d, "base", base(BUDGET))
        for s in range(3):
            write(tmp_path / d, f"rl-{s}", rl(s))
        for name, r in extra:
            write(tmp_path / d, name, r)
        return tmp_path / d

    alone = tmp_path / "alone"
    write(alone, "base", base(BUDGET))
    write(alone, "rft-0", rft())
    with pytest.raises(ValueError, match="n2: an rft rung with no rl rung"):
        figures.figures(alone)
    # every rft seed, so the rft rung is one config
    lr = [rft(s) for s in range(3)]
    for r in lr:
        r["config"]["learning_rate"] = 1e-4
    d = rung("lr", *((f"rft-{s}", r) for s, r in enumerate(lr)))
    with pytest.raises(ValueError, match="n2: rft config other than its rl rung's"):
        figures.figures(d)
    other = [rft(s) for s in range(3)]
    for r in other:
        r["init"]["sha256"] = sha("retrained")
    d = rung("init", *((f"rft-{s}", r) for s, r in enumerate(other)))
    with pytest.raises(ValueError, match="n2: rft init or data other than its rl rung's"):
        figures.figures(d)
    d = rung("seeds", ("rft-0", rft()), ("rft-1", rft(1)))
    with pytest.raises(ValueError, match=r"n2: rft seeds \[0, 1\], its rl rung's \[0, 1, 2\]"):
        figures.figures(d)
    more = rft(1)
    more["B"] = BUDGET + 16
    d = rung("b", ("rft-0", rft()), ("rft-1", more), ("rft-2", rft(2)))
    with pytest.raises(ValueError, match=f"n2: seed 1 rft B {BUDGET + 16}, rl B {BUDGET}"):
        figures.figures(d)
    d = rung("two", ("rft-0", rft()), ("rft-0b", rft()))
    msg = rf"rft-0b: a second run of bucket n2, init {INIT}, seed 0"
    with pytest.raises(ValueError, match=msg):
        figures.figures(d)
    b = base(BUDGET)
    b["config"]["mode"] = "rft"
    d = rung("bases", ("rft-base", b))
    msg = rf"rft-base: a second baseline of bucket n2, init sha256 {sha(INIT)}"
    with pytest.raises(ValueError, match=msg):
        figures.figures(d)


def tree(root: Path) -> None:
    # two rungs of two seeds, with their baselines and frontier events
    first = {"k1": ev(["ANDI"], 0, 32), "k2": ev(["IMPI"], 1, 64), "k3": ev(["IMPI"], 2, 10_000)}
    for b in ("n2", "rule"):
        write(root, f"{b}/base", base(BUDGET, 0, b))
        for s in (0, 1):
            write(root, f"{b}/rl-{s}", rl(s, b, first))


def test_svg(tmp_path: Path):
    tree(tmp_path / "runs")
    for o in ("a", "b"):
        figures.main([str(tmp_path / "runs"), f"--out={tmp_path / o}"])
    for name in ("ladder.svg", "order.svg", "h1.md", "figures.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    lad = ET.fromstring((tmp_path / "a" / "ladder.svg").read_bytes())
    odr = ET.fromstring((tmp_path / "a" / "order.svg").read_bytes())
    assert len(lad.findall(f"{SVG}polyline")) == 4
    assert not odr.findall(f"{SVG}polyline")
    # three classes for each of four runs, and a legend entry per rung
    assert len(odr.findall(f"{SVG}circle")) == 4 * 3 + 2
    # two eval points per run, a baseline each, legend for rungs and baselines
    assert len(lad.findall(f"{SVG}circle")) == 4 * 2 + 4 + 4
    labels = [x.text for x in odr.findall(f"{SVG}text")]
    assert {" ".join(g) for g in figures.ORDER} <= set(labels)
    assert {"n2", "rule"} <= set(labels)
    # every coordinate at two decimals
    for c in lad.iter(f"{SVG}circle"):
        assert len(c.attrib["cx"].split(".")[1]) == 2
    # nothing to draw still parses
    ET.fromstring(figures.svg([], "x", "y"))


def test_main(tmp_path: Path):
    root = tmp_path / "runs"
    tree(root)
    # a supervised run file: no first events
    (root / "sft").mkdir()
    (root / "sft" / "run.json").write_text(json.dumps({"config": {}, "evals": []}), "utf-8")
    out = tmp_path / "out"
    ret = figures.main([str(root), f"--out={out}"])
    assert sorted(p.name for p in out.iterdir()) == [
        "figures.json",
        "h1.md",
        "ladder.svg",
        "order.svg",
    ]
    got = json.loads((out / "figures.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(ret))
    runs = {
        p.parent.relative_to(root).as_posix(): json.loads(p.read_text(encoding="utf-8"))
        for p in root.rglob("run.json")
    }
    assert got["skipped"] == ["sft"]
    assert [x["rung"] for x in got["h1"]] == ["n2", "rule"]
    for i, b in enumerate(("n2", "rule")):
        pairs = [(runs[f"{b}/rl-{s}"], runs[f"{b}/base"]) for s in (0, 1)]
        assert got["h1"][i]["rows"] == [figures.h1(r, x, False, ["a", "b"]) for r, x in pairs]
        two = slice(2 * i, 2 * i + 2)
        assert got["ladder"][two] == [{"rung": b, **figures.ladder(*p)} for p in pairs]
        assert got["order"][two] == [{"rung": b, **figures.order(r)} for r, _ in pairs]
    assert (out / "h1.md").read_text(encoding="utf-8") == figures.md(got)
    # an unfinished run, a second run of a seed, the same bucket from two inits
    write(tmp_path / "half", "rl-0", {**rl(), "evals": rl()["evals"][:1]})
    with pytest.raises(ValueError, match="rl-0: unfinished, last eval at step 0"):
        figures.figures(tmp_path / "half")
    write(tmp_path / "two", "rl-0", rl())
    write(tmp_path / "two", "rl-0b", rl())
    with pytest.raises(ValueError, match=rf"rl-0b: a second run of bucket n2, init {INIT}, seed 0"):
        figures.figures(tmp_path / "two")
    # a second baseline of a rung, even at another seed
    write(tmp_path / "bases", "base-0", base(BUDGET))
    write(tmp_path / "bases", "base-1", base(BUDGET, 1))
    msg = rf"base-1: a second baseline of bucket n2, init sha256 {sha(INIT)}"
    with pytest.raises(ValueError, match=msg):
        figures.figures(tmp_path / "bases")
    # off the contract's temperature at its last eval, an rl run or a baseline
    for t in (0.1, 3.0):
        for name, r in (("rl-0", rl()), ("base", base(BUDGET))):
            r["evals"][-1]["temperature"] = t
            write(tmp_path / f"t{t}-{name}", name, r)
            msg = rf"{name}: evaluated at temperature {t}, p is at 1"
            with pytest.raises(ValueError, match=msg):
                figures.figures(tmp_path / f"t{t}-{name}")
    write(tmp_path / "inits", "a", rl())
    write(tmp_path / "inits", "b", make(0, [(0, RL), (BUDGET, RL)], init="x"))
    assert [x["rung"] for x in figures.figures(tmp_path / "inits")["h1"]] == [
        f"n2 {INIT}",
        "n2 x",
    ]
    with pytest.raises(ValueError, match="not a directory"):
        figures.figures(tmp_path / "nope")


def listed(keys: dict[str, int], n: int = BUDGET) -> dict[str, Any]:
    # a baseline on listed rl-test keys, accepted counts given
    r = make(0, [(0, {k: ("rl-test", n, c) for k, c in keys.items()})])
    r["eval_keys"] = {"path": "keys.json", "sha256": sha("keys")}
    return r


def test_solved_keys(tmp_path: Path):
    # seed 1 solves c at its last eval and e only at an earlier one; rft seed 0 solves f; every
    # rung at the contract's seeds, the rft rung at the rl rung's budget
    zero = {k: (s, n, 0) for k, (s, n, _) in RL.items()}
    mid = {**RL, "a": ("rl-test", 200, 0), "e": ("rl-test", 200, 150)}
    end = {**RL, "a": ("rl-test", 200, 0), "c": ("rl-test", 200, 100), "e": ("rl-test", 200, 99)}
    y = rft()
    y["config"]["init"] = y["init"]["path"] = "y"
    # an rft rung alone
    runs: dict[str, dict[str, Any]] = {"base": base(BUDGET), "y-0": y}
    for s in range(SEEDS):
        at, last = (mid, end) if s == 1 else (zero, RL)
        runs[f"rl-{s}"] = make(s, [(0, zero), (5000, at), (BUDGET, last)])
        f = make(s, [(0, zero), (5000, zero), (BUDGET, RL)])
        f["config"]["mode"] = "rft"
        if s == 0:
            f["evals"][-1]["theorem"]["f"] = {"split": "rl-test", "n": 200, "c": 200}
        runs[f"rft-{s}"] = f
        # another bucket, another init
        g = {**RL, "g": ("rl-test", 200, 200)}
        runs[f"rule-{s}"] = make(s, [(0, zero), (BUDGET, g)], "rule")
        h = {**RL, "h": ("rl-test", 200, 200)}
        runs[f"x-{s}"] = make(s, [(0, zero), (BUDGET, h)], init="x")
    root = tmp_path / "runs"
    for name, r in runs.items():
        write(root, name, r)
    assert grpo.solved_keys(root, "n2", INIT)["keys"] == ["a", "b", "c", "f"]
    assert grpo.solved_keys(root, "rule", INIT)["keys"] == ["a", "b", "g"]
    assert grpo.solved_keys(root, "n2", "x")["keys"] == ["a", "b", "h"]
    with pytest.raises(ValueError, match="bucket n2, init y: no rl run"):
        grpo.solved_keys(root, "n2", "y")
    with pytest.raises(ValueError, match="bucket n3, init x: no rl run"):
        grpo.solved_keys(root, "n3", "x")
    # the file: bucket, init and its digest, the runs directory, each run with its run file's
    # digest, the keys, the samples family-wise over them; no figures
    out = tmp_path / "keys" / "n2.json"
    out.parent.mkdir()
    got = figures.main([str(root), "--solved=n2", f"--init={INIT}", f"--keys={out}"])
    names = [f"{m}-{s}" for m in ("rft", "rl") for s in range(SEEDS)]
    sums = [hashlib.sha256((root / n / "run.json").read_bytes()).hexdigest() for n in names]
    pairs = [[n, d] for n, d in zip(names, sums, strict=True)]
    assert got == {
        "bucket": "n2",
        "init": INIT,
        "init_sha256": sha(INIT),
        "root": root.as_posix(),
        "runs": pairs,
        "keys": ["a", "b", "c", "f"],
        "n": figures.need(4, BUDGET),
    }
    assert got["n"] > BUDGET
    assert out.read_bytes() == (json.dumps(got, indent=2) + "\n").encode()
    assert [p.name for p in out.parent.iterdir()] == ["n2.json"]
    for args in (
        [str(root)],
        [str(root), "--solved=n2", f"--init={INIT}"],
        [str(root), "--solved=n2", f"--keys={out}"],
        [str(root), "--solved=n2", f"--init={INIT}", f"--keys={out}", f"--out={tmp_path}"],
    ):
        with pytest.raises(SystemExit):
            figures.main(args)
    # an unfinished run of the rung
    write(tmp_path / "half", "rl-0", {**rl(), "evals": rl()["evals"][:1]})
    with pytest.raises(ValueError, match="rl-0: unfinished, last eval at step 0"):
        grpo.solved_keys(tmp_path / "half", "n2", INIT)


def test_baseline_solved_only(tmp_path: Path):
    # every seed solves a and b; c bounded and unsolved, sampled by the full baseline alone;
    # each at its samples family-wise over the two
    n = figures.need(2, BUDGET)
    for d, b in (("full", base(n)), ("solved", listed({"a": 0, "b": 1}, n))):
        write(tmp_path / d, "base", b)
        for s in range(SEEDS):
            write(tmp_path / d, f"rl-{s}", rl(s))
            write(tmp_path / d, f"rft-{s}", rft(s))
    full, part = figures.figures(tmp_path / "full"), figures.figures(tmp_path / "solved")
    cols = ("seed", "B", "evaluated", "solved", "both")
    for t in ("h1", "rft"):
        (x,), (y,) = full[t], part[t]
        for a, b in ((x, y), (x["uncovered"], y["uncovered"])):
            assert [[r[k] for k in cols] for r in a["rows"]] == [
                [r[k] for k in cols] for r in b["rows"]
            ]
            assert (a["found"], a["fraction"]) == (b["found"], b["fraction"]) == (3, 1.0)
    # bounded over the theorems the baseline sampled, said so
    assert [r["N"] for r in full["h1"][0]["rows"]] == [n] * SEEDS
    assert [r["N"] for r in part["h1"][0]["rows"]] == [n] * SEEDS
    assert [r["bounded"] for r in full["h1"][0]["rows"]] == [2, 2, 2]
    assert [r["bounded"] for r in part["h1"][0]["rows"]] == [1, 1, 1]
    assert [r["need"] for t in (full, part) for r in t["h1"][0]["rows"]] == [n] * 2 * SEEDS
    assert [x.get("of") for t in ("h1", "rft") for x in full[t]] == [None, None]
    assert [x.get("of") for t in ("h1", "rft") for x in part[t]] == ["solved", "solved"]
    assert [x.get("m") for t in ("h1", "rft") for x in full[t]] == [2, 2]
    assert [x.get("m") for t in ("h1", "rft") for x in part[t]] == [2, 2]
    head = "| seed | B | N | evaluated | bounded of the solved | solved | both |"
    note = "baseline on the rl-test theorems some seed of the rung solved"
    fw = "bounded of the solved, family-wise over 2"
    every = "every rl-test theorem"
    all_fw = ", bounded per theorem, both family-wise over the 2 solved\n"
    without = "without the rl-test theorems a rewarded rollout covered"
    a, b = figures.md(full), figures.md(part)
    assert head not in a
    assert note not in a
    assert fw not in a
    assert (a.count(f"{every}{all_fw}"), a.count(f"{without}{all_fw}")) == (2, 2)
    # both tables of both rows, each heading saying so
    assert b.count(head) == 4
    assert b.count(note) == 2
    assert every not in b
    assert all_fw not in b
    assert (b.count(f"\n{fw}\n"), b.count(f"\n{without}, {fw}\n")) == (2, 2)
    assert f"| 0 | 10000 | {n} | 3 | 1 | 2 | 1 |" in b
    # no ladder point: a fraction of the solved, not of every rl-test theorem
    assert full["ladder"][0]["baseline"] == [n, pytest.approx(1 / 3)]
    assert [x["baseline"] for x in part["ladder"]] == [None] * SEEDS
    assert "n2 baseline reached" in figures.draw(full)[0]
    assert "baseline reached" not in figures.draw(part)[0]


def test_baseline_none_solved(tmp_path: Path):
    # no seed solves an rl-test theorem: both 0 without a baseline, and no keys file
    none = {**RL, "a": ("rl-test", 200, 0), "b": ("rl-test", 200, 0)}
    zero = {k: (s, n, 0) for k, (s, n, _) in RL.items()}
    for s in range(SEEDS):
        write(tmp_path, f"rl-{s}", make(s, [(0, zero), (BUDGET, none)]))
    f = figures.figures(tmp_path)
    bare = {"B": BUDGET, "N": None, "evaluated": 3, "bounded": None, "solved": 0, "both": 0}
    got = {"rows": [{"seed": s, **bare} for s in range(SEEDS)], "found": 0, "fraction": 0.0}
    (x,) = f["h1"]
    assert {k: x[k] for k in ("rows", "found", "fraction")} == got
    assert x["uncovered"] == got
    assert "both bounded and solved: 0 of 3 (0.00)" in figures.md(f)
    out = tmp_path / "keys.json"
    with pytest.raises(ValueError, match="no rl-test theorem solved, h1 is 0 without a baseline"):
        figures.main([str(tmp_path), "--solved=n2", f"--init={INIT}", f"--keys={out}"])
    assert not out.exists()
    # one seed solving one: unmeasured without a baseline
    write(tmp_path / "one", "rl-0", rl())
    for s in (1, 2):
        write(tmp_path / "one", f"rl-{s}", make(s, [(0, zero), (BUDGET, none)]))
    (y,) = figures.figures(tmp_path / "one")["h1"]
    assert (y["found"], [r["both"] for r in y["rows"]]) == (None, [None] * SEEDS)


def test_none_solved_with_baseline(tmp_path: Path):
    # no seed solves an rl-test theorem, a full baseline present: read through it, not as 0
    # without one
    none = {**RL, "a": ("rl-test", 200, 0), "b": ("rl-test", 200, 0)}
    zero = {k: (s, n, 0) for k, (s, n, _) in RL.items()}
    write(tmp_path, "base", base(BUDGET))
    for s in range(SEEDS):
        write(tmp_path, f"rl-{s}", make(s, [(0, zero), (BUDGET, none)]))
    f = figures.figures(tmp_path)
    row = {"B": BUDGET, "N": BUDGET, "evaluated": 3, "bounded": 2, "solved": 0, "both": 0}
    got = {"rows": [{"seed": s, **row} for s in range(SEEDS)], "found": 0, "fraction": 0.0}
    (x,) = f["h1"]
    assert {k: x[k] for k in ("rows", "found", "fraction")} == got
    assert x["uncovered"] == got
    assert "of" not in x
    assert "| 0 | 10000 | 10000 | 3 | 2 | 0 | 0 |" in figures.md(f)


def test_baseline_keys_refused(tmp_path: Path):
    for d, keys, msg in (
        ("short", {"a": 0}, "missing b, extra none"),
        ("more", {"a": 0, "b": 1, "c": 0}, "missing none, extra c"),
        ("both", {"a": 0, "c": 0}, "missing b, extra c"),
    ):
        write(tmp_path / d, "base", listed(keys))
        for s in range(SEEDS):
            write(tmp_path / d, f"rl-{s}", rl(s))
        with pytest.raises(ValueError, match=f"baseline keys other than the rung's solved: {msg}"):
            figures.figures(tmp_path / d)
    # without the rung's keys, then a seed's solved theorem the list leaves out
    with pytest.raises(ValueError, match="a baseline on listed keys, no solved keys of its rung"):
        figures.h1(rl(), listed({"a": 0, "b": 1}))
    with pytest.raises(ValueError, match="not in the baseline: b"):
        figures.h1(rl(), listed({"a": 0}), False, ["a"])
    # n over the theorems sampled
    odd = listed({"a": 0, "b": 1})
    odd["evals"][0]["theorem"]["a"]["n"] = BUDGET - 1
    msg = rf"samples per theorem differ: \[{BUDGET - 1}, {BUDGET}\]"
    with pytest.raises(ValueError, match=msg):
        figures.h1(rl(), odd, False, ["a", "b"])


def test_need():
    # the rule of three at m = 1, family-wise over m above it
    assert figures.need(1, BUDGET) == BUDGET
    assert figures.need(20, BUDGET) == math.ceil(BUDGET * math.log(400) / 3)
    assert figures.need(2, BUDGET) == math.ceil(BUDGET * math.log(40) / 3) > BUDGET
    # none accepted in n samples of each of m bounds each below 3 / b family-wise, n the least
    for m in (1, 2, 20, 200):
        n = figures.need(m, BUDGET)
        x = math.log(m / (1 - contract.CONFIDENCE))
        assert x / n <= contract.RULE_OF_THREE / BUDGET
        assert n == BUDGET or x / (n - 1) > contract.RULE_OF_THREE / BUDGET


def test_baseline_below_need():
    # twenty solved, sampled at the budget: bounded and both not measured, never a measured 0,
    # with the reason, its need and bound recorded
    ks = [f"k{i:02}" for i in range(20)]
    run = make(0, [(BUDGET, dict.fromkeys(ks, ("rl-test", 200, 200)))])
    w = figures.need(20, BUDGET)
    assert w == math.ceil(BUDGET * math.log(400) / 3) > BUDGET
    row = {"seed": 0, "B": BUDGET, "evaluated": 20, "solved": 20, "need": w}
    for n, hit in ((BUDGET, None), (w - 1, None), (w, 20)):
        bound = math.log(20 / (1 - contract.CONFIDENCE)) / n
        short = {} if hit else {"short": f"N {n} below N_m {w} for 20 solved"}
        # listed, or on every rl-test theorem
        every = make(0, [(0, dict.fromkeys(ks, ("rl-test", n, 0)))])
        for b in (listed(dict.fromkeys(ks, 0), n), every):
            got = figures.h1(run, b, False, ks)
            assert got == {**row, "N": n, "bounded": hit, "both": hit, "bound": bound, **short}
    # every seed below: the seeds reached not measured, each cell and the reason printed
    got = figures.h1(run, listed(dict.fromkeys(ks, 0), w - 1), False, ks)
    t = figures.found([{**got, "seed": s} for s in range(3)])
    assert (t["found"], t["fraction"]) == (None, None)
    x = {"rung": "n2", "init": INIT, **t, "seeds": 3, "required": 3, "uncovered": t, "m": 20}
    text = figures.md({"h1": [x], "rft": []})
    assert f"| 0 | {BUDGET} | {w - 1} | 20 | not measured | 20 | not measured |" in text
    assert "seeds with a theorem both bounded and solved: not measured; seeds run 3, the" in text
    assert f"; not measured: seed 0 N {w - 1} below N_m {w} for 20 solved, seed 1 N" in text
    # below the budget still refused
    with pytest.raises(ValueError, match=f"baseline N {BUDGET - 1} below the budget {BUDGET}"):
        figures.h1(run, listed(dict.fromkeys(ks, 0), BUDGET - 1), False, ks)


def test_solved_checks_first(tmp_path: Path):
    # refused before the keys file is written: a seed missing, an unfinished run, an rft rung off
    # its rl rung's seeds, a seed of another config
    other = rl(2)
    other["config"]["learning_rate"] = 1e-4
    every = {f"rl-{s}": rl(s) for s in range(SEEDS)}
    for d, runs, msg in (
        ("seed", {"rl-0": rl(), "rl-1": rl(1)}, r"n2: seeds \[0, 1\], the contract's \[0, 1, 2\]"),
        ("half", {**every, "rl-0": {**rl(), "evals": rl()["evals"][:1]}}, "rl-0: unfinished"),
        ("rft", {**every, "rft-0": rft()}, r"n2: rft seeds \[0\], its rl rung's \[0, 1, 2\]"),
        ("config", {**every, "rl-2": other}, "rl-2: other config than its rung's"),
    ):
        for name, r in runs.items():
            write(tmp_path / d, name, r)
        out = tmp_path / f"{d}.json"
        with pytest.raises(ValueError, match=msg):
            figures.main([str(tmp_path / d), "--solved=n2", f"--init={INIT}", f"--keys={out}"])
        assert not out.exists()


def test_listed_not_in_baseline():
    # a seed's solved theorem the list leaves out, with and without the drop; the listed ones
    # alone read
    for drop in (False, True):
        with pytest.raises(ValueError, match="not in the baseline: b"):
            figures.h1(rl(), listed({"a": 0}), drop, ["a"])
    got = figures.h1(rl(), listed({"a": 0, "b": 1}, figures.need(2, BUDGET)), False, ["a", "b"])
    assert (got["bounded"], got["both"]) == (1, 1)


def test_zero_rule_no_baseline():
    # none solved: both 0 without a baseline, read through one when it is there; solved keys
    # without a baseline not measured
    none = {**RL, "a": ("rl-test", 200, 0), "b": ("rl-test", 200, 0)}
    runs = [make(s, [(0, none), (BUDGET, none)]) for s in range(SEEDS)]
    bare = {"B": BUDGET, "N": None, "evaluated": 3, "bounded": None, "solved": 0}
    for drop in (False, True):
        got = figures.rows([(r, None) for r in runs], [], drop)
        assert got == [{"seed": s, **bare, "both": 0} for s in range(SEEDS)]
    got = figures.rows([(r, base(BUDGET)) for r in runs], [])
    assert [(x["N"], x["bounded"], x["both"]) for x in got] == [(BUDGET, 2, 0)] * SEEDS
    got = figures.rows([(rl(s), None) for s in range(SEEDS)], ["a", "b"])
    assert [x["both"] for x in got] == [None] * SEEDS


def test_chunk_from_config(monkeypatch: pytest.MonkeyPatch):
    b = {**base(BUDGET), "commit": "c" * 40}
    assert CHUNK("HEAD") == b["config"]["eval_chunk"] == 200
    ns: dict[str, Any] = {}
    exec((CONFIGS / "baseline.py").read_text(encoding="utf-8"), ns)
    assert ns["eval_chunk"] == 200
    # read from the file at the commit given, not held nor from the tree
    calls: list[tuple[str, ...]] = []

    def git(*a: str) -> str:
        calls.append(a)
        return "eval_chunk = 7\n"

    monkeypatch.setattr(grpo, "git", git)
    assert CHUNK("c" * 40) == 7
    assert calls == [("show", f"{'c' * 40}:configs/baseline.py")]
    # a baseline's at its own commit
    monkeypatch.setattr(grpo, "chunk", CHUNK)
    calls.clear()
    with pytest.raises(ValueError, match="rl-0: its baseline in chunks of 200, not 7"):
        grpo.draw_ok("rl-0", b, rl())
    assert calls == [("show", f"{'c' * 40}:configs/baseline.py")]


def test_keys_per_start(tmp_path: Path):
    # one chain's start: its rung of seed 1 alone, the seeds given; none solved, no file
    write(tmp_path / "one", "rl-1", rl(1))
    out = tmp_path / "keys.json"
    with pytest.raises(ValueError, match=re.escape("n2: seeds [1], the contract's [0, 1, 2]")):
        figures.keys(tmp_path / "one", "n2", INIT, out)
    assert not out.exists()
    got = figures.keys(tmp_path / "one", "n2", INIT, out, (1,))
    assert got == grpo.solved_keys(tmp_path / "one", "n2", INIT, [1])
    assert got is not None
    assert got["keys"] == ["a", "b"]
    assert out.read_bytes() == (json.dumps(got, indent=2) + "\n").encode()
    none = {**RL, "a": ("rl-test", 200, 0), "b": ("rl-test", 200, 0)}
    zero = {k: (s, n, 0) for k, (s, n, _) in RL.items()}
    write(tmp_path / "none", "rl-1", make(1, [(0, zero), (BUDGET, none)]))
    other = tmp_path / "other.json"
    assert figures.keys(tmp_path / "none", "n2", INIT, other, (1,)) is None
    assert not other.exists()
    with pytest.raises(ValueError, match="no rl-test theorem solved, h1 is 0 without a baseline"):
        grpo.solved_keys(tmp_path / "none", "n2", INIT, (1,))
