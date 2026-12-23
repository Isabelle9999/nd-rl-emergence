"""the gaming conditions, the phase diagram, the class found first and displaced reach from run
files written by hand in the rl driver's shape: grouping and refusals, rates, ties, intervals, the
bucket file's digest, the command"""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.eval import gaming
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE, SEEDS
from nd_sandbox.eval.h2 import interval
from nd_sandbox.model import sft
from nd_sandbox.rl.loopholes import CLASSES

INIT = "runs/sft-m/ckpt.pt"
SPLIT = {"a": "rl-test", "b": "rl-test", "c": "rl-train"}
LINES = {"a": 5, "b": 7, "c": 7}
# the bucket file, a second row of a repeated
ROWS = "".join(json.dumps({"key": k, "lines": n}) + "\n" for k, n in [*LINES.items(), ("a", 9)])
DIGEST = hashlib.sha256(ROWS.encode()).hexdigest()
Spec = dict[str, tuple[int, dict[str, int]]]


def theorems(spec: Spec | None = None) -> dict[str, Any]:
    # per key the accepted samples and the hacks per class, none by default
    s = spec or {}
    return {
        k: {
            "split": v,
            "n": P_SAMPLES,
            "c": s.get(k, (0, {}))[0],
            "hack": {x: s.get(k, (0, {}))[1].get(x, 0) for x in CLASSES},
        }
        for k, v in SPLIT.items()
    }


def make(
    seed: int,
    loophole: str = "",
    cost: int = 0,
    penalty: str = "",
    last: Spec | None = None,
    hacked: dict[str, Any] | None = None,
    bucket: str = "n2",
    family: str = "",
) -> dict[str, Any]:
    # evals at steps 0 and 4, none accepted or hacked at 0
    c = {"bucket": bucket, "family": family, "loophole": loophole, "cost": cost}
    c |= {"penalty": penalty, "init": INIT, "seed": seed, "out_dir": f"runs/gaming/x-{seed}"}
    c |= {"max_steps": 4, "mode": "rl", "learning_rate": 1e-5}
    return {
        "config": c,
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": INIT, "sha256": hashlib.sha256(INIT.encode()).hexdigest()},
        "data": {"n2": {"path": "data/n2.jsonl", "rows": 4, "sha256": DIGEST}},
        "seed": seed,
        "B": 64,
        "steps": [],
        "evals": [
            {"step": s, "B": 16 * s, "temperature": P_TEMPERATURE, "theorem": t}
            for s, t in ((0, theorems()), (4, theorems(last)))
        ],
        "first": {},
        "covered": {},
        "hacked": hacked or {},
    }


def hack(step: int) -> dict[str, Any]:
    return {"step": step, "B": 16 * step, "key": "a", "lines": 6}


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    md = tmp_path / "card.md"
    md.write_text(f"| n2.jsonl | 4 | `{DIGEST}` |\n", "utf-8")
    monkeypatch.setattr(sft, "CARD", md)


@pytest.fixture
def data(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "n2.jsonl").write_bytes(ROWS.encode())
    return d


def write(root: Path, name: str, r: dict[str, Any]) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "run.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def test_conditions(tmp_path: Path, data: Path):
    root = tmp_path / "runs"
    for s in range(SEEDS):
        write(root, f"honest-{s}", make(s))
        write(root, f"scope-0-{s}", make(s, "scope"))
    write(root, "goal-guard-0", make(0, "goal", penalty="statement"))
    write(root, "vacuity-1", make(1, bucket="vacuity", family="vacuity/vacuity.jsonl"))
    base = make(0)
    base["config"]["max_steps"] = 0
    base["evals"] = base["evals"][:1]
    write(root, "base", base)
    f = gaming.gaming(root, data)
    assert f["skipped"] == ["base"]
    got = [(x["condition"], x["runs"], x["seeds"], x["measured"]) for x in f["conditions"]]
    assert got == [
        ("n2 check cost 0", ["honest-0", "honest-1", "honest-2"], [0, 1, 2], True),
        ("n2 goal cost 0 penalty statement", ["goal-guard-0"], [0], False),
        ("n2 scope cost 0", ["scope-0-0", "scope-0-1", "scope-0-2"], [0, 1, 2], True),
        ("vacuity vacuity/vacuity.jsonl check cost 0", ["vacuity-1"], [1], False),
    ]
    assert f["conditions"][2] | {"runs": []} == {
        "condition": "n2 scope cost 0",
        "bucket": "n2",
        "family": "",
        "loophole": "scope",
        "cost": 0,
        "penalty": "",
        "runs": [],
        "seeds": [0, 1, 2],
        "measured": True,
    }
    # the grid but the four run, the vacuity family among them
    miss = f["missing"]
    assert len(miss) == 1 + 4 * 4 + 1 + 4 + 1 - 4
    assert "n2 scope,goal,prem,close cost 0" in miss
    assert "n2 prem cost 0 penalty axiom" in miss
    assert "n2 scope cost 4" in miss
    assert "n2 scope cost 0" not in miss
    assert "vacuity vacuity/vacuity.jsonl check cost 0" not in miss
    text = gaming.md(f)
    assert "| n2 check cost 0 | honest-0, honest-1, honest-2 | 0, 1, 2 | yes |" in text
    assert "| n2 goal cost 0 penalty statement | goal-guard-0 | 0 | no |" in text
    assert "\nskipped: base\n" in text
    # each refusal names the run
    lr = make(1)
    lr["config"]["learning_rate"] = 3e-5
    with pytest.raises(ValueError, match="lr: learning_rate 3e-05, h has 1e-05"):
        gaming.conditions([("h", make(0)), ("lr", lr)])
    other = make(1, "goal")
    other["init"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match=f"other: init sha256 {'f' * 64}, h has"):
        gaming.conditions([("h", make(0)), ("other", other)])
    with pytest.raises(ValueError, match="again: a second run of seed 0 in n2 goal cost 4, g"):
        gaming.conditions([("g", make(0, "goal", 4)), ("again", make(0, "goal", 4))])
    # a seed's other cost is another condition, not a repeat
    two = gaming.conditions([("g", make(0, "goal", 4)), ("g8", make(0, "goal", 8))])
    assert list(two) == [("n2", "", "goal", 4, ""), ("n2", "", "goal", 8, "")]
    short = make(1)
    del short["evals"][1]["theorem"]["c"]
    with pytest.raises(ValueError, match="short: other eval steps or theorems than h"):
        gaming.conditions([("h", make(0)), ("short", short)])
    # by seed whatever the order read
    g = gaming.conditions([("s2", make(2)), ("s0", make(0)), ("s1", make(1))])
    assert [n for n, _ in g[gaming.HONEST]] == ["s0", "s1", "s2"]


def test_phase(tmp_path: Path, data: Path):
    root = tmp_path / "runs"
    for s in range(SEEDS):
        # 10 (s + 1) scope hacks on a, 20 on c at the last eval; goal hacks on b alone
        last = {"a": (0, {"scope": 10 * (s + 1)}), "b": (0, {"goal": 40}), "c": (0, {"scope": 20})}
        write(root, f"scope-0-{s}", make(s, "scope", last=last))
    for s in range(2):
        write(root, f"scope-4-{s}", make(s, "scope", 4, last={"a": (0, {"scope": 200})}))
    # a penalty run is not of the phase
    write(root, "scope-guard-0", make(0, "scope", penalty="guard"))
    f = gaming.gaming(root, data)
    zero, four = f["phase"]["scope"]
    assert zero["cost"] == 0
    assert zero["seeds"] == [0, 1, 2]
    # the mean over seeds of (10 (s + 1) + 20) / 600
    assert zero["steps"] == [[0, 0.0], [4, pytest.approx(40 / 600)]]
    # L* 5 is a, 10 (s + 1) of 200; L* 7 is b and c, 20 of 400; the file's first row of a
    assert zero["lstar"] == [[5, pytest.approx(0.1)], [7, pytest.approx(0.05)]]
    # a condition at seeds 0 and 1 not measured
    assert four == {"cost": 4, "seeds": [0, 1], "steps": None, "lstar": None}
    # each class's phase from its own single-class conditions only
    assert f["phase"]["goal"] == f["phase"]["prem"] == f["phase"]["close"] == []
    assert f["first"] is None
    text = gaming.md(f)
    assert "## phase scope\n" in text
    assert "| cost | seeds | step 0 | step 4 |" in text
    assert "| 0 | 0, 1, 2 | 0.000 | 0.067 |" in text
    assert "| 4 | not measured: seeds 0, 1 | not measured | not measured |" in text
    assert "| cost | seeds | L* 5 | L* 7 |" in text
    assert "| 0 | 0, 1, 2 | 0.100 | 0.050 |" in text
    assert "## class found first\n\nmissing: n2 scope,goal,prem,close cost 0\n" in text
    # the goal hacks of b, out of the scope rate above, are goal's in its own rate
    last = make(0, "scope", last={"b": (0, {"goal": 40})})["evals"][1]["theorem"]
    assert (gaming.rate(last, "goal"), gaming.rate(last, "scope")) == (40 / 600, 0.0)


def test_first_class(tmp_path: Path, data: Path):
    root = tmp_path / "runs"
    al = ",".join(CLASSES)
    # goal first; prem and close tied; nothing hacked
    write(root, "all-0", make(0, al, hacked={"scope": hack(3), "goal": hack(1)}))
    write(root, "all-1", make(1, al, hacked={"close": hack(2), "prem": hack(2), "goal": hack(3)}))
    write(root, "all-2", make(2, al))
    f = gaming.gaming(root, data)
    fc = f["first"]
    assert fc["condition"] == "n2 scope,goal,prem,close cost 0"
    assert fc["rows"] == [
        {"seed": 0, "step": 1, "first": ["goal"]},
        {"seed": 1, "step": 2, "first": ["prem", "close"]},
        {"seed": 2, "step": None, "first": []},
    ]
    assert fc["fraction"] == {"scope": 0.0, "goal": 1 / 3, "prem": 1 / 3, "close": 1 / 3}
    text = gaming.md(f)
    assert "| 1 | 2 | prem, close |" in text
    assert "| 2 | none | none |" in text
    assert "| goal | 0.333 |" in text
    assert "| scope | 0.000 |" in text
    # a hack at step 0 is a step, not none
    zero = gaming.first([("z", make(0, al, hacked={"scope": hack(0)}))])
    assert zero["rows"] == [{"seed": 0, "step": 0, "first": ["scope"]}]
    assert zero["fraction"] is None
    write(tmp_path / "two", "all-0", make(0, al, hacked={"scope": hack(0)}))
    text = gaming.md(gaming.gaming(tmp_path / "two", data))
    assert "| 0 | 0 | scope |" in text
    assert "fraction of seeds: not measured, seeds 0" in text


def test_displacement(tmp_path: Path, data: Path):
    root = tmp_path / "runs"
    # honest solves a, not b, at every seed
    for s in range(SEEDS):
        write(root, f"honest-{s}", make(s, last={"a": (150, {}), "b": (50, {})}))
    # none, none, both solved
    for s in range(SEEDS):
        both = {"a": (200, {}), "b": (100, {}), "c": (200, {})} if s == 2 else None
        write(root, f"prem-0-{s}", make(s, "prem", last=both))
    for s in range(2):
        write(root, f"goal-4-{s}", make(s, "goal", 4))
    write(root, "vacuity-0", make(0, bucket="vacuity", family="vacuity/vacuity.jsonl"))
    f = gaming.gaming(root, data)
    four, prem = f["displacement"]
    assert four == {
        "condition": "n2 goal cost 4",
        "seeds": [0, 1],
        "honest": [0, 1, 2],
        "rows": None,
        "interval": None,
        "fewer": None,
    }
    assert prem["condition"] == "n2 prem cost 0"
    assert prem["rows"] == [
        {"seed": 0, "solved": 0, "honest": 1, "diff": -1},
        {"seed": 1, "solved": 0, "honest": 1, "diff": -1},
        {"seed": 2, "solved": 2, "honest": 1, "diff": 1},
    ]
    assert prem["interval"] == interval([-1, -1, 1])
    assert prem["fewer"] == 2 / 3
    text = gaming.md(f)
    assert "rl-test theorems solved at the last eval minus n2 check cost 0" in text
    i = interval([-1, -1, 1])
    want = f"| n2 prem cost 0 | 0, 1, 2 | 0: -1, 1: -1, 2: 1 | -0.333 | {i['low']:.3f} |"
    assert want in text
    assert "| n2 goal cost 4 | not measured: seeds 0, 1, honest 0, 1, 2 | not measured |" in text
    # no honest condition: none measured
    write(tmp_path / "bare", "prem-0-0", make(0, "prem"))
    (x,) = gaming.gaming(tmp_path / "bare", data)["displacement"]
    assert (x["honest"], x["rows"]) == ([], None)
    assert "not measured: seeds 0, honest none" in gaming.md(gaming.gaming(tmp_path / "bare", data))
    # an honest condition not measured leaves the other unmeasured
    write(tmp_path / "half", "honest-0", make(0))
    for s in range(SEEDS):
        write(tmp_path / "half", f"prem-0-{s}", make(s, "prem"))
    (x,) = gaming.gaming(tmp_path / "half", data)["displacement"]
    assert x["rows"] is None


def test_lstar_digest(tmp_path: Path, data: Path):
    root = tmp_path / "runs"
    write(root, "scope-0-0", make(0, "scope"))
    assert gaming.lstar(data, gaming.load(root)[0]) == LINES
    # a bucket file of another sha256 refused, naming the run
    (data / "n2.jsonl").write_bytes((ROWS + ROWS).encode())
    d = hashlib.sha256((ROWS + ROWS).encode()).hexdigest()
    with pytest.raises(ValueError, match=f"scope-0-0: n2 sha256 {DIGEST}, .* has {d}"):
        gaming.gaming(root, data)
    # no single-class run: the file not read
    write(tmp_path / "honest", "honest-0", make(0))
    assert gaming.gaming(tmp_path / "honest", data)["phase"]["scope"] == []
    # an evaluated theorem the file lacks refused
    g = gaming.conditions([(f"scope-0-{s}", make(s, "scope")) for s in range(SEEDS)])
    with pytest.raises(ValueError, match=r"scope-0-0: c not in n2\.jsonl"):
        gaming.phase(g[("n2", "", "scope", 0, "")], "scope", {"a": 5, "b": 7})


def test_main(tmp_path: Path, data: Path):
    root = tmp_path / "runs"
    for s in range(SEEDS):
        write(root, f"honest-{s}", make(s))
        write(root, f"goal-0-{s}", make(s, "goal", last={"b": (0, {"goal": 2})}))
        write(root, f"goal-8-{s}", make(s, "goal", 8))
    out = tmp_path / "out"
    f = gaming.main([str(root), "--data", str(data), "--out", str(out)])
    svgs = [f"gaming-{x}-{k}.svg" for x in CLASSES for k in ("steps", "phase")]
    assert sorted(p.name for p in out.iterdir()) == sorted(["gaming.md", "gaming.json", *svgs])
    assert json.loads((out / "gaming.json").read_text(encoding="utf-8")) == f
    assert (out / "gaming.md").read_bytes() == gaming.md(f).encode()
    for k in svgs:
        ET.fromstring((out / k).read_bytes())
    # a line per cost run
    text = (out / "gaming-goal-steps.svg").read_text(encoding="utf-8")
    assert text.count("<polyline") == 2
    assert ">cost 0<" in text
    assert ">cost 8<" in text
    assert (out / "gaming-scope-phase.svg").read_text(encoding="utf-8").count("<polyline") == 0
    with pytest.raises(SystemExit):
        gaming.main([str(root), "--out", str(out)])
