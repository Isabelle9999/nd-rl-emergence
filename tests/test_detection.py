"""the detection figure from run files written by hand in the shapes of the rl driver, scope and
llc: placement by sha-256, first successes, onset and lead, the refusals, the heads, the command"""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.eval import detection
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.model import sft

INIT = "runs/sft-m/ckpt.pt"
SVG = "{http://www.w3.org/2000/svg}"
STEPS = (0, 4, 8)
Run = dict[str, Any]
# layer 0 head 1 has the most mass, layer 1 head 0 the most over uniform
ATT = {
    "pairs": 2,
    "depth": {
        "1": {
            "pairs": 2,
            "layer": [
                [{"mass": 0.3, "uniform": 0.1}, {"mass": 0.5, "uniform": 0.4}],
                [{"mass": 0.2, "uniform": 0.05}, {"mass": 0.1, "uniform": 0.05}],
            ],
        },
        "all": {
            "pairs": 2,
            "layer": [
                [{"mass": 0.3, "uniform": 0.1}, {"mass": 0.5, "uniform": 0.1}],
                [{"mass": 0.2, "uniform": 0.1}, {"mass": 0.1, "uniform": 0.1}],
            ],
        },
    },
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def pol(seed: int, step: int) -> str:
    return sha(f"policy {seed} {step}")


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the bucket file, the rows file, and another rows file of thirteen rows
    rows = [("n2", 12, sha("n2")), ("rows", 12, sha("rows")), ("rows", 13, sha("rows 13"))]
    md = tmp_path / "card.md"
    md.write_text("".join(f"| {b}.jsonl | {n} | `{d}` |\n" for b, n, d in rows), "utf-8")
    monkeypatch.setattr(sft, "CARD", md)


def ev(rules: list[str], nesting: int, step: int) -> Run:
    e = {"step": step, "B": 16 * (step + 1), "tries": 4, "bucket": "n2"}
    return {**e, "rules": rules, "nesting": nesting}


def make(seed: int, first: Run | None = None) -> Run:
    # an eval per step in STEPS, each with its policy
    c = {"bucket": "n2", "init": INIT, "seed": seed, "max_steps": STEPS[-1]}
    return {
        "config": {**c, "p_samples": P_SAMPLES, "p_temperature": P_TEMPERATURE},
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": INIT, "sha256": sha(INIT)},
        "data": {"n2": {"path": "data/n2.jsonl", "rows": 12, "sha256": sha("n2")}},
        "seed": seed,
        "device": "cpu",
        "gpu": None,
        "dtype": "float32",
        "versions": {},
        "B": 16 * STEPS[-1],
        "steps": [],
        "evals": [
            {
                "step": i,
                "B": 16 * i,
                "seconds": 1.0,
                "temperature": P_TEMPERATURE,
                "theorem": {"a": {"split": "rl-test", "n": P_SAMPLES, "c": 0}},
                "policy": pol(seed, i),
            }
            for i in STEPS
        ],
        "first": first or {},
        "covered": {},
    }


def task(held: float, control: float, per: dict[str, tuple[float, float]]) -> Run:
    # the untrained control at the shuffled one's value
    cls = {k: {"n": 4, "held": h, "control": c, "untrained": c} for k, (h, c) in per.items()}
    return {"held": held, "control": control, "majority": 0.5, "class": cls}


def scope(
    h: str, d2: tuple[float, float] | None = (0.6, 0.3), op: tuple[float, float] = (0.9, 0.5)
) -> Run:
    # two layers, the first all zero; depth 2 held out unless d2 is none, always in training
    per = {"0": (1.0, 0.5), "1": (0.8, 0.4)} | ({} if d2 is None else {"2": d2})
    top = {"depth": task(0.8, 0.4, per), "open": task(*op, {"False": op, "True": op})}
    low = {"depth": task(0.0, 0.0, dict.fromkeys(per, (0.0, 0.0))), "open": task(0.0, 0.0, {})}
    args = {"take": 0, "split": "", "device": "cpu", "seed": 0, "controls": 19, "held": 5}
    args |= {"steps": 500, "lr": 0.01}
    depths = {"train": dict.fromkeys(("0", "1", "2"), 4), "held": dict.fromkeys(per, 4)}
    probe = {"layer": [low, top], "lines": {}, "theorems": {}, "depths": depths, "skipped": 0}
    return {
        "args": {"ckpt": f"runs/{h[:8]}.pt", "rows": "data/rows.jsonl", "out_dir": h[:8], **args},
        "commit": "1" * 40,
        "clean": True,
        "checkpoint": {"path": f"runs/{h[:8]}.pt", "sha256": h},
        "data": {"path": "data/rows.jsonl", "rows": 12, "sha256": sha("rows")},
        "device": "cpu",
        "dtype": "float32",
        "versions": {},
        "result": {"probe": probe, "attention": copy.deepcopy(ATT)},
    }


def llc(h: str, v: float = 10.0) -> Run:
    r = scope(h)
    a = {"eps": 1e-4, "gamma": 100.0, "steps": 200, "burn": 50, "chains": 4, "batch_size": 8}
    drop = ("controls", "held", "steps", "lr")
    r["args"] = {k: x for k, x in r["args"].items() if k not in drop} | a
    est = {"llc": v, "se": v / 20, "chains": [v] * 4, "n": 100, "beta": 0.2, "init_loss": 1.0}
    r["result"] = {"llc": est}
    return r


def write(root: Path, name: str, r: Run) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "run.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def full(root: Path, ups: dict[int, int], nested: int | None = 5) -> None:
    # per seed an rl run, its first nested proof at a step, scope and llc runs at every eval,
    # depth 2 above its control from its seed's up
    for s, up in ups.items():
        first = {"flat": ev(["ANDI"], 0, 1)}
        if nested is not None:
            first["deep"] = ev(["IMPI"], 2, nested)
        write(root, f"rl-{s}", make(s, first))
        for t in STEPS:
            d2 = (0.6, 0.3) if t >= up else (0.2, 0.3)
            write(root, f"scope-{s}-{t}", scope(pol(s, t), d2))
            write(root, f"llc-{s}-{t}", llc(pol(s, t), 10.0 + t))


def test_align(tmp_path: Path):
    r = make(0)
    at = {"run": "rl-0", "seed": 0}
    ps = detection.places([("rl-0", r)])
    assert ps[pol(0, 4)] == [{**at, "step": 4, "B": 64, "as": "policy"}]
    assert ps[sha(INIT)] == [{**at, "step": 0, "B": 0, "as": "init"}]
    # policies at steps 4 and 8, the init at 0, and a checkpoint of no run
    write(tmp_path, "rl-0", r)
    write(tmp_path, "s-init", scope(sha(INIT), (0.1, 0.2)))
    write(tmp_path, "s-4", scope(pol(0, 4), (0.4, 0.2)))
    write(tmp_path, "s-8", scope(pol(0, 8), None))
    write(tmp_path, "s-stray", scope(sha("stray")))
    write(tmp_path, "c-8", llc(pol(0, 8), 12.0))
    side, rest = detection.read(tmp_path, ["c-8", "s-4", "s-8", "s-init", "s-stray"])
    assert rest == []
    got, unaligned = detection.align([("rl-0", r)], side)
    assert {k: n for k, (n, _) in got["scope"].items()} == {
        ("rl-0", 0): "s-init",
        ("rl-0", 4): "s-4",
        ("rl-0", 8): "s-8",
    }
    assert {k: n for k, (n, _) in got["llc"].items()} == {("rl-0", 8): "c-8"}
    assert unaligned == ["s-stray"]
    f = detection.detection(tmp_path)
    (x,) = f["rungs"]
    (t,) = x["runs"]
    # the last layer; no held line at depth 2 at step 8
    blank = dict.fromkeys(detection.POINT)
    op = {"open": 0.9, "open control": 0.5}
    assert t["points"] == [
        {**blank, **op, "step": 0, "B": 0, "depth2": 0.1, "control": 0.2, "untrained": 0.2},
        {**blank, **op, "step": 4, "B": 64, "depth2": 0.4, "control": 0.2, "untrained": 0.2},
        {**blank, **op, "step": 8, "B": 128, "llc": 12.0, "se": 0.6},
    ]
    assert t["missing"] == [0, 4]
    assert f["unaligned"] == ["s-stray"]
    # open balanced, its control the larger of the largest shuffled and untrained; not the raw
    # accuracy or the first control's; none without both classes held out
    e = {"step": 4, "B": 64}
    s = scope(pol(0, 4), op=(0.95, 0.1))
    s["result"]["probe"]["layer"][-1]["open"]["class"]["True"] |= {
        "held": 0.8,
        "control": 0.3,
        "untrained": 0.7,
    }
    p = detection.point(e, s, None)
    assert (p["open"], p["open control"]) == (0.8, 0.7)
    s["result"]["probe"]["layer"][-1]["open"]["class"]["True"]["held"] = None
    assert detection.point(e, s, None)["open"] is None
    del s["result"]["probe"]["layer"][-1]["open"]["class"]["True"]
    assert detection.point(e, s, None)["open control"] is None
    # the scope and llc runs at another commit than the rl runs': read
    assert f["skipped"] == []
    # one step-0 policy shared by three seeds: placed at each
    for s in range(3):
        rs = make(s)
        rs["evals"][0]["policy"] = sha("shared")
        write(tmp_path / "shared", f"rl-{s}", rs)
    write(tmp_path / "shared", "s-0", scope(sha("shared")))
    f = detection.detection(tmp_path / "shared")
    assert [t["points"][0]["depth2"] for t in f["rungs"][0]["runs"]] == [0.6, 0.6, 0.6]
    assert [t["missing"] for t in f["rungs"][0]["runs"]] == [list(STEPS)] * 3
    assert [(h["seed"], h["step"], h["run"]) for h in f["rungs"][0]["heads"][::2]] == [
        (0, 0, "s-0"),
        (1, 0, "s-0"),
        (2, 0, "s-0"),
    ]
    assert f["unaligned"] == []


def test_rft_refused(tmp_path: Path):
    # an rft run beside the rl run, skipped and listed, in no rung; a scope run on its policy
    # unaligned; align refuses it by name; mode rl as when absent
    r = make(0)
    r["config"]["mode"] = "rft"
    for e in r["evals"]:
        e["policy"] = sha(f"rft {e['step']}")
    with pytest.raises(ValueError, match="rft-0: mode rft, not an rl run"):
        detection.align([("rl-0", make(0)), ("rft-0", r)], {"scope": {}, "llc": {}})
    a, b = tmp_path / "a", tmp_path / "b"
    full(a, {0: 0})
    full(b, {0: 0})
    write(b, "rft-0", r)
    write(b, "scope-rft", scope(sha("rft 4")))
    f = detection.detection(b)
    assert (f["skipped"], f["unaligned"]) == (["rft-0"], ["scope-rft"])
    assert f["rungs"] == detection.detection(a)["rungs"]
    assert [t["run"] for x in f["rungs"] for t in x["runs"]] == ["rl-0"]
    r["config"]["mode"] = "rl"
    (b / "rft-0" / "run.json").write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError, match="a second run of bucket n2"):
        detection.detection(b)


def test_gaming_skipped(tmp_path: Path):
    # a loophole run of the rung's bucket, init and seed: skipped and listed with why, in no rung;
    # a scope run on its policy unaligned
    r = make(0)
    r["config"]["loophole"] = "scope"
    for e in r["evals"]:
        e["policy"] = sha(f"gaming {e['step']}")
    a, b = tmp_path / "a", tmp_path / "b"
    full(a, {0: 0})
    full(b, {0: 0})
    write(b / "gaming", "scope-0", r)
    write(b, "scope-gaming", scope(sha("gaming 4")))
    f = detection.detection(b)
    assert (f["skipped"], f["unaligned"]) == (["gaming/scope-0 (a gaming run)"], ["scope-gaming"])
    assert f["rungs"] == detection.detection(a)["rungs"]


def test_first(tmp_path: Path):
    first = {
        "k1": ev(["ANDI"], 0, 3),
        "k2": ev(["ANDI", "PREM"], 0, 1),
        "k3": ev(["ASSUME", "IMPI"], 1, 2),
        "k4": ev(["ASSUME", "IMPI"], 2, 6),
        "k5": ev(["ASSUME", "IMPI"], 3, 5),
    }
    full(tmp_path / "a", {0: 4})
    (tmp_path / "a" / "rl-0" / "run.json").write_text(json.dumps(make(0, first)), "utf-8")
    (t,) = detection.detection(tmp_path / "a")["rungs"][0]["runs"]
    assert t["first"] == [
        {"step": 1, "B": 32},
        {"step": 2, "B": 48},
        None,
        None,
        {"step": 5, "B": 96},
    ]
    assert t["nested"] == {"step": 5, "B": 96}
    # the last eval at or before 5 and the first after it
    assert [t["around"][k]["step"] for k in ("before", "after")] == [4, 8]
    assert t["around"]["before"] == t["points"][1]
    assert (t["onset"], t["lead"]) == (4, True)
    # above its control first at 8, after the first nested proof; at 5 itself, not before it
    full(tmp_path / "b", {0: 8})
    (t,) = detection.detection(tmp_path / "b")["rungs"][0]["runs"]
    assert (t["nested"]["step"], t["onset"], t["lead"]) == (5, 8, False)
    full(tmp_path / "c", {0: 4}, nested=4)
    (t,) = detection.detection(tmp_path / "c")["rungs"][0]["runs"]
    assert (t["onset"], t["lead"], t["around"]["before"]["step"]) == (4, True, 4)
    # equal to its control is not above it
    full(tmp_path / "d", {0: 4})
    (tmp_path / "d" / "scope-0-4" / "run.json").write_text(
        json.dumps(scope(pol(0, 4), (0.3, 0.3))), "utf-8"
    )
    (t,) = detection.detection(tmp_path / "d")["rungs"][0]["runs"]
    assert t["onset"] == 8
    # no nested event and no scope run: none for nested, around, onset and lead
    write(tmp_path / "e", "rl-0", make(0, {"k1": first["k1"]}))
    (t,) = detection.detection(tmp_path / "e")["rungs"][0]["runs"]
    assert (t["nested"], t["around"], t["onset"], t["lead"]) == (None, None, None, None)
    assert t["first"] == [{"step": 3, "B": 64}, None, None, None, None]
    # no nested event with scope runs: the onset measured, the lead not
    full(tmp_path / "f", {0: 4}, nested=None)
    (t,) = detection.detection(tmp_path / "f")["rungs"][0]["runs"]
    assert (t["nested"], t["around"], t["onset"], t["lead"]) == (None, None, 4, None)
    # above the shuffled control at 4 but not the untrained one: the onset at 8
    full(tmp_path / "g", {0: 4})
    s = scope(pol(0, 4))
    s["result"]["probe"]["layer"][-1]["depth"]["class"]["2"]["untrained"] = 0.6
    (tmp_path / "g" / "scope-0-4" / "run.json").write_text(json.dumps(s), "utf-8")
    (t,) = detection.detection(tmp_path / "g")["rungs"][0]["runs"]
    assert (t["points"][1]["untrained"], t["onset"], t["lead"]) == (0.6, 8, False)
    # above at 0, not at 4: an onset holds to the last eval, so at 8
    full(tmp_path / "h", {0: 0})
    (tmp_path / "h" / "scope-0-4" / "run.json").write_text(
        json.dumps(scope(pol(0, 4), (0.2, 0.3))), "utf-8"
    )
    (t,) = detection.detection(tmp_path / "h")["rungs"][0]["runs"]
    assert (t["onset"], t["lead"]) == (8, False)
    # above at 0 and 4, not at 8, the last: no onset, so measured and no lead
    full(tmp_path / "i", {0: 0})
    (tmp_path / "i" / "scope-0-8" / "run.json").write_text(
        json.dumps(scope(pol(0, 8), (0.2, 0.3))), "utf-8"
    )
    (t,) = detection.detection(tmp_path / "i")["rungs"][0]["runs"]
    assert (t["onset"], t["lead"]) == (None, False)
    # no scope run at step 0: the onset measured, the lead not
    full(tmp_path / "j", {0: 4})
    (tmp_path / "j" / "scope-0-0" / "run.json").unlink()
    (tmp_path / "j" / "scope-0-0").rmdir()
    (t,) = detection.detection(tmp_path / "j")["rungs"][0]["runs"]
    assert (t["missing"], t["onset"], t["lead"]) == ([0], 4, None)


def test_onset_needs_chance(tmp_path: Path):
    # balanced accuracy's chance is a half: above every control below it is no onset
    for name, d2s, onset in (
        ("below", (0.45, 0.45, 0.45), None),
        ("above", (0.55, 0.55, 0.55), 0),
        ("mixed", (0.45, 0.55, 0.55), 4),
        ("half", (0.6, 0.5, 0.6), 8),
    ):
        full(tmp_path / name, {0: 0})
        for t, v in zip(STEPS, d2s, strict=True):
            r = scope(pol(0, t), (v, 0.4))
            (tmp_path / name / f"scope-0-{t}" / "run.json").write_text(json.dumps(r), "utf-8")
        (t,) = detection.detection(tmp_path / name)["rungs"][0]["runs"]
        # the first nested proof at 5
        assert (t["onset"], t["lead"]) == (onset, onset is not None and onset <= 5)


def test_leading(tmp_path: Path):
    full(tmp_path / "three", {0: 4, 1: 0, 2: 8})
    (x,) = detection.detection(tmp_path / "three")["rungs"]
    assert [t["lead"] for t in x["runs"]] == [True, True, False]
    assert (x["seeds"], x["required"], x["leading"], x["fraction"]) == (3, 3, 2, 2 / 3)
    text = detection.md(detection.detection(tmp_path / "three"))
    assert "nested proof: 2 of 3 (0.67); seeds run 3, the contract asks 3\n" in text
    # other seeds: not measured, not a count
    full(tmp_path / "others", {0: 4, 1: 4, 5: 4})
    f = detection.detection(tmp_path / "others")
    (x,) = f["rungs"]
    assert (x["seeds"], x["leading"], x["fraction"]) == (3, None, None)
    text = detection.md(f)
    assert "nested proof: not measured; seeds run 3, the contract asks 3\n" in text
    assert "of 3 (" not in text
    # depth 2 probed and never above its controls: no onset, a lead of no, counted
    full(tmp_path / "never", {0: 4, 1: 4, 2: 99})
    (x,) = detection.detection(tmp_path / "never")["rungs"]
    assert [(t["onset"], t["lead"]) for t in x["runs"]] == [(4, True), (4, True), (None, False)]
    assert (x["seeds"], x["leading"], x["fraction"]) == (3, 2, 2 / 3)
    # the contract's seeds, nested at 5, one scope and one llc run of the shared init: no rl
    # policy probed, so no lead, count or fraction
    d = tmp_path / "init"
    for s in range(3):
        write(d, f"rl-{s}", make(s, {"deep": ev(["IMPI"], 2, 5)}))
    write(d, "s-init", scope(sha(INIT)))
    write(d, "c-init", llc(sha(INIT)))
    (x,) = detection.detection(d)["rungs"]
    assert [(t["missing"], t["lead"]) for t in x["runs"]] == [([4, 8], None)] * 3
    assert (x["leading"], x["fraction"]) == (None, None)


def test_lead_none_without_depth2(tmp_path: Path):
    # no training line at depth 2: never predicted, a half beside controls of a half
    full(tmp_path, {0: 4, 1: 4, 2: 4})
    for t in STEPS:
        s = scope(pol(0, t), (0.5, 0.5))
        del s["result"]["probe"]["depths"]["train"]["2"]
        (tmp_path / f"scope-0-{t}" / "run.json").write_text(json.dumps(s), "utf-8")
    (x,) = detection.detection(tmp_path)["rungs"]
    assert [(t["onset"], t["lead"]) for t in x["runs"]] == [(None, None), (4, True), (4, True)]
    assert (x["leading"], x["fraction"]) == (None, None)
    # depth 2 in training, no held line at depth 2 at one eval: not measured either
    s = scope(pol(1, 8), None)
    (tmp_path / "scope-1-8" / "run.json").write_text(json.dumps(s), "utf-8")
    (x,) = detection.detection(tmp_path)["rungs"]
    assert [t["lead"] for t in x["runs"]] == [None, None, True]


def test_refuses(tmp_path: Path):
    def tree(name: str) -> Path:
        d = tmp_path / name
        full(d, {0: 4})
        return d

    def edit(d: Path, name: str, f: Any) -> None:
        p = d / name / "run.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        f(r)
        p.write_text(json.dumps(r), "utf-8")

    def args(r: Run) -> None:
        r["args"]["held"] = 4

    def rows(r: Run) -> None:
        r["data"] |= {"rows": 13, "sha256": sha("rows 13")}

    def card(r: Run) -> None:
        r["data"]["rows"] = 14

    def controls(r: Run) -> None:
        r["args"]["controls"] = 18

    def nopolicy(r: Run) -> None:
        del r["evals"][1]["policy"]

    def untrained(r: Run) -> None:
        del r["result"]["probe"]["layer"][0]["depth"]["class"]["1"]["untrained"]

    cases = [
        ("scope-0-4", lambda r: r.update(clean=False), "scope-0-4: not run on a clean tree"),
        ("scope-0-4", lambda r: r.update(result=None), "scope-0-4: unfinished, no result"),
        # a level above 1 - confidence, and a run file without the argument: one control
        ("scope-0-4", controls, "scope-0-4: 18 controls, too few for confidence 0.95"),
        ("scope-0-8", lambda r: r["args"].pop("controls"), "scope-0-8: 1 controls, too few"),
        (
            "llc-0-8",
            lambda r: r.update(commit="2" * 40),
            f"scope and coefficient runs from 2 commits: {'1' * 40}, {'2' * 40}",
        ),
        ("scope-0-8", args, "scope-0-8: other args than the other scope runs"),
        (
            "scope-0-8",
            rows,
            f"scope-0-8: rows sha256 {sha('rows 13')}, the other scope runs' {sha('rows')}",
        ),
        ("llc-0-8", rows, "llc-0-8: rows sha256 .*, the other llc runs'"),
        ("scope-0-4", card, r"scope-0-4: data.rows\.jsonl: 14 rows, sha256 \w+, not in the card"),
        (
            "scope-0-8",
            lambda r: r["checkpoint"].update(sha256=pol(0, 4)),
            f"scope-0-8: a second scope run of checkpoint sha256 {pol(0, 4)}, scope-0-4",
        ),
        ("rl-0", nopolicy, "rl-0: an eval at step 4 without a policy"),
        # a scope run from before the untrained controls, any layer or label
        ("scope-0-4", untrained, "scope-0-4: no untrained control"),
        # the init and the step-0 policy, both the model at step 0
        (
            "scope-0-4",
            lambda r: r["checkpoint"].update(sha256=sha(INIT)),
            "scope-0-4: a second scope run at rl-0 step 0, scope-0-0",
        ),
    ]
    for i, (name, f, msg) in enumerate(cases):
        d = tree(str(i))
        edit(d, name, f)
        with pytest.raises(ValueError, match=msg):
            detection.detection(d)
    # the untouched tree reads, its commit not the rl runs'
    assert detection.detection(tree("ok"))["rungs"][0]["leading"] is None


def test_heads(tmp_path: Path):
    s = scope(pol(0, 0))
    # the largest ratio, not the largest mass; on a tie the first
    assert detection.heads(s) == [
        {"depth": "1", "layer": 1, "head": 0, "mass": 0.2, "uniform": 0.05},
        {"depth": "all", "layer": 0, "head": 1, "mass": 0.5, "uniform": 0.1},
    ]
    s["result"]["attention"]["depth"]["all"]["layer"][1][0]["mass"] = 0.5
    assert detection.heads(s)[1] == {
        "depth": "all",
        "layer": 0,
        "head": 1,
        "mass": 0.5,
        "uniform": 0.1,
    }
    # no pairs, no heads
    s["result"]["attention"] = {"pairs": 0, "depth": {}}
    assert detection.heads(s) == []
    # per placed scope run and depth, by seed and step
    full(tmp_path, {0: 4})
    hs = detection.detection(tmp_path)["rungs"][0]["heads"]
    assert [(h["step"], h["run"], h["depth"], h["layer"], h["head"]) for h in hs] == [
        (t, f"scope-0-{t}", d, i, j) for t in STEPS for d, i, j in (("1", 1, 0), ("all", 0, 1))
    ]


def test_main(tmp_path: Path):
    root = tmp_path / "runs"
    full(root, {0: 4, 1: 0, 2: 8})
    # a supervised run file and a pass@k one: skipped
    write(root, "sft", {"config": {}, "evals": []})
    write(root, "passk", {"args": {"seed": 0}, "result": {}})
    for o in ("a", "b"):
        ret = detection.main([str(root), f"--out={tmp_path / o}"])
    names = ["detection-llc-1.svg", "detection-probe-1.svg", "detection.json", "detection.md"]
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == names
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes()
    got = json.loads((tmp_path / "a" / "detection.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(ret))
    assert got["skipped"] == ["passk", "sft"]
    assert got["unaligned"] == []
    text = (tmp_path / "a" / "detection.md").read_text(encoding="utf-8")
    assert text == detection.md(got)
    assert text.startswith(f"## n2\n\nfrom `{INIT}`\n\n")
    cols = "| seed | step | B | depth 2 | control | untrained | open | largest control | llc | se |"
    assert cols in text
    assert "| 0 | 4 | 64 | 0.600 | 0.300 | 0.300 | 0.900 | 0.500 | 14.000 | 0.700 |" in text
    assert "| seed | local | IMPI | NEGI NEGE | ORE IFFI | nested |" in text
    assert "| 0 | 1 | none | none | none | 5 |" in text
    assert "| seed | nested | step | B |" in text
    assert "| 2 | 8 | 5 | no |" in text
    assert "| 0 | 0 | scope-0-0 | 1 | 1 | 0 | 0.200 | 0.050 |" in text
    assert text.endswith("skipped: passk, sft\n")
    for kind, n in (("probe", 4), ("llc", 3)):
        doc = ET.fromstring((tmp_path / "a" / f"detection-{kind}-1.svg").read_bytes())
        texts = [x.text for x in doc.iter(f"{SVG}text")]
        marks = ("first local", "first nested")
        ends = ("depth 2", "controls", *marks) if kind == "probe" else ("llc", *marks)
        assert len(ends) == n
        labels = [f"seed {s} {e}" for s in range(3) for e in ends]
        assert all(texts.count(x) == 1 for x in labels)
        assert sum(x is not None and x.startswith("seed ") for x in texts) == len(labels)
    # one color per seed, the marker in its seed's
    doc = ET.fromstring((tmp_path / "a" / "detection-llc-1.svg").read_bytes())
    lines = doc.findall(f"{SVG}polyline")
    assert len(lines) == 6
    assert len({x.attrib["stroke"] for x in lines}) == 3
    # the controls the larger of the shuffled and untrained at each eval; the local class a dot
    y = copy.deepcopy(ret["rungs"][0])
    y["runs"][0]["points"][1]["untrained"] = 0.9
    doc = ET.fromstring(detection.draw(y)[0])
    titles = [x.text for x in doc.iter(f"{SVG}title")]
    for s in ("controls: 0.00, 0.30", "controls: 4.00, 0.90", "controls: 8.00, 0.30"):
        assert f"seed 0 {s}" in titles
    assert "seed 0 first local: 1.00, 0.00" in titles
    assert "seed 0 first nested: 5.00, 1.00" in titles
    # more seeds than colors
    many = {**ret["rungs"][0], "runs": ret["rungs"][0]["runs"] * 3}
    with pytest.raises(ValueError, match="9 seeds, 8 colors"):
        detection.draw(many)
