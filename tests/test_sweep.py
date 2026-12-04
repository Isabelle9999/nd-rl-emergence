"""the learning-rate sweep from run files written by hand in the rl driver's shape: the counts, the
rule and its ties, the rates, the refusals, the command"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.eval import sweep
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.eval.sweep import RATES
from nd_sandbox.model import sft

INIT = "runs/sft-m/ckpt.pt"
# accepted counts of four rl-train theorems at steps 0, 2 and 4
START = [0, 0, 0, 0]
RUNS = {
    3e-6: [START, [100, 0, 0, 0], [120, 10, 0, 0]],
    1e-5: [START, [100, 0, 0, 0], [200, 150, 100, 50]],
    3e-5: [START, [100, 100, 0, 0], [100, 100, 0, 0]],
    1e-4: [START, [0, 0, 0, 0], [0, 0, 0, 0]],
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def make(rate: float, counts: list[list[int]], **over: Any) -> dict[str, Any]:
    # an eval every two steps of 16 rollouts; a never prompted theorem, solved, beside them
    c = {
        "bucket": "n2",
        "init": INIT,
        "seed": 0,
        "max_steps": 2 * (len(counts) - 1),
        "learning_rate": rate,
        "out_dir": f"runs/sweep/lr-{rate}",
        "eval_split": "rl-train",
        "p_samples": P_SAMPLES,
        "p_temperature": P_TEMPERATURE,
        **over,
    }
    keys = "abcd"
    return {
        "config": c,
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": INIT, "sha256": sha(INIT)},
        "data": {"n2": {"path": "data/n2.jsonl", "rows": 12, "sha256": sha("n2")}},
        "seed": 0,
        "device": "cpu",
        "gpu": None,
        "dtype": "float32",
        "versions": {},
        "B": 32 * (len(counts) - 1),
        "steps": [],
        "evals": [
            {
                "step": 2 * i,
                "B": 32 * i,
                "seconds": 1.0,
                "temperature": P_TEMPERATURE,
                "theorem": {
                    **{
                        k: {"split": "rl-train", "n": P_SAMPLES, "c": x}
                        for k, x in zip(keys, t, strict=True)
                    },
                    "e": {"split": "unprompted", "n": P_SAMPLES, "c": P_SAMPLES},
                },
                "policy": sha(f"{rate} {i}"),
            }
            for i, t in enumerate(counts)
        ],
        "first": {},
        "covered": {},
    }


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    md = tmp_path / "card.md"
    md.write_text(f"| n2.jsonl | 12 | `{sha('n2')}` |\n", "utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    # the sweep's config at the runs' four steps
    cfg = tmp_path / "lr_sweep.py"
    cfg.write_text("max_steps = 4\n", "utf-8")
    monkeypatch.setattr(sweep, "CONFIG", cfg)


def write(root: Path, name: str, r: dict[str, Any]) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "run.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def runs(root: Path, rs: dict[float, list[list[int]]], **over: Any) -> Path:
    for i, (x, t) in enumerate(rs.items()):
        write(root, f"lr-{i}", make(x, t, **over))
    return root


def test_choose(tmp_path: Path):
    f = sweep.sweep(runs(tmp_path / "a", RUNS))
    # solved 1, 3, 2 and 0 at the last eval
    assert f["chosen"] == 1e-5
    assert f["skipped"] == []
    rows = [
        {"rate": 3e-6, "evals": [[0, 0], [2, 1], [4, 1]], "solved": 1, "p": 0.1625},
        {"rate": 1e-5, "evals": [[0, 0], [2, 1], [4, 3]], "solved": 3, "p": 0.625},
        {"rate": 3e-5, "evals": [[0, 0], [2, 2], [4, 2]], "solved": 2, "p": 0.25},
        {"rate": 1e-4, "evals": [[0, 0], [2, 0], [4, 0]], "solved": 0, "p": 0.0},
    ]
    want = [{"seed": 0, "steps": 4, "B": 64, "theorems": 4, **x} for x in rows]
    assert [{**x, "p": pytest.approx(x["p"])} for x in f["runs"]] == want
    # a tie on solved: the larger p
    tie = {**RUNS, 3e-5: [START, START, [200, 200, 100, 99]]}
    assert sweep.sweep(runs(tmp_path / "b", tie))["chosen"] == 3e-5
    # a full tie: the smaller rate, wherever its run file sorts
    full = {**RUNS, 1e-4: RUNS[1e-5], 3e-6: RUNS[1e-5]}
    assert sweep.sweep(runs(tmp_path / "c", dict(reversed(full.items()))))["chosen"] == 3e-6
    text = sweep.md(sweep.sweep(tmp_path / "a"))
    head = "| rate | seed | steps | B | rl-train theorems | solved at each eval | solved | p |"
    assert text.startswith(head + " chosen |\n|---|---|---|---|---|---|---|---|---|\n")
    assert "| 3e-06 | 0 | 4 | 64 | 4 | 0: 0, 2: 1, 4: 1 | 1 | 0.1625 |  |" in text
    assert "| 1e-05 | 0 | 4 | 64 | 4 | 0: 0, 2: 1, 4: 3 | 3 | 0.6250 | yes |" in text
    assert "| 0.0001 | 0 | 4 | 64 | 4 | 0: 0, 2: 0, 4: 0 | 0 | 0.0000 |  |" in text
    assert text.endswith("\n\nchosen: 1e-05, of 3e-06, 1e-05, 3e-05, 0.0001\n")


def test_rates(tmp_path: Path):
    # three of the rates, or a fifth: every run listed, none chosen
    three = {x: RUNS[x] for x in RATES[1:]}
    f = sweep.sweep(runs(tmp_path / "a", three))
    assert ([x["rate"] for x in f["runs"]], f["chosen"]) == (list(RATES[1:]), None)
    five = {**RUNS, 2e-5: RUNS[1e-5]}
    f = sweep.sweep(runs(tmp_path / "b", five))
    assert ([x["rate"] for x in f["runs"]], f["chosen"]) == (sorted(five), None)
    note = "no rate chosen: the rates run are 3e-06, 1e-05, 2e-05, 3e-05, 0.0001, the sweep asks"
    assert note in sweep.md(f)
    (tmp_path / "none").mkdir()
    assert sweep.sweep(tmp_path / "none") == {"skipped": [], "runs": [], "chosen": None}
    # every rate, none solving more than at step 0, from none or from one
    for i, t in enumerate((START, [100, 0, 0, 0])):
        f = sweep.sweep(runs(tmp_path / f"flat{i}", {x: [t, t, t] for x in RATES}))
        assert ([x["rate"] for x in f["runs"]], f["chosen"]) == (list(RATES), None)
        note = "\n\nno rate chosen: no run solves more at its last eval than at step 0\n"
        assert sweep.md(f).endswith(note)
    # a rate twice
    root = runs(tmp_path / "c", RUNS)
    write(root, "lr-9", make(1e-5, RUNS[1e-5], out_dir="runs/sweep/again"))
    with pytest.raises(ValueError, match="lr-9: a second run at learning rate 1e-05"):
        sweep.sweep(root)


def test_refuses(tmp_path: Path):
    # another config key, named; the first that differs, or one the first run lacks
    root = runs(tmp_path / "a", RUNS)
    write(root, "lr-9", make(2e-5, RUNS[1e-5], seed=1, max_steps=4))
    with pytest.raises(ValueError, match="lr-9: seed 1, lr-0 has 0"):
        sweep.sweep(root)
    root = runs(tmp_path / "b", RUNS)
    write(root, "lr-9", make(2e-5, RUNS[1e-5], temperature=0.7))
    with pytest.raises(ValueError, match=r"lr-9: temperature 0\.7, lr-0 has None"):
        sweep.sweep(root)
    # another checkpoint by digest, at the same path
    root = runs(tmp_path / "c", RUNS)
    other = make(2e-5, RUNS[1e-5])
    other["init"]["sha256"] = sha("other")
    write(root, "lr-9", other)
    with pytest.raises(ValueError, match=f"lr-9: init sha256 {sha('other')}, lr-0 has {sha(INIT)}"):
        sweep.sweep(root)
    # every split, or rl-test, not the sweep's
    for s in ("", "rl-test"):
        root = runs(tmp_path / f"d{s}", {x: RUNS[x] for x in RATES[:3]})
        write(root, "lr-3", make(1e-4, RUNS[1e-4], eval_split=s))
        with pytest.raises(ValueError, match=f"lr-3: eval_split {s!r}, the sweep is on 'rl-train'"):
            sweep.sweep(root)


def test_refuses_other_rung(tmp_path: Path):
    # every run on another rung, so they agree
    with pytest.raises(ValueError, match="lr-0: bucket 'n3', the sweep is on 'n2'"):
        sweep.sweep(runs(tmp_path / "a", RUNS, bucket="n3"))


def test_refuses_other_seed(tmp_path: Path):
    with pytest.raises(ValueError, match="lr-0: seed 1, the sweep is at seed 0"):
        sweep.sweep(runs(tmp_path / "a", RUNS, seed=1))


def test_refuses_other_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # an eval more, six steps, against the config's four
    longer = {x: [*t, t[-1]] for x, t in RUNS.items()}
    want = f"lr-0: max_steps 6, {sweep.CONFIG.as_posix()} has 4"
    with pytest.raises(ValueError, match=re.escape(want)):
        sweep.sweep(runs(tmp_path / "a", longer))
    # the repository's config, from its root
    monkeypatch.chdir(Path(__file__).parent.parent)
    monkeypatch.setattr(sweep, "CONFIG", Path("configs/lr_sweep.py"))
    with pytest.raises(ValueError, match=r"lr-0: max_steps 4, configs/lr_sweep\.py has 256"):
        sweep.sweep(runs(tmp_path / "b", RUNS))


def test_main(tmp_path: Path):
    root = runs(tmp_path / "runs", RUNS)
    f = sweep.main([str(root), f"--out={tmp_path / 'a'}"])
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["sweep.json", "sweep.md"]
    assert json.loads((tmp_path / "a" / "sweep.json").read_bytes()) == f
    assert f == sweep.sweep(root)
    assert (tmp_path / "a" / "sweep.md").read_bytes() == sweep.md(f).encode()
    sweep.main([str(root), f"--out={tmp_path / 'b'}"])
    for k in ("sweep.json", "sweep.md"):
        assert (tmp_path / "a" / k).read_bytes() == (tmp_path / "b" / k).read_bytes()
