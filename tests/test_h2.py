"""the h2 table from run files written by hand in the rl driver's shape, each beside a supervised
run file: reach, start and convergence, matched size, the interval, skipped runs, the command, the
configs"""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.data.augment import FILES
from nd_sandbox.eval import h2
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE, SEEDS
from nd_sandbox.model import sft
from nd_sandbox.rl import grpo

CONFIGS = Path(__file__).parent.parent / "configs"
AUG = 40
# rl-test a, b, c and rl-train d, e: samples and accepted, at steps 0, 1 and 2
EVALS = (
    {"a": 0, "b": 5, "c": 0, "d": 0, "e": 0},
    {"a": 120, "b": 50, "c": 0, "d": 150, "e": 0},
    {"a": 120, "b": 100, "c": 99, "d": 150, "e": 120},
)
SPLIT = {"a": "rl-test", "b": "rl-test", "c": "rl-test", "d": "rl-train", "e": "rl-train"}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


@pytest.fixture(autouse=True)
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    # three rl-test theorems per run file here
    monkeypatch.setattr(h2, "RL_TEST_MIN", 3)


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the bucket file of the rl runs
    md = tmp_path / "card.md"
    md.write_text(f"| n3.jsonl | 12 | `{sha('n3')}` |\n", "utf-8")
    monkeypatch.setattr(sft, "CARD", md)


def theorems(cs: dict[str, int]) -> dict[str, Any]:
    return {k: {"split": SPLIT[k], "n": P_SAMPLES, "c": c} for k, c in cs.items()}


def make(seed: int, init: Path, evals: tuple[dict[str, int], ...] = EVALS) -> dict[str, Any]:
    # one eval per step, 100 rollouts a step
    c = {"bucket": "n3", "init": str(init), "seed": seed, "max_steps": len(evals) - 1}
    return {
        "config": {**c, "p_samples": P_SAMPLES, "p_temperature": P_TEMPERATURE},
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": str(init), "sha256": hashlib.sha256(init.read_bytes()).hexdigest()},
        "data": {"n3": {"path": "data/n3.jsonl", "rows": 12, "sha256": sha("n3")}},
        "seed": seed,
        "B": 100 * (len(evals) - 1),
        "evals": [
            {"step": i, "B": 100 * i, "temperature": P_TEMPERATURE, "theorem": theorems(t)}
            for i, t in enumerate(evals)
        ],
        "first": {},
        "covered": {},
    }


def write(root: Path, name: str, r: dict[str, Any]) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "run.json").write_text(json.dumps(r, indent=2), encoding="utf-8")


def sup(
    root: Path,
    arm: str,
    seed: int,
    rows: int = AUG,
    digest: str = "",
    n_layer: int = 6,
    carded: bool = True,
) -> Path:
    # a supervised run file and its checkpoint; '' arm for none
    name = f"h2-{arm or 'none'}-{seed}"
    f = FILES.get(arm, "")
    data: dict[str, Any] = {"train": {"path": "data/train.jsonl", "rows": 100, "sha256": sha("t")}}
    if f:
        aug = {"path": f"data/{f}", "rows": rows, "sha256": digest or sha(arm), "carded": carded}
        data["aug"] = aug
    cfg = {"seed": seed, "out_dir": f"runs/{name}", "aug_file": f, "n_layer": n_layer}
    r = {"config": cfg, "clean": True, "stopped": "early", "seed": seed, "data": data}
    write(root, name, r)
    ck = root / name / "ckpt.pt"
    ck.write_bytes(name.encode())
    return ck


def tree(root: Path, arms: tuple[str, ...] = tuple(FILES), seeds: int = SEEDS) -> None:
    # per arm and seed a supervised run and its next rung
    for a in arms:
        for s in range(seeds):
            write(root, f"h2-{a}-{s}-n3", make(s, sup(root, a, s)))


def test_reach_and_convergence(tmp_path: Path):
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"x")
    # a and b solved at the end, b alone accepted at step 0; rl-train at 2 first at step 2
    got = h2.measures(make(0, ck))
    assert got == {"reach": 2 / 3, "start": 1 / 3, "converge": {"step": 2, "B": 200}}
    # the final count first reached at step 1
    flat = (*EVALS[:2], {**EVALS[2], "e": 0})
    assert h2.measures(make(0, ck, flat))["converge"] == {"step": 1, "B": 100}
    # none solved at the end: no convergence
    none = tuple({**e, "d": 0, "e": 0} for e in EVALS)
    assert h2.measures(make(0, ck, none)) == {"reach": 2 / 3, "start": 1 / 3, "converge": None}
    # solved at step 0 and kept
    early = tuple({**e, "d": 150} for e in EVALS)
    assert h2.measures(make(0, ck, early))["converge"] == {"step": 2, "B": 200}
    early = tuple({**e, "d": 150, "e": 150} for e in EVALS)
    assert h2.measures(make(0, ck, early))["converge"] == {"step": 0, "B": 0}
    r = make(0, ck)
    r["evals"] = r["evals"][1:]
    with pytest.raises(ValueError, match="first eval at step 1, not 0"):
        h2.measures(r)
    r = make(0, ck)
    del r["evals"][0]["theorem"]["c"]
    with pytest.raises(ValueError, match="other rl-test theorems at step 0"):
        h2.measures(r)
    r = make(0, ck)
    del r["evals"][-1]["theorem"]["c"]
    with pytest.raises(ValueError, match="2 rl-test theorems evaluated, the contract asks 3"):
        h2.measures(r)


def test_matched_size(tmp_path: Path):
    for d in ("size", "digest", "shared", "config", "uncarded"):
        (tmp_path / d).mkdir()
    # another size in another arm
    root = tmp_path / "size"
    tree(root, ("rl",), 1)
    write(root, "h2-oracle-0-n3", make(0, sup(root, "oracle", 0, AUG + 1)))
    with pytest.raises(ValueError, match=rf"augmentations of unequal size: \[{AUG}, {AUG + 1}\]"):
        h2.h2(root)
    # two digests in one arm
    root = tmp_path / "digest"
    tree(root, ("rl",), 1)
    write(root, "h2-rl-1-n3", make(1, sup(root, "rl", 1, AUG, sha("rl2"))))
    with pytest.raises(ValueError, match="arm rl: 2 augmentation digests"):
        h2.h2(root)
    # two arms on one file's digest
    root = tmp_path / "shared"
    tree(root, ("rl",), 1)
    write(root, "h2-gen-0-n3", make(0, sup(root, "gen", 0, AUG, sha("rl"))))
    with pytest.raises(ValueError, match="two arms on one augmentation"):
        h2.h2(root)
    # another supervised config in one arm
    root = tmp_path / "config"
    tree(root, ("rl",), 1)
    write(root, "h2-gen-0-n3", make(0, sup(root, "gen", 0, n_layer=4)))
    # read in order of name, gen first
    with pytest.raises(ValueError, match="h2-rl-0-n3: other config than its rung's"):
        h2.h2(root)
    # not carded when trained
    root = tmp_path / "uncarded"
    write(root, "h2-rl-0-n3", make(0, sup(root, "rl", 0, carded=False)))
    with pytest.raises(ValueError, match=r"h2-rl-0-n3: its augmentation data/h2-rl\.jsonl was not"):
        h2.h2(root)
    # a file of no arm
    p = root / "h2-rl-0" / "run.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**s, "config": {**s["config"], "aug_file": "x.jsonl"}}), "utf-8")
    with pytest.raises(ValueError, match=r"h2-rl-0-n3: augmentation x\.jsonl, not one of h2-rl"):
        h2.h2(root)


def test_interval():
    got = h2.interval([0.2, 0.4, 0.6])
    w = 4.303 * 0.2 / math.sqrt(3)
    assert got == pytest.approx({"mean": 0.4, "low": 0.4 - w, "high": 0.4 + w})
    # one degree of freedom
    got = h2.interval([1.0, 3.0])
    assert got == pytest.approx({"mean": 2.0, "low": 2.0 - 12.706, "high": 2.0 + 12.706})
    assert h2.interval([0.2]) == {"mean": 0.2, "low": None, "high": None}
    assert h2.interval([0.5] * 11)["low"] == 0.5
    with pytest.raises(ValueError, match="12 seeds, the t table ends at 11"):
        h2.interval([0.5] * 12)


def test_skipped(tmp_path: Path):
    tree(tmp_path, ("rl",), 1)
    # from a model without an augmentation, and a baseline of an augmented one
    write(tmp_path, "rl-n3", make(0, sup(tmp_path, "", 0)))
    base = make(0, tmp_path / "h2-rl-0" / "ckpt.pt", EVALS[:1])
    write(tmp_path, "base-n3", base)
    f = h2.h2(tmp_path)
    assert f["skipped"] == ["base-n3", "h2-none-0", "h2-rl-0", "rl-n3"]
    assert [(x["arm"], x["seeds"]) for x in f["h2"]] == [("rl", 1)]
    # the checkpoint changed since the rl run read it
    (tmp_path / "h2-rl-0" / "ckpt.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match=r"h2-rl-0-n3: .*ckpt\.pt has sha256 [0-9a-f]{64}, the"):
        h2.h2(tmp_path)


def test_main(tmp_path: Path):
    root = tmp_path / "runs"
    tree(root)
    ret = h2.main([str(root), f"--out={tmp_path / 'a'}"])
    h2.main([str(root), f"--out={tmp_path / 'b'}"])
    for f in ("h2.json", "h2.md"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["h2.json", "h2.md"]
    got = json.loads((tmp_path / "a" / "h2.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(ret)) == json.loads(json.dumps(h2.h2(root)))
    assert [x["arm"] for x in got["h2"]] == list(FILES)
    for x in got["h2"]:
        ps = [root / f"h2-{x['arm']}-{s}-n3" / "run.json" for s in range(SEEDS)]
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in ps]
        assert [r["seed"] for r in x["runs"]] == [0, 1, 2]
        assert [{k: r[k] for k in ("reach", "start", "converge")} for r in x["runs"]] == [
            h2.measures(r) for r in runs
        ]
        assert (x["bucket"], x["seeds"], x["required"], x["rows"]) == ("n3", 3, SEEDS, AUG)
        assert x["sha256"] == sha(x["arm"])
        # every seed alike: no spread
        assert x["reach"] == {"mean": 2 / 3, "low": 2 / 3, "high": 2 / 3}
        assert x["converge"] == {"mean": 200, "low": 200, "high": 200}
    text = (tmp_path / "a" / "h2.md").read_text(encoding="utf-8")
    assert text == h2.md(got)
    head = "| arm | seeds | augmentation rows | reach | start | converge B |"
    assert text.startswith(f"## n3\n\n{head}\n")
    assert f"| rl | 3 of 3 | {AUG} | 0.667 [0.667, 0.667] | 0.333 [0.333, 0.333] |" in text
    assert "| gen | 2 | 0.667 | 0.333 | 2 | 200 |" in text
    # one seed short, one seed unconverged
    (root / "h2-gen-2-n3" / "run.json").unlink()
    none = tuple({**e, "d": 0, "e": 0} for e in EVALS)
    r = make(1, root / "h2-oracle-1" / "ckpt.pt", none)
    (root / "h2-oracle-1-n3" / "run.json").write_text(json.dumps(r), encoding="utf-8")
    f = h2.h2(root)
    rl, oracle, gen = f["h2"]
    assert (gen["seeds"], gen["required"]) == (2, SEEDS)
    # a seed short: no means, the per-seed rows kept
    assert (gen["reach"], gen["start"], gen["converge"]) == (None, None, None)
    assert [r["seed"] for r in gen["runs"]] == [0, 1]
    assert oracle["converge"] is None
    assert oracle["reach"] is not None
    assert rl["converge"] is not None
    text = h2.md(f)
    assert "| gen | 2 of 3 |" in text
    assert "| oracle | 1 | 0.667 | 0.333 | missing | missing |" in text
    assert "| not measured |" in text
    # a second run of one bucket, arm and supervised seed
    write(root, "h2-rl-0-n3b", make(0, root / "h2-rl-0" / "ckpt.pt"))
    with pytest.raises(ValueError, match="h2-rl-0-n3b: a second run of bucket n3, arm rl, seed 0"):
        h2.h2(root)


def test_seeds(tmp_path: Path):
    # three seeds, not the contract's
    root = tmp_path / "other"
    for s in (5, 6, 7):
        write(root, f"h2-rl-{s}-n3", make(s, sup(root, "rl", s)))
    (x,) = h2.h2(root)["h2"]
    assert (x["seeds"], x["reach"], x["start"], x["converge"]) == (3, None, None, None)
    assert [r["seed"] for r in x["runs"]] == [5, 6, 7]
    text = h2.md(h2.h2(root))
    assert f"| rl | 3 of 3 | {AUG} | not measured | not measured | not measured |" in text
    assert "| rl | 5 | 0.667 | 0.333 | 2 | 200 |" in text
    # an rl seed from another seed's supervised run
    root = tmp_path / "cross"
    tree(root, ("rl",), 1)
    write(root, "h2-rl-0-n3b", make(1, root / "h2-rl-0" / "ckpt.pt"))
    with pytest.raises(ValueError, match="h2-rl-0-n3b: seed 1, its supervised run's 0"):
        h2.h2(root)


def test_unfinished(tmp_path: Path):
    tree(tmp_path, ("rl",), 1)
    p = tmp_path / "h2-rl-0" / "run.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    for bad in ({"stopped": None}, {"clean": False}):
        p.write_text(json.dumps({**s, **bad}), "utf-8")
        with pytest.raises(ValueError, match="h2-rl-0-n3: its supervised run is unfinished or not"):
            h2.h2(tmp_path)
    p.write_text(json.dumps(s), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["rl"]


def test_configs():
    m = sft.configure([str(CONFIGS / "sft_m.py")])
    outs: set[str] = set()
    for arm, f in FILES.items():
        p = CONFIGS / f"h2_{arm}.py"
        c = sft.configure([str(CONFIGS / "sft_m.py"), str(p)])
        assert c["aug_file"] == f
        assert c["out_dir"] == f"runs/h2-{arm}"
        free = ("aug_file", "out_dir")
        assert {k: v for k, v in c.items() if k not in free} == {
            k: v for k, v in m.items() if k not in free
        }
        outs.add(c["out_dir"])
        # the commands of the docstring
        doc = " ".join(p.read_text(encoding="utf-8").split())
        assert f"--seed=k --out_dir=runs/h2-{arm}-k," in doc
        assert f"--init=runs/h2-{arm}-k/ckpt.pt --seed=k --out_dir=runs/h2-{arm}-k-n3" in doc
        init = f"{c['out_dir']}-0/ckpt.pt"
        r = sft.configure([str(CONFIGS / "rl_n3.py"), f"--init={init}"], grpo.CONFIG)
        assert (r["bucket"], r["init"]) == ("n3", init)
        assert (r["p_samples"], r["p_temperature"]) == (P_SAMPLES, P_TEMPERATURE)
    assert len(outs) == len(FILES)
    assert m["aug_file"] == ""
