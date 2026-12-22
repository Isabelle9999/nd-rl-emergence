"""the h2 table from run files written by hand in the rl driver's shape, each beside a supervised
run file: solved, start and convergence, matched size, the interval, skipped runs, the command, the
configs, the none arm, an arm on another file, supervised runs from other checkpoints, commits or
data"""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.data.augment import FILES, GEN_VAL
from nd_sandbox.eval import h2, sweep
from nd_sandbox.eval.contract import AUG_PASSES, AUG_SHARE, P_SAMPLES, P_TEMPERATURE, SEEDS
from nd_sandbox.eval.sweep import PEAKS
from nd_sandbox.model import sft
from nd_sandbox.rl import grpo

CONFIGS = Path(__file__).parent.parent / "configs"
AUG = 40
TOKENS = 30 * AUG
INIT = "runs/sft-m/ckpt.pt"
# the peak sweep's choice
PEAK = 1.0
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
    # the bucket file of the rl runs and each arm's augmentation
    md = tmp_path / "card.md"
    arms = "".join(f"| {f} | {AUG} | `{sha(a)}` |\n" for a, f in FILES.items())
    md.write_text(f"| n3.jsonl | 12 | `{sha('n3')}` |\n" + arms, "utf-8")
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


@pytest.fixture(autouse=True)
def base(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # the base run behind INIT, at the end of its schedule, and its checkpoint, the one sup
    # records and the one the run file left, from a directory of its own
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))
    cfg = {"max_epochs": 10, "max_iters": 100, "lr_decay_iters": 100, "learning_rate": 1e-3}
    r = {"config": cfg, "clean": True, "stopped": "max_iters", "epochs": 10.0}
    r["checkpoint_sha256"] = sha("sft-m")
    write(Path(), str(Path(INIT).parent), r)
    Path(INIT).write_bytes(b"sft-m")


def sup(
    root: Path,
    arm: str,
    seed: int,
    rows: int = AUG,
    digest: str = "",
    n_layer: int = 6,
    init: str = "sft-m",
) -> Path:
    # a supervised run file and its checkpoint, fine-tuned from init; '' arm for a run of no arm
    name = f"h2-{arm}-{seed}" if arm else f"sft-{seed}"
    f = FILES.get(arm, "")
    data: dict[str, Any] = {
        "train": {"path": "data/train.jsonl", "rows": 100, "sha256": sha("t")},
        "val": {"path": "data/val.jsonl", "rows": 10, "sha256": sha("v")},
    }
    if f:
        x = {"path": f"data/{f}", "rows": rows, "tokens": TOKENS, "sha256": digest or sha(arm)}
        data["aug"] = {**x, "share": 0.296875, "passes": AUG_PASSES, "steps": 9}
    cfg = {
        "seed": seed,
        "out_dir": f"runs/{name}",
        "init": INIT,
        "arm": arm,
        "aug_file": f,
        "aug_share": AUG_SHARE,
        "aug_passes": AUG_PASSES,
        "n_layer": n_layer,
        "max_iters": 9,
        "ft_peak": PEAK,
        "learning_rate": PEAK * 1e-3,
        "warmup_iters": 1,
    }
    r = {
        "config": cfg,
        "commit": "1" * 40,
        "clean": True,
        "stopped": "max_iters",
        "seed": seed,
        "init": {"path": INIT, "sha256": sha(init)},
        "data": data,
    }
    write(root, name, r)
    ck = root / name / "ckpt.pt"
    ck.write_bytes(name.encode())
    return ck


def choice(tmp: Path, peak: float | None = PEAK, **over: Any) -> Path:
    # the peak sweep from INIT and its choice file, peak the lowest, of the fine-tunes' recipe and
    # files, over's config; none chosen, a run missing
    root = tmp / f"sweep-{peak}"
    files = {
        "train": {"path": "data/train.jsonl", "rows": 100, "sha256": sha("t")},
        "val": {"path": "data/val.jsonl", "rows": 10, "sha256": sha("v")},
    }
    files |= {k: over.pop(k) for k in ("train", "val") if k in over}
    with sft.CARD.open("a", encoding="utf-8") as f:
        for x in files.values():
            f.write(f"| {Path(x['path']).name} | {x['rows']} | `{x['sha256']}` |\n")
    for x in PEAKS:
        for s in range(SEEDS):
            if peak is None and (x, s) == (PEAKS[-1], 0):
                continue
            c = {"seed": s, "out_dir": f"runs/sweep/ft-{x}-{s}", "init": INIT, "arm": "gen"}
            c |= {"aug_file": FILES["gen"], "aug_val_file": GEN_VAL, "aug_share": AUG_SHARE}
            c |= {"aug_passes": AUG_PASSES, "ft_peak": x, "learning_rate": x * 1e-3, "max_iters": 9}
            c |= {"n_layer": 6, **over}
            y = 1.0 if x == peak else 2.0
            r = {"config": c, "commit": "1" * 40, "clean": True, "stopped": "max_iters", "seed": s}
            r["init"] = {"path": INIT, "sha256": sha("sft-m")}
            aug = {"path": f"data/{FILES['gen']}", "rows": AUG, "sha256": sha("gen")}
            r["data"] = {**files, "aug": aug}
            r["evals"] = [{"iter": 0, "val": 3.0, "aug_val": 3.0}, {"iter": 9, "val": y}]
            r["evals"][1]["aug_val"] = y
            write(root, f"ft-{x}-{s}", r)
    sweep.main([str(root), "--ft", f"--out={root}"])
    return root / "ft.json"


def tree(root: Path, arms: tuple[str, ...] = h2.ARMS, seeds: int = SEEDS) -> None:
    # per arm and seed a supervised run and its next rung
    for a in arms:
        for s in range(seeds):
            write(root, f"h2-{a}-{s}-n3", make(s, sup(root, a, s)))


def test_reach_and_convergence(tmp_path: Path):
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"x")
    # a and b solved at the end, b alone accepted at step 0; rl-train at 2 first at step 2
    got = h2.measures(make(0, ck))
    assert got == {
        "solved": 2 / 3,
        "start": 1 / 3,
        "converge": {"step": 2, "B": 200},
        "uncovered": 2 / 3,
    }
    # the final count first reached at step 1
    flat = (*EVALS[:2], {**EVALS[2], "e": 0})
    assert h2.measures(make(0, ck, flat))["converge"] == {"step": 1, "B": 100}
    # none solved at the end: no convergence
    none = tuple({**e, "d": 0, "e": 0} for e in EVALS)
    assert h2.measures(make(0, ck, none)) == {
        "solved": 2 / 3,
        "start": 1 / 3,
        "converge": None,
        "uncovered": 2 / 3,
    }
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


def test_uncovered(tmp_path: Path):
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"x")
    at = {"step": 1, "B": 100}
    # a, solved, covered by a rewarded rollout: solved unchanged, uncovered b of b and c
    r = make(0, ck)
    r["covered"] = {"a": at}
    got = h2.measures(r)
    assert (got["solved"], got["uncovered"]) == (2 / 3, 1 / 2)
    # c, unsolved, covered: a and b of a and b
    r["covered"] = {"c": at}
    assert h2.measures(r)["uncovered"] == 1.0
    # every one covered: none
    r["covered"] = dict.fromkeys("abc", at)
    assert h2.measures(r)["uncovered"] is None
    # per arm over seeds, one seed's a covered
    root = tmp_path / "runs"
    tree(root, ("rl",))
    p = root / "h2-rl-1-n3" / "run.json"
    x = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**x, "covered": {"a": at}}), "utf-8")
    (row,) = h2.h2(root)["h2"]
    assert row["solved"] == {"mean": 2 / 3, "low": 2 / 3, "high": 2 / 3}
    w = 4.303 * (1 / 6) / math.sqrt(3) / math.sqrt(3)
    want = {"mean": 11 / 18, "low": 11 / 18 - w, "high": 11 / 18 + w}
    assert row["uncovered"] == pytest.approx(want)
    assert h2.interval([2 / 3, 1 / 2, 2 / 3]) == pytest.approx(want)
    text = h2.md(h2.h2(root))
    assert "solved | start | converge B | solved, uncovered |\n" in text
    assert "| rl | 1 | 0.667 | 0.333 | 2 | 200 | 0.500 |" in text
    assert "| rl | 0 | 0.667 | 0.333 | 2 | 200 | 0.667 |" in text
    # a seed with every one covered: the arm's uncovered not measured, its solved kept
    p.write_text(json.dumps({**x, "covered": dict.fromkeys("abc", at)}), "utf-8")
    (row,) = h2.h2(root)["h2"]
    assert row["uncovered"] is None
    assert row["solved"] == {"mean": 2 / 3, "low": 2 / 3, "high": 2 / 3}
    text = h2.md(h2.h2(root))
    assert "| rl | 1 | 0.667 | 0.333 | 2 | 200 | missing |" in text
    assert "| 200 [200, 200] | not measured |\n" in text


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
    # not in the current card at its rows, or with another digest
    root = tmp_path / "uncarded"
    write(root, "h2-rl-0-n3", make(0, sup(root, "rl", 0, AUG + 2)))
    with pytest.raises(RuntimeError, match=rf"h2-rl\.jsonl: {AUG + 2} rows, .*not in the card"):
        h2.h2(root)
    p = root / "h2-rl-0" / "run.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s["data"]["aug"] |= {"rows": AUG, "sha256": sha("x")}
    p.write_text(json.dumps(s), "utf-8")
    with pytest.raises(ValueError, match=rf"h2-rl\.jsonl: {AUG} rows, sha256 \w{{64}}, the card"):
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
    # from a model of no arm, and a baseline of an augmented one
    write(tmp_path, "rl-n3", make(0, sup(tmp_path, "", 0)))
    base = make(0, tmp_path / "h2-rl-0" / "ckpt.pt", EVALS[:1])
    write(tmp_path, "base-n3", base)
    f = h2.h2(tmp_path)
    assert f["skipped"] == ["base-n3", "h2-rl-0", "rl-n3", "sft-0"]
    assert [(x["arm"], x["seeds"]) for x in f["h2"]] == [("rl", 1)]
    # the checkpoint changed since the rl run read it
    (tmp_path / "h2-rl-0" / "ckpt.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match=r"h2-rl-0-n3: .*ckpt\.pt has sha256 [0-9a-f]{64}, the"):
        h2.h2(tmp_path)


def test_rft_refused(tmp_path: Path):
    # an rft run from an arm's model, refused by name; mode rl as when absent
    a, b = tmp_path / "a", tmp_path / "b"
    tree(a, ("rl",), 1)
    r = make(0, a / "h2-rl-0" / "ckpt.pt")
    write(a, "rft-rl-0-n3", {**r, "config": {**r["config"], "mode": "rft"}})
    with pytest.raises(ValueError, match="rft-rl-0-n3: mode rft, not an rl run"):
        h2.h2(a)
    tree(b, ("rl",), 1)
    p = b / "h2-rl-0-n3" / "run.json"
    x = json.loads(p.read_text(encoding="utf-8"))
    x["config"]["mode"] = "rl"
    p.write_text(json.dumps(x), encoding="utf-8")
    assert [(x["arm"], x["seeds"]) for x in h2.h2(b)["h2"]] == [("rl", 1)]


def test_main(tmp_path: Path):
    root = tmp_path / "runs"
    tree(root)
    sw = f"--ft_sweep={choice(tmp_path)}"
    ret = h2.main([str(root), f"--out={tmp_path / 'a'}", sw])
    h2.main([str(root), f"--out={tmp_path / 'b'}", sw])
    for f in ("h2.json", "h2.md"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["h2.json", "h2.md"]
    got = json.loads((tmp_path / "a" / "h2.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(ret)) == json.loads(json.dumps(h2.h2(root)))
    assert [x["arm"] for x in got["h2"]] == ["none", *FILES]
    for x in got["h2"][1:]:
        ps = [root / f"h2-{x['arm']}-{s}-n3" / "run.json" for s in range(SEEDS)]
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in ps]
        assert [r["seed"] for r in x["runs"]] == [0, 1, 2]
        ms = ("solved", "start", "converge", "uncovered")
        assert [{k: r[k] for k in ms} for r in x["runs"]] == [h2.measures(r) for r in runs]
        got_x = (x["bucket"], x["seeds"], x["required"], x["rows"], x["tokens"])
        assert got_x == ("n3", 3, SEEDS, AUG, TOKENS)
        assert x["sha256"] == sha(x["arm"])
        # every seed alike: no spread
        assert x["solved"] == {"mean": 2 / 3, "low": 2 / 3, "high": 2 / 3}
        assert x["converge"] == {"mean": 200, "low": 200, "high": 200}
    text = (tmp_path / "a" / "h2.md").read_text(encoding="utf-8")
    assert text == h2.md(got)
    head = (
        "| arm | seeds | augmentation rows | augmentation tokens | solved | start | converge B | "
        "solved, uncovered |"
    )
    assert text.startswith(f"## n3\n\n{head}\n")
    row = f"| rl | 3 of 3 | {AUG} | {TOKENS} | 0.667 [0.667, 0.667] | 0.333 [0.333, 0.333] |"
    assert row in text
    assert "| gen | 2 | 0.667 | 0.333 | 2 | 200 |" in text
    # one seed short, one seed unconverged
    (root / "h2-gen-2-n3" / "run.json").unlink()
    none = tuple({**e, "d": 0, "e": 0} for e in EVALS)
    r = make(1, root / "h2-oracle-1" / "ckpt.pt", none)
    (root / "h2-oracle-1-n3" / "run.json").write_text(json.dumps(r), encoding="utf-8")
    f = h2.h2(root)
    _, rl, oracle, gen = f["h2"]
    assert (gen["seeds"], gen["required"]) == (2, SEEDS)
    # a seed short: no means, the per-seed rows kept
    assert (gen["solved"], gen["start"], gen["converge"]) == (None, None, None)
    assert [r["seed"] for r in gen["runs"]] == [0, 1]
    assert oracle["converge"] is None
    assert oracle["solved"] is not None
    assert rl["converge"] is not None
    text = h2.md(f)
    assert "| gen | 2 of 3 |" in text
    assert "| oracle | 1 | 0.667 | 0.333 | missing | missing |" in text
    assert "| not measured |" in text
    # a second run of one bucket, arm and supervised seed
    write(root, "h2-rl-0-n3b", make(0, root / "h2-rl-0" / "ckpt.pt"))
    with pytest.raises(ValueError, match="h2-rl-0-n3b: a second run of bucket n3, arm rl, seed 0"):
        h2.h2(root)


def test_ft_peak_refused(tmp_path: Path):
    root = tmp_path / "runs"
    tree(root, ("rl", "gen"), 1)

    def peak(name: str, x: float | None) -> None:
        p = root / name / "run.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        r["config"]["ft_peak"] = x
        p.write_text(json.dumps(r), encoding="utf-8")

    assert [x["arm"] for x in h2.h2(root, PEAK)["h2"]] == ["rl", "gen"]
    # a fine-tune at another peak than the choice
    msg = r"h2-gen-0-n3: its supervised run at ft_peak 1\.0, the sweep's 0\.5"
    with pytest.raises(ValueError, match=msg):
        h2.h2(root, 0.5)
    # from before the key, none
    peak("h2-gen-0", None)
    with pytest.raises(ValueError, match="h2-gen-0-n3: its supervised run at ft_peak None, the"):
        h2.h2(root, PEAK)
    # arms at two peaks: in one rung, or across rungs, with or without a choice
    peak("h2-gen-0", 0.5)
    with pytest.raises(ValueError, match="h2-rl-0-n3: other config than its rung's"):
        h2.h2(root)
    p = root / "h2-gen-0-n3" / "run.json"
    r = json.loads(p.read_text(encoding="utf-8"))
    r["config"]["bucket"] = "n2"
    p.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError, match="supervised runs at 2 ft_peaks"):
        h2.h2(root)
    # the command: the choice file required, its run files unchanged, a peak chosen
    peak("h2-gen-0", PEAK)
    out = f"--out={tmp_path / 'a'}"
    with pytest.raises(SystemExit):
        h2.main([str(root), out])
    f = choice(tmp_path)
    assert h2.main([str(root), out, f"--ft_sweep={f}"]) == h2.h2(root, PEAK)
    # a sweep from another init than the fine-tunes'
    msg = f"-0-n3: its supervised run from init {sha('sft-m')}, the sweep's {sha('x')}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h2.h2(root, PEAK, sha("x"))
    with pytest.raises(ValueError, match=r"sweep-None.ft\.json: no peak chosen"):
        h2.main([str(root), out, f"--ft_sweep={choice(tmp_path, None)}"])
    p = tmp_path / "sweep-1.0" / "ft-1.0-0" / "run.json"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=r"ft-1\.0-0/run\.json has sha256 [0-9a-f]{64}, the"):
        h2.main([str(root), out, f"--ft_sweep={f}"])
    with pytest.raises(ValueError, match=r"h2-gen-0-n3: its supervised run at ft_peak 1\.0, the"):
        h2.main([str(root), out, f"--ft_sweep={choice(tmp_path, 2.0)}"])


def test_sweep_recipe(tmp_path: Path):
    # a sweep of another batch size or training file than the fine-tunes' refused, naming the key
    root = tmp_path / "runs"
    tree(root)
    out = f"--out={tmp_path / 'a'}"
    assert h2.main([str(root), out, f"--ft_sweep={choice(tmp_path)}"]) == h2.h2(root)
    other = {"path": "data/train.jsonl", "rows": 99, "sha256": sha("other")}
    for over, key in (({"batch_size": 8}, "batch_size"), ({"train": other}, "train")):
        msg = f"h2-gen-0-n3: of other recipe than the peak sweep's: {key}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            h2.main([str(root), out, f"--ft_sweep={choice(tmp_path / key, PEAK, **over)}"])


def test_seeds(tmp_path: Path):
    # three seeds, not the contract's
    root = tmp_path / "other"
    for s in (5, 6, 7):
        write(root, f"h2-rl-{s}-n3", make(s, sup(root, "rl", s)))
    (x,) = h2.h2(root)["h2"]
    assert (x["seeds"], x["solved"], x["start"], x["converge"]) == (3, None, None, None)
    assert [r["seed"] for r in x["runs"]] == [5, 6, 7]
    text = h2.md(h2.h2(root))
    row = f"| rl | 3 of 3 | {AUG} | {TOKENS} | not measured | not measured | not measured |"
    assert row in text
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
    for bad in ({"stopped": None}, {"stopped": "early"}, {"clean": False}):
        p.write_text(json.dumps({**s, **bad}), "utf-8")
        with pytest.raises(ValueError, match="h2-rl-0-n3: its supervised run is unfinished or not"):
            h2.h2(tmp_path)
    p.write_text(json.dumps(s), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["rl"]
    # the base run behind the fine-tune dirty, unfinished, short or cut before its schedule's end
    q = Path(INIT).parent / "run.json"
    b = json.loads(q.read_text(encoding="utf-8"))
    for bad, msg in (
        ({"clean": False}, "is not from a clean tree"),
        ({"stopped": None}, "did not finish at max_iters"),
        ({"stopped": "early"}, "did not finish at max_iters"),
        ({"epochs": 1.0}, "has 1.0 epochs, max_epochs 10"),
        ({"config": {**b["config"], "lr_decay_iters": 999}}, "lr_decay_iters 999, max_iters 100"),
    ):
        q.write_text(json.dumps({**b, **bad}), "utf-8")
        with pytest.raises(ValueError, match=f"h2-rl-0-n3: its base run .* {msg}"):
            h2.h2(tmp_path)
    q.write_text(json.dumps(b), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["rl"]
    # the base checkpoint retrained since the fine-tune
    Path(INIT).write_bytes(b"retrained")
    msg = f"h2-rl-0-n3: base checkpoint .* has sha256 {sha('retrained')}, the fine-tune"
    with pytest.raises(ValueError, match=msg):
        h2.h2(tmp_path)
    Path(INIT).write_bytes(b"sft-m")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["rl"]


def test_configs():
    m = sft.configure([str(CONFIGS / "sft_m.py")])
    outs: set[str] = set()
    for arm in h2.ARMS:
        p = CONFIGS / f"h2_{arm}.py"
        c = sft.configure([str(CONFIGS / "sft_m.py"), str(p)])
        # fine-tuned from sft_m.py's checkpoint at the contract's share and passes
        assert (c["arm"], c["aug_file"]) == (arm, FILES.get(arm, ""))
        assert c["init"] == f"{m['out_dir']}/ckpt.pt"
        assert (c["aug_share"], c["aug_passes"]) == (AUG_SHARE, AUG_PASSES)
        # apart from the h1 runs and their commit
        assert c["out_dir"] == f"runs/h2/{arm}"
        free = ("aug_file", "out_dir", "init", "arm")
        assert {k: v for k, v in c.items() if k not in free} == {
            k: v for k, v in m.items() if k not in free
        }
        outs.add(c["out_dir"])
        # the commands of the docstring
        doc = " ".join(p.read_text(encoding="utf-8").split())
        assert f"--seed=k --out_dir=runs/h2/{arm}-k," in doc
        assert f"--init=runs/h2/{arm}-k/ckpt.pt --seed=k --out_dir=runs/h2/{arm}-k-n3" in doc
        init = f"{c['out_dir']}-0/ckpt.pt"
        r = sft.configure([str(CONFIGS / "rl_n3.py"), f"--init={init}"], grpo.CONFIG)
        assert (r["bucket"], r["init"]) == ("n3", init)
        assert (r["p_samples"], r["p_temperature"]) == (P_SAMPLES, P_TEMPERATURE)
    assert len(outs) == len(h2.ARMS)
    assert (m["aug_file"], m["init"], m["arm"]) == ("", "", "")


def test_none_arm(tmp_path: Path):
    # first, no augmentation, the same rows as the arms' measures
    tree(tmp_path)
    none, *arms = h2.h2(tmp_path)["h2"]
    assert none["arm"] == "none"
    assert (none["rows"], none["tokens"], none["sha256"]) == (0, 0, None)
    assert {k: none[k] for k in ("solved", "start", "converge")} == {
        k: arms[0][k] for k in ("solved", "start", "converge")
    }
    assert "| none | 3 of 3 | 0 | 0 | 0.667 [0.667, 0.667] |" in h2.md(h2.h2(tmp_path))
    # alone, and none still first in name order
    root = tmp_path / "alone"
    tree(root, ("none", "gen"), 1)
    assert [x["arm"] for x in h2.h2(root)["h2"]] == ["none", "gen"]
    # trained for other steps than the arms
    p = root / "h2-none-0" / "run.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**s, "config": {**s["config"], "max_iters": 10}}), "utf-8")
    with pytest.raises(ValueError, match="h2-none-0-n3: other config than its rung's"):
        h2.h2(root)


def test_arm_file_mismatch(tmp_path: Path):
    tree(tmp_path, ("none", "rl"), 1)
    for arm, (key, val), msg in (
        ("rl", ("aug_file", "h2-gen.jsonl"), r"arm rl on h2-gen\.jsonl, not h2-rl\.jsonl"),
        ("rl", ("aug_file", ""), r"arm rl on no augmentation, not h2-rl\.jsonl"),
        ("none", ("aug_file", "h2-rl.jsonl"), r"arm none on h2-rl\.jsonl, not no augmentation"),
        ("rl", ("arm", "x"), "arm x, not one of none, rl, oracle, gen"),
        # off the contract's share or passes
        ("rl", ("aug_share", 0.5), r"share and passes \(0\.5, 4\), the contract's \(0\.3, 4\)"),
        ("none", ("aug_passes", 2), r"share and passes \(0\.3, 2\), the contract's \(0\.3, 4\)"),
    ):
        p = tmp_path / f"h2-{arm}-0" / "run.json"
        s = json.loads(p.read_text(encoding="utf-8"))
        p.write_text(json.dumps({**s, "config": {**s["config"], key: val}}), "utf-8")
        with pytest.raises(ValueError, match=f"h2-{arm}-0-n3: {msg}"):
            h2.h2(tmp_path)
        p.write_text(json.dumps(s), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["none", "rl"]


def test_init_differs(tmp_path: Path):
    # one arm fine-tuned from another checkpoint, at sft-m's path: not the checkpoint there
    tree(tmp_path, ("none", "rl"), 1)
    write(tmp_path, "h2-gen-0-n3", make(0, sup(tmp_path, "gen", 0, init="other")))
    with pytest.raises(ValueError, match=r"h2-gen-0-n3: base checkpoint .* the fine-tune"):
        h2.h2(tmp_path)
    # at a path of its own, beside its base run
    p = tmp_path / "h2-gen-0" / "run.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    other = Path("runs/other/ckpt.pt")
    other.parent.mkdir()
    b = json.loads((Path(INIT).parent / "run.json").read_text(encoding="utf-8"))
    (other.parent / "run.json").write_text(json.dumps({**b, "checkpoint_sha256": sha("other")}))
    other.write_bytes(b"other")
    p.write_text(json.dumps({**s, "config": {**s["config"], "init": str(other)}}), "utf-8")
    with pytest.raises(ValueError, match="supervised runs from 2 init checkpoints"):
        h2.h2(tmp_path)
    # or trained fresh
    p.write_text(json.dumps({**s, "init": None}), "utf-8")
    with pytest.raises(ValueError, match="h2-gen-0-n3: its supervised run is not fine-tuned"):
        h2.h2(tmp_path)
    p.write_text(json.dumps({**s, "init": {**s["init"], "sha256": sha("sft-m")}}), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["none", "rl", "gen"]


def test_other_commit(tmp_path: Path):
    # one arm fine-tuned at another commit, the others alike
    tree(tmp_path, ("none", "rl", "gen"), 1)
    p = tmp_path / "h2-gen-0" / "run.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**s, "commit": "2" * 40}), "utf-8")
    msg = f"supervised runs from 2 commits: {'1' * 40}, {'2' * 40}"
    with pytest.raises(ValueError, match=msg):
        h2.h2(tmp_path)
    # the rl runs' commit is not the supervised runs'
    p.write_text(json.dumps(s), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["none", "rl", "gen"]


def test_other_train_data(tmp_path: Path):
    # one arm fine-tuned on another training file, or with another validation file
    tree(tmp_path, ("none", "rl"), 1)
    p = tmp_path / "h2-rl-0" / "run.json"
    for split, what in (("train", "training"), ("val", "validation")):
        s = json.loads(p.read_text(encoding="utf-8"))
        other = {**s["data"], split: {**s["data"][split], "sha256": sha("other")}}
        p.write_text(json.dumps({**s, "data": other}), "utf-8")
        ds = ", ".join(sorted([s["data"][split]["sha256"], sha("other")]))
        with pytest.raises(ValueError, match=f"supervised runs from 2 {what} files: {ds}"):
            h2.h2(tmp_path)
        p.write_text(json.dumps(s), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["none", "rl"]


def test_base_run_digest(tmp_path: Path):
    # the base run file beside the checkpoint, retrained since or of another checkpoint: its
    # recorded digest not the one the fine-tune started from
    tree(tmp_path, ("rl",), 1)
    q = Path(INIT).parent / "run.json"
    b = json.loads(q.read_text(encoding="utf-8"))
    for got in (sha("retrained"), None):
        q.write_text(json.dumps({**b, "checkpoint_sha256": got}), "utf-8")
        msg = f"h2-rl-0-n3: its base run {q} left checkpoint sha256 {got}, the fine-tune "
        msg += sha("sft-m")
        with pytest.raises(ValueError, match=re.escape(msg)):
            h2.h2(tmp_path)
    q.write_text(json.dumps(b), "utf-8")
    assert [x["arm"] for x in h2.h2(tmp_path)["h2"]] == ["rl"]
