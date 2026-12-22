"""the learning-rate sweep from run files written by hand in the rl driver's shape: the counts, the
rule and its ties, the rates, the refusals, the command; the fine-tune peak sweep from run files in
sft's shape: the choice, its ties, missing runs, the refusals, the choice file, the command"""

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from nd_sandbox.data.augment import FILES, GEN_VAL
from nd_sandbox.eval import sweep
from nd_sandbox.eval.contract import AUG_PASSES, AUG_SHARE, P_SAMPLES, P_TEMPERATURE, SEEDS
from nd_sandbox.eval.sweep import PEAKS, RATES
from nd_sandbox.model import sft
from nd_sandbox.rl.grpo import SYSTEM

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


# the base run's learning rate; each peak's last validation and held-out losses at seed 0, one
# tenth more on the validation loss per seed
BASE_LR = 1e-3
LOSS = {0.1: (2.0, 3.0), 0.5: (1.5, 2.5), 1.0: (1.6, 2.6), 2.0: (2.5, 3.5)}
DATA = {"train": "train.jsonl", "val": "val.jsonl", "aug": FILES["gen"], "aug_val": GEN_VAL}


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ft_base(tmp: Path) -> str:
    # the base run file beside the init checkpoint, the data carded
    init = tmp / "sft-m" / "ckpt.pt"
    r = {"config": {"learning_rate": BASE_LR}, "checkpoint_sha256": sha("sft-m")}
    write(tmp, "sft-m", r)
    md = sft.CARD
    lines = "".join(f"| {f} | 10 | `{sha(f)}` |\n" for f in DATA.values())
    md.write_text(md.read_text(encoding="utf-8") + lines, "utf-8")
    return str(init)


def ft_make(
    init: str,
    peak: float,
    seed: int,
    val: float,
    held: float,
    start: tuple[float, float] = (9.0, 9.0),
) -> dict[str, Any]:
    # a finished fine-tune of the generator arm in sft's run file shape, its losses at iter 0 start
    c = {
        "seed": seed,
        "out_dir": f"runs/sweep/ft-{peak}-{seed}",
        "init": init,
        "arm": "gen",
        "aug_file": FILES["gen"],
        "aug_val_file": GEN_VAL,
        "aug_share": AUG_SHARE,
        "aug_passes": AUG_PASSES,
        "ft_peak": peak,
        "learning_rate": peak * BASE_LR,
        "max_iters": 9,
    }
    return {
        "config": c,
        "commit": "1" * 40,
        "clean": True,
        "stopped": "max_iters",
        "seed": seed,
        "init": {"path": init, "sha256": sha("sft-m")},
        "data": {k: {"path": f"data/{f}", "rows": 10, "sha256": sha(f)} for k, f in DATA.items()},
        "evals": [
            {"iter": 0, "val": start[0], "aug_val": start[1]},
            {"iter": 9, "val": val, "aug_val": held},
        ],
    }


def ft_runs(root: Path, init: str, losses: dict[float, tuple[float, float]] = LOSS) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for x, (v, a) in losses.items():
        for s in range(SEEDS):
            write(root, f"ft-{x}-{s}", ft_make(init, x, s, v + s / 10, a))
    return root


def test_ft_choice(tmp_path: Path):
    init = ft_base(tmp_path)
    root = ft_runs(tmp_path / "a", init)
    f = sweep.ft(root)
    # the mean of the two losses each over its start 9, so means 2.55, 2.05, 2.15 and 3.05 over 9:
    # the lowest
    assert f["chosen"] == 0.5
    assert [(y["peak"], y["seeds"]) for y in f["peaks"]] == [(x, SEEDS) for x in PEAKS]
    means = [2.55 / 9, 2.05 / 9, 2.15 / 9, 3.05 / 9]
    assert [y["mean"] for y in f["peaks"]] == pytest.approx(means)
    assert len(f["runs"]) == len(PEAKS) * SEEDS
    one = {"peak": 0.1, "seed": 1, "steps": 9, "val0": 9.0, "val": 2.1, "aug_val0": 9.0}
    assert f["runs"][1] == {**one, "aug_val": 3.0, "loss": pytest.approx((2.1 / 9 + 3.0 / 9) / 2)}
    assert f["sha256"] == {p.as_posix(): digest(p) for p in root.rglob("run.json")}
    assert (f["root"], f["init_sha256"]) == (root.as_posix(), sha("sft-m"))
    assert f["skipped"] == []
    text = sweep.ft_md(f)
    head = "| peak | seed | steps | val at 0 | val | aug_val at 0 | aug_val | loss |\n"
    assert text.startswith(head + "|---|---|---|---|---|---|---|---|\n")
    assert "| 0.1 | 1 | 9 | 9.0000 | 2.1000 | 9.0000 | 3.0000 | 0.2833 |" in text
    assert "| 0.5 | 3 of 3 | 0.2278 | yes |" in text
    assert "| 2.0 | 3 of 3 | 0.3389 |  |" in text
    assert text.endswith("\n\nchosen: 0.5, of 0.1, 0.5, 1.0, 2.0\n")
    # a tie: the smaller peak, at the grid's edge
    tie = {**LOSS, 0.1: LOSS[0.5]}
    f = sweep.ft(ft_runs(tmp_path / "b", init, tie))
    assert f["chosen"] == 0.1
    assert sweep.ft_md(f).endswith("\n\nchosen: 0.1, of 0.1, 0.5, 1.0, 2.0, at the grid's edge\n")
    # a small validation loss doubled and a large held-out one halved: their plain mean would pick
    # 2.0, each over its start picks 0.5
    probe = {0.1: (0.027, 1.0), 0.5: (0.030, 0.8), 1.0: (0.040, 0.6), 2.0: (0.054, 0.5)}
    sc = tmp_path / "scale"
    for x, (v, a) in probe.items():
        for s in range(SEEDS):
            write(sc, f"ft-{x}-{s}", ft_make(init, x, s, v, a, (0.0268, 1.2)))
    rel = {x: v / 0.0268 + a / 1.2 for x, (v, a) in probe.items()}
    assert min(rel, key=lambda x: rel[x]) == 0.5
    assert min(probe, key=lambda x: sum(probe[x])) == 2.0
    assert sweep.ft(sc)["chosen"] == 0.5
    # a run missing: that peak without a mean, none chosen
    (root / "ft-2.0-1" / "run.json").unlink()
    f = sweep.ft(root)
    assert f["chosen"] is None
    assert [(y["seeds"], y["mean"] is None) for y in f["peaks"]] == [(3, False)] * 3 + [(2, True)]
    text = sweep.ft_md(f)
    assert "| 2.0 | 2 of 3 | not measured |  |" in text
    note = "\n\nno peak chosen: the sweep asks every peak of 0.1, 0.5, 1.0, 2.0 at seeds 0 to 2\n"
    assert text.endswith(note)
    # an rl run file skipped
    write(root, "lr-0", make(1e-5, RUNS[1e-5]))
    assert sweep.ft(root)["skipped"] == ["lr-0"]
    assert sweep.ft(ft_runs(tmp_path / "c", init, {}))["chosen"] is None


def test_ft_system(tmp_path: Path):
    # one system for every peak and seed: device, gpu, determinism and versions
    init = ft_base(tmp_path)
    over: list[tuple[str, Any]] = [
        ("device", "cuda"),
        ("gpu", "other"),
        ("deterministic", True),
        ("versions", {"torch": "0"}),
    ]
    for k, v in over:
        root = ft_runs(tmp_path / k, init)
        p = root / "ft-2.0-1" / "run.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        r[k] = v
        p.write_text(json.dumps(r), encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(f"ft-2.0-1: {k} {v}, ft-0.1-0 has None")):
            sweep.ft(root)


def test_ft_refuses(tmp_path: Path):
    init = ft_base(tmp_path)
    cases: list[tuple[Callable[[dict[str, Any]], None], str]] = [
        (lambda r: r.update(clean=False), "unfinished or not from a clean tree"),
        (lambda r: r.update(stopped=None), "unfinished or not from a clean tree"),
        (lambda r: r.update(init=None), "not a fine-tune"),
        (lambda r: r["config"].update(aug_share=0.5), "aug_share 0.5, ft-0.1-0 has 0.3"),
        (lambda r: r["evals"][0].update(iter=1), "ft-2.0-1: first eval at iter 1, not 0"),
        (lambda r: r.update(commit="2" * 40), "run files from 2 commits"),
        (lambda r: r["init"].update(sha256=sha("x")), f"init sha256 {sha('x')}, ft-0.1-0 has"),
        (lambda r: r["data"]["aug_val"].update(sha256=sha("x")), "other data than ft-0.1-0"),
        (lambda r: r["config"].update(learning_rate=1.0), "learning_rate 1.0, not 2.0 times"),
        (lambda r: r["config"].update(seed=3), r"peak 2\.0, seed 3, not of"),
        (lambda r: r["config"].update(seed=0), r"a second run at peak 2\.0, seed 0"),
    ]
    for i, (f, msg) in enumerate(cases):
        root = ft_runs(tmp_path / f"r{i}", init)
        p = root / "ft-2.0-1" / "run.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        f(r)
        p.write_text(json.dumps(r), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            sweep.ft(root)
    # every run off the generator arm, at a peak outside PEAKS, on uncarded data, or beside a base
    # run file of another checkpoint
    root = tmp_path / "rl"
    for s in range(SEEDS):
        r = ft_make(init, 0.1, s, 1.0, 1.0)
        r["config"]["aug_val_file"] = ""
        write(root, f"ft-{s}", r)
    with pytest.raises(ValueError, match=r"ft-0: arm, file and validation file \('gen', 'h2-gen"):
        sweep.ft(root)
    root = tmp_path / "odd"
    r = ft_make(init, 0.3, 0, 1.0, 1.0)
    write(root, "ft-0", r)
    with pytest.raises(ValueError, match=r"ft-0: peak 0\.3, seed 0, not of \(0\.1"):
        sweep.ft(root)
    root = tmp_path / "card"
    r = ft_make(init, 0.1, 0, 1.0, 1.0)
    r["data"]["train"]["rows"] = 11
    write(root, "ft-0", r)
    with pytest.raises(RuntimeError, match=r"train\.jsonl: 11 rows, sha256 .*, not in the card"):
        sweep.ft(root)
    root = ft_runs(tmp_path / "base", init)
    write(tmp_path, "sft-m-2", {"config": {"learning_rate": 1.0}, "checkpoint_sha256": sha("y")})
    for p in root.rglob("run.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        r["config"]["init"] = str(tmp_path / "sft-m-2" / "ckpt.pt")
        p.write_text(json.dumps(r), encoding="utf-8")
    msg = f"its base run .*sft-m-2.run.json left checkpoint sha256 {sha('y')}, the fine-tune"
    with pytest.raises(ValueError, match=msg):
        sweep.ft(root)
    with pytest.raises(ValueError, match="none: not a directory"):
        sweep.ft(tmp_path / "none")
    # every run without a training file, so no recipe to tie the fine-tunes to
    root = tmp_path / "notrain"
    for s in range(SEEDS):
        r = ft_make(init, 0.1, s, 1.0, 1.0)
        del r["data"]["train"]
        write(root, f"ft-{s}", r)
    with pytest.raises(ValueError, match="ft-0: no training or validation file recorded"):
        sweep.ft(root)
    # every run off the contract's share and passes, so they agree
    root = tmp_path / "share"
    for s in range(SEEDS):
        r = ft_make(init, 0.1, s, 1.0, 1.0)
        r["config"]["aug_passes"] = 2
        write(root, f"ft-{s}", r)
    with pytest.raises(ValueError, match=r"ft-0: share and passes \(0\.3, 2\), the contract's"):
        sweep.ft(root)


def test_ft_base_before_digest(tmp_path: Path):
    # a base run file from before checkpoint_sha256, tied to the init by the checkpoint's own best
    # eval and config
    ft_base(tmp_path)
    ck = tmp_path / "old" / "ckpt.pt"
    cfg = {"learning_rate": BASE_LR, "max_iters": 100}
    b = {"config": cfg, "best_iter": 90, "best_val_loss": 0.25}
    write(tmp_path, "old", b)
    torch.save({"iter_num": 90, "best_val_loss": 0.25, "config": cfg, "model": {}}, ck)
    root = ft_runs(tmp_path / "a", str(ck))
    for p in root.rglob("run.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        r["init"]["sha256"] = digest(ck)
        p.write_text(json.dumps(r), encoding="utf-8")
    f = sweep.ft(root)
    assert (f["chosen"], f["init_sha256"]) == (0.5, digest(ck))
    # another best eval or config than the checkpoint's, or another checkpoint than the runs'
    for k, x in (("best_iter", 80), ("best_val_loss", 0.5), ("config", {**cfg, "max_iters": 9})):
        (tmp_path / "old" / "run.json").write_text(json.dumps({**b, k: x}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"ckpt\.pt not the best eval and config of its base"):
            sweep.ft(root)
    (tmp_path / "old" / "run.json").write_text(json.dumps(b), encoding="utf-8")
    ck.write_bytes(ck.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=f"ckpt.pt has sha256 {digest(ck)}, the fine-tune"):
        sweep.ft(root)


def test_ft_main(tmp_path: Path):
    init = ft_base(tmp_path)
    root = ft_runs(tmp_path / "runs", init)
    f = sweep.main([str(root), "--ft", f"--out={tmp_path / 'a'}"])
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["ft.json", "ft.md"]
    choice = tmp_path / "a" / "ft.json"
    assert json.loads(choice.read_bytes()) == f == sweep.ft(root)
    assert (tmp_path / "a" / "ft.md").read_bytes() == sweep.ft_md(f).encode()
    # the choice file: its peak, init and recipe, the first run's config but what a fine-tune may
    # change, its files, commit and system, while its run files stand and give it again
    recipe = {"config": {"init": init, "aug_share": AUG_SHARE, "aug_passes": AUG_PASSES}}
    recipe |= {"train": sha("train.jsonl"), "val": sha("val.jsonl")}
    recipe |= {"commit": "1" * 40, "system": dict.fromkeys(SYSTEM)}
    assert sweep.peak(choice) == (0.5, sha("sft-m"), recipe)
    raw = choice.read_bytes()
    tamper = (("chosen", 2.0), ("init_sha256", sha("x")), ("root", str(tmp_path / "a")))
    for k, x in (*tamper, ("recipe", {**recipe, "train": sha("x")})):
        choice.write_text(json.dumps({**f, k: x}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"ft\.json: not the sweep of "):
            sweep.peak(choice)
    choice.write_text(json.dumps({**f, "sha256": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"ft\.json: no run files"):
        sweep.peak(choice)
    choice.write_bytes(raw)
    p = root / "ft-1.0-2" / "run.json"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=f"{re.escape(p.as_posix())} has sha256 {digest(p)}, the"):
        sweep.peak(choice)
    p.unlink()
    with pytest.raises(ValueError, match="has sha256 None, the choice"):
        sweep.peak(choice)
    # none chosen
    sweep.main([str(root), "--ft", f"--out={tmp_path / 'b'}"])
    with pytest.raises(ValueError, match=r"ft\.json: no peak chosen"):
        sweep.peak(tmp_path / "b" / "ft.json")


def test_ft_tied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a fine-tune of the sweep's recipe: its system the sweep's, and at another commit only with
    # no file changed since that a fine-tune runs, as git lists them
    init = ft_base(tmp_path)
    recipe = sweep.ft(ft_runs(tmp_path / "runs", init))["recipe"]
    calls: list[tuple[str, ...]] = []
    out = {"diff": "nd_sandbox/model/sft.py"}

    def git(*a: str) -> str:
        calls.append(a)
        return out["diff"]

    monkeypatch.setattr(sft, "git", git)
    s = ft_make(init, 0.5, 0, 1.0, 1.0)
    sweep.tied("x", s, recipe)
    assert calls == []
    s["commit"] = "2" * 40
    out["diff"] = "docs/data.md\nconfigs/h3_accumulate.py\nnd_sandbox/eval/h3.py\nnd_sandbox/rl/a"
    sweep.tied("x", s, recipe)
    assert calls == [("diff", "--name-only", "1" * 40, "2" * 40)]
    code = (
        "nd_sandbox/bounds.py",
        "nd_sandbox/logic/verifier.py",
        "nd_sandbox/data/tokenizer.py",
        "nd_sandbox/model/gpt.py",
        "configs/sft_m.py",
    )
    for f in code:
        out["diff"] = f"docs/data.md\n{f}"
        msg = f"x: of other recipe than the peak sweep's: {f}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            sweep.tied("x", s, recipe)
    out["diff"] = ""
    for k, v in (("gpu", "other"), ("deterministic", True), ("versions", {"torch": "0"})):
        msg = f"x: of other recipe than the peak sweep's: {k}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            sweep.tied("x", {**s, k: v}, recipe)
