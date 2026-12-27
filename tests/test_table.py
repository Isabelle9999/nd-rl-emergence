"""the table from run files: real training and pass@k runs joined per seed, the fraction of seeds
bounded, and every run set it refuses: dirty, two commits, a repeated seed, a seed sampled at
another, a changed checkpoint, unfinished or shortened training, other data, other config, other
sampling, a file that is not a pass@k run"""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from nd_sandbox.eval import passk, table
from nd_sandbox.eval.contract import P_SAMPLES
from nd_sandbox.eval.reach import bounded
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.verifier import header
from nd_sandbox.model import sft
from nd_sandbox.model.sft import configure, train

CORPUS = Path(__file__).parent / "corpus"
CONFIGS = Path(__file__).parent.parent / "configs"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def row(name: str, bucket: str) -> dict[str, Any]:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines()
    text = " ".join(" ".join(x for x in lines if not x.startswith("#")).split())
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    k = key(g, ps)
    return {
        "key": k,
        "goal": show(g),
        "prems": [show(p) for p in ps],
        "text": text,
        "bucket": bucket,
    }


def put(path: Path, f: Callable[[dict[str, Any]], object]) -> None:
    # a run file with a field changed
    run = json.loads(path.read_text(encoding="utf-8"))
    f(run)
    path.write_text(json.dumps(run), encoding="utf-8")


def copy(tmp: Path, p: Path, name: str) -> tuple[Path, Path]:
    # a scored run and a copy of its training directory
    s = json.loads(p.read_text(encoding="utf-8"))
    d = tmp / name
    shutil.copytree(Path(s["checkpoint"]["path"]).parent, d)
    s["checkpoint"]["path"] = str(d / "ckpt.pt")
    out = tmp / f"{name}.json"
    out.write_text(json.dumps(s), encoding="utf-8")
    return out, d / "run.json"


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    # two seeds of one size, each scored once
    def git(*args: str) -> str:
        return "" if args[0] == "status" else "c0"

    monkeypatch.setattr(sft, "git", git)
    monkeypatch.setattr(passk, "git", git)
    rs = [
        {**row("pos/impi.txt", "a"), "split": "rl-test"},
        {**row("pos/andi.txt", "b"), "split": "rl-test"},
    ]
    raw = "".join(json.dumps(x) + "\n" for x in rs).encode()
    digest = hashlib.sha256(raw).hexdigest()
    md = tmp_path / "data.md"
    md.write_text(
        "".join(f"| {f} | 2 | `{digest}` |\n" for f in ("train.jsonl", "val.jsonl", "rows.jsonl")),
        encoding="utf-8",
    )
    monkeypatch.setattr(sft, "CARD", md)
    for f in ("train.jsonl", "val.jsonl", "rows.jsonl"):
        (tmp_path / f).write_bytes(raw)
    out: list[Path] = []
    for seed in (0, 1):
        ck = train(
            configure(
                [
                    str(CONFIGS / "sft_s.py"),
                    "--n_layer=1",
                    "--n_head=2",
                    "--n_embd=32",
                    "--device=cpu",
                    "--batch_size=2",
                    "--eval_iters=1",
                    "--warmup_iters=0",
                    "--max_epochs=2",
                    "--eval_interval=1",
                    "--train_size=2",
                    f"--seed={seed}",
                    f"--data_dir={tmp_path}",
                    f"--out_dir={tmp_path / f'sft{seed}'}",
                ]
            )
        )["checkpoint"]
        d = tmp_path / f"p{seed}"
        passk.main(
            [
                ck,
                str(tmp_path / "rows.jsonl"),
                "--device=cpu",
                "--n=4",
                "--split=rl-test",
                f"--seed={seed}",
                f"--out_dir={d}",
            ]
        )
        out.append(d / "run.json")
    return out


def test_table(
    runs: list[Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    # the fixture's two seeds as the contract's
    monkeypatch.setattr(table, "SEEDS", 2)
    s = [json.loads(p.read_text(encoding="utf-8")) for p in runs]
    t = [
        json.loads((Path(x["checkpoint"]["path"]).parent / "run.json").read_text(encoding="utf-8"))
        for x in s
    ]
    for b in (4, 5):
        got = table.table(runs, b)
        assert [(r["bucket"], r["seeds"]) for r in got] == [("a", [0, 1]), ("b", [0, 1])]
        for r in got:
            v = [x["result"]["bucket"][r["bucket"]] for x in s]
            assert r["size"] == "1x2x32"
            assert r["train_size"] == 2
            assert (r["rows"], r["split"], r["theorems"]) == ("rows.jsonl", "rl-test", 1)
            assert r["reached"] == [x["reached"] for x in v]
            assert r["upper"] == [x["upper"] for x in v]
            assert r["pass@1"] == [x["result"]["pass"]["pass@1"] for x in s]
            assert r["val_loss"] == [x["best_val_loss"] for x in t]
            # every theorem has 4 samples: none at budget 5
            assert r["bounded"] == sum(x["reached"] == 0 and bounded(4, 0, b) for x in v)
            if b == 5:
                assert r["bounded"] == 0
    rows = table.main([*map(str, runs), "--budget=4"])
    text = capsys.readouterr().out
    assert text == "runs at commit c0, printed at commit c0, clean tree\n" + table.card(rows)
    lines = text.splitlines()
    assert len(lines) == 5
    r = rows[0]
    assert lines[3].startswith(
        f"| 1x2x32 | 2 | rows.jsonl | rl-test | a | 1 | 0 / 1 |"
        f" {r['reached'][0]} / {r['reached'][1]} |"
    )
    assert f" {r['bounded']}/2 |" in lines[3]
    with pytest.raises(SystemExit):
        table.main([str(runs[0])])


def test_header_commit(
    runs: list[Path], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    # the runs' commit, the printing code's commit and clean flag, each seed's scored checkpoint
    cks = [json.loads(p.read_text(encoding="utf-8"))["checkpoint"]["path"] for p in runs]
    sums = [hashlib.sha256(Path(c).read_bytes()).hexdigest() for c in cks]
    rows = table.main([*map(str, runs), "--budget=4"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "runs at commit c0, printed at commit c0, clean tree"
    assert [r["commit"] for r in rows] == ["c0", "c0"]
    assert lines[1].endswith(" | val loss | checkpoint sha256 |")
    assert [r["sha256"] for r in rows] == [sums, sums]
    assert all(x.endswith(f" | {sums[0]} / {sums[1]} |") for x in lines[3:])

    def git(*args: str) -> str:
        return " M x" if args[0] == "status" else "c1"

    monkeypatch.setattr(sft, "git", git)
    table.main([*map(str, runs), "--budget=4"])
    # printed later than the runs, each commit labelled
    got = capsys.readouterr().out.splitlines()[0]
    assert got == "runs at commit c0, printed at commit c1, dirty tree"


def test_seeds(runs: list[Path], monkeypatch: pytest.MonkeyPatch):
    # fewer, other or more seeds than the contract's
    assert [r["bounded"] for r in table.table(runs, 4)] == [None, None]
    monkeypatch.setattr(table, "SEEDS", 2)
    for ps in (runs[:1], runs[1:]):
        rows = table.table(ps, 4)
        assert [r["bounded"] for r in rows] == [None, None]
        lines = table.card(rows).splitlines()
        assert all(" not measured |" in x for x in lines[2:])
        assert not any(re.search(r" \d+/1 \|", x) for x in lines[2:])
    monkeypatch.setattr(table, "SEEDS", 1)
    assert [r["bounded"] for r in table.table(runs, 4)] == [None, None]
    assert [r["bounded"] for r in table.table(runs[1:], 4)] == [None, None]
    assert all(r["bounded"] in (0, 1) for r in table.table(runs[:1], 4))


def test_refused(runs: list[Path], tmp_path: Path):
    p0, p1 = runs

    def refused(paths: list[Path], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            table.table(paths, 4)

    refused([], "no run files")
    with pytest.raises(ValueError, match="budget 0"):
        table.table(runs, 0)
    # the same run twice, a seed repeated in another directory
    refused([p0, p0], "seed 0 scored twice")
    dup, tr = copy(tmp_path, p1, "dup")
    put(tr, lambda r: r.update(seed=0))
    refused([p0, dup], re.escape(f"{tr.parent}: seed 0 already trained in "))
    # sampled at another seed than its training seed
    q, _ = copy(tmp_path, p1, "sampling")
    put(q, lambda r: r.update(seed=0))
    refused([p0, q], "sampling seed 0, its training seed 1")
    # dirty, scored or trained
    q, _ = copy(tmp_path, p1, "dirty")
    put(q, lambda r: r.update(clean=False))
    refused([p0, q], "not run on a clean tree")
    q, tr = copy(tmp_path, p1, "dirty-train")
    put(tr, lambda r: r.update(clean=False))
    refused([p0, q], "not run on a clean tree")
    q, tr = copy(tmp_path, p1, "dirty-absent")
    put(tr, lambda r: r.pop("clean"))
    refused([p0, q], "not run on a clean tree")
    # two commits
    q, _ = copy(tmp_path, p1, "commit")
    put(q, lambda r: r.update(commit="c1"))
    refused([p0, q], "from 2 commits: c0, c1")
    q, tr = copy(tmp_path, p1, "commit-train")
    put(tr, lambda r: r.update(commit="c1"))
    refused([q], "from 2 commits")
    # the checkpoint replaced since scoring
    q, tr = copy(tmp_path, p1, "ckpt")
    (tr.parent / "ckpt.pt").write_bytes(b"other")
    refused([p0, q], "is not the checkpoint it scored")
    # training not finished
    q, tr = copy(tmp_path, p1, "unfinished")
    put(tr, lambda r: r.update(stopped=None))
    refused([q], "training did not finish")
    # stopped early, before this schedule
    q, tr = copy(tmp_path, p1, "early")
    put(tr, lambda r: r.update(stopped="early"))
    refused([q], "training did not finish at max_iters")
    # stopped at a max_iters short of its schedule
    q, tr = copy(tmp_path, p1, "short")
    put(tr, lambda r: r.update(epochs=1.0))
    refused([q], re.escape(f"{tr.parent}: 1.0 epochs, its config's max_epochs 2"))
    # a schedule ending past its last step
    q, tr = copy(tmp_path, p1, "decay")
    put(tr, lambda r: r["config"].update(lr_decay_iters=100))
    mx = json.loads(tr.read_text(encoding="utf-8"))["config"]["max_iters"]
    refused([q], re.escape(f"{tr.parent}: lr_decay_iters 100, its max_iters {mx}"))
    # other training data in one condition
    q, tr = copy(tmp_path, p1, "data")
    put(tr, lambda r: r["data"]["val"].update(sha256="0" * 64))
    refused([p0, q], "other training data")
    # other hyperparameters in one condition
    for name, f in (
        ("lr", lambda r: r["config"].update(learning_rate=0.5)),
        ("iters", lambda r: r["config"].update(max_iters=1)),
        ("device", lambda r: r["config"].update(device="cuda")),
    ):
        q, tr = copy(tmp_path, p1, name)
        put(tr, f)
        refused([p0, q], re.escape(f"{tr.parent}: other training config"))
    # its own seed and output directory differ
    q, tr = copy(tmp_path, p1, "config")
    put(tr, lambda r: r["config"].update(out_dir="elsewhere"))
    assert [r["seeds"] for r in table.table([p0, q], 4)] == [[0, 1], [0, 1]]
    # one file scored two ways
    for name, f in (
        ("rows", lambda r: r["data"].update(sha256="0" * 64)),
        ("n", lambda r: r["args"].update(n=5)),
        ("take", lambda r: r["args"].update(take=1)),
    ):
        q, _ = copy(tmp_path, p1, name)
        put(q, f)
        refused([p0, q], "rows.jsonl scored with other rows, samples or take")
    # another split of the same file is its own row
    q, _ = copy(tmp_path, p1, "split")
    put(q, lambda r: r["args"].update(split="rl-train"))
    assert [(r["split"], r["bucket"], r["seeds"]) for r in table.table([p0, q], 4)] == [
        ("rl-test", "a", [0]),
        ("rl-test", "b", [0]),
        ("rl-train", "a", [1]),
        ("rl-train", "b", [1]),
    ]
    # not a finished pass@k run
    for name, f in (
        ("seedless", lambda r: r.pop("seed")),
        ("running", lambda r: r.update(result=None)),
        ("likelihood", lambda r: r.update(result={"k": {"logprob": 0.0}})),
    ):
        q, _ = copy(tmp_path, p1, name)
        put(q, f)
        refused([q], "not a finished pass@k run")


def test_other_chunk(runs: list[Path], tmp_path: Path):
    # a seed re-scored at another chunk, or with none recorded
    p0, p1 = runs
    for name, f in (
        ("chunk", lambda r: r["args"].update(chunk=7)),
        ("chunkless", lambda r: r["args"].pop("chunk")),
    ):
        q, _ = copy(tmp_path, p1, name)
        put(q, f)
        ch = json.loads(q.read_text(encoding="utf-8"))["args"].get("chunk")
        with pytest.raises(ValueError, match=f"sampled in chunks of {ch}, passk's {P_SAMPLES}"):
            table.table([p0, q], 4)
    assert len(table.table([p0, p1], 4)) == 2


def test_other_device(runs: list[Path], tmp_path: Path):
    # one seed of a condition sampled on another device
    p0, p1 = runs
    q, _ = copy(tmp_path, p1, "device")
    put(q, lambda r: r.update(device="cuda"))
    with pytest.raises(ValueError, match="sampled on cuda, its condition's other seeds on cpu"):
        table.table([p0, q], 4)
    # alone, or every seed alike
    assert [r["seeds"] for r in table.table([q], 4)] == [[1], [1]]
    r, _ = copy(tmp_path, p0, "device0")
    put(r, lambda x: x.update(device="cuda"))
    assert [x["seeds"] for x in table.table([r, q], 4)] == [[0, 1], [0, 1]]


def test_other_gpu(runs: list[Path], tmp_path: Path):
    # one seed of a condition on the same device string, another gpu or library
    p0, p1 = runs
    v = json.loads(p0.read_text(encoding="utf-8"))["versions"]
    for name, f, match in (
        ("gpu", lambda r: r.update(gpu="other"), "gpu other, its condition's other seeds None"),
        (
            "torch",
            lambda r: r["versions"].update(torch="0.0"),
            f"torch 0.0, its condition's other seeds {v['torch']}",
        ),
        ("det", lambda r: r.update(deterministic=not r["deterministic"]), "deterministic "),
        ("cudnn", lambda r: r["versions"].pop("cudnn"), "cudnn absent, "),
    ):
        q, _ = copy(tmp_path, p1, name)
        put(q, f)
        with pytest.raises(ValueError, match=re.escape(f"{q}: {match}")):
            table.table([p0, q], 4)
    # or trained on another gpu or library
    for name, f, match in (
        ("tgpu", lambda r: r.update(gpu="other"), "gpu other, its condition's other seeds None"),
        ("tcudnn", lambda r: r["versions"].pop("cudnn"), "cudnn absent, "),
    ):
        q, tr = copy(tmp_path, p1, name)
        put(tr, f)
        with pytest.raises(ValueError, match=re.escape(f"{tr.parent}: {match}")):
            table.table([p0, q], 4)
    # alone, or every seed alike
    q, _ = copy(tmp_path, p1, "gpu1")
    put(q, lambda r: r.update(gpu="other"))
    assert [r["seeds"] for r in table.table([q], 4)] == [[1], [1]]
    r, _ = copy(tmp_path, p0, "gpu0")
    put(r, lambda x: x.update(gpu="other"))
    assert [x["seeds"] for x in table.table([r, q], 4)] == [[0, 1], [0, 1]]
