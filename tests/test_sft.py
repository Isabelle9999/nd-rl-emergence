"""supervised training on cpu: the masked targets, the schedule, overfitting, seeds, the run file,
the dataset card, the overrides, the block limit, no early stopping, the learning rate, gradient
accumulation and clipping"""

import copy
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from contextlib import nullcontext
from itertools import pairwise, permutations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nd_sandbox.bounds import ATOMS, BLOCK_SIZE
from nd_sandbox.data.splits import SIZES, VAL
from nd_sandbox.data.tokenizer import IDS, PAD, encode
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.model.sft import CONFIG, batch, card, configure, get_lr, load, train

# the real card, before a test points it at its own
CARD = sft.CARD
CONFIGS = Path(__file__).parent.parent / "configs"
POS = sorted((Path(__file__).parent / "corpus" / "pos").glob("*.txt"))
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
TINY = (
    "--n_layer=1",
    "--n_head=2",
    "--n_embd=32",
    "--device=cpu",
    "--batch_size=8",
    "--eval_iters=2",
    "--warmup_iters=0",
)
NOPROBE = (
    "import torch\ndef boom():\n    raise RuntimeError('cuda probed')\n"
    "torch.cuda.is_available = boom\nfrom nd_sandbox.model import sft\n"
    "print(sft.CONFIG['device'], sft.CONFIG['dtype'])"
)


def proof(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def write(path: Path, texts: list[str]) -> bytes:
    raw = "".join(json.dumps({"key": str(i), "text": t}) + "\n" for i, t in enumerate(texts))
    path.write_bytes(raw.encode())
    return raw.encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def listed(md: Path, *rows: tuple[str, int, str]) -> None:
    md.write_text("".join(f"| {f} | {n} | `{d}` |\n" for f, n, d in rows), encoding="utf-8")


@pytest.fixture(autouse=True)
def tmp_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # temporary data, a temporary card
    monkeypatch.setattr(sft, "CARD", tmp_path / "data.md")


def setup(tmp: Path, n: int = 8, train_rows: list[str] | None = None) -> None:
    texts = [proof(p) for p in POS[:n]]
    tr = write(tmp / "train.jsonl", train_rows or texts)
    va = write(tmp / "val.jsonl", texts)
    # every training prefix and the validation file
    lines = tr.splitlines(keepends=True)
    pre = [("train.jsonl", k, sha(b"".join(lines[:k]))) for k in range(1, len(lines) + 1)]
    listed(tmp / "data.md", *pre, ("val.jsonl", len(texts), sha(va)))


def record(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[torch.optim.Optimizer]]:
    # at each step, before the update: every group's lr and every gradient
    seen: list[dict[str, Any]] = []
    opts: list[torch.optim.Optimizer] = []
    make = GPT.configure_optimizers

    def wrap(self: GPT, *a: Any) -> torch.optim.Optimizer:
        opt = make(self, *a)
        step = opt.step

        def rec(*b: Any, **k: Any) -> Any:
            ps = [p for g in opt.param_groups for p in g["params"]]
            grads = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in ps]
            seen.append({"lr": [g["lr"] for g in opt.param_groups], "grad": grads})
            return step(*b, **k)

        monkeypatch.setattr(opt, "step", rec)
        opts.append(opt)
        return opt

    monkeypatch.setattr(GPT, "configure_optimizers", wrap)
    return seen, opts


def weights(opt: torch.optim.Optimizer) -> list[torch.Tensor]:
    return [p.detach().clone() for g in opt.param_groups for p in g["params"]]


def norm(grads: list[torch.Tensor]) -> float:
    return float(torch.linalg.vector_norm(torch.cat([x.flatten() for x in grads])))


def cfg(tmp: Path, *over: str) -> dict[str, Any]:
    return configure(
        [
            str(CONFIGS / "sft_s.py"),
            *TINY,
            f"--data_dir={tmp}",
            f"--out_dir={tmp / 'out'}",
            "--train_size=8",
            *over,
        ]
    )


def test_targets_mask_prompt(tmp_path: Path):
    texts = [proof(p) for p in POS]
    write(tmp_path / "rows.jsonl", texts)
    rows, _ = load(tmp_path / "rows.jsonl")
    x, y = batch(rows, torch.arange(len(texts)))
    longest = max(len(encode(t)) for t in texts)
    assert x.shape == y.shape == (len(texts), longest - 1)
    for k, t in enumerate(texts):
        ids = encode(t)
        n, s = len(ids), ids.index(IDS["START"])
        assert x[k, : n - 1].tolist() == ids[:-1]
        # the prompt and START
        assert (y[k, :s] == -1).all()
        # each proof token is the next input
        assert y[k, s : n - 1].tolist() == ids[s + 1 :]
        assert y[k, s : n - 2].tolist() == x[k, s + 1 : n - 1].tolist()
        assert ids[s + 1] == IDS["1"]
        assert ids[-1] == IDS["QED"]
        # padding
        assert (x[k, n - 1 :] == IDS[PAD]).all()
        assert (y[k, n - 1 :] == -1).all()
        assert int((y[k] != -1).sum()) == n - 1 - s
    write(tmp_path / "bad.jsonl", ["GOAL p PREMS p ; 1 p PREM . QED"])
    with pytest.raises(ValueError, match="no START"):
        load(tmp_path / "bad.jsonl")


def test_lr_schedule():
    c = configure([str(CONFIGS / "sft_s.py")])
    w, d = c["warmup_iters"], c["lr_decay_iters"]
    lrs = [get_lr(i, c) for i in range(d + 100)]
    assert all(a < b for a, b in pairwise(lrs[: w + 1]))
    assert lrs[0] == c["learning_rate"] / (w + 1)
    assert lrs[w] == c["learning_rate"]
    assert all(a > b for a, b in pairwise(lrs[w : d + 1]))
    assert lrs[d] == pytest.approx(c["min_lr"])
    assert lrs[(w + d) // 2] == pytest.approx((c["learning_rate"] + c["min_lr"]) / 2, rel=1e-3)
    assert all(x == c["min_lr"] for x in lrs[d + 1 :])


def test_overfits(tmp_path: Path):
    setup(tmp_path)
    run = train(
        cfg(
            tmp_path,
            "--max_iters=40",
            "--eval_interval=40",
            "--learning_rate=0.01",
            "--lr_decay_iters=40",
            "--min_lr=0.001",
        )
    )
    first, last = run["evals"][0], run["evals"][-1]
    assert [first["iter"], last["iter"]] == [0, 40]
    assert last["train"] < first["train"] / 3


def test_seed_repeats(tmp_path: Path):
    setup(tmp_path)
    over = ("--max_iters=4", "--eval_interval=2", "--gradient_accumulation_steps=2")
    a = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'a'}"))
    b = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'b'}"))
    c = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'c'}", "--seed=1"))
    assert [e["iter"] for e in a["evals"]] == [0, 2, 4]
    assert a["evals"] == b["evals"]
    assert a["evals"] != c["evals"]
    assert a["evals"][0]["train"] != c["evals"][0]["train"]


def test_seed_init_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    setup(tmp_path)
    seen: list[list[int]] = []
    evals: list[list[int]] = []

    def wrap(rows: Any, ix: torch.Tensor, device: str = "cpu") -> Any:
        # training batches apart, evals run without grad
        (seen if torch.is_grad_enabled() else evals).append(ix.tolist())
        return batch(rows, ix, device)

    monkeypatch.setattr(sft, "batch", wrap)
    init: list[dict[str, torch.Tensor]] = []
    order: list[list[list[int]]] = []
    for d, s in (("a", 0), ("b", 0), ("c", 1)):
        # no step: the initial weights; a decay past it, so no empty one
        over = ("--max_iters=0", "--lr_decay_iters=1", f"--seed={s}")
        run = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / d}"))
        init.append(torch.load(run["checkpoint"])["model"])
        assert seen == []
        over = ("--max_iters=3", "--gradient_accumulation_steps=2", f"--seed={s}")
        evals.clear()
        train(cfg(tmp_path, *over, f"--out_dir={tmp_path / (d + 'x')}"))
        # the eval stream not the training one
        assert evals[0] != seen[0]
        order.append(seen[:])
        seen.clear()
    a, b, c = init
    mats = [k for k in a if a[k].dim() == 2]
    assert mats
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not any(torch.equal(a[k], c[k]) for k in mats)
    assert len(order[0]) == 6
    assert order[0] == order[1]
    assert order[0] != order[2]


def test_run_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    setup(tmp_path)
    c = cfg(tmp_path, "--max_iters=3", "--eval_interval=2", "--train_size=5")
    out = Path(c["out_dir"])
    train(c)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert set(run) == {
        "config",
        "commit",
        "clean",
        "init",
        "data",
        "seed",
        "device",
        "dtype",
        "gpu",
        "deterministic",
        "versions",
        "checkpoint",
        "checkpoint_sha256",
        "train_loss",
        "val_loss",
        "best_iter",
        "best_val_loss",
        "epochs",
        "stopped",
        "evals",
    }
    assert run["config"] == c
    assert set(run["config"]) == set(CONFIG)
    here = Path(__file__).parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True)
    assert run["commit"] == head.stdout.strip()
    assert isinstance(run["clean"], bool)
    # a fresh model
    assert run["init"] is None
    raw = (tmp_path / "train.jsonl").read_bytes()
    lines = raw.splitlines(keepends=True)
    assert run["data"]["train"]["sha256"] == hashlib.sha256(b"".join(lines[:5])).hexdigest()
    assert run["data"]["train"]["sha256"] != hashlib.sha256(raw).hexdigest()
    assert run["data"]["train"]["rows"] == 5
    val = (tmp_path / "val.jsonl").read_bytes()
    assert run["data"]["val"] == {
        "path": str(tmp_path / "val.jsonl"),
        "rows": 8,
        "sha256": hashlib.sha256(val).hexdigest(),
    }
    assert run["seed"] == c["seed"] == 0
    assert run["device"] == "cpu"
    # bfloat16 asked, float32 on cpu
    assert c["dtype"] == "bfloat16"
    assert run["dtype"] == "float32"
    # cuda fields null on cpu
    assert run["gpu"] is None
    assert run["deterministic"] is False
    assert run["versions"] == {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": None,
        "cudnn": None,
    }
    assert [e["iter"] for e in run["evals"]] == [0, 2, 3]
    assert run["train_loss"] == run["evals"][-1]["train"]
    assert run["val_loss"] == run["evals"][-1]["val"]
    # three steps of 8 rows over 5
    assert run["epochs"] == 3 * 8 / 5
    assert run["stopped"] == "max_iters"
    best = min(run["evals"], key=lambda e: e["val"])
    assert run["best_iter"] == best["iter"]
    assert run["best_val_loss"] == best["val"]
    assert run["checkpoint"] == str(out / "ckpt.pt")
    # the digest of the checkpoint it leaves
    assert run["checkpoint_sha256"] == hashlib.sha256((out / "ckpt.pt").read_bytes()).hexdigest()
    ck = torch.load(run["checkpoint"])
    assert ck["iter_num"] == run["best_iter"]
    assert ck["best_val_loss"] == run["best_val_loss"]
    assert ck["model_args"]["n_layer"] == 1
    assert ck["config"] == c

    # written at the start, before any step
    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("no save")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(RuntimeError, match="no save"):
        train(cfg(tmp_path, f"--out_dir={tmp_path / 'early'}"))
    early = json.loads((tmp_path / "early" / "run.json").read_text(encoding="utf-8"))
    assert early["train_loss"] is None
    assert early["val_loss"] is None
    for k in ("best_iter", "best_val_loss", "epochs", "stopped"):
        assert early[k] is None
    assert early["evals"] == []
    assert early["data"]["train"] == {
        "path": str(tmp_path / "train.jsonl"),
        "rows": 8,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert early["data"]["val"] == run["data"]["val"]
    with pytest.raises(ValueError, match="8 rows, fewer than 9"):
        train(cfg(tmp_path, "--train_size=9", f"--out_dir={tmp_path / 'short'}"))
    # on cuda, without one: deterministic algorithms, the gpu and its versions
    flags: list[tuple[bool, bool]] = []

    def det(on: bool, warn_only: bool = False) -> None:
        flags.append((on, warn_only))

    monkeypatch.setattr(torch, "use_deterministic_algorithms", det)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: bool(flags))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: f"gpu {d}")
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91002)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert sft.system("cpu")["deterministic"] is False
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    env = sft.system("cuda:1")
    assert flags == [(True, True)]
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert env == {
        "gpu": "gpu cuda:1",
        "deterministic": True,
        "versions": {**run["versions"], "cuda": "12.8", "cudnn": 91002},
    }


def test_card(tmp_path: Path):
    # every built training prefix and the validation file
    assert Path("docs/data.md") == CARD
    cards = card(CARD)
    assert {("train.jsonl", n) for n in SIZES} | {("val.jsonl", VAL)} <= set(cards)
    assert len(cards) == 17
    assert all(len(d) == 64 for d in cards.values())
    setup(tmp_path)
    tr = sha((tmp_path / "train.jsonl").read_bytes())
    va = sha((tmp_path / "val.jsonl").read_bytes())
    md = tmp_path / "data.md"
    assert md == sft.CARD
    over = ("--max_iters=0", "--lr_decay_iters=1")
    listed(md, ("train.jsonl", 8, tr), ("train.jsonl", 5, "0" * 64), ("val.jsonl", 8, va))
    run = train(cfg(tmp_path, *over))
    assert run["data"]["train"]["sha256"] == tr
    assert run["data"]["val"]["sha256"] == va
    # listed with this row count, another digest
    for name, n in (("train.jsonl", 5), ("val.jsonl", 8)):
        listed(md, ("train.jsonl", 8, tr), ("val.jsonl", 8, va), (name, n, "0" * 64))
        out = tmp_path / f"stale-{n}"
        bad = f"{n} rows, sha256 [0-9a-f]{{64}}, the card has 0{{64}}"
        with pytest.raises(ValueError, match=bad):
            train(cfg(tmp_path, *over, f"--train_size={n}", f"--out_dir={out}"))
        assert not (out / "run.json").exists()


def test_uncarded_raises(tmp_path: Path):
    setup(tmp_path)
    raw = (tmp_path / "train.jsonl").read_bytes()
    tr, five = sha(raw), sha(b"".join(raw.splitlines(keepends=True)[:5]))
    va = sha((tmp_path / "val.jsonl").read_bytes())
    md = tmp_path / "data.md"
    # the file, its row count and its digest named; no run file
    for i, (rows, n, want) in enumerate(
        (
            ([("train.jsonl", 8, tr)], 8, ("val.jsonl", 8, va)),
            ([("train.jsonl", 8, tr), ("val.jsonl", 8, va)], 5, ("train.jsonl", 5, five)),
            # under another name
            ([("val.jsonl", 8, va), ("rows.jsonl", 8, tr)], 8, ("train.jsonl", 8, tr)),
        )
    ):
        listed(md, *rows)
        f, k, d = want
        out = tmp_path / f"uncarded-{i}"
        msg = re.escape(f"{tmp_path / f}: {k} rows, sha256 {d}, not in the card")
        with pytest.raises(RuntimeError, match=msg):
            train(cfg(tmp_path, "--max_iters=0", f"--train_size={n}", f"--out_dir={out}"))
        assert not (out / "run.json").exists()


def test_train_file(tmp_path: Path):
    # eight rows in train.jsonl, ten in the other, only the other carded at ten
    setup(tmp_path)
    raw = write(tmp_path / "other.jsonl", [proof(p) for p in POS[8:18]])
    va = sha((tmp_path / "val.jsonl").read_bytes())
    md = tmp_path / "data.md"
    listed(md, ("other.jsonl", 10, sha(raw)), ("val.jsonl", 8, va))
    over = ("--max_iters=0", "--lr_decay_iters=1", "--train_size=10", "--train_file=other.jsonl")
    run = train(cfg(tmp_path, *over))
    assert run["config"]["train_file"] == "other.jsonl"
    assert run["data"]["train"] == {
        "path": str(tmp_path / "other.jsonl"),
        "rows": 10,
        "sha256": sha(raw),
    }
    # listed with this row count, another digest
    listed(md, ("other.jsonl", 10, "0" * 64), ("val.jsonl", 8, va))
    out = tmp_path / "stale"
    with pytest.raises(ValueError, match=r"other\.jsonl: 10 rows, sha256 [0-9a-f]{64}, the card"):
        train(cfg(tmp_path, *over, f"--out_dir={out}"))
    assert not (out / "run.json").exists()


def test_val_file(tmp_path: Path):
    # eight rows in val.jsonl, five in the other, only the other carded
    setup(tmp_path)
    raw = write(tmp_path / "other.jsonl", [proof(p) for p in POS[8:13]])
    tr = sha((tmp_path / "train.jsonl").read_bytes())
    md = tmp_path / "data.md"
    listed(md, ("train.jsonl", 8, tr), ("other.jsonl", 5, sha(raw)))
    over = ("--max_iters=0", "--lr_decay_iters=1", "--train_size=8", "--val_file=other.jsonl")
    run = train(cfg(tmp_path, *over))
    assert run["config"]["val_file"] == "other.jsonl"
    assert run["data"]["val"] == {
        "path": str(tmp_path / "other.jsonl"),
        "rows": 5,
        "sha256": sha(raw),
    }
    # listed with this row count, another digest
    listed(md, ("train.jsonl", 8, tr), ("other.jsonl", 5, "0" * 64))
    out = tmp_path / "stale"
    with pytest.raises(ValueError, match=r"other\.jsonl: 5 rows, sha256 [0-9a-f]{64}, the card"):
        train(cfg(tmp_path, *over, f"--out_dir={out}"))
    assert not (out / "run.json").exists()


def test_one_run_per_dir(tmp_path: Path):
    setup(tmp_path)
    c = cfg(tmp_path, "--max_iters=1", "--eval_interval=1")
    out = Path(c["out_dir"])
    train(c)
    first = (out / "run.json").read_bytes()
    ck = (out / "ckpt.pt").read_bytes()
    with pytest.raises(ValueError, match=r"run\.json exists"):
        train(cfg(tmp_path, "--max_iters=1", "--eval_interval=1", "--seed=1"))
    assert (out / "run.json").read_bytes() == first
    assert (out / "ckpt.pt").read_bytes() == ck
    # a checkpoint alone
    (tmp_path / "lone").mkdir()
    (tmp_path / "lone" / "ckpt.pt").write_bytes(ck)
    with pytest.raises(ValueError, match=r"ckpt\.pt exists"):
        train(cfg(tmp_path, f"--out_dir={tmp_path / 'lone'}"))
    assert not (tmp_path / "lone" / "run.json").exists()


def test_overrides(tmp_path: Path):
    s = str(CONFIGS / "sft_s.py")
    c = configure([s, "--n_layer=2", "--learning_rate=1", "--dtype=float32", "--out_dir=runs/x"])
    assert c["n_layer"] == 2
    assert c["learning_rate"] == 1.0
    assert type(c["learning_rate"]) is float
    assert c["dtype"] == "float32"
    assert c["out_dir"] == "runs/x"
    # from the file
    assert c["n_embd"] == 128
    assert all(type(c[k]) is type(v) for k, v in CONFIG.items())
    # later wins
    assert configure(["--n_layer=3", s])["n_layer"] == 4
    for bad in ("--n_layer=2.5", "--n_layer=True", "--grad_clip=x"):
        with pytest.raises(ValueError, match="is not of type"):
            configure([s, bad])
    with pytest.raises(ValueError, match="unknown config key: nope"):
        configure([s, "--nope=1"])
    (tmp_path / "bad.py").write_text("nope = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config key: nope"):
        configure([str(tmp_path / "bad.py")])
    with pytest.raises(ValueError, match="without a value"):
        configure(["--n_layer"])
    with pytest.raises(ValueError, match="not written --key=value"):
        configure(["n_layer=2"])


def test_block_size(tmp_path: Path):
    base = proof(POS[0])
    head, rest = base.split(" ", 1)
    pad = BLOCK_SIZE - len(encode(base))
    # negations pad the goal
    fits = f"{head} {'N ' * pad}{rest}"
    long = f"{head} {'N ' * (pad + 1)}{rest}"
    assert len(encode(fits)) == BLOCK_SIZE
    write(tmp_path / "fits.jsonl", [fits])
    rows, _ = load(tmp_path / "fits.jsonl")
    x, _ = batch(rows, torch.zeros(1, dtype=torch.long))
    assert x.shape == (1, BLOCK_SIZE - 1)
    setup(tmp_path, train_rows=[*(proof(p) for p in POS[:7]), long])
    with pytest.raises(ValueError, match=f"train.jsonl:8: {BLOCK_SIZE + 1} tokens, block size"):
        train(cfg(tmp_path))


def test_import_no_cuda_probe():
    # a forked mutant run inherits what the import set up
    r = subprocess.run([sys.executable, "-c", NOPROBE], capture_output=True, text=True, check=True)
    assert r.stdout.split() == ["cuda", "bfloat16"]


def test_max_iters_from_epochs(tmp_path: Path):
    for name in ("sft_s.py", "sft_m.py", "sft_l.py"):
        c = configure([str(CONFIGS / name)])
        per = c["batch_size"] * c["gradient_accumulation_steps"]
        assert c["max_iters"] == math.ceil(c["max_epochs"] * c["train_size"] / per)
        assert c["lr_decay_iters"] == c["max_iters"]
    s = str(CONFIGS / "sft_s.py")
    # 30 rows, 4 a step, rounded up
    over = ("--train_size=10", "--batch_size=2", "--gradient_accumulation_steps=2")
    c = configure([s, *over, "--max_epochs=3"])
    assert (c["max_iters"], c["lr_decay_iters"]) == (8, 8)
    # given, kept; the decay follows it unless given
    c = configure([s, *over, "--max_iters=7"])
    assert (c["max_iters"], c["lr_decay_iters"]) == (7, 7)
    c = configure([s, *over, "--max_iters=7", "--lr_decay_iters=5"])
    assert (c["max_iters"], c["lr_decay_iters"]) == (7, 5)
    setup(tmp_path)
    # 3 passes over 8 rows, 8 and then 16 a step
    for acc, iters, epochs in ((1, 3, 3.0), (2, 2, 4.0)):
        out = tmp_path / f"acc-{acc}"
        over = ("--max_epochs=3", f"--gradient_accumulation_steps={acc}", "--eval_interval=100")
        run = train(cfg(tmp_path, *over, f"--out_dir={out}"))
        assert run["config"]["max_iters"] == run["config"]["lr_decay_iters"] == iters
        assert [e["iter"] for e in run["evals"]] == [0, iters]
        assert run["epochs"] == epochs
        assert run["stopped"] == "max_iters"


def test_no_early_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    setup(tmp_path)
    # the validation loss falls to iteration 4, then not below it
    vals = iter([5.0, 4.0, 3.0, 3.0, 3.5, 3.2, 3.1, 3.0, 3.4, 3.3, 3.2, 1.0])
    monkeypatch.setattr(sft, "estimate_loss", lambda *a: {"train": 1.0, "val": next(vals)})
    over = ("--eval_interval=2", "--lr_decay_iters=20")
    run = train(cfg(tmp_path, *over, "--max_iters=20", f"--out_dir={tmp_path / 'a'}"))
    assert [e["iter"] for e in run["evals"]] == list(range(0, 21, 2))
    assert next(vals) == 1.0
    assert run["stopped"] == "max_iters"
    assert run["epochs"] == 20.0
    assert (run["best_iter"], run["best_val_loss"]) == (4, 3.0)
    assert (run["train_loss"], run["val_loss"]) == (1.0, 3.2)
    disk = json.loads((tmp_path / "a" / "run.json").read_text(encoding="utf-8"))
    assert disk == run
    ck = torch.load(run["checkpoint"])
    assert (ck["iter_num"], ck["best_val_loss"]) == (4, 3.0)
    # the weights of iteration 4: a run of 4 steps, every eval lower
    n = iter(range(100))
    monkeypatch.setattr(sft, "estimate_loss", lambda *a: {"train": 1.0, "val": -next(n) * 1.0})
    four = train(cfg(tmp_path, *over, "--max_iters=4", f"--out_dir={tmp_path / 'b'}"))
    assert four["best_iter"] == 4
    b = torch.load(four["checkpoint"])["model"]
    assert ck["model"].keys() == b.keys()
    assert all(torch.equal(ck["model"][k], b[k]) for k in b)


def test_early_stop(tmp_path: Path):
    # no patience to set
    with pytest.raises(ValueError, match="unknown config key: patience"):
        cfg(tmp_path, "--patience=3")


def test_lr_reaches_optimizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    setup(tmp_path)
    seen, opts = record(monkeypatch)
    c = cfg(tmp_path, "--max_iters=6", "--warmup_iters=2", "--eval_interval=100")
    train(c)
    lrs = [get_lr(k, c) for k in range(6)]
    assert len(set(lrs)) == 6
    # at every step, in every group
    assert [s["lr"] for s in seen] == [[x, x] for x in lrs]
    # after 6 steps
    assert [g["lr"] for g in opts[0].param_groups] == [get_lr(5, c)] * 2


def test_grad_accumulation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # one proof renamed: rows of one length, so the mean of the two halves is the mean
    base = proof(POS[[p.name for p in POS].index("de-morgan.txt")])
    rows = [
        " ".join({"p": a, "q": b}.get(t, t) for t in base.split())
        for a, b in list(permutations(ATOMS, 2))[:8]
    ]
    assert len(set(rows)) == 8
    assert len({len(encode(r)) for r in rows}) == 1
    setup(tmp_path, train_rows=rows)
    seen, opts = record(monkeypatch)
    # unclipped, so a summed gradient shows
    over = ("--max_iters=4", "--eval_interval=100", "--grad_clip=0.0")
    acc = ("--batch_size=4", "--gradient_accumulation_steps=2")
    train(cfg(tmp_path, *over, *acc, f"--out_dir={tmp_path / 'a'}"))
    train(cfg(tmp_path, *over, "--batch_size=8", f"--out_dir={tmp_path / 'b'}"))
    # the same gradients at every step, so the same weights
    assert len(seen) == 8
    for x, y in zip(seen[:4], seen[4:], strict=True):
        pairs = zip(x["grad"], y["grad"], strict=True)
        assert all(torch.allclose(g, h, rtol=0, atol=1e-6) for g, h in pairs)
    wa, wb = weights(opts[0]), weights(opts[1])
    assert all(torch.allclose(p, q, rtol=0, atol=1e-5) for p, q in zip(wa, wb, strict=True))


def test_grad_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    setup(tmp_path)
    seen, opts = record(monkeypatch)
    over = ("--max_iters=3", "--eval_interval=100")
    for clip in (1e-9, 0.0, 1e9):
        train(cfg(tmp_path, *over, f"--grad_clip={clip}", f"--out_dir={tmp_path / str(clip)}"))
    tiny, off, huge = (seen[k : k + 3] for k in (0, 3, 6))
    # clipped to the tiny norm
    assert all(norm(s["grad"]) == pytest.approx(1e-9, rel=1e-3) for s in tiny)
    # 0.0 clips nothing, as a bound never reached
    assert all(norm(s["grad"]) > 1e-3 for s in off)
    for s, t in zip(off, huge, strict=True):
        assert all(torch.equal(g, h) for g, h in zip(s["grad"], t["grad"], strict=True))
    wt, wo, wh = (weights(o) for o in opts)
    assert all(torch.equal(p, q) for p, q in zip(wo, wh, strict=True))
    # the tiny bound changes the update
    assert max(float((p - q).abs().max()) for p, q in zip(wt, wo, strict=True)) > 1e-4


def first(tmp: Path) -> Path:
    # a finished fresh run to fine-tune from, at learning rates of its own
    over = ("--max_epochs=4", "--eval_interval=2", "--learning_rate=0.01", "--min_lr=0.002")
    return Path(train(cfg(tmp, *over, f"--out_dir={tmp / 'init'}"))["checkpoint"])


def aug(tmp: Path, name: str = "aug.jsonl", n: int = 6) -> bytes:
    # n augmentation rows, carded
    raw = write(tmp / name, [proof(p) for p in POS[8 : 8 + n]])
    md = tmp / "data.md"
    md.write_text(md.read_text(encoding="utf-8") + f"| {name} | {n} | `{sha(raw)}` |\n", "utf-8")
    return raw


def drawn(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    # the rows of every training batch
    seen: list[list[int]] = []

    def wrap(rows: Any, ix: torch.Tensor, device: str = "cpu") -> Any:
        if torch.is_grad_enabled():
            seen.append(ix.tolist())
        return batch(rows, ix, device)

    monkeypatch.setattr(sft, "batch", wrap)
    return seen


def test_aug_file(tmp_path: Path):
    # a fine-tuning run's augmentation against the block size and the card
    setup(tmp_path)
    ck = first(tmp_path)
    texts = [proof(p) for p in POS[8:11]]
    raw = write(tmp_path / "aug.jsonl", texts)
    one = ("--train_size=5", f"--init={ck}", "--aug_file=aug.jsonl")
    # over the block size
    base = proof(POS[0])
    head, rest = base.split(" ", 1)
    long = f"{head} {'N ' * (BLOCK_SIZE - len(encode(base)) + 1)}{rest}"
    write(tmp_path / "long.jsonl", [texts[0], long])
    out = tmp_path / "long"
    with pytest.raises(ValueError, match=f"long.jsonl:2: {BLOCK_SIZE + 1} tokens, block size"):
        train(cfg(tmp_path, *one, "--aug_file=long.jsonl", f"--out_dir={out}"))
    assert not (out / "run.json").exists()
    # carded with this digest; listed at its rows with another refused
    md = tmp_path / "data.md"
    card_text = md.read_text(encoding="utf-8")
    md.write_text(card_text + f"| aug.jsonl | 3 | `{sha(raw)}` |\n", encoding="utf-8")
    run = train(cfg(tmp_path, *one, f"--out_dir={tmp_path / 'carded'}"))
    disk = json.loads((tmp_path / "carded" / "run.json").read_text(encoding="utf-8"))
    assert disk["data"]["aug"] == run["data"]["aug"]
    assert (run["data"]["aug"]["rows"], run["data"]["aug"]["sha256"]) == (3, sha(raw))
    assert (disk["data"]["train"]["rows"], disk["config"]["aug_file"]) == (5, "aug.jsonl")
    md.write_text(card_text + f"| aug.jsonl | 3 | `{'0' * 64}` |\n", encoding="utf-8")
    out = tmp_path / "stale"
    with pytest.raises(ValueError, match=r"aug\.jsonl: 3 rows, sha256 [0-9a-f]{64}, the card"):
        train(cfg(tmp_path, *one, f"--out_dir={out}"))
    assert not (out / "run.json").exists()
    # listed at another row count, from an earlier build
    md.write_text(card_text + f"| aug.jsonl | 4 | `{sha(raw)}` |\n", encoding="utf-8")
    out = tmp_path / "count"
    with pytest.raises(RuntimeError, match=r"aug\.jsonl: 3 rows, sha256 [0-9a-f]{64}, not in the"):
        train(cfg(tmp_path, *one, f"--out_dir={out}"))
    assert not (out / "run.json").exists()
    # none: the run file's data as before
    none = ("--train_size=5", "--max_iters=0", "--lr_decay_iters=1")
    run = train(cfg(tmp_path, *none, f"--out_dir={tmp_path / 'none'}"))
    assert run["config"]["aug_file"] == ""
    assert set(run["data"]) == {"train", "val"}


def test_finetune_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 6 augmentation rows, 2 of every batch of 8: 4 passes in 12 steps
    setup(tmp_path)
    ck = first(tmp_path)
    src = json.loads((ck.parent / "run.json").read_text(encoding="utf-8"))
    lr = src["config"]["learning_rate"]
    assert lr != configure([str(CONFIGS / "sft_s.py")])["learning_rate"]
    raw = aug(tmp_path)
    seen = drawn(monkeypatch)
    steps, _ = record(monkeypatch)
    over = (f"--init={ck}", "--arm=rl", "--aug_file=aug.jsonl")
    run = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'a'}"))
    assert run["config"]["max_iters"] == run["config"]["lr_decay_iters"] == 12
    assert len(seen) == len(steps) == 12
    # two augmentation rows, after the 8 training rows, then 6 training rows
    assert all(len(x) == 8 and min(x[:2]) >= 8 and max(x[2:]) < 8 for x in seen)
    order = [i - 8 for x in seen for i in x[:2]]
    passes = [order[p : p + 6] for p in range(0, 24, 6)]
    # every row once a pass, the passes shuffled apart
    assert all(sorted(p) == list(range(6)) for p in passes)
    assert len({tuple(p) for p in passes}) > 1
    # re-warmed over 1 step to the init run's learning rate, ft_peak 1, then linearly to 0
    want = [lr / 2] + [lr * (12 - i) / 11 for i in range(1, 12)]
    assert [s["lr"] for s in steps] == [[x] * 2 for x in want]
    assert [(e["iter"], e["lr"]) for e in run["evals"]] == [(0, lr / 2), (12, 0.0)]
    got = (run["config"]["warmup_iters"], run["config"]["min_lr"], run["config"]["learning_rate"])
    assert got == (1, 0.0, lr)
    # the init's weights at the start: its best eval's validation loss, and its training loss on
    # the training rows alone
    best = next(e for e in src["evals"] if e["iter"] == src["best_iter"])
    assert run["evals"][0]["val"] == src["best_val_loss"]
    assert run["evals"][0]["train"] == best["train"]
    assert run["data"]["aug"] == {
        "path": str(tmp_path / "aug.jsonl"),
        "rows": 6,
        "tokens": sum(len(encode(proof(p))) for p in POS[8:14]),
        "sha256": sha(raw),
        "share": 0.25,
        "passes": 4,
        "steps": 12,
    }
    assert run["init"] == {"path": str(ck), "sha256": sha(ck.read_bytes())}
    # no early stop, the last model kept
    assert (run["stopped"], run["best_iter"], run["epochs"]) == ("max_iters", None, 12.0)
    last = torch.load(run["checkpoint"])
    assert last["iter_num"] == 12
    start = torch.load(ck)["model"]
    assert any(not torch.equal(start[k], last["model"][k]) for k in start)
    # seeded and repeatable
    a = seen[:]
    seen.clear()
    b = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'b'}"))
    assert (seen, b["evals"]) == (a, run["evals"])
    seen.clear()
    train(cfg(tmp_path, *over, "--seed=1", f"--out_dir={tmp_path / 'c'}"))
    assert len(seen) == 12
    assert seen != a


def test_finetune_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 5 augmentation rows, 1 of every batch of 8, 40 passes: 200 steps, a warm-up of 2
    setup(tmp_path)
    ck = first(tmp_path)
    base = json.loads((ck.parent / "run.json").read_text(encoding="utf-8"))["config"]
    aug(tmp_path, n=5)
    steps, _ = record(monkeypatch)
    over = (f"--init={ck}", "--aug_file=aug.jsonl", "--aug_share=0.125", "--aug_passes=40")
    run = train(cfg(tmp_path, *over, "--ft_peak=0.5", f"--out_dir={tmp_path / 'a'}"))
    c = run["config"]
    peak = 0.5 * base["learning_rate"]
    assert (c["max_iters"], c["lr_decay_iters"], c["warmup_iters"]) == (200, 200, 2)
    assert (c["learning_rate"], c["min_lr"], c["ft_peak"]) == (peak, 0.0, 0.5)
    assert all(len(set(s["lr"])) == 1 for s in steps)
    lrs = [s["lr"][0] for s in steps]
    assert len(lrs) == 200
    # rising to the peak at the end of the warm-up
    assert lrs[:2] == [peak / 3, peak * 2 / 3]
    assert lrs[2] == pytest.approx(peak)
    assert max(lrs) == pytest.approx(peak)
    # then by equal steps to 0: half the peak midway, one step's share at the last
    assert lrs[101] == pytest.approx(peak / 2)
    assert lrs[199] == pytest.approx(peak / 198)
    d = [a - b for a, b in pairwise(lrs[2:])]
    assert min(d) > 0
    assert max(d) == pytest.approx(min(d))
    assert [(e["iter"], e["lr"]) for e in run["evals"]] == [(0, peak / 3), (200, 0.0)]
    # the base schedule's warm-up and floor ignored
    assert (base["warmup_iters"], base["min_lr"]) == (0, 0.002)


def test_aug_val_recorded(tmp_path: Path):
    # a held-out file's loss beside val at the start and the end, as estimate_loss gives it; the
    # training and validation losses and the training unchanged
    setup(tmp_path)
    ck = first(tmp_path)
    aug(tmp_path)
    raw = aug(tmp_path, "held.jsonl", 4)
    over = (f"--init={ck}", "--aug_file=aug.jsonl")
    plain = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'a'}"))
    run = train(cfg(tmp_path, *over, "--aug_val_file=held.jsonl", f"--out_dir={tmp_path / 'b'}"))
    assert [e["iter"] for e in run["evals"]] == [0, 12]
    for e, p in zip(run["evals"], plain["evals"], strict=True):
        assert {k: v for k, v in e.items() if k != "aug_val"} == p
        assert e["aug_val"] > 0
    assert all("aug_val" not in e for e in plain["evals"])
    held = {"path": str(tmp_path / "held.jsonl"), "rows": 4, "sha256": sha(raw)}
    assert run["data"]["aug_val"] == held
    assert "aug_val" not in plain["data"]
    disk = json.loads((tmp_path / "b" / "run.json").read_text(encoding="utf-8"))
    assert (disk["data"], disk["evals"]) == (run["data"], run["evals"])
    a, b = torch.load(plain["checkpoint"])["model"], torch.load(run["checkpoint"])["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    # the start, recomputed from the init
    src = torch.load(ck)
    model = GPT(GPTConfig(**src["model_args"]))
    model.load_state_dict(src["model"])
    rows = {
        "train": load(tmp_path / "train.jsonl", 8)[0],
        "val": load(tmp_path / "val.jsonl")[0],
        "aug_val": load(tmp_path / "held.jsonl")[0],
    }
    got = sft.estimate_loss(model, rows, run["config"], nullcontext())
    assert got == {k: run["evals"][0][k] for k in (*rows, "val_batches")}
    # val's loss per eval batch beside its mean, at every eval
    for e in run["evals"]:
        assert len(e["val_batches"]) == run["config"]["eval_iters"]
        assert sum(e["val_batches"]) / len(e["val_batches"]) == pytest.approx(e["val"])
    # without init, or off the card
    out = tmp_path / "refused"
    with pytest.raises(ValueError, match=r"aug_val_file held\.jsonl without init"):
        train(cfg(tmp_path, "--aug_val_file=held.jsonl", f"--out_dir={out}"))
    write(tmp_path / "other.jsonl", [proof(p) for p in POS[8:11]])
    with pytest.raises(RuntimeError, match=r"other\.jsonl: 3 rows, sha256 [0-9a-f]{64}, not in"):
        train(cfg(tmp_path, *over, "--aug_val_file=other.jsonl", f"--out_dir={out}"))
    assert not (out / "run.json").exists()


def test_finetune_optimizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # at the first step, before it: the init run's adam moments, a fresh run's none
    setup(tmp_path)
    ck = first(tmp_path)
    saved = torch.load(ck)["optimizer"]
    assert saved["state"]
    aug(tmp_path)
    made: list[torch.optim.Optimizer] = []
    starts: list[dict[str, Any]] = []
    make = GPT.configure_optimizers

    def wrap(self: GPT, *a: Any) -> torch.optim.Optimizer:
        opt = make(self, *a)
        step = opt.step

        def rec(*b: Any, **k: Any) -> Any:
            if len(starts) < len(made):
                starts.append(copy.deepcopy(opt.state_dict()))
            return step(*b, **k)

        monkeypatch.setattr(opt, "step", rec)
        made.append(opt)
        return opt

    monkeypatch.setattr(GPT, "configure_optimizers", wrap)
    over = (f"--init={ck}", "--arm=rl", "--aug_file=aug.jsonl")
    run = train(cfg(tmp_path, *over, f"--out_dir={tmp_path / 'ft'}"))
    train(cfg(tmp_path, "--max_iters=2", f"--out_dir={tmp_path / 'fresh'}"))
    ft, fresh = starts
    assert torch.equal(ft["state"][0]["exp_avg"], saved["state"][0]["exp_avg"])
    assert torch.equal(ft["state"][0]["step"], saved["state"][0]["step"])
    assert float(saved["state"][0]["step"]) > 0
    assert fresh["state"] == {}
    # the hyperparameters of the init run, the lr the fine-tune's
    for g, h in zip(ft["param_groups"], saved["param_groups"], strict=True):
        assert {**g, "lr": h["lr"]} == h
        assert g["lr"] == run["evals"][0]["lr"]


def test_finetune_refuses(tmp_path: Path):
    setup(tmp_path)
    ck = first(tmp_path)
    aug(tmp_path)
    write(tmp_path / "other.jsonl", [proof(p) for p in POS[8:11]])
    over = (f"--init={ck}", "--aug_file=aug.jsonl")
    # a copy of the checkpoint, alone or beside an unfinished run or one without a best_iter
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "ckpt.pt").write_bytes(ck.read_bytes())
    copy = (f"--init={lone / 'ckpt.pt'}", "--aug_file=aug.jsonl")
    src = json.loads((ck.parent / "run.json").read_text(encoding="utf-8"))
    md = tmp_path / "data.md"
    card_text = md.read_text(encoding="utf-8")
    two = "".join(f"| h2-rl.jsonl | {n} | `{'0' * 64}` |\n" for n in (6, 7))
    cases: list[tuple[tuple[str, ...], type[Exception], str, Any, str]] = [
        (("--aug_file=aug.jsonl",), ValueError, "aug_file aug.jsonl without init", None, ""),
        ((*over, "--n_layer=2"), ValueError, r"ckpt\.pt: model_args .*, not the config", None, ""),
        ((*over, "--aug_share=0.01"), ValueError, "aug_share 0.01: 0 of 8 rows a batch", None, ""),
        (
            (f"--init={ck}", "--aug_file=other.jsonl"),
            RuntimeError,
            r"other\.jsonl: 3 rows, sha256 [0-9a-f]{64}, not in the card",
            None,
            "",
        ),
        (copy, ValueError, "no run file beside the init checkpoint", None, ""),
        (copy, ValueError, "unfinished or without a best_iter", {**src, "stopped": None}, ""),
        (copy, ValueError, "unfinished or without a best_iter", {**src, "stopped": "early"}, ""),
        (copy, ValueError, "unfinished or without a best_iter", {**src, "best_iter": None}, ""),
        (copy, ValueError, "0.5 epochs, its config's max_epochs 4", {**src, "epochs": 0.5}, ""),
        # a schedule ending past its last step
        (
            copy,
            ValueError,
            f"lr_decay_iters 999, its max_iters {src['config']['max_iters']}",
            {**src, "config": {**src["config"], "lr_decay_iters": 999}},
            "",
        ),
        # the none arm without the rl arm's card line, or with two
        ((f"--init={ck}", "--arm=none"), ValueError, "h2-rl.jsonl: 0 card lines", None, ""),
        ((f"--init={ck}",), ValueError, "h2-rl.jsonl: 2 card lines, the none arm needs", None, two),
        # rows for the none arm's steps without init, beside an augmentation, or below 0
        (("--none_rows=5",), ValueError, "none_rows 5 without init", None, ""),
        ((*over, "--none_rows=5"), ValueError, "none_rows 5: below 0, or with aug_file", None, ""),
        ((f"--init={ck}", "--none_rows=-1"), ValueError, "none_rows -1: below 0", None, ""),
    ]
    for i, (args, err, msg, init, lines) in enumerate(cases):
        if init is not None:
            (lone / "run.json").write_text(json.dumps(init), encoding="utf-8")
        md.write_text(card_text + lines, encoding="utf-8")
        out = tmp_path / f"refused-{i}"
        with pytest.raises(err, match=msg):
            train(cfg(tmp_path, *args, f"--out_dir={out}"))
        assert not (out / "run.json").exists()


def test_none_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the rl arm on 7 rows, 3 of every batch of 10: 28 draws in 10 steps, 1 in the last
    setup(tmp_path, train_rows=[proof(p) for p in POS[:10]])
    ck = first(tmp_path)
    aug(tmp_path, sft.FILES["rl"], 7)
    seen = drawn(monkeypatch)
    steps, _ = record(monkeypatch)
    ten = ("--batch_size=10", "--train_size=10", f"--init={ck}")
    out = f"--out_dir={tmp_path / 'rl'}"
    rl = train(cfg(tmp_path, *ten, "--arm=rl", "--aug_file=h2-rl.jsonl", out))
    assert rl["config"]["max_iters"] == rl["data"]["aug"]["steps"] == 10
    assert [sum(i >= 10 for i in x) for x in seen] == [3] * 9 + [1]
    assert sorted(i for x in seen for i in x if i >= 10) == sorted(list(range(10, 17)) * 4)
    assert all(len(x) == 10 for x in seen)
    seen.clear()
    none = train(cfg(tmp_path, *ten, "--arm=none", f"--out_dir={tmp_path / 'none'}"))
    # the same steps and learning rates, on training rows alone
    assert none["config"]["max_iters"] == 10
    none_steps = steps[10:]
    assert [s["lr"] for s in none_steps] == [s["lr"] for s in steps[:10]]
    assert len(seen) == 10
    assert all(len(x) == 10 and max(x) < 10 for x in seen)
    assert set(none["data"]) == {"train", "val"}
    assert none["init"] == rl["init"]
    # the steps count micro-batches: 28 draws, 6 a step
    acc = ("--gradient_accumulation_steps=2", f"--out_dir={tmp_path / 'acc'}")
    assert train(cfg(tmp_path, *ten, "--arm=none", *acc))["config"]["max_iters"] == 5
    # rows given: their steps, not the card line's, on training rows alone, the same schedule
    seen.clear()
    del steps[:]
    rows = train(cfg(tmp_path, *ten, "--none_rows=7", f"--out_dir={tmp_path / 'rows'}"))
    assert (rows["config"]["max_iters"], rows["config"]["warmup_iters"]) == (10, 1)
    assert [s["lr"] for s in steps] == [s["lr"] for s in none_steps]
    assert all(len(x) == 10 and max(x) < 10 for x in seen)
    assert set(rows["data"]) == {"train", "val"}
    more = train(cfg(tmp_path, *ten, "--none_rows=14", f"--out_dir={tmp_path / 'more'}"))
    assert more["config"]["max_iters"] == 19
