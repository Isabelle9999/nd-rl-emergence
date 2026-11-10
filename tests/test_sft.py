"""supervised training on cpu: the masked targets, the schedule, overfitting, seeds, the run file,
the dataset card, the overrides, the block limit"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.splits import SIZES, VAL
from nd_sandbox.data.tokenizer import IDS, PAD, encode
from nd_sandbox.model import sft
from nd_sandbox.model.sft import CONFIG, batch, card, configure, get_lr, load, train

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


def setup(tmp: Path, n: int = 8, train_rows: list[str] | None = None) -> None:
    texts = [proof(p) for p in POS[:n]]
    write(tmp / "train.jsonl", train_rows or texts)
    write(tmp / "val.jsonl", texts)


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

    def wrap(rows: Any, ix: torch.Tensor, device: str = "cpu") -> Any:
        # training batches only, evals run without grad
        if torch.is_grad_enabled():
            seen.append(ix.tolist())
        return batch(rows, ix, device)

    monkeypatch.setattr(sft, "batch", wrap)
    init: list[dict[str, torch.Tensor]] = []
    order: list[list[list[int]]] = []
    for d, s in (("a", 0), ("b", 0), ("c", 1)):
        # no step: the initial weights
        run = train(cfg(tmp_path, "--max_iters=0", f"--seed={s}", f"--out_dir={tmp_path / d}"))
        init.append(torch.load(run["checkpoint"])["model"])
        assert seen == []
        over = ("--max_iters=3", "--gradient_accumulation_steps=2", f"--seed={s}")
        train(cfg(tmp_path, *over, f"--out_dir={tmp_path / (d + 'x')}"))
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
        "data",
        "seed",
        "device",
        "dtype",
        "versions",
        "checkpoint",
        "train_loss",
        "val_loss",
        "evals",
    }
    assert run["config"] == c
    assert set(run["config"]) == set(CONFIG)
    here = Path(__file__).parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True)
    assert run["commit"] == head.stdout.strip()
    assert isinstance(run["clean"], bool)
    raw = (tmp_path / "train.jsonl").read_bytes()
    lines = raw.splitlines(keepends=True)
    assert run["data"]["train"]["sha256"] == hashlib.sha256(b"".join(lines[:5])).hexdigest()
    assert run["data"]["train"]["sha256"] != hashlib.sha256(raw).hexdigest()
    assert run["data"]["train"]["rows"] == 5
    assert run["data"]["train"]["carded"] is False
    val = (tmp_path / "val.jsonl").read_bytes()
    assert run["data"]["val"] == {
        "path": str(tmp_path / "val.jsonl"),
        "rows": 8,
        "sha256": hashlib.sha256(val).hexdigest(),
        "carded": False,
    }
    assert run["seed"] == c["seed"] == 0
    assert run["device"] == "cpu"
    # bfloat16 asked, float32 on cpu
    assert c["dtype"] == "bfloat16"
    assert run["dtype"] == "float32"
    assert run["versions"] == {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    assert [e["iter"] for e in run["evals"]] == [0, 2, 3]
    assert run["train_loss"] == run["evals"][-1]["train"]
    assert run["val_loss"] == run["evals"][-1]["val"]
    assert run["checkpoint"] == str(out / "ckpt.pt")
    ck = torch.load(run["checkpoint"])
    assert ck["iter_num"] == 3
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
    assert early["evals"] == []
    assert early["data"]["train"] == {
        "path": str(tmp_path / "train.jsonl"),
        "rows": 8,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "carded": False,
    }
    assert early["data"]["val"] == run["data"]["val"]
    with pytest.raises(ValueError, match="8 rows, fewer than 9"):
        train(cfg(tmp_path, "--train_size=9", f"--out_dir={tmp_path / 'short'}"))


def test_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # every built training prefix and the validation file
    cards = card(sft.CARD)
    assert {("train.jsonl", n) for n in SIZES} | {("val.jsonl", VAL)} <= set(cards)
    assert len(cards) == 16
    assert all(len(d) == 64 for d in cards.values())
    setup(tmp_path)
    tr = hashlib.sha256((tmp_path / "train.jsonl").read_bytes()).hexdigest()
    md = tmp_path / "data.md"
    monkeypatch.setattr(sft, "CARD", md)

    def listed(*rows: tuple[str, int, str]) -> None:
        md.write_text("".join(f"| {f} | {n} | `{d}` |\n" for f, n, d in rows), encoding="utf-8")

    listed(("train.jsonl", 8, tr), ("train.jsonl", 5, "0" * 64))
    run = train(cfg(tmp_path, "--max_iters=0"))
    assert run["data"]["train"]["carded"] is True
    assert run["data"]["val"]["carded"] is False
    # listed with this row count, another digest
    for name, n in (("train.jsonl", 5), ("val.jsonl", 8)):
        listed(("train.jsonl", 8, tr), (name, n, "0" * 64))
        out = tmp_path / f"stale-{n}"
        bad = f"{n} rows, sha256 [0-9a-f]{{64}}, the card has 0{{64}}"
        with pytest.raises(ValueError, match=bad):
            train(cfg(tmp_path, "--max_iters=0", f"--train_size={n}", f"--out_dir={out}"))
        assert not (out / "run.json").exists()


def test_train_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # eight rows in train.jsonl, ten in the other
    setup(tmp_path)
    raw = write(tmp_path / "other.jsonl", [proof(p) for p in POS[8:18]])
    over = ("--max_iters=0", "--train_size=10", "--train_file=other.jsonl")
    run = train(cfg(tmp_path, *over))
    assert run["config"]["train_file"] == "other.jsonl"
    assert run["data"]["train"] == {
        "path": str(tmp_path / "other.jsonl"),
        "rows": 10,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "carded": False,
    }
    # listed with this row count, another digest
    md = tmp_path / "data.md"
    monkeypatch.setattr(sft, "CARD", md)
    md.write_text(f"| other.jsonl | 10 | `{'0' * 64}` |\n", encoding="utf-8")
    out = tmp_path / "stale"
    with pytest.raises(ValueError, match=r"other\.jsonl: 10 rows, sha256 [0-9a-f]{64}, the card"):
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
