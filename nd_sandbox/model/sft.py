"""supervised training on the proof streams: the loss on the proof lines only, a run file per run

python -m nd_sandbox.model.sft configs/sft_m.py [--key=value ...]"""

import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from array import array
from ast import literal_eval
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.tokenizer import IDS, PAD, encode
from nd_sandbox.model.gpt import GPT, GPTConfig

# lowercase globals are the config
out_dir = "runs/sft"
eval_interval = 1000
eval_iters = 200
seed = 0
# data
data_dir = "data"
train_file = "train.jsonl"
train_size = 2_000_000
batch_size = 64
gradient_accumulation_steps = 1
# model
n_layer = 6
n_head = 6
n_embd = 384
# adamw
learning_rate = 1e-3
max_iters = 31_250
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# schedule
warmup_iters = 500
lr_decay_iters = 31_250
min_lr = 1e-4
# system, no cuda probe on import
device = "cuda"
dtype = "bfloat16"

CONFIG = {
    k: v
    for k, v in globals().items()
    if k.islower() and not k.startswith("_") and isinstance(v, int | float | bool | str)
}
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
CARD = Path("docs/data.md")

Rows = tuple[np.ndarray, np.ndarray]


def typed(key: str, val: Any, cfg: dict[str, Any]) -> Any:
    if key not in cfg:
        raise ValueError(f"unknown config key: {key}")
    want = type(cfg[key])
    if want is float and type(val) is int:
        val = float(val)
    if type(val) is not want:
        raise ValueError(f"{key}: {val!r} is not of type {want.__name__}")
    return val


def configure(args: Sequence[str], defaults: dict[str, Any] = CONFIG) -> dict[str, Any]:
    # the defaults, then config files and --key=value in order, each type kept
    cfg = dict(defaults)
    for arg in args:
        if "=" not in arg:
            if arg.startswith("--"):
                raise ValueError(f"an override without a value: {arg}")
            ns: dict[str, Any] = {}
            exec(Path(arg).read_text(encoding="utf-8"), ns)
            for k, v in ns.items():
                if not k.startswith("__"):
                    cfg[k] = typed(k, v, cfg)
            continue
        if not arg.startswith("--"):
            raise ValueError(f"an override not written --key=value: {arg}")
        key, val = arg[2:].split("=", 1)
        try:
            v = literal_eval(val)
        except (SyntaxError, ValueError):
            v = val
        cfg[key] = typed(key, v, cfg)
    return cfg


def load(path: Path, n: int | None = None) -> tuple[Rows, str]:
    # the first n rows, all when n is None: tokens end to end, row offsets; sha256 of the bytes
    h = hashlib.sha256()
    toks = array("B")
    offs = array("q", [0])
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            if n is not None and i > n:
                break
            h.update(line)
            ids = encode(json.loads(line)["text"])
            if len(ids) > BLOCK_SIZE:
                raise ValueError(f"{path}:{i}: {len(ids)} tokens, block size is {BLOCK_SIZE}")
            if IDS["START"] not in ids:
                raise ValueError(f"{path}:{i}: no START")
            toks.extend(ids)
            offs.append(len(toks))
    if n is not None and len(offs) - 1 < n:
        raise ValueError(f"{path}: {len(offs) - 1} rows, fewer than {n}")
    return (np.frombuffer(toks, dtype=np.uint8), np.frombuffer(offs, dtype=np.int64)), h.hexdigest()


def card(path: Path) -> dict[tuple[str, int], str]:
    # the sha-256 table: (file, lines) to digest
    text = path.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\S+\.jsonl) \| (\d+) \| `([0-9a-f]{64})` \|$", text, re.M)
    return {(f, int(n)): d for f, n, d in rows}


def carded(path: Path, rows: int, digest: str, cards: dict[tuple[str, int], str]) -> bool:
    # listed with this row count: the digest must match
    want = cards.get((path.name, rows))
    if want is not None and want != digest:
        raise ValueError(f"{path}: {rows} rows, sha256 {digest}, the card has {want}")
    return want is not None


def batch(rows: Rows, ix: Tensor, device: str = "cpu") -> tuple[Tensor, Tensor]:
    # padded to the longest row; targets -1 up to and including START and at padding
    toks, offs = rows
    rs = [torch.from_numpy(toks[offs[i] : offs[i + 1]].astype(np.int64)) for i in ix.tolist()]
    t = max(len(r) for r in rs) - 1
    x = torch.full((len(rs), t), IDS[PAD], dtype=torch.long)
    y = torch.full((len(rs), t), -1, dtype=torch.long)
    for k, r in enumerate(rs):
        x[k, : len(r) - 1] = r[:-1]
        y[k, : len(r) - 1] = r[1:]
        s = int((r == IDS["START"]).nonzero()[0])
        y[k, :s] = -1
    return x.to(device), y.to(device)


def get_lr(it: int, c: dict[str, Any]) -> float:
    # linear warmup, then cosine decay to min_lr
    if it < c["warmup_iters"]:
        return c["learning_rate"] * (it + 1) / (c["warmup_iters"] + 1)
    if it > c["lr_decay_iters"]:
        return c["min_lr"]
    decay_ratio = (it - c["warmup_iters"]) / (c["lr_decay_iters"] - c["warmup_iters"])
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return c["min_lr"] + coeff * (c["learning_rate"] - c["min_lr"])


def git(*args: str) -> str:
    here = Path(__file__).parent
    return subprocess.run(
        ["git", *args], cwd=here, capture_output=True, text=True, check=True
    ).stdout.strip()


def save(path: Path, run: dict[str, Any]) -> None:
    path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


def train(c: dict[str, Any]) -> dict[str, Any]:
    out = Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # one run per directory
    for f in ("run.json", "ckpt.pt"):
        if (out / f).exists():
            raise ValueError(f"{out}: {f} exists")
    device_type = "cuda" if "cuda" in c["device"] else "cpu"
    # float32 on cpu
    dt = c["dtype"] if device_type == "cuda" else "float32"
    if dt not in DTYPES:
        raise ValueError(f"dtype {dt}, not one of {', '.join(DTYPES)}")
    if dt == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("bfloat16 is not supported on this device")
    ctx = nullcontext() if dt == "float32" else torch.autocast(device_type, dtype=DTYPES[dt])
    data = Path(c["data_dir"])
    tf = data / c["train_file"]
    tr, tr_sum = load(tf, c["train_size"])
    va, va_sum = load(data / "val.jsonl")
    # against the dataset card
    cards = card(CARD)
    tr_card = carded(tf, c["train_size"], tr_sum, cards)
    va_card = carded(data / "val.jsonl", len(va[1]) - 1, va_sum, cards)
    torch.manual_seed(c["seed"])
    model = GPT(GPTConfig(n_layer=c["n_layer"], n_head=c["n_head"], n_embd=c["n_embd"]))
    model.to(c["device"])
    opt = model.configure_optimizers(
        c["weight_decay"], c["learning_rate"], (c["beta1"], c["beta2"]), device_type
    )
    ckpt = out / "ckpt.pt"
    run: dict[str, Any] = {
        "config": c,
        "commit": git("rev-parse", "HEAD"),
        "clean": git("status", "--porcelain") == "",
        "data": {
            "train": {
                "path": str(tf),
                "rows": c["train_size"],
                "sha256": tr_sum,
                "carded": tr_card,
            },
            "val": {
                "path": str(data / "val.jsonl"),
                "rows": len(va[1]) - 1,
                "sha256": va_sum,
                "carded": va_card,
            },
        },
        "seed": c["seed"],
        "device": c["device"],
        "dtype": dt,
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "checkpoint": str(ckpt),
        "train_loss": None,
        "val_loss": None,
        "evals": [],
    }
    save(out / "run.json", run)
    g = torch.Generator().manual_seed(c["seed"])

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        # the same batches at every eval
        ge = torch.Generator().manual_seed(c["seed"])
        res: dict[str, float] = {}
        model.eval()
        for split, rows in (("train", tr), ("val", va)):
            losses = torch.zeros(c["eval_iters"])
            for k in range(c["eval_iters"]):
                ix = torch.randint(len(rows[1]) - 1, (c["batch_size"],), generator=ge)
                x, y = batch(rows, ix, c["device"])
                with ctx:
                    _, loss, _ = model(x, y)
                assert loss is not None
                losses[k] = loss.item()
            res[split] = losses.mean().item()
        model.train()
        return res

    losses: dict[str, float] = {}
    for it in range(c["max_iters"] + 1):
        lr = get_lr(it, c)
        if it % c["eval_interval"] == 0 or it == c["max_iters"]:
            losses = estimate_loss()
            run["evals"].append({"iter": it, "lr": lr, **losses})
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "model_args": asdict(model.config),
                    "iter_num": it,
                    "config": c,
                },
                ckpt,
            )
        if it == c["max_iters"]:
            break
        for group in opt.param_groups:
            group["lr"] = lr
        # gradient accumulation
        for _ in range(c["gradient_accumulation_steps"]):
            ix = torch.randint(len(tr[1]) - 1, (c["batch_size"],), generator=g)
            x, y = batch(tr, ix, c["device"])
            with ctx:
                _, loss, _ = model(x, y)
            assert loss is not None
            (loss / c["gradient_accumulation_steps"]).backward()
        if c["grad_clip"] != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
    run["train_loss"], run["val_loss"] = losses["train"], losses["val"]
    save(out / "run.json", run)
    return run


if __name__ == "__main__":
    train(configure(sys.argv[1:]))
