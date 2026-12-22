"""supervised training on the proof streams: the loss on the proof lines only, to the end of the
schedule, the checkpoint at the lowest validation loss kept, a run file per run; or fine-tuning
from a trained checkpoint and its optimizer, an augmentation a fixed share of every batch for a
fixed number of passes, the learning rate re-warmed over 1% of the steps to ft_peak times the base
run's peak, then decayed linearly to 0

python -m nd_sandbox.model.sft configs/sft_m.py [--key=value ...]"""

import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from array import array
from ast import literal_eval
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.augment import FILES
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
# '' a fresh model; else the checkpoint fine-tuned
init = ""
# '' no arm; else rl, oracle, gen or none, recorded
arm = ""
# '' none; else with init, aug_share of each batch for aug_passes passes
aug_file = ""
aug_share = 0.3
aug_passes = 4
# with init and no aug_file, the rows its steps count; 0: the rl arm's card line
none_rows = 0
# with init, the peak lr as a multiple of the init run's learning_rate
ft_peak = 1.0
# '' none; else with init, its loss recorded beside val as aug_val
aug_val_file = ""
train_size = 2_000_000
val_file = "val.jsonl"
batch_size = 64
gradient_accumulation_steps = 1
# model
n_layer = 6
n_head = 6
n_embd = 384
# adamw
learning_rate = 1e-3
# -1: max_epochs passes
max_iters = -1
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# schedule
warmup_iters = 500
# -1: max_iters
lr_decay_iters = -1
min_lr = 1e-4
max_epochs = 10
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
    cfg: dict[str, Any] = dict(defaults)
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
    # rows per iteration, rounded up; sft keys only
    if cfg.get("max_iters") == -1:
        rows = cfg["batch_size"] * cfg["gradient_accumulation_steps"]
        cfg["max_iters"] = math.ceil(cfg["max_epochs"] * cfg["train_size"] / rows)
    if cfg.get("lr_decay_iters") == -1:
        cfg["lr_decay_iters"] = cfg["max_iters"]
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


def carded(path: Path, rows: int, digest: str, cards: dict[tuple[str, int], str]) -> None:
    # listed with this row count and this digest
    want = cards.get((path.name, rows))
    if want is None:
        raise RuntimeError(f"{path}: {rows} rows, sha256 {digest}, not in the card")
    if want != digest:
        raise ValueError(f"{path}: {rows} rows, sha256 {digest}, the card has {want}")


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


def warmup(steps: int) -> int:
    # a fine-tune's: 1% of its steps, at least 1
    return max(1, -(-steps // 100))


def get_lr(it: int, c: dict[str, Any]) -> float:
    # linear warmup
    if it < c["warmup_iters"]:
        return c["learning_rate"] * (it + 1) / (c["warmup_iters"] + 1)
    # fine-tuning: linear decay to 0
    if c["init"]:
        w = c["warmup_iters"]
        return c["learning_rate"] * (c["max_iters"] - it) / max(1, c["max_iters"] - w)
    # cosine decay to min_lr
    if it > c["lr_decay_iters"]:
        return c["min_lr"]
    decay_ratio = (it - c["warmup_iters"]) / (c["lr_decay_iters"] - c["warmup_iters"])
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return c["min_lr"] + coeff * (c["learning_rate"] - c["min_lr"])


@torch.no_grad()
def estimate_loss(
    model: GPT, splits: dict[str, Rows], c: dict[str, Any], ctx: AbstractContextManager[Any]
) -> dict[str, Any]:
    # the same batches at every eval, a stream apart from training's; val's per batch too
    ge = torch.Generator().manual_seed(c["seed"] + 1)
    res: dict[str, Any] = {}
    model.eval()
    for split, rows in splits.items():
        losses = torch.zeros(c["eval_iters"])
        for k in range(c["eval_iters"]):
            ix = torch.randint(len(rows[1]) - 1, (c["batch_size"],), generator=ge)
            x, y = batch(rows, ix, c["device"])
            with ctx:
                _, loss = model(x, y)
            assert loss is not None
            losses[k] = loss.item()
        res[split] = losses.mean().item()
        if split == "val":
            res["val_batches"] = losses.tolist()
    model.train()
    return res


def system(device: str) -> dict[str, Any]:
    # deterministic on cuda; the gpu and the versions, cuda fields null off cuda
    cuda = device.startswith("cuda")
    if cuda:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cuda": torch.version.cuda if cuda else None,
            "cudnn": torch.backends.cudnn.version() if cuda else None,
        },
    }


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
    vf = data / c["val_file"]
    tr, tr_sum = load(tf, c["train_size"])
    va, va_sum = load(vf)
    # against the dataset card
    cards = card(CARD)
    carded(tf, c["train_size"], tr_sum, cards)
    carded(vf, len(va[1]) - 1, va_sum, cards)
    for x in ("aug_file", "aug_val_file", "none_rows"):
        if c[x] and not c["init"]:
            raise ValueError(f"{x} {c[x]} without init")
    if c["none_rows"] < 0 or (c["none_rows"] and c["aug_file"]):
        raise ValueError(f"none_rows {c['none_rows']}: below 0, or with aug_file {c['aug_file']!r}")
    aug: dict[str, Any] = {}
    # the losses estimated, any augmentation's validation last
    splits = {"train": tr, "val": va}
    # augmentation rows per batch, and in the file
    k, na = round(c["aug_share"] * c["batch_size"]), 0
    # the rows drawn: training rows, then any augmentation's
    mix = tr
    ck: dict[str, Any] = {}
    if c["init"]:
        if not 0 < k <= c["batch_size"]:
            raise ValueError(f"aug_share {c['aug_share']}: {k} of {c['batch_size']} rows a batch")
        if c["aug_file"]:
            af = data / c["aug_file"]
            (at, ao), a_sum = load(af)
            n = na = len(ao) - 1
            carded(af, n, a_sum, cards)
            # after the training rows, drawn by index
            mix = (np.concatenate([tr[0], at]), np.concatenate([tr[1], ao[1:] + len(tr[0])]))
            aug = {"aug": {"path": str(af), "rows": na, "tokens": len(at), "sha256": a_sum}}
        elif c["none_rows"]:
            # the steps of an augmentation of these rows, on training rows alone
            n = c["none_rows"]
        else:
            # the none arm: the rl arm's rows, as its card line lists them
            ns = [m for f, m in cards if f == FILES["rl"]]
            if len(ns) != 1:
                raise ValueError(f"{FILES['rl']}: {len(ns)} card lines, the none arm needs 1")
            n = ns[0]
        acc = c["gradient_accumulation_steps"]
        steps = math.ceil(c["aug_passes"] * n / (k * acc))
        if aug:
            aug["aug"] |= {"share": k / c["batch_size"], "passes": c["aug_passes"], "steps": steps}
        if c["aug_val_file"]:
            avf = data / c["aug_val_file"]
            splits["aug_val"], v_sum = load(avf)
            nv = len(splits["aug_val"][1]) - 1
            carded(avf, nv, v_sum, cards)
            aug["aug_val"] = {"path": str(avf), "rows": nv, "sha256": v_sum}
        ck = torch.load(c["init"], map_location=c["device"])
        got = {x: ck["model_args"][x] for x in ("n_layer", "n_head", "n_embd")}
        if got != {x: c[x] for x in got}:
            raise ValueError(f"{c['init']}: model_args {got}, not the config's")
        # the peak: ft_peak times the init run's
        p = Path(c["init"]).parent / "run.json"
        if not p.exists():
            raise ValueError(f"{p}: no run file beside the init checkpoint")
        s = json.loads(p.read_text(encoding="utf-8"))
        if s["stopped"] != "max_iters" or s["best_iter"] is None:
            raise ValueError(f"{p}: unfinished or without a best_iter")
        # the whole schedule, not a shorter max_iters
        ep, top = s["epochs"], s["config"]["max_epochs"]
        if ep < top:
            raise ValueError(f"{p}: {ep} epochs, its config's max_epochs {top}")
        # a schedule ending at its last step
        ld, mx = s["config"]["lr_decay_iters"], s["config"]["max_iters"]
        if ld != mx:
            raise ValueError(f"{p}: lr_decay_iters {ld}, its max_iters {mx}")
        lr = c["ft_peak"] * s["config"]["learning_rate"]
        sched = {"warmup_iters": warmup(steps), "lr_decay_iters": steps, "min_lr": 0.0}
        c = {**c, "learning_rate": lr, "max_iters": steps, **sched}
    env = system(c["device"])
    torch.manual_seed(c["seed"])
    if ck:
        model = GPT(GPTConfig(**ck["model_args"]))
        model.load_state_dict(ck["model"])
    else:
        model = GPT(GPTConfig(n_layer=c["n_layer"], n_head=c["n_head"], n_embd=c["n_embd"]))
    model.to(c["device"])
    opt = model.configure_optimizers(
        c["weight_decay"], c["learning_rate"], (c["beta1"], c["beta2"]), device_type
    )
    # fine-tuning continues the init run's optimizer, its lr set each step
    if ck:
        opt.load_state_dict(ck["optimizer"])
    ckpt = out / "ckpt.pt"
    run: dict[str, Any] = {
        "config": c,
        "commit": git("rev-parse", "HEAD"),
        "clean": git("status", "--porcelain") == "",
        "init": {
            "path": c["init"],
            "sha256": hashlib.sha256(Path(c["init"]).read_bytes()).hexdigest(),
        }
        if c["init"]
        else None,
        "data": {
            "train": {
                "path": str(tf),
                "rows": c["train_size"],
                "sha256": tr_sum,
            },
            "val": {
                "path": str(vf),
                "rows": len(va[1]) - 1,
                "sha256": va_sum,
            },
            **aug,
        },
        "seed": c["seed"],
        "device": c["device"],
        "dtype": dt,
        **env,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": None,
        "train_loss": None,
        "val_loss": None,
        "best_iter": None,
        "best_val_loss": None,
        "epochs": None,
        "stopped": None,
        "evals": [],
    }
    save(out / "run.json", run)
    g = torch.Generator().manual_seed(c["seed"])
    per = c["batch_size"] * c["gradient_accumulation_steps"]
    # every augmentation row once a pass, each pass shuffled
    order = torch.zeros(0, dtype=torch.long)
    if na:
        order = torch.cat([torch.randperm(na, generator=g) for _ in range(c["aug_passes"])])
    ft, pos = bool(c["init"]), 0
    losses: dict[str, Any] = {}
    for it in range(c["max_iters"] + 1):
        lr = get_lr(it, c)
        # fine-tuning: at the start and the end only
        due = it == 0 if ft else it % c["eval_interval"] == 0
        if due or it == c["max_iters"]:
            # on training rows alone, the same batches in every arm
            losses = estimate_loss(model, splits, c, ctx)
            run["evals"].append({"iter": it, "lr": lr, **losses})
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            # the best checkpoint kept; fine-tuning keeps the last, no early stop
            best = run["best_val_loss"] is None or losses["val"] < run["best_val_loss"]
            if not ft and best:
                run["best_iter"], run["best_val_loss"] = it, losses["val"]
            if run["best_iter"] == it or (ft and it == c["max_iters"]):
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "model_args": asdict(model.config),
                        "iter_num": it,
                        "best_val_loss": losses["val"],
                        "config": c,
                    },
                    ckpt,
                )
                run["checkpoint_sha256"] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if it == c["max_iters"]:
            run["epochs"] = it * per / c["train_size"]
            run["stopped"] = "max_iters"
            break
        for group in opt.param_groups:
            group["lr"] = lr
        # gradient accumulation
        for _ in range(c["gradient_accumulation_steps"]):
            # the next k augmentation rows, fewer at the end, the rest training rows
            a = c["train_size"] + order[pos : pos + k]
            pos += len(a)
            rest = torch.randint(c["train_size"], (c["batch_size"] - len(a),), generator=g)
            ix = torch.cat([a, rest])
            x, y = batch(mix, ix, c["device"])
            with ctx:
                _, loss = model(x, y)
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
