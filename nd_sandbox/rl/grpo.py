"""the policy-gradient step: reward from check alone, a halt on an accepted proof of an invalid
sequent or with an invalid line, advantages centred on the group mean, a token sum over a constant,
separate low and high clip ranges, the reference penalty off by default; what a step logs, first
successes, and rewarded rollouts that cover an rl-test theorem; the run driver, no prompt that
covers an rl-test theorem, rl-train and rl-test theorems, one split of them or a baseline's listed
rl-test theorems, from a keys file of the run's init and unchanged run files, scored at fixed
intervals, rl-train ones never prompted apart, a run file per run,
a halt by the guard recorded in it with its proof, every accepted training proof of a frontier row
in a proofs file beside it, the policy's weights kept at every eval; the run samples, scores and
updates in float32; in mode rft the same prompts, rollouts and guard, the accepted rollouts of each
step a completion-only loss, every rollout counted toward the budget

python -m nd_sandbox.rl.grpo configs/rl_n2.py [configs/abl_kl.py] [--key=value ...]
python -m nd_sandbox.rl.grpo configs/rft_n2.py [--key=value ...]"""

import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from nd_sandbox.data.splits import Index, Row, seq
from nd_sandbox.data.tokenizer import IDS
from nd_sandbox.logic.formulas import covers, key
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check, derived, header, step
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.model.sft import git, save
from nd_sandbox.rl.rollout import Batch, Mixture, heldout, logps, rollout

# rule tokens past the premises and assumptions
RULES = [IDS[x] for x in REFS if x not in ("PREM", "ASSUME")]
# the guard's message, before the proof
UNSOUND = "accepted and invalid: "
MODES = ("rl", "rft")


class UnsoundError(RuntimeError):
    pass


# lowercase globals are the config
out_dir = "runs/rl"
seed = 0
init = "runs/sft-m/ckpt.pt"
# data
data_dir = "data"
bucket = "n2"
mix_file = "train.jsonl"
mix_size = 100_000
rho = 0.5
# rollouts
n_prompts = 64
group = 16
temperature = 1.0
max_new = 256
# adamw, constant rate
learning_rate = 1e-5
weight_decay = 0.0
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# the step
# rl, or rft: the accepted rollouts as supervised targets
mode = "rl"
minibatches = 4
clip_low = 0.2
clip_high = 0.28
kl = 0.0
std = False
max_steps = 1024
# eval
eval_interval = 128
# at least the contract's rl-test minimum on n2 and rule
eval_take = 450
# one split of the take, '' all
eval_split = ""
# a baseline's keys file from figures --solved, '' none
eval_keys = ""
p_samples = 200
p_temperature = 1.0
eval_chunk = 200
# system, no cuda probe on import
device = "cuda"

CONFIG = {
    k: v
    for k, v in globals().items()
    if k.islower() and not k.startswith("_") and isinstance(v, int | float | bool | str)
}


def reward(b: Batch, rows: Sequence[Row]) -> Tensor:
    # 1 for an accepted proof of its own row's sequent; every acceptance against truth first, its
    # sequent and each derived line from its dependencies
    out: list[float] = []
    for i, text in enumerate(b.texts):
        r = check(text)
        h = header(text.split()) if r.ok else None
        if h is not None and not (
            valid(h[0].goal, h[0].prems) and all(valid(f, ps) for f, ps in derived(text))
        ):
            raise UnsoundError(UNSOUND + text)
        ok = h is not None and (h[0].goal, h[0].prems) == seq(rows[int(b.row[i])])
        out.append(1.0 if ok else 0.0)
    return torch.tensor(out, device=b.ids.device)


def advantages(rew: Tensor, group: int, std: bool = False) -> Tensor:
    # one per rollout, minus its group's mean; with std, over the group's deviation too, of two
    # or more
    if std and group < 2:
        raise ValueError(f"std over a group of {group}")
    r = rew.view(-1, group)
    adv = r - r.mean(1, keepdim=True)
    if std:
        adv = adv / (r.std(1, keepdim=True) + 1e-8)
    return adv.view(-1)


def loss(
    lp: Tensor,
    old: Tensor,
    adv: Tensor,
    mask: Tensor,
    clip_low: float,
    clip_high: float,
    norm: float,
    ref: Tensor | None = None,
    kl: float = 0.0,
) -> Tensor:
    # per token the larger of the plain and the clipped term; per rollout the token sum over norm,
    # then the mean over rollouts
    ratio = torch.exp(lp - old)
    a = adv[:, None]
    pg = torch.max(-a * ratio, -a * ratio.clamp(1 - clip_low, 1 + clip_high))
    out = (pg * mask).sum(1) / norm
    if kl > 0:
        if ref is None:
            raise ValueError(f"kl {kl} without reference log-probabilities")
        x = (ref - lp).clamp(-40.0, 40.0)
        out = out + kl * ((torch.expm1(x) - x) * mask).sum(1) / norm
    return out.mean()


def update(
    model: GPT,
    opt: torch.optim.Optimizer,
    b: Batch,
    adv: Tensor,
    c: dict[str, Any],
    gen: torch.Generator,
    ref: GPT | None = None,
) -> float:
    # the old log-probabilities once, then one pass over equal minibatches in a seeded order
    n, m, t = len(b.texts), c["minibatches"], c["temperature"]
    if m < 1 or n % m:
        raise ValueError(f"{n} rollouts in {m} minibatches")
    with torch.no_grad():
        old = logps(model, b, t)[0]
        # no reference run at kl 0
        rp = logps(ref, b, t)[0] if c["kl"] > 0 and ref is not None else None
    order = torch.randperm(n, generator=gen).to(b.ids.device)
    total = 0.0
    for ix in order.chunk(m):
        texts = [b.texts[j] for j in ix.tolist()]
        mb = Batch(b.ids[ix], b.start[ix], b.end[ix], b.mask[ix], texts, b.row[ix])
        lp = logps(model, mb, t)[0]
        x = loss(
            lp,
            old[ix],
            adv[ix],
            mb.mask,
            c["clip_low"],
            c["clip_high"],
            c["max_new"],
            None if rp is None else rp[ix],
            c["kl"],
        )
        x.backward()
        if c["grad_clip"] != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        total += x.item()
    return total / m


def tune(
    model: GPT,
    opt: torch.optim.Optimizer,
    b: Batch,
    rew: Tensor,
    c: dict[str, Any],
    gen: torch.Generator,
) -> float | None:
    # update's seeded order; per minibatch the supervised token mean on its accepted rollouts,
    # none accepted no step; the mean over minibatches that stepped
    n, m = len(b.texts), c["minibatches"]
    if m < 1 or n % m:
        raise ValueError(f"{n} rollouts in {m} minibatches")
    order = torch.randperm(n, generator=gen).to(b.ids.device)
    out: list[float] = []
    for ix in order.chunk(m):
        ok = ix[rew[ix] > 0]
        if not len(ok):
            continue
        # -1 through start and at padding, as sft.batch
        y = torch.where(b.mask[ok], b.ids[ok, 1:], -1).contiguous()
        x = model(b.ids[ok, :-1], y)[1]
        assert x is not None
        x.backward()
        if c["grad_clip"] != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        out.append(x.item())
    return sum(out) / len(out) if out else None


def nesting(text: str) -> int:
    # an accepted proof only; the most subproofs open at once
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    top = 0
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        r = step(s, t[i:e])
        assert not isinstance(r, str)
        s, i = r, e + 1
        top = max(top, len(s.stack))
    return top


def mean(x: Tensor) -> float | None:
    return float(x.float().mean()) if x.numel() else None


def stats(b: Batch, rew: Tensor, ent: Tensor, rows: Sequence[Row]) -> dict[str, Any]:
    # reward per bucket, entropy at sampled rule and assume tokens, lengths
    bs = [rows[int(i)].get("bucket", "train") for i in b.row]
    y = b.ids[:, 1:]
    rule = b.mask & torch.isin(y, torch.tensor(RULES, device=y.device))
    assume = b.mask & (y == IDS["ASSUME"])
    ok = [i for i in range(len(bs)) if rew[i] > 0]
    by = {k: [i for i, x in enumerate(bs) if x == k] for k in dict.fromkeys(bs)}
    return {
        "reward": {k: mean(rew[ix]) for k, ix in by.items()},
        "entropy": {"rule": mean(ent[rule]), "ASSUME": mean(ent[assume])},
        "tokens": mean(b.mask.sum(1)),
        "lines": mean(torch.tensor([b.texts[i].split().count(".") for i in ok])),
        "rollouts": len(bs),
    }


def first(
    events: dict[str, dict[str, Any]],
    b: Batch,
    rew: Tensor,
    rows: Sequence[Row],
    step: int,
    spent: int,
    seen: dict[str, int],
) -> None:
    # the first rewarded rollout per key, in batch order, with the rollouts on its key so far;
    # never overwritten
    for i, text in enumerate(b.texts):
        r = rows[int(b.row[i])]
        if rew[i] > 0 and r["key"] not in events:
            events[r["key"]] = {
                "step": step,
                "B": spent,
                "tries": seen[r["key"]],
                "bucket": r.get("bucket", "train"),
                "rules": sorted({x for x in text.split() if x in REFS}),
                "nesting": nesting(text),
            }


def keep(
    path: Path,
    kept: set[tuple[str, str]],
    b: Batch,
    rew: Tensor,
    rows: Sequence[Row],
    step: int,
    spent: int,
) -> None:
    # every rewarded rollout of a frontier row, in batch order, once per key and text; bytes, so
    # line ends do not depend on the platform
    with path.open("ab") as f:
        for i, text in enumerate(b.texts):
            r = rows[int(b.row[i])]
            if rew[i] > 0 and r.get("bucket", "train") != "train" and (r["key"], text) not in kept:
                kept.add((r["key"], text))
                x = {"key": r["key"], "step": step, "B": spent, "text": text}
                f.write((json.dumps(x, separators=(",", ":")) + "\n").encode())


def covered(
    events: dict[str, dict[str, Any]],
    b: Batch,
    rew: Tensor,
    rows: Sequence[Row],
    step: int,
    spent: int,
    idx: dict[str, Index],
    own: str,
    keys: Sequence[str],
) -> dict[str, int]:
    # rewarded rollouts with a closed segment that covers an rl-test theorem, per bucket; the
    # first per theorem of the own bucket, keys in the order of its index, as exercises marks them
    bs = [rows[int(i)].get("bucket", "train") for i in b.row]
    out = dict.fromkeys(bs, 0)
    for i, text in enumerate(b.texts):
        if rew[i] <= 0:
            continue
        n = text.split().count(".")
        segs = [d for a in range(1, n + 1) for d in derived(text, a)]
        out[bs[i]] += any(x.hit(g, ps) for g, ps in segs for x in idx.values())
        mine = [(g, ps) for g, ps in segs if idx[own].hit(g, ps)]
        if not mine:
            continue
        for k, (tg, tps) in zip(keys, idx[own].seqs, strict=True):
            if k not in events and any(covers(g, ps, tg, tps) for g, ps in mine):
                events[k] = {"step": step, "B": spent}
    return out


def hits(idx: dict[str, Index], rows: Sequence[Row]) -> list[list[str]]:
    # per row, the buckets with an rl-test theorem its sequent covers
    return [[b for b, x in idx.items() if x.hit(*seq(r))] for r in rows]


def budget(c: dict[str, Any]) -> int:
    # checker calls in training, one per rollout
    return c["max_steps"] * c["n_prompts"] * c["group"]


def pool(path: Path, n: int) -> tuple[list[Row], int, str]:
    # the first n rows; the line count and sha-256 of the whole file
    h = hashlib.sha256()
    rows: list[Row] = []
    lines = 0
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            lines += 1
            if lines <= n:
                rows.append(json.loads(line))
    if lines < n:
        raise ValueError(f"{path}: {lines} rows, fewer than {n}")
    return rows, lines, h.hexdigest()


def train(c: dict[str, Any]) -> dict[str, Any]:
    # the mode, then std as advantages refuses, before any run file
    if c["mode"] not in MODES:
        raise ValueError(f"mode {c['mode']!r}, not one of {', '.join(MODES)}")
    if c["mode"] == "rft" and c["kl"] > 0:
        raise ValueError(f"kl {c['kl']} in mode rft")
    if c["mode"] == "rft" and c["std"]:
        raise ValueError("std in mode rft")
    if c["std"] and c["group"] < 2:
        raise ValueError(f"std over a group of {c['group']}")
    if c["eval_keys"] and (c["max_steps"], c["eval_split"]) != (0, "rl-test"):
        raise ValueError(
            f"eval_keys with max_steps {c['max_steps']} and eval_split {c['eval_split']!r},"
            " a baseline on rl-test only"
        )
    out = Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # one run per directory, kept policies too
    pol = sorted(p.name for p in out.glob("ckpt-*.pt"))
    for f in ("run.json", "ckpt.pt", "proofs.jsonl", *pol):
        if (out / f).exists():
            raise ValueError(f"{out}: {f} exists")
    device_type = "cuda" if "cuda" in c["device"] else "cpu"
    # data before anything is written, so a tripped assertion leaves no run file
    data = Path(c["data_dir"])
    held, sums, tests = heldout(data)
    banned = {k for t in tests.values() for k in t}
    # the rl-test theorems of every bucket, by the build's leak rule
    tested = {b: [r for r in rs if r.get("split") == "rl-test"] for b, rs in held.items()}
    idx = {b: Index([seq(r) for r in rs]) for b, rs in tested.items()}
    pooled, lines, digest = pool(data / c["mix_file"], c["mix_size"])
    # a cover of the own bucket halts, as its build never writes one; other covers out of the
    # base pool, counted under every bucket they cover
    hb = hits(idx, pooled)
    for r, h in zip(pooled, hb, strict=True):
        if c["bucket"] in h:
            t = next(t for t in tested[c["bucket"]] if covers(*seq(r), *seq(t)))
            raise RuntimeError(f"an rl-test theorem of {c['bucket']} in the base pool: {t['key']}")
    base = [r for r, h in zip(pooled, hb, strict=True) if not h]
    files = {k: (data / f"{k}.jsonl", len(rs), sums[k]) for k, rs in held.items()}
    files["mix"] = (data / c["mix_file"], lines, digest)
    # against the dataset card
    cards = sft.card(sft.CARD)
    for p, n, d in files.values():
        sft.carded(p, n, d, cards)
    info = {k: {"path": str(p), "rows": n, "sha256": d} for k, (p, n, d) in files.items()}
    info["mix"]["dropped"] = {b: sum(b in h for h in hb) for b in idx}
    rows = held[c["bucket"]]
    front = [r for r in rows if r["split"] == "rl-train"]
    hf = hits(idx, front)
    info[c["bucket"]]["covered"] = {b: sum(b in h for h in hf) for b in idx}
    # covers out of the frontier; an rl-test sequent itself stays, for the guard to trip on
    front = [r for r, h in zip(front, hf, strict=True) if not h or key(*seq(r)) in banned]
    # rl-train rows outside it are never prompted
    fk = {r["key"] for r in front}
    mix = Mixture(front, base, c["rho"], banned, list(idx.values()), c["seed"])
    own = [r["key"] for r in tested[c["bucket"]]]
    # the take rule of passk: the first row per key, keys by sha-256
    keys: dict[str, Row] = {}
    for r in rows:
        keys.setdefault(r["key"], r)
    order = sorted(keys, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    ev = [keys[k] for k in order[: c["eval_take"] or None]]
    # the split's rows after the take, so the theorems are the rl runs' own
    ev = [r for r in ev if not c["eval_split"] or r["split"] == c["eval_split"]]
    # a baseline on listed keys: those rows alone, each listed once
    listed: dict[str, Any] = {}
    if c["eval_keys"]:
        p = Path(c["eval_keys"])
        raw = p.read_bytes()
        kf = json.loads(raw)
        if kf["bucket"] != c["bucket"]:
            raise ValueError(f"{p}: bucket {kf['bucket']}, the run's {c['bucket']}")
        # the rung's checkpoint, its run files unchanged, the samples the file asks
        if kf["init"] != c["init"]:
            raise ValueError(f"{p}: init {kf['init']}, the run's {c['init']}")
        h = hashlib.sha256(Path(c["init"]).read_bytes()).hexdigest()
        if kf["init_sha256"] != h:
            raise ValueError(f"{p}: init_sha256 {kf['init_sha256']}, the run's {h}")
        for name, d in kf["runs"]:
            q = Path(kf["root"]) / name / "run.json"
            now = hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else "missing"
            if now != d:
                raise ValueError(f"{p}: {name} sha256 {d}, its run file's {now}")
        if c["p_samples"] < kf["n"]:
            raise ValueError(f"{p}: n {kf['n']}, the run's p_samples {c['p_samples']}")
        if not kf["keys"]:
            raise ValueError(f"{p}: no keys, a rung with nothing solved needs no baseline")
        got = {r["key"] for r in ev}
        for k, n in Counter(kf["keys"]).items():
            if n > 1:
                raise ValueError(f"{p}: {k} listed {n} times")
            if k not in got:
                raise ValueError(f"{p}: {k} not an rl-test theorem of {c['bucket']} in the take")
        ev = [r for r in ev if r["key"] in kf["keys"]]
        listed["eval_keys"] = {"path": c["eval_keys"], "sha256": hashlib.sha256(raw).hexdigest()}
    if not ev:
        raise ValueError(f"{data / (c['bucket'] + '.jsonl')}: no row of split {c['eval_split']!r}")
    env = sft.system(c["device"])
    # a supervised init finished, a base run its whole schedule; an rl policy has no stopped
    p = Path(c["init"]).parent / "run.json"
    src = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if "stopped" in src:
        if src["stopped"] != "max_iters":
            raise ValueError(f"{p}: training did not finish at max_iters")
        ep, top = src["epochs"], src["config"]["max_epochs"]
        if not src["config"]["init"] and ep < top:
            raise ValueError(f"{p}: {ep} epochs, its config's max_epochs {top}")
        # a schedule ending at its last step
        ld, mx = src["config"]["lr_decay_iters"], src["config"]["max_iters"]
        if not src["config"]["init"] and ld != mx:
            raise ValueError(f"{p}: lr_decay_iters {ld}, its max_iters {mx}")
    torch.manual_seed(c["seed"])
    ck = torch.load(c["init"], map_location=c["device"])

    def net() -> GPT:
        m = GPT(GPTConfig(**ck["model_args"]))
        m.load_state_dict(ck["model"])
        return m.to(c["device"])

    model = net()
    # frozen, only with the penalty on
    ref = net().eval().requires_grad_(False) if c["kl"] > 0 else None
    opt = model.configure_optimizers(
        c["weight_decay"], c["learning_rate"], (c["beta1"], c["beta2"]), device_type
    )
    run: dict[str, Any] = {
        "config": c,
        "commit": git("rev-parse", "HEAD"),
        "clean": git("status", "--porcelain") == "",
        "init": {
            "path": c["init"],
            "sha256": hashlib.sha256(Path(c["init"]).read_bytes()).hexdigest(),
        },
        "data": info,
        **listed,
        "seed": c["seed"],
        "device": c["device"],
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        **env,
        "B": 0,
        "steps": [],
        "evals": [],
        "first": {},
        "covered": {},
    }
    save(out / "run.json", run)
    # accepted frontier proofs from training, the texts run.json does not hold
    (out / "proofs.jsonl").write_bytes(b"")
    kept: set[tuple[str, str]] = set()
    dev = next(model.parameters()).device
    g = torch.Generator(device=dev).manual_seed(c["seed"])
    gm = torch.Generator().manual_seed(c["seed"])
    # training rollouts per key
    seen: Counter[str] = Counter()

    def scored(b: Batch, rows: Sequence[Row], it: int) -> Tensor:
        # a halt by the guard on record, with its proof, before it stops the run
        try:
            return reward(b, rows)
        except UnsoundError as e:
            run["halt"] = {"step": it, "B": run["B"], "proof": str(e).removeprefix(UNSOUND)}
            save(out / "run.json", run)
            raise

    def evaluate(it: int) -> dict[str, Any]:
        # a stream per theorem and step, at the temperature it records; accepted proofs counted,
        # texts not kept
        tp = c["p_temperature"]
        per: dict[str, dict[str, Any]] = {}
        for r in ev:
            h = hashlib.sha256(f"{c['seed']} {it} {r['key']}".encode()).digest()
            ge = torch.Generator(device=dev).manual_seed(int.from_bytes(h[:8], "big"))
            n = k = 0
            while n < c["p_samples"]:
                m = min(c["eval_chunk"], c["p_samples"] - n)
                # the block, as passk samples
                b = rollout(model, [r], m, tp, model.config.block_size, ge)
                n += m
                k += int(scored(b, [r], it).sum())
            s = "unprompted" if r["split"] == "rl-train" and r["key"] not in fk else r["split"]
            per[r["key"]] = {"split": s, "n": n, "c": k}
        return {"temperature": tp, "theorem": per}

    for it in range(c["max_steps"] + 1):
        if it % c["eval_interval"] == 0 or it == c["max_steps"]:
            t = time.perf_counter()
            e = evaluate(it)
            run["evals"].append(
                {"step": it, "B": run["B"], "seconds": time.perf_counter() - t, **e}
            )
            got = sum(v["c"] > 0 for v in e["theorem"].values())
            print(f"step {it}: B {run['B']}, {got} of {len(e['theorem'])} theorems reached")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "model_args": asdict(model.config),
                    "step": it,
                    "B": run["B"],
                    "config": c,
                },
                out / "ckpt.pt",
            )
            # the policy alone, for the probes
            p = out / f"ckpt-{it}.pt"
            torch.save({"model": model.state_dict(), "model_args": asdict(model.config)}, p)
            run["evals"][-1]["policy"] = hashlib.sha256(p.read_bytes()).hexdigest()
            save(out / "run.json", run)
        if it == c["max_steps"]:
            break
        prompts = mix.draw(c["n_prompts"])
        b = rollout(model, prompts, c["group"], c["temperature"], c["max_new"], g)
        # the guard halts here, nothing scored after it
        rew = scored(b, prompts, it)
        # one checker call per rollout
        run["B"] += len(b.texts)
        for r in prompts:
            seen[r["key"]] += c["group"]
        first(run["first"], b, rew, prompts, it, run["B"], seen)
        keep(out / "proofs.jsonl", kept, b, rew, prompts, it, run["B"])
        # counted, still rewarded
        cov = covered(run["covered"], b, rew, prompts, it, run["B"], idx, c["bucket"], own)
        with torch.no_grad():
            ent = logps(model, b, c["temperature"])[1]
        # in float32, the policy that sampled; the one branch between the modes
        if c["mode"] == "rl":
            x = update(model, opt, b, advantages(rew, c["group"], c["std"]), c, gm, ref)
        else:
            x = tune(model, opt, b, rew, c, gm)
        s = stats(b, rew, ent, prompts)
        run["steps"].append({"step": it, "B": run["B"], "loss": x, **s, "covered": cov})
    save(out / "run.json", run)
    return run


if __name__ == "__main__":
    train(sft.configure(sys.argv[1:], CONFIG))
