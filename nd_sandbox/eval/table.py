"""the boundary table and the training curves from run files: per model size, training rows,
scored file and bucket, every seed's values and checkpoint sha256 and the fraction of seeds whose
bucket is bounded, under the runs' commit and the printing code's commit and clean flag, none
unless the seeds are exactly the contract's 0 to SEEDS - 1, each sampled at its own seed, in
passk's chunk and on its condition's one device, gpu and library versions

python -m nd_sandbox.eval.table <run.json ...> --budget=<b>"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nd_sandbox.eval.contract import P_SAMPLES, SEEDS
from nd_sandbox.eval.reach import bounded
from nd_sandbox.model import sft


def read(path: Path) -> dict[str, Any]:
    # a run on a clean tree
    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if run.get("clean") is not True:
        raise ValueError(f"{path}: not run on a clean tree")
    return run


def table(paths: Sequence[Path], b: int) -> list[dict[str, Any]]:
    # pass@k run files, each joined to the training run beside its checkpoint
    if not paths:
        raise ValueError("no run files")
    if b < 1:
        raise ValueError(f"budget {b} is not positive")
    commits: set[str] = set()
    sums: dict[Path, str] = {}
    # per condition: the training digests and config, each seed's training directory
    digests: dict[tuple[int, ...], tuple[str, str]] = {}
    cfgs: dict[tuple[int, ...], dict[str, Any]] = {}
    dirs: dict[tuple[int, ...], dict[int, Path]] = {}
    devs: dict[tuple[int, ...], str] = {}
    envs: dict[tuple[int, ...], dict[str, Any]] = {}
    tenvs: dict[tuple[int, ...], dict[str, Any]] = {}
    # per scored file and split: its digest, samples and take
    specs: dict[tuple[str, str], tuple[str, int, int]] = {}
    cells: dict[tuple[Any, ...], dict[int, dict[str, Any]]] = {}
    for p in paths:
        s = read(p)
        res = s.get("result")
        if "seed" not in s or not isinstance(res, dict) or "bucket" not in res:
            raise ValueError(f"{p}: not a finished pass@k run")
        ck = Path(s["checkpoint"]["path"])
        if ck not in sums:
            sums[ck] = hashlib.sha256(ck.read_bytes()).hexdigest()
        if sums[ck] != s["checkpoint"]["sha256"]:
            raise ValueError(f"{p}: {ck} is not the checkpoint it scored")
        t = read(ck.parent / "run.json")
        c = t["config"]
        if t["stopped"] != "max_iters":
            raise ValueError(f"{ck.parent}: training did not finish at max_iters")
        # the whole schedule, not a shorter max_iters
        ep, top = t["epochs"], c["max_epochs"]
        if ep < top:
            raise ValueError(f"{ck.parent}: {ep} epochs, its config's max_epochs {top}")
        commits.update((s["commit"], t["commit"]))
        cond = (c["n_layer"], c["n_head"], c["n_embd"], c["train_size"])
        d = (t["data"]["train"]["sha256"], t["data"]["val"]["sha256"])
        if digests.setdefault(cond, d) != d:
            raise ValueError(f"{ck.parent}: other training data than its condition's")
        # all but seed and output directory
        same = {k: v for k, v in c.items() if k not in ("seed", "out_dir")}
        if cfgs.setdefault(cond, same) != same:
            raise ValueError(f"{ck.parent}: other training config than its condition's")
        # a schedule ending at its last step
        ld, mx = c["lr_decay_iters"], c["max_iters"]
        if ld != mx:
            raise ValueError(f"{ck.parent}: lr_decay_iters {ld}, its max_iters {mx}")
        seed = t["seed"]
        # distinct seeds
        if dirs.setdefault(cond, {}).setdefault(seed, ck.parent) != ck.parent:
            raise ValueError(f"{ck.parent}: seed {seed} already trained in {dirs[cond][seed]}")
        if s["seed"] != seed:
            raise ValueError(f"{p}: sampling seed {s['seed']}, its training seed {seed}")
        f = (Path(s["data"]["path"]).name, s["args"]["split"])
        spec = (s["data"]["sha256"], s["args"]["n"], s["args"]["take"])
        if specs.setdefault(f, spec) != spec:
            raise ValueError(f"{p}: {f[0]} scored with other rows, samples or take")
        # chunk and device change the samples at a seed
        ch = s["args"].get("chunk")
        if ch != P_SAMPLES:
            raise ValueError(f"{p}: sampled in chunks of {ch}, passk's {P_SAMPLES}")
        dv = s["device"]
        if devs.setdefault(cond, dv) != dv:
            raise ValueError(f"{p}: sampled on {dv}, its condition's other seeds on {devs[cond]}")
        # and the gpu and versions, of sampling and of training
        for w, r, got in ((p, s, envs), (ck.parent, t, tenvs)):
            ev = {"gpu": r["gpu"], "deterministic": r["deterministic"], **r["versions"]}
            e = got.setdefault(cond, ev)
            for k in sorted(e.keys() | ev.keys()):
                x, y = ev.get(k, "absent"), e.get(k, "absent")
                if x != y:
                    raise ValueError(f"{w}: {k} {x}, its condition's other seeds {y}")
        # the fewest samples of any theorem
        n = min(v["n"] for v in res["theorem"].values())
        for name, v in res["bucket"].items():
            cell = cells.setdefault((*cond, *f, name), {})
            if seed in cell:
                raise ValueError(f"{p}: seed {seed} scored twice")
            cell[seed] = {
                "theorems": v["theorems"],
                "reached": v["reached"],
                "upper": v["upper"],
                "bounded": v["reached"] == 0 and bounded(n, 0, b),
                "pass@1": res["pass"]["pass@1"],
                "val_loss": t["best_val_loss"],
                "sha256": sums[ck],
            }
    if len(commits) != 1:
        raise ValueError(f"run files from {len(commits)} commits: {', '.join(sorted(commits))}")
    out: list[dict[str, Any]] = []
    for (nl, nh, ne, ts, rows, split, name), cell in sorted(cells.items()):
        ks = sorted(cell)
        out.append(
            {
                "size": f"{nl}x{nh}x{ne}",
                "train_size": ts,
                "rows": rows,
                "split": split,
                "bucket": name,
                # the runs' one commit
                "commit": next(iter(commits)),
                "theorems": cell[ks[0]]["theorems"],
                "seeds": ks,
                **{
                    x: [cell[k][x] for k in ks]
                    for x in ("reached", "upper", "pass@1", "val_loss", "sha256")
                },
                "bounded": (
                    sum(cell[k]["bounded"] for k in ks) if ks == list(range(SEEDS)) else None
                ),
            }
        )
    return out


def card(rows: list[dict[str, Any]]) -> str:
    # per seed values in seed order
    lines = [
        "| size | training rows | rows | split | bucket | theorems | seeds | reached |"
        " largest upper | bounded seeds | pass@1 | val loss | checkpoint sha256 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['size']} | {r['train_size']} | {r['rows']} | {r['split']} | {r['bucket']} |"
        f" {r['theorems']} | {' / '.join(map(str, r['seeds']))} |"
        f" {' / '.join(map(str, r['reached']))} |"
        f" {' / '.join(f'{u:.3g}' for u in r['upper'])} |"
        + (" not measured |" if r["bounded"] is None else f" {r['bounded']}/{len(r['seeds'])} |")
        + f" {' / '.join(f'{x:.3f}' for x in r['pass@1'])} |"
        f" {' / '.join(f'{x:.4f}' for x in r['val_loss'])} |"
        f" {' / '.join(r['sha256'])} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> list[dict[str, Any]]:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.eval.table")
    a.add_argument("runs", type=Path, nargs="+", help="run.json files of pass@k")
    a.add_argument("--budget", type=int, required=True, help="checker calls rl spends, b")
    args = a.parse_args(argv)
    rows = table(args.runs, args.budget)
    # the runs' commit, then the code that printed it
    clean = sft.git("status", "--porcelain") == ""
    runs = " ".join(sorted({r["commit"] for r in rows}))
    head = sft.git("rev-parse", "HEAD")
    print(f"runs at commit {runs}, printed at commit {head}, {'clean' if clean else 'dirty'} tree")
    print(card(rows), end="")
    return rows


if __name__ == "__main__":
    main()
