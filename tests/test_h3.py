"""the h3 table, figure and saturation analysis from round files written by hand in the round
driver's shape, round t on rung t, each seed a chain: reach of each round's rung per chain, the
chains that compound and plateau, saturation from the point on the rung a plateau fails, the
labels, the next rung, the compute, the chain refused, the command"""

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.data.augment import FILES, GEN_VAL
from nd_sandbox.eval import figures, h2, h3, sweep
from nd_sandbox.eval.contract import (
    AUG_PASSES,
    AUG_SHARE,
    CONFIDENCE,
    P_SAMPLES,
    P_TEMPERATURE,
    ROUNDS,
    RUNGS_PER_ROUND,
)
from nd_sandbox.eval.reach import upper
from nd_sandbox.eval.sweep import PEAKS
from nd_sandbox.model import sft
from nd_sandbox.rl import grpo, rounds

# rl-test theorems of its rung solved per chain; each chain reaches it from two, its start's
# baseline accepting a
SOLVED = {
    "round-1": (2, 1, 2),
    "round-2": (2, 2, 3),
    "accumulate-3": (3, 3, 3),
    "replace-3": (1, 2, 2),
}
ITERS = {"round-2": 5, "accumulate-3": 7, "replace-3": 6}
# discovery rows of seed 0, one more per seed
AUG = {"round-2": 10, "accumulate-3": 30, "replace-3": 20}
ORDER = (("accumulate", 1), ("accumulate", 2), ("accumulate", 3), ("replace", 3))
BUCKETS = [b for b, _ in rounds.RUNGS]
TAKE = {"n2": 450, "n2-long": 0, "n3": 0}
P_NEXT = 1000
# samples per theorem of each baseline, at least b family-wise over its keys
BASE_N = 400
# each fine-tune's and none arm's validation loss at its start, and at its end by default
VAL = 1.0
# the peak sweep's choice
PEAK = 1.0


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def body(f: str, rows: int) -> bytes:
    # a data file's rows, keys k0, k1, ... in order, each with the file's name as its text
    return "".join(json.dumps({"key": f"k{i}", "text": f}) + "\n" for i in range(rows)).encode()


def entry(f: str, rows: int = 12) -> dict[str, Any]:
    return {"path": f"data/{f}", "rows": rows, "sha256": hashlib.sha256(body(f, rows)).hexdigest()}


def held(f: str, rows: int) -> dict[str, Any]:
    # a round file's record of a data file, its one distinct text
    return {**entry(f, rows), "texts": 1}


# every fine-tune's validation file
VALS = entry("val.jsonl", 10)


def put(x: dict[str, Any]) -> None:
    # an entry's file, under the working directory
    p = Path(x["path"])
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(body(p.name, x["rows"]))


def buckets() -> dict[str, Any]:
    # every held-out bucket, as rl records them
    return {b: entry(f"{b}.jsonl") for b in BUCKETS}


@pytest.fixture(autouse=True)
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    # three rl-test theorems per run file here
    monkeypatch.setattr(h2, "RL_TEST_MIN", 3)
    monkeypatch.setattr(figures, "RL_TEST_MIN", 3)


@pytest.fixture(autouse=True)
def head(monkeypatch: pytest.MonkeyPatch) -> None:
    # the fixtures' commits are not the repository's: configs/baseline.py's chunk at head
    n = grpo.chunk("HEAD")
    monkeypatch.setattr(grpo, "chunk", lambda commit: n)
    # and between the sweep's and a round's, the card alone changed
    monkeypatch.setattr(sft, "git", lambda *a: "docs/data.md")


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the buckets and each chain's discoveries, the data files under tmp_path
    monkeypatch.chdir(tmp_path)
    md = tmp_path / "card.md"
    fs = [(f"{b}.jsonl", 12) for b in BUCKETS]
    fs += [
        (rounds.seeded(v, t, k), AUG[rounds.where(tmp_path, v, t).name] + k)
        for v, t in ORDER[1:]
        for k in range(3)
    ]
    # round 3's samples of k0, round 2's rows, and from round 2 the reference of k0's rows
    fs += [(rounds.sampled(v, 3, k), AUG["round-2"] + k) for v, _ in ORDER[2:] for k in range(3)]
    fs += [(rounds.referred(v, t, k), AUG["round-2"] + k) for v, t in ORDER[1:] for k in range(3)]
    md.write_text("".join(f"| {f} | {n} | `{entry(f, n)['sha256']}` |\n" for f, n in fs), "utf-8")
    monkeypatch.setattr(sft, "CARD", md)


def write(d: Path, r: dict[str, Any], name: str = "run.json") -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(r, indent=2), encoding="utf-8")


def edit(path: Path, f: Any) -> None:
    r = json.loads(path.read_text(encoding="utf-8"))
    f(r)
    path.write_text(json.dumps(r), encoding="utf-8")


def rl(out: Path, seed: int, k: int, b: str, start: Path, commit: str) -> None:
    # k of a, b, c solved at the last eval, the next one reached; a reached at step 0 on odd seeds
    last = {x: 150 if i < k else 5 if i == k else 0 for i, x in enumerate("abc")}
    evals = ({"a": seed % 2, "b": 0, "c": 0, "d": 0}, {**last, "d": 0})
    out.mkdir(parents=True)
    pol = out / "ckpt-1.pt"
    pol.write_bytes(f"policy {out}".encode())
    c = {"bucket": b, "init": str(start), "seed": seed, "out_dir": str(out), "max_steps": 1}
    c |= {"eval_take": TAKE[b], "p_samples": P_SAMPLES, "p_temperature": P_TEMPERATURE, "group": 4}
    r = {
        "config": c,
        "commit": commit,
        "clean": True,
        "init": {"path": str(start), "sha256": digest(start)},
        "data": buckets(),
        "seed": seed,
        "B": 100,
        "evals": [
            {
                "step": i,
                "B": 100 * i,
                "temperature": P_TEMPERATURE,
                "theorem": {
                    x: {"split": "rl-train" if x == "d" else "rl-test", "n": P_SAMPLES, "c": n}
                    for x, n in e.items()
                },
                "policy": digest(pol) if i else sha(f"policy {out} 0"),
            }
            for i, e in enumerate(evals)
        ],
        "first": {},
        "covered": {},
    }
    write(out, r)
    (out / "proofs.jsonl").write_bytes(f"{out}\n".encode())


def probe(
    out: Path, seed: int, b: str, pol: Path, commit: str, cs: dict[str, int], n: int = P_NEXT
) -> None:
    # one eval at step 0 of the rl-test theorems of cs, n samples and its count accepted of each;
    # the rl config with configs/baseline.py's chunk
    cfg = {"bucket": b, "init": str(pol), "seed": seed, "out_dir": str(out), "max_steps": 0}
    cfg |= {"group": 4, "eval_chunk": grpo.chunk("HEAD")}
    r = {
        "config": {**cfg, "eval_take": TAKE[b], "p_samples": n, "p_temperature": P_TEMPERATURE},
        "commit": commit,
        "clean": True,
        "init": {"path": str(pol), "sha256": digest(pol)},
        "data": buckets(),
        "seed": seed,
        "B": 0,
        "evals": [
            {
                "step": 0,
                "B": 0,
                "temperature": P_TEMPERATURE,
                "theorem": {x: {"split": "rl-test", "n": n, "c": c} for x, c in cs.items()},
                "policy": sha(f"{out}"),
            }
        ],
        "first": {},
        "covered": {},
    }
    write(out, r)


def baseline(out: Path, b: str, start: Path, commit: str, ks: str, acc: dict[str, int]) -> None:
    # the start on its chains' solved keys at seed 0, after rl, as the driver runs it
    probe(out, 0, b, start, commit, {x: acc.get(x, 0) for x in ks}, BASE_N)
    kf = str(out.parent / f"keys-{out.name.removeprefix('base-')}.json")

    def keyed(r: dict[str, Any]) -> None:
        r["config"]["eval_keys"] = kf
        r["eval_keys"] = {"path": kf, "sha256": sha(kf)}

    edit(out / "run.json", keyed)


def sup(
    d: Path,
    k: int,
    f: str,
    init: Path,
    commit: str,
    val: float = VAL,
    ref: float = VAL,
    pre: str = "",
    n: str = "",
) -> Path:
    # seed k's fine-tune of sft-m on its discoveries and its none arm beside it, in sft's run file
    # shape, the validation loss of each VAL at its start, val and ref at its end; with pre and n,
    # on round n's rows and steps, without a none arm; its file written
    n = n or d.name
    o = d / f"{pre}sft-{k}"
    cfg = {
        "seed": k,
        "out_dir": str(o),
        "init": str(init),
        "arm": "",
        "aug_file": f,
        "aug_share": AUG_SHARE,
        "aug_passes": AUG_PASSES,
        "none_rows": 0,
        "n_layer": 6,
        "max_iters": ITERS[n],
        "lr_decay_iters": ITERS[n],
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
        "ft_peak": PEAK,
        "learning_rate": PEAK * 1e-3,
        "warmup_iters": 1,
    }
    aug = {**entry(f, AUG[n] + k), "tokens": 30, "share": 0.25, "passes": AUG_PASSES}
    aug["steps"] = ITERS[n]
    r = {
        "config": cfg,
        "commit": commit,
        "clean": True,
        "stopped": "max_iters",
        "seed": k,
        "init": {"path": str(init), "sha256": digest(init)},
        "data": {"train": entry("train.jsonl", 100), "val": entry("val.jsonl", 10), "aug": aug},
        "evals": [{"iter": 0, "val": VAL}, {"iter": ITERS[n], "val": val}],
    }
    write(o, r)
    put(aug)
    if not pre:
        q = d / f"none-{k}"
        nc = {**cfg, "out_dir": str(q), "aug_file": "", "none_rows": aug["rows"]}
        ev = [{"iter": 0, "val": VAL}, {"iter": ITERS[n], "val": ref}]
        data = {a: r["data"][a] for a in ("train", "val")}
        write(q, {**r, "config": nc, "data": data, "evals": ev})
    ck = o / "ckpt.pt"
    ck.write_bytes(f"sft {d.name} {pre}{k}".encode())
    return ck


def refer(d: Path, k: int, f: str, val: float, pre: str = "") -> None:
    # beside seed k's fine-tune of pre on its k0 rows its reference arm, the same on f, its last
    # validation loss val; f written
    r = json.loads((d / f"{pre}sft-{k}" / "run.json").read_text(encoding="utf-8"))
    o = d / f"ref-sft-{k}"
    x = r["data"]["aug"]
    r["config"] |= {"out_dir": str(o), "aug_file": f}
    r["data"]["aug"] = {**x, **entry(f, x["rows"])}
    r["evals"][-1]["val"] = val
    write(o, r)
    put(r["data"]["aug"])


def choice(root: Path, peak: float | None = PEAK, **over: Any) -> Path:
    # the peak sweep from root's init and its choice file, peak the lowest, of the fine-tunes'
    # recipe and files, over's config; none chosen, a run missing
    init = root.with_name(f"{root.name}-sft-m.pt")
    files = {"train": entry("train.jsonl", 100), "val": entry("val.jsonl", 10)}
    files |= {k: over.pop(k) for k in ("train", "val") if k in over}
    with sft.CARD.open("a", encoding="utf-8") as f:
        f.write(f"| {FILES['gen']} | 10 | `{entry(FILES['gen'], 10)['sha256']}` |\n")
        for x in files.values():
            f.write(f"| {Path(x['path']).name} | {x['rows']} | `{x['sha256']}` |\n")
    sw = root.with_name(f"{root.name}-sweep-{peak}")
    for x in PEAKS:
        for s in range(3):
            if peak is None and (x, s) == (PEAKS[-1], 0):
                continue
            c = {"seed": s, "out_dir": str(sw / f"ft-{x}-{s}"), "init": str(init), "arm": "gen"}
            c |= {"aug_file": FILES["gen"], "aug_val_file": GEN_VAL, "aug_share": AUG_SHARE}
            c |= {"aug_passes": AUG_PASSES, "ft_peak": x, "learning_rate": x * 1e-3, "max_iters": 9}
            c |= {"n_layer": 6, "batch_size": 4, "gradient_accumulation_steps": 2, **over}
            y = 1.0 if x == peak else 2.0
            r = {"config": c, "commit": "1" * 40, "clean": True, "stopped": "max_iters", "seed": s}
            r["init"] = {"path": str(init), "sha256": digest(init)}
            r["data"] = {**files, "aug": entry(FILES["gen"], 10)}
            r["evals"] = [{"iter": 0, "val": 3.0, "aug_val": 3.0}, {"iter": 9, "val": y}]
            r["evals"][1]["aug_val"] = y
            write(sw / f"ft-{x}-{s}", r)
    sweep.main([str(sw), "--ft", f"--out={sw}"])
    return sw / "ft.json"


def tree(
    root: Path,
    solved: dict[str, tuple[int, ...]] | None = None,
    hits: dict[tuple[str, int], int] | None = None,
    base: dict[tuple[str, int], dict[str, int]] | None = None,
    empty: set[tuple[str, int]] | None = None,
    loss: dict[str, tuple[float, ...]] | None = None,
    ref: dict[str, tuple[float, ...]] | None = None,
    at: dict[str, tuple[float, ...]] | None = None,
    refs: dict[str, tuple[float, ...]] | None = None,
) -> None:
    # rounds 1 and 2 shared, round 3 of each variant; round t on rung t, from round 2 each chain's
    # start probed on it, hits accepted of each of its theorems; each start's baseline on its
    # chains' solved keys accepting a, or base's, none when they solve none; the chains of empty
    # with no discoveries, so from the init; each fine-tune's last validation loss VAL or loss's,
    # its none arm's VAL or ref's; in round 3 each chain with round 2 rows, k0, fine-tuned on a
    # sample of k0 too, its last validation loss VAL or at's; beside round 2's fine-tune and round
    # 3's on the sample a reference arm, its last validation loss VAL or refs'; beside the init the
    # run file of sft-m that left it
    ks_all = {**SOLVED, **(solved or {})}
    hits, base, empty, loss, ref = hits or {}, base or {}, empty or set(), loss or {}, ref or {}
    at, refs = at or {}, refs or {}
    init = root.with_name(f"{root.name}-sft-m.pt")
    init.write_bytes(b"sft-m")
    b0 = {"checkpoint_sha256": digest(init), "config": {"learning_rate": 1e-3}}
    write(init.parent, {**b0, "data": {"val": entry("val.jsonl", 10)}})
    for v, t in ORDER:
        d = rounds.where(root, v, t)
        commit = str(t) * 40
        rung = rounds.RUNGS[t - 1][0]
        chains: list[dict[str, Any]] = []
        bases: dict[Path, Path | None] = {}
        sol = ks_all[d.name]
        own = [t >= 2 and (d.name, k) not in empty for k in range(len(sol))]
        # the init's chains' solved: the first of a, b and c
        top = max((n for k, n in enumerate(sol) if not own[k]), default=0)
        for k, n in enumerate(sol):
            f = rounds.seeded(v, t, k)
            tuned = own[k]
            val = loss.get(d.name, (VAL,) * len(sol))[k]
            rv = ref.get(d.name, (VAL,) * len(sol))[k]
            start = sup(d, k, f, init, commit, val, rv) if tuned else init
            k0 = 0 if ("round-2", k) in empty else AUG["round-2"] + k
            fx = t >= 3 and tuned and 0 < k0 <= AUG[d.name] + k
            if fx:
                av = at.get(d.name, (VAL,) * len(sol))[k]
                sup(d, k, rounds.sampled(v, t, k), init, commit, av, VAL, "fixed-", "round-2")
            rk = (t == 2 and tuned) or fx
            if rk:
                rf = refs.get(d.name, (VAL,) * len(sol))[k]
                refer(d, k, rounds.referred(v, t, k), rf, "fixed-" if fx else "")
            p = d / f"rl-{k}"
            rl(p, k, n, rung, start, commit)
            # one start sampled once: round 1's, and the init of a round's chains without any
            if start not in bases:
                m = n if tuned else top
                bases[start] = d / f"base-{rung}-{k}" if m else None
                if m:
                    acc = base.get((d.name, k), {"a": 1})
                    baseline(d / f"base-{rung}-{k}", rung, start, commit, "abc"[:m], acc)
            bp = bases[start]
            # from round 2 its start probed on the rung
            pr = d / f"probe-{rung}-{k}" if t >= 2 else None
            if pr is not None:
                probe(pr, k, rung, start, commit, dict.fromkeys("pqr", hits.get((d.name, k), 0)))
            read = [
                {
                    "round": e,
                    "path": str(q),
                    "run": digest(q / "run.json"),
                    "proofs": digest(q / "proofs.jsonl"),
                }
                for e in rounds.earlier(v, t)
                for q in [Path(rounds.state(rounds.where(root, v, e))["chains"][k]["rl"])]
            ]
            chains.append(
                {
                    "seed": k,
                    "read": read,
                    "data": None if t == 1 else held(f, AUG[d.name] + k) if tuned else rounds.NONE,
                    "sft": str(d / f"sft-{k}") if tuned else None,
                    "none": str(d / f"none-{k}") if tuned else None,
                    "k0": k0 if t >= 3 else None,
                    "fixed": held(rounds.sampled(v, t, k), k0) if fx else None,
                    "fixed_sft": str(d / f"fixed-sft-{k}") if fx else None,
                    "ref": held(rounds.referred(v, t, k), k0) if rk else None,
                    "ref_sft": str(d / f"ref-sft-{k}") if rk else None,
                    "start": {"path": str(start), "sha256": digest(start)},
                    "base": None if bp is None else str(bp),
                    "rl": str(p),
                    "probe": None if pr is None else str(pr),
                }
            )
        r = {
            "t": t,
            "variant": "shared" if t <= rounds.SHARED else v,
            "config": {"variant": v, "t": t, "p_next": P_NEXT},
            "commit": commit,
            "clean": True,
            "changed": ["docs/data.md"] if t >= 2 else [],
            "init": {"path": str(init), "sha256": digest(init)},
            "chains": chains,
            "finished": True,
        }
        write(d, r, "round.json")


# two chains from round 2 on
TWO = {"round-2": (2, 2), "accumulate-3": (3, 3), "replace-3": (1, 2)}


def test_reach(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    f = h3.h3(root)
    acc, rep = f["h3"]
    assert [(x["variant"], x["rounds"], x["required"]) for x in f["h3"]] == [
        ("accumulate", 3, ROUNDS),
        ("replace", 3, ROUNDS),
    ]
    assert [r["dir"] for r in acc["round"]] == ["round-1", "round-2", "accumulate-3"]
    assert [r["dir"] for r in rep["round"]] == ["round-1", "round-2", "replace-3"]
    # per chain, by hand: solved and accepted any
    want = {
        "round-1": ([2 / 3, 1 / 3, 2 / 3], [1.0, 2 / 3, 1.0]),
        "round-2": ([2 / 3, 2 / 3, 1.0], [1.0, 1.0, 1.0]),
        "accumulate-3": ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
        "replace-3": ([1 / 3, 2 / 3, 2 / 3], [2 / 3, 1.0, 1.0]),
    }
    start = [0.0, 1 / 3, 0.0]
    for x in (acc, rep):
        for r in x["round"]:
            solved, acc_any = want[r["dir"]]
            assert [m["seed"] for m in r["runs"]] == [0, 1, 2]
            assert [m["solved"] for m in r["runs"]] == solved
            assert [m["accepted any"] for m in r["runs"]] == acc_any
            assert [m["start"] for m in r["runs"]] == start
            assert [m["B"] for m in r["runs"]] == [100] * 3
            assert (r["seeds"], r["required"]) == (3, 3)
            assert r["solved"] == h2.interval(solved)
            assert r["accepted any"] == h2.interval(acc_any)
            assert r["start"] == h2.interval(start)
            assert r["commit"] == str(r["t"]) * 40
    # each chain's own discoveries
    want_rows = [[0, 0, 0], [10, 11, 12], [30, 31, 32]]
    assert [[m["rows"] for m in r["runs"]] for r in acc["round"]] == want_rows
    assert [r["rows"] for r in rep["round"]] == [0, 33, 63]
    # the shared rounds alike in both
    assert acc["round"][:2] == rep["round"][:2]
    assert f["skipped"] == []
    # its start's baseline on a and b, which it solves, accepting a
    assert "| 2 | 1 | 11 | 100 | 0.667 | 1.000 | 0.333 | 400 | 1 | 1 |" in h3.md(f)


def test_rung_reach_per_chain(tmp_path: Path):
    root = tmp_path / "h3"
    # seed 1's start in round 2 accepts a and b, so its two solved are not both bounded
    tree(root, base={("round-2", 1): {"a": 1, "b": 1}})
    f = h3.h3(root)
    acc, rep = f["h3"]
    assert [(r["dir"], r["rung"]) for r in acc["round"]] == [
        ("round-1", "n2"),
        ("round-2", "n2-long"),
        ("accumulate-3", "n3"),
    ]
    # per chain, by hand: solved, both bounded by its own start and solved, bounded of the keys
    # its start's baseline lists, its start's chains' solved, m of them
    want = {
        "round-1": ([2, 1, 2], [1, 0, 1], [1, 1, 1], [2, 2, 2]),
        "round-2": ([2, 2, 3], [1, 0, 2], [1, 0, 2], [2, 2, 3]),
        "accumulate-3": ([3, 3, 3], [2, 2, 2], [2, 2, 2], [3, 3, 3]),
        "replace-3": ([1, 2, 2], [0, 1, 1], [0, 1, 1], [1, 2, 2]),
    }
    for x in (acc, rep):
        for r in x["round"]:
            solved, bs, bounded, m = want[r["dir"]]
            n = sum(b >= 1 for b in bs)
            assert r["reach"] == {
                "rows": [
                    {
                        "seed": s,
                        "B": 100,
                        "N": BASE_N,
                        "evaluated": 3,
                        "bounded": bounded[s],
                        "solved": solved[s],
                        "both": bs[s],
                        "need": figures.need(m[s], 100),
                        "bound": math.log(m[s] / (1 - CONFIDENCE)) / BASE_N,
                    }
                    for s in range(3)
                ],
                "found": n,
                "fraction": n / 3,
            }
    # round 2's seed 1 solves as many as seed 0, yet does not reach against its own start
    assert [m["solved"] for m in acc["round"][1]["runs"]][:2] == [2 / 3, 2 / 3]
    text = h3.md(f)
    row = r"^\| 2 \| n2-long \| length \| 3 of 3 \| 33 \|( [^|]+ \|){3} 2 of 3 \(0\.67\) \|"
    assert re.search(row, text, re.M)
    assert "| 2 | 1 | 11 | 100 | 0.667 | 1.000 | 0.333 | 400 | 0 | 0 |" in text
    # a baseline of fewer samples than b refused
    root = tmp_path / "short"
    tree(root)
    for p in root.glob("*/base-*/run.json"):
        edit(p, lambda r: [v.update(n=99) for v in r["evals"][0]["theorem"].values()])
    with pytest.raises(ValueError, match="baseline N 99 below the budget 100"):
        h3.h3(root)


def test_compound_fraction(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    acc, rep = h3.h3(root)["h3"]
    # reached per chain: round 1 0 and 2, round 2 all, accumulate-3 all, replace-3 1 and 2
    assert (acc["rungs per round"], acc["rungs required"]) == ([1, 0, 1], RUNGS_PER_ROUND)
    assert acc["compounded"] == {"found": 2, "fraction": 2 / 3}
    assert rep["rungs per round"] == [0, 0, 1]
    assert rep["compounded"] == {"found": 1, "fraction": 1 / 3}
    text = h3.md(h3.h3(root))
    assert "rungs per round by seed 1, 0, 1, the contract asks 1\n" in text
    assert "chains compounding 2 of 3 (0.67), each reaching its rung at every round" in text
    assert "chains compounding 1 of 3 (0.33)," in text
    # two chains from round 2: not measured
    root = tmp_path / "two"
    tree(root, TWO)
    for x in h3.h3(root)["h3"]:
        assert x["rungs per round"] is None
        assert x["compounded"] == {"found": None, "fraction": None}
    assert "chains compounding not measured," in h3.md(h3.h3(root))
    # fewer rounds than the contract's: not measured
    root = tmp_path / "short"
    tree(root)
    for d in ("accumulate-3", "replace-3"):
        shutil.rmtree(root / d)
    for x in h3.h3(root)["h3"]:
        assert x["rounds"] == 2
        assert (x["rungs per round"], x["compounded"]["found"]) == (None, None)


def test_chain_without_discoveries(tmp_path: Path):
    # replace-3's seed 1 has none: no fine-tune, rl from round 1's init, still a chain
    root = tmp_path / "h3"
    tree(root, empty={("replace-3", 1)})
    acc, rep = h3.h3(root)["h3"]
    r3 = rep["round"][2]
    assert [m["rows"] for m in r3["runs"]] == [20, 0, 22]
    assert r3["rows"] == 42
    # two fine-tunes and their none arms of 6 iterations by 4 rows by 2 accumulation steps, and
    # their fixed-size ones of round 2's 5
    assert r3["cost"]["rows"] == 192 + 160
    assert (r3["reach"]["found"], r3["plateau"]["found"]) == (2, 1)
    assert rep["compounded"] == {"found": 1, "fraction": 1 / 3}
    # accumulate as with every chain fine-tuned
    tree(tmp_path / "full")
    assert acc["round"] == h3.h3(tmp_path / "full")["h3"][0]["round"]
    assert "| 3 | 1 | 0 | 100 | 0.667 |" in h3.md(h3.h3(root))
    # replace-3's seed 2, the one chain reaching every rung, has none: it does not compound
    root = tmp_path / "late"
    tree(root, empty={("replace-3", 2)})
    rep = h3.h3(root)["h3"][1]
    assert [m["rows"] for m in rep["round"][2]["runs"]] == [20, 21, 0]
    assert [z["both"] for z in rep["round"][2]["reach"]["rows"]] == [0, 1, 1]
    assert rep["rungs per round"] == [0, 0, 0]
    assert rep["compounded"] == {"found": 0, "fraction": 0.0}
    # replace-3's seeds 0 and 2 from the init: one baseline, read as round 1's
    root = tmp_path / "both"
    tree(root, empty={("replace-3", 0), ("replace-3", 2)})
    assert sorted(p.name for p in (root / "replace-3").glob("base-*")) == [
        "base-n3-0",
        "base-n3-1",
    ]
    r3 = h3.h3(root)["h3"][1]["round"][2]
    assert [m["rows"] for m in r3["runs"]] == [0, 21, 0]
    assert [z["N"] for z in r3["reach"]["rows"]] == [BASE_N] * 3
    full = h3.h3(tmp_path / "full")["h3"][1]["round"][2]
    # the shared baseline's samples counted once: a and b for seeds 0 and 2, a and b for seed 1,
    # against a, a and b, a and b
    assert (r3["cost"]["base"], full["cost"]["base"]) == (4 * BASE_N, 5 * BASE_N)


def ctl(d: Path, init: Path, ks: dict[str, tuple[int, ...]]) -> None:
    # the h1 rung runs from init, k solved per seed, each rung's baseline accepting a
    for b, ns in ks.items():
        for k, n in enumerate(ns):
            rl(d / f"rl-{b}-{k}", k, n, b, init, "c" * 40)
        probe(d / f"base-{b}", 0, b, init, "c" * 40, {"a": 1, "b": 0, "c": 0}, BASE_N)


def test_control(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    init = tmp_path / "h3-sft-m.pt"
    a, b = tmp_path / "rl-n2-long", tmp_path / "rl-n3"
    ctl(a, init, {"n2-long": (1, 1, 2)})
    ctl(b, init, {"n3": (2, 2, 2)})
    f = h3.h3(root, [a, b])
    for x in f["h3"]:
        assert [r["control"] for r in x["round"]] == [
            None,
            {"seeds": 3, "found": 1, "fraction": 1 / 3},
            {"seeds": 3, "found": 3, "fraction": 1.0},
        ]
    text = h3.md(f)
    assert "| round | rung | reached | reached from sft-m alone |" in text
    assert "| 1 | n2 | 2 of 3 (0.67) | not run |" in text
    assert "| 2 | n2-long | 3 of 3 (1.00) | 1 of 3 (0.33) |" in text
    assert "| 3 | n3 | 3 of 3 (1.00) | 3 of 3 (1.00) |" in text
    assert "| 3 | n3 | 2 of 3 (0.67) | 3 of 3 (1.00) |" in text
    # without a control the rest unchanged
    g = h3.h3(root)
    for x, y in zip(f["h3"], g["h3"], strict=True):
        assert [r["control"] for r in y["round"]] == [None] * 3
        assert [{**r, "control": None} for r in x["round"]] == y["round"]
    assert "| 2 | n2-long | 3 of 3 (1.00) | not run |" in h3.md(g)
    sw = f"--ft_sweep={choice(root)}"
    ret = h3.main([str(root), f"--out={tmp_path / 'o'}", sw, "--control", str(a), str(b)])
    assert ret == f

    def keyed(d: Path, ks: str) -> None:
        # its baseline on listed keys alone, as the driver records one
        def cut(r: dict[str, Any]) -> None:
            t = r["evals"][0]["theorem"]
            r["evals"][0]["theorem"] = {k: v for k, v in t.items() if k in ks}
            r["config"]["eval_keys"] = "keys.json"
            r["eval_keys"] = {"path": "keys.json", "sha256": sha("keys")}

        for p in d.glob("base-*/run.json"):
            edit(p, cut)

    # the baselines on their rungs' solved keys, a and b, as configs/baseline.py has them: the
    # same; one listing c too refused
    la, lb, lw = (tmp_path / f"listed-{x}" for x in ("n2-long", "n3", "wrong"))
    for src, dst, ks in ((a, la, "ab"), (b, lb, "ab"), (b, lw, "abc")):
        shutil.copytree(src, dst)
        keyed(dst, ks)
    assert h3.h3(root, [la, lb]) == f
    with pytest.raises(ValueError, match="other than the rung's solved: missing none, extra c"):
        h3.h3(root, [a, lw])
    # no seed solving on n3, no baseline: 0, as the h1 table reads it; one seed solving, not
    # measured
    none = tmp_path / "none-n3"
    shutil.copytree(b, none)
    for p in none.glob("base-*"):
        shutil.rmtree(p)
    for p in none.glob("rl-*/run.json"):
        edit(
            p,
            lambda r: [
                v.update(c=0) for v in r["evals"][-1]["theorem"].values() if v["split"] == "rl-test"
            ],
        )
    f = h3.h3(root, [a, none])
    for x in f["h3"]:
        assert x["round"][2]["control"] == {"seeds": 3, "found": 0, "fraction": 0.0}
    text = h3.md(f)
    assert "| 3 | n3 | 3 of 3 (1.00) | 0 of 3 (0.00) |" in text
    assert "| 3 | n3 | 2 of 3 (0.67) | 0 of 3 (0.00) |" in text
    shutil.copy(b / "rl-n3-0" / "run.json", none / "rl-n3-0" / "run.json")
    f = h3.h3(root, [a, none])
    for x in f["h3"]:
        assert x["round"][2]["control"] == {"seeds": 3, "found": None, "fraction": None}
    assert "| 3 | n3 | 3 of 3 (1.00) | not measured |" in h3.md(f)
    # two seeds: not measured
    shutil.rmtree(a / "rl-n2-long-2")
    assert "| 2 | n2-long | 3 of 3 (1.00) | not measured |" in h3.md(h3.h3(root, [a, b]))
    other = tmp_path / "other.pt"
    other.write_bytes(b"other")
    c, e, t = tmp_path / "from-other", tmp_path / "config", tmp_path / "take"
    ctl(c, other, {"n3": (2, 2, 2)})
    ctl(e, init, {"n3": (2, 2, 2)})
    # its baseline with it, as figures refuses a baseline off its rung's config
    for p in e.glob("*/run.json"):
        edit(p, lambda r: r["config"].update(group=8))
    ctl(t, init, {"n3": (2, 2, 2)})
    edit(t / "base-n3" / "run.json", lambda r: r["config"].update(eval_take=4))
    # samples, which the overlay sets per start, left to h1; other data than the round's refused
    s = tmp_path / "samples"
    ctl(s, init, {"n3": (2, 2, 2)})
    edit(s / "base-n3" / "run.json", lambda r: r["config"].update(p_samples=2 * BASE_N))
    assert h3.h3(root, [s])["h3"][0]["round"][2]["control"]["found"] == 3
    edit(s / "base-n3" / "run.json", lambda r: r["data"].update(n2=entry("n3.jsonl")))
    for dirs, msg in (
        ([b, b], f"{b}: a second control of n3"),
        ([c], f"control rl on n3 at seed 0: init sha256 {digest(other)}, round 1's {digest(init)}"),
        ([e], "control rl on n3 at seed 0: other config, take or data than the round's"),
        ([t], "rl-n3-0: its baseline of other config: eval_take"),
        ([s], "control base on n3 at seed 0: other config, take or data than the round's"),
    ):
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.h3(root, dirs)
    # no round baseline yet in the variant, round 1 solving none: a control baseline read for
    # its take, data and init alone
    root = tmp_path / "bare"
    tree(root, {"round-1": (0, 0, 0)})
    init = tmp_path / "bare-sft-m.pt"
    n2 = tmp_path / "rl-n2"
    ctl(n2, init, {"n2": (2, 2, 2)})
    for x in h3.h3(root, [n2])["h3"]:
        assert x["round"][0]["control"] == {"seeds": 3, "found": 3, "fraction": 1.0}
    edit(n2 / "base-n2" / "run.json", lambda r: r["data"].update(n3=entry("n2.jsonl")))
    msg = "control base on n2 at seed 0: other config, take or data than the round's"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root, [n2])


def test_control_tied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a control on another system than the rounds', or at a commit the round's changes in rl code
    # since, refused; a commit changing the card alone read
    root = tmp_path / "h3"
    tree(root)
    init = tmp_path / "h3-sft-m.pt"
    a = tmp_path / "rl-n3"
    ctl(a, init, {"n3": (2, 2, 2)})
    assert h3.h3(root, [a])["h3"][0]["round"][2]["control"]["found"] == 3
    calls: list[tuple[str, ...]] = []

    def git(*x: str) -> str:
        calls.append(x)
        return "docs/data.md\nnd_sandbox/eval/h3.py\nnd_sandbox/rl/grpo.py\nconfigs/rl_n3.py"

    monkeypatch.setattr(sft, "git", git)
    msg = f"control rl on n3 at seed 0: at commit {'c' * 40}, the round's {'3' * 40} changes "
    msg += "nd_sandbox/rl/grpo.py, configs/rl_n3.py"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root, [a])
    assert calls == [("diff", "--name-only", "c" * 40, "3" * 40)]
    monkeypatch.setattr(sft, "git", lambda *x: "docs/data.md\nnd_sandbox/eval/h3.py")
    assert h3.h3(root, [a])["h3"][0]["round"][2]["control"]["found"] == 3
    for y, v in (("gpu", "other"), ("deterministic", False), ("versions", {"torch": "0"})):
        b = tmp_path / f"rl-n3-{y}"
        shutil.copytree(a, b)
        # its baseline alike, so its draw holds
        for p in b.glob("*/run.json"):
            edit(p, lambda r, y=y, v=v: r.update({y: v}))
        sy = dict.fromkeys(grpo.SYSTEM) | {y: v}
        msg = f"control rl on n3 at seed 0: system {sy}, the round's {dict.fromkeys(grpo.SYSTEM)}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.h3(root, [b])


def test_control_listed_baseline(tmp_path: Path):
    # the round's baselines on their starts' keys files, as the driver writes them, the
    # control's on the keys file figures --solved writes, of other keys and samples: no config
    # mismatch; the rl runs left unchanged, since later rounds hold their digests
    root = tmp_path / "h3"
    tree(root)
    init = tmp_path / "h3-sft-m.pt"
    a = tmp_path / "rl-n3"
    ctl(a, init, {"n3": (2, 2, 2)})
    kf = tmp_path / "keys-n3.json"
    keys = figures.main([str(a), "--solved=n3", f"--init={init}", f"--keys={kf}"])["keys"]
    assert keys == ["a", "b"]

    def cut(r: dict[str, Any]) -> None:
        t = r["evals"][0]["theorem"]
        r["evals"][0]["theorem"] = {k: v for k, v in t.items() if k in keys}
        r["config"]["eval_keys"] = str(kf)
        r["eval_keys"] = {"path": str(kf), "sha256": digest(kf)}

    edit(a / "base-n3" / "run.json", cut)
    for x in h3.h3(root, [a])["h3"]:
        assert [r["control"] for r in x["round"]] == [
            None,
            None,
            {"seeds": 3, "found": 3, "fraction": 1.0},
        ]


def test_plateau(tmp_path: Path):
    # the review's finding: round 2's solved low at or below round 1's mean, the old rule's
    # plateau, though every chain reaches round 2's rung
    root = tmp_path / "h3"
    tree(root)
    r1, r2, _ = h3.h3(root)["h3"][0]["round"]
    assert r2["solved"]["low"] <= r1["solved"]["mean"]
    assert (r2["reach"]["found"], r2["plateau"]) == (3, {"found": 0, "fraction": 0.0})
    # every chain solving a alone, which its start accepts, plateaus; solving b too, none does
    root = tmp_path / "tie"
    tree(root, {"round-1": (1, 1, 1), "round-2": (2, 2, 2)})
    r1, r2, _ = h3.h3(root)["h3"][0]["round"]
    assert (r1["plateau"]["found"], r2["plateau"]["found"]) == (3, 0)


def test_plateau_fraction(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    acc, rep = h3.h3(root)["h3"]
    # the chains that do not reach the round's rung
    assert [r["plateau"]["found"] for r in acc["round"]] == [1, 0, 0]
    assert [r["plateau"]["found"] for r in rep["round"]] == [1, 0, 1]
    assert [r["plateau"]["fraction"] for r in rep["round"]] == [1 / 3, 0.0, 1 / 3]
    # replace-3's seed 0 solves a alone, which its start accepts: solved, yet a plateau
    assert rep["round"][2]["runs"][0]["solved"] == 1 / 3
    text = h3.md(h3.h3(root))
    assert re.search(
        r"^\| 3 \| n3 \| nesting \|( [^|]+ \|){5} 2 of 3 \(0\.67\) \| 1 of 3 \(0\.33\) \|",
        text,
        re.M,
    )
    # two chains: not measured there, measured in round 1
    root = tmp_path / "two"
    tree(root, TWO)
    for x in h3.h3(root)["h3"]:
        r1, r2, _ = x["round"]
        assert (r2["seeds"], r2["solved"], r2["start"], r2["accepted any"]) == (2, None, None, None)
        assert (r2["reach"]["found"], r2["reach"]["fraction"]) == (None, None)
        assert [m["seed"] for m in r2["runs"]] == [0, 1]
        assert [r["plateau"]["found"] for r in x["round"]] == [1, None, None]
        assert r1["solved"] is not None
    row = "| 2 | n2-long | length | 2 of 3 | 21 | not measured | not measured | not measured | "
    assert row + "not measured | not measured | not measured | not measured |" in h3.md(h3.h3(root))


def test_saturation_point(tmp_path: Path):
    # replace-3's seed 0 plateaus on n3; its start, the model its rl climbed from, samples n3 with
    # 8 of 1000 accepted on each of three theorems: p below 1 / b, its bound not
    root = tmp_path / "h3"
    tree(root, hits={("replace-3", 0): 8})
    acc, rep = h3.h3(root)["h3"]
    z = rep["round"][2]["probe"]["runs"][0]
    assert (z["n"], z["c"], z["threshold"]) == (3000, 24, 0.01)
    assert z["p"] < 0.01 <= z["upper"] == upper(3000, 24)
    assert (z["point"], z["below"]) == (True, False)
    # the saturation follows the point
    assert rep["round"][2]["saturation"] == {
        "plateaued": 1,
        "saturated": 1,
        "fraction": 1.0,
        "bounded": 0,
        "bounded fraction": 0.0,
    }
    # its accumulate-3 chain, from another start, probed apart
    assert acc["round"][2]["probe"]["runs"][0]["c"] == 0
    # no plateau in accumulate-3 nor in round 2; round 1 has no probe of its rung
    for r in (acc["round"][2], acc["round"][1]):
        assert r["saturation"] == {
            "plateaued": 0,
            "saturated": 0,
            "fraction": None,
            "bounded": 0,
            "bounded fraction": None,
        }
    assert acc["round"][0]["saturation"] is None
    text = h3.md(h3.h3(root))
    assert re.search(
        r"^\| 3 \| n3 \| nesting \|( [^|]+ \|){7} 1 of 1 \(1\.00\) \| 0 of 1 \(0\.00\) \|",
        text,
        re.M,
    )
    assert re.search(r"^\| 1 \| n2 \|( [^|]+ \|){8} not measured \| not measured \|", text, re.M)
    assert re.search(r"^\| 3 \| n3 \|( [^|]+ \|){8} 0 of 0 \| 0 of 0 \|", text, re.M)
    # a point at or above 1 / b: not saturated, though plateaued
    root = tmp_path / "above"
    tree(root, hits={("replace-3", 0): 10})
    s = h3.h3(root)["h3"][1]["round"][2]["saturation"]
    assert (s["plateaued"], s["saturated"], s["bounded"]) == (1, 0, 0)
    # round 2's probe, of another start, not read by round 3: its own accepts none
    root = tmp_path / "before"
    tree(root, hits={("round-2", 0): 10})
    s = h3.h3(root)["h3"][1]["round"][2]["saturation"]
    assert (s["plateaued"], s["saturated"], s["bounded"]) == (1, 1, 1)
    # too few samples to bound p at 1 / b: not measured
    root = tmp_path / "few"
    tree(root)
    for p in root.glob("*-3/probe-*/run.json"):
        edit(p, lambda r: [v.update(n=99) for v in r["evals"][0]["theorem"].values()])
    assert [x["round"][2]["saturation"] for x in h3.h3(root)["h3"]] == [None, None]


def test_labels(tmp_path: Path):
    assert [h3.kind(b) for b in ("n2", "n3", "n2-long", "n3-long")] == [
        "nesting",
        "nesting",
        "length",
        "length",
    ]
    for b in ("rule", "n2-short", "long"):
        with pytest.raises(ValueError, match=f"{b}: neither a nesting nor a length rung"):
            h3.kind(b)
    root = tmp_path / "h3"
    tree(root)
    acc, rep = h3.h3(root)["h3"]
    assert [(r["rung"], r["kind"]) for r in acc["round"]] == [
        ("n2", "nesting"),
        ("n2-long", "length"),
        ("n3", "nesting"),
    ]
    assert rep["round"][0]["probe"] is None
    assert [(r["probe"]["rung"], r["probe"]["kind"]) for r in rep["round"][1:]] == [
        ("n2-long", "length"),
        ("n3", "nesting"),
    ]
    text = h3.md(h3.h3(root))
    assert "| 2 | n2-long | length | 0 | 3000 | 0 | 0 |" in text
    assert "| 3 | n3 | nesting | 2 | 3000 | 0 | 0 |" in text
    assert "rule" not in text


def test_next_rung(tmp_path: Path):
    root = tmp_path / "h3"
    hits = {("round-2", 1): 20, ("replace-3", 0): 20}
    tree(root, hits=hits)
    acc, rep = h3.h3(root)["h3"]
    for x in (acc, rep):
        # round 1 probes none; from round 2 each start on the round's rung, the last round's too
        assert x["round"][0]["probe"] is None
        for r in x["round"][1:]:
            y = r["probe"]
            assert y["rung"] == rounds.RUNGS[r["t"] - 1][0]
            assert y["measured"] is True
            assert [z["seed"] for z in y["runs"]] == [0, 1, 2]
            for z in y["runs"]:
                c = 3 * hits.get((r["dir"], z["seed"]), 0)
                assert (z["n"], z["c"], z["p"]) == (3 * P_NEXT, c, c / (3 * P_NEXT))
                assert z["upper"] == upper(3 * P_NEXT, c)
                # b 100: saturation over b at 0.01
                assert z["threshold"] == 0.01
                # none accepted of 3000 below it, 60 neither below nor at a point below
                assert (z["below"], z["point"]) == ((True, True) if c == 0 else (False, False))
    # replace-3's seed 0 plateaus, its point above
    assert rep["round"][2]["saturation"]["saturated"] == 0
    text = h3.md(h3.h3(root))
    assert "| 2 | n2-long | length | 1 | 3000 | 60 | 0.02 |" in text
    # a probe of another model than its chain's start, on another rung or at another seed
    d = rounds.where(root, "accumulate", 2)
    p = d / "probe-n2-long-1" / "run.json"
    raw = p.read_bytes()
    h = rounds.state(d)["chains"][1]["start"]["sha256"]
    for f, got in (
        (lambda r: r["init"].update(sha256="1" * 64), f"n2-long, init sha256 {'1' * 64}, seed 1"),
        (lambda r: r["config"].update(bucket="n3"), f"n3, init sha256 {h}, seed 1"),
        (lambda r: r.update(seed=2), f"n2-long, init sha256 {h}, seed 2"),
    ):
        edit(p, f)
        msg = f"round-2/probe-n2-long-1: bucket {got}, not the rung from seed 1's start"
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.h3(root)
        p.write_bytes(raw)
    assert h3.h3(root)["h3"] == [acc, rep]
    # a probe in round 1, or none from round 2
    one = tmp_path / "one"
    tree(one)
    d = rounds.where(one, "accumulate", 1)
    probe(d / "probe-n2-1", 1, "n2", tmp_path / "one-sft-m.pt", "1" * 40, dict.fromkeys("pqr", 0))
    edit(d / "round.json", lambda r: r["chains"][1].update(probe=str(d / "probe-n2-1")))
    msg = f"round-1: seed 1 probe {d / 'probe-n2-1'}, one from round 2 alone"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(one)
    bare = tmp_path / "bare"
    tree(bare)
    d = rounds.where(bare, "accumulate", 2)
    shutil.rmtree(d / "probe-n2-long-1")
    edit(d / "round.json", lambda r: r["chains"][1].update(probe=None))
    with pytest.raises(ValueError, match="round-2: seed 1 probe None, one from round 2 alone"):
        h3.h3(bare)
    # k samples per theorem, 3 k pooled against 3 b = 300: from 300 measured, below it not
    for k, want in ((100, (True, True)), (99, (None, None))):
        root = tmp_path / str(k)
        tree(root)
        for p in root.glob("*/probe-*/run.json"):
            edit(p, lambda r, k=k: [v.update(n=k) for v in r["evals"][0]["theorem"].values()])
        r2 = h3.h3(root)["h3"][0]["round"][1]
        assert [(z["n"], z["below"], z["point"]) for z in r2["probe"]["runs"]] == [
            (3 * k, *want)
        ] * 3
        assert r2["probe"]["measured"] is (k == 100)
    assert "| 3 | n3 | nesting | 0 | 297 | 0 | 0 | 0.01 | 0.01 | not measured | not measured |" in (
        h3.md(h3.h3(root))
    )
    # two chains in round 2: not measured, though each chain is
    root = tmp_path / "two"
    tree(root, TWO)
    for x in h3.h3(root)["h3"]:
        y = x["round"][1]["probe"]
        assert [(z["below"], z["point"]) for z in y["runs"]] == [(True, True)] * 2
        assert y["measured"] is False
        assert x["round"][1]["saturation"] is None


def test_cost(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    acc, rep = h3.h3(root)["h3"]
    # 3 chains of b 100; 2 evals of 4 theorems at 200 a chain; round 1's one baseline of the 2
    # theorems its chains solve at 400, a baseline a chain after on the 2, 2 and 3 or 3, 3 and 3
    # or 1, 2 and 2 its chain solves; from round 2, 3 chains by one probe of the round's rung by
    # 3 theorems at 1000; fine-tune iterations by 4 rows by 2 accumulation steps a chain, its none
    # arm's as many, in round 2 its reference arm's too, in round 3 its fixed-size fine-tune's and
    # reference arm's of round 2's 5 iterations
    one = [
        {"rl": 300, "evals": 4800, "base": 800, "probes": 0, "calls": 5900},
        {"rl": 300, "evals": 4800, "base": 2800, "probes": 9000, "calls": 16900},
    ]
    last = {"rl": 300, "evals": 4800, "probes": 9000}
    for x, rows, b in ((acc, [0, 360, 576], 3600), (rep, [0, 360, 528], 2000)):
        assert [r["cost"]["rows"] for r in x["round"]] == rows
        three = {**last, "base": b, "calls": 14100 + b}
        assert [{k: r["cost"][k] for k in one[0]} for r in x["round"]] == [*one, three]
        cum = [r["cost"]["cumulative"] for r in x["round"]]
        assert [c["calls"] for c in cum] == [5900, 22800, 22800 + 14100 + b]
        assert [c["rows"] for c in cum] == [0, 360, 360 + rows[2]]
    text = h3.md(h3.h3(root))
    assert "| 100 | 4800 | 3600 | 9000 | 576 | 17700 | 40500 | 936 |" in text
    assert "| 100 | 4800 | 2000 | 9000 | 528 | 16100 | 38900 | 888 |" in text


def test_chain_refuses(tmp_path: Path):
    def at(*p: str) -> Path:
        return Path(*p)

    def rw(p: Path, f: Any) -> Any:
        return lambda root: edit(root / p, f)

    def ch(k: int, **kw: Any) -> Any:
        return lambda r: r["chains"][k].update(**kw)

    def read_one(root: Path) -> None:
        edit(
            root / "replace-3" / "round.json",
            lambda r: r["chains"][0].update(
                read=rounds.state(root / "accumulate-3")["chains"][0]["read"]
            ),
        )

    def append(root: Path) -> None:
        p = root / "round-1" / "rl-0" / "run.json"
        p.write_bytes(p.read_bytes() + b"\n")

    def uncard(root: Path) -> None:
        md = sft.CARD
        md.write_text(
            "".join(x for x in md.read_text("utf-8").splitlines(True) if "replace-3" not in x),
            "utf-8",
        )

    def other(r: dict[str, Any]) -> None:
        r["data"]["aug"]["sha256"] = sha("x")

    def rename(root: Path) -> None:
        (root / "accumulate-3").rename(root / "accumulate-4")

    def fourth(root: Path) -> None:
        shutil.copytree(root / "accumulate-3", root / "accumulate-4")
        edit(root / "accumulate-4" / "round.json", lambda r: r.update(t=4))

    def stray(root: Path) -> None:
        write(root / "round-1" / "stray", {})

    def n2_other(root: Path) -> None:
        # another carded n2 file in one rl run of round 3
        with sft.CARD.open("a", encoding="utf-8") as f:
            f.write(f"| n2.jsonl | 13 | `{sha('n2 other')}` |\n")
        new = {"path": "data/n2.jsonl", "rows": 13, "sha256": sha("n2 other")}
        edit(root / "replace-3" / "rl-0" / "run.json", lambda r: r["data"].update(n2=new))

    def unsup(root: Path) -> None:
        for n in ("sft-2", "none-2"):
            shutil.rmtree(root / "round-2" / n)
        edit(root / "round-2" / "round.json", ch(2, sft=None, none=None))

    def nodata(root: Path) -> None:
        # no discoveries, so no fixed-size fine-tune, yet started from its fine-tune
        for n in ("sft-1", "none-1", "fixed-sft-1", "ref-sft-1"):
            shutil.rmtree(root / "replace-3" / n)
        fx = dict.fromkeys(("fixed", "fixed_sft", "ref", "ref_sft"))
        edit(root / "replace-3" / "round.json", ch(1, sft=None, none=None, data=rounds.NONE, **fx))

    def tuned(d: str, k: int, f: Any, pre: str = "") -> Any:
        # a fine-tune and its none arm alike, a fixed-size one alone
        return lambda root: [
            edit(root / d / f"{pre}{n}-{k}" / "run.json", f)
            for n in (("sft",) if pre else ("sft", "none"))
        ]

    def unfixed(root: Path) -> None:
        for n in ("fixed-sft-1", "ref-sft-1"):
            shutil.rmtree(root / "accumulate-3" / n)
        none = dict.fromkeys(("fixed", "fixed_sft", "ref", "ref_sft"))
        edit(root / "accumulate-3" / "round.json", ch(1, **none))

    def unref(root: Path) -> None:
        # a reference file other than the one its arm records
        p = Path("data", rounds.referred("accumulate", 2, 0))
        p.write_bytes(p.read_bytes() + b"\n")

    def regroup(root: Path) -> None:
        # seed 2's rl run and its own start's baseline alike, so the draw holds
        for n in ("rl-2", "base-n3-2"):
            edit(root / "accumulate-3" / n / "run.json", lambda r: r["config"].update(group=8))

    def unbased(root: Path) -> None:
        shutil.rmtree(root / "round-2" / "base-n2-long-0")
        edit(root / "round-2" / "round.json", ch(0, base=None))

    def sys2(root: Path) -> None:
        # chain 1 of round 2, its rl run, baseline and probe alike, so its draw holds
        for n in ("rl-1", "base-n2-long-1", "probe-n2-long-1"):
            edit(root / "round-2" / n / "run.json", lambda r: r.update(gpu="other", versions={}))

    def unsolved(root: Path) -> None:
        # seed 0 of replace-3, its own start's one chain, solving none at its last eval
        edit(
            root / "replace-3" / "rl-0" / "run.json",
            lambda r: r["evals"][-1]["theorem"]["a"].update(c=0),
        )

    cases: list[tuple[Any, type[Exception], str]] = [
        (
            rw(at("round-2", "round.json"), lambda r: r.update(finished=False)),
            ValueError,
            "round-2: round unfinished or not from a clean tree",
        ),
        (
            rw(
                at("accumulate-3", "round.json"),
                lambda r: r.update(changed=["docs/data.md", "nd_sandbox/rl/grpo.py"]),
            ),
            ValueError,
            "accumulate-3: changed since the round before: nd_sandbox/rl/grpo.py",
        ),
        (read_one, ValueError, "replace-3: seed 0 read names other runs than its rl runs of [2]"),
        (append, ValueError, "round-2: round-1/rl-0/run.json changed since it was read"),
        (
            rw(at("round-1", "rl-1", "run.json"), lambda r: r["init"].update(sha256="1" * 64)),
            ValueError,
            f"round-1/rl-1: init sha256 {'1' * 64}, seed 1's start ",
        ),
        (
            rw(at("round-2", "sft-0", "run.json"), lambda r: r["config"].update(aug_share=0.5)),
            ValueError,
            "round-2/sft-0: share and passes (0.5, 4), the contract's (0.3, 4)",
        ),
        (
            rw(
                at("accumulate-3", "sft-1", "run.json"), lambda r: r["init"].update(sha256=sha("o"))
            ),
            ValueError,
            f"accumulate-3/sft-1: from init sha256 {sha('o')}, round 1's ",
        ),
        (
            rw(at("round-2", "sft-0", "run.json"), other),
            ValueError,
            f"round-2/sft-0: on 10 rows, sha256 {sha('x')}, its chain's 10 rows, "
            f"sha256 {entry('h3-2-0.jsonl', 10)['sha256']}",
        ),
        (uncard, RuntimeError, "h3-replace-3-0.jsonl: 20 rows, sha256 "),
        (
            regroup,
            ValueError,
            "accumulate-3/rl-2: other config than its variant's",
        ),
        (
            rw(at("accumulate-3", "rl-2", "run.json"), lambda r: r["config"].update(group=8)),
            ValueError,
            "accumulate-3/rl-2: its baseline of other config: group",
        ),
        (rename, ValueError, "accumulate-4 without accumulate-3"),
        (fourth, ValueError, "accumulate-4: round 4, the ladder has 3 rungs"),
        (
            rw(at("round-2", "sft-2", "run.json"), lambda r: r.update(commit="9" * 40)),
            ValueError,
            f"round-2/sft-2: at commit {'9' * 40}, the round's",
        ),
        (
            rw(at("round-1", "round.json"), lambda r: r.update(commit="9" * 40)),
            ValueError,
            f"round-1/base-n2-0: commit {'1' * 40}, its round's {'9' * 40}",
        ),
        (
            rw(at("round-2", "round.json"), lambda r: r.update(clean=False)),
            ValueError,
            "round-2: round unfinished or not from a clean tree",
        ),
        (
            rw(at("accumulate-3", "round.json"), lambda r: r.update(variant="replace")),
            ValueError,
            "accumulate-3: round 3 of replace, not 3 of accumulate",
        ),
        (
            rw(at("round-2", "round.json"), lambda r: r.update(t=1)),
            ValueError,
            "round-2: round 1 of shared, not 2 of shared",
        ),
        (
            rw(at("round-1", "round.json"), lambda r: r["init"].update(sha256="1" * 64)),
            ValueError,
            "round-1: round 1 fine-tuned or not from its init",
        ),
        (
            rw(at("round-1", "round.json"), ch(0, data=entry("h3-2-0.jsonl", 10))),
            ValueError,
            "round-1: round 1 fine-tuned or not from its init",
        ),
        (
            rw(at("round-2", "round.json"), ch(0, probe=None)),
            ValueError,
            "round-2: probe runs ['probe-n2-long-0', 'probe-n2-long-1', 'probe-n2-long-2'], the "
            "round names ['probe-n2-long-1', 'probe-n2-long-2']",
        ),
        (stray, ValueError, "round-1: run files without first events ['stray'], not []"),
        (
            rw(
                at("round-2", "sft-0", "run.json"),
                lambda r: r["config"].update(aug_file="h3-accumulate-3-0.jsonl"),
            ),
            ValueError,
            "round-2/sft-0: on h3-accumulate-3-0.jsonl, not h3-2-0.jsonl",
        ),
        (
            rw(at("round-2", "round.json"), ch(0, rl=None)),
            ValueError,
            "round-2: seed 0 without its rl run",
        ),
        # a start's chains solving with no baseline, or solving none with one, or one off a list
        (unbased, ValueError, "round-2: seeds [0] solve a, b, no baseline"),
        (unsolved, ValueError, "replace-3/base-n3-0: a baseline, seeds [0] solve none"),
        (
            rw(at("round-1", "base-n2-0", "run.json"), lambda r: r.pop("eval_keys")),
            ValueError,
            "round-1/base-n2-0: a baseline on no listed keys",
        ),
        (
            rw(
                at("round-2", "round.json"),
                lambda r: r["chains"][0].update(base=r["chains"][0]["probe"]),
            ),
            ValueError,
            "round-2: probe runs ['base-n2-long-0', ",
        ),
        (
            rw(
                at("round-2", "base-n2-long-0", "run.json"),
                lambda r: r["init"].update(sha256="1" * 64),
            ),
            ValueError,
            f"round-2/base-n2-long-0: bucket n2-long, init sha256 {'1' * 64}, not the rung from "
            "seed 0's start",
        ),
        # a baseline's config its chain's rl run's, as figures draws it
        (
            rw(at("accumulate-3", "base-n3-0", "run.json"), lambda r: r["config"].update(group=8)),
            ValueError,
            "accumulate-3/rl-0: its baseline of other config: group",
        ),
        (
            rw(
                at("accumulate-3", "base-n3-1", "run.json"),
                lambda r: r["config"].update(eval_take=4),
            ),
            ValueError,
            "accumulate-3/rl-1: its baseline of other config: eval_take",
        ),
        # one take per bucket: a probe samples the theorems its round's rl runs evaluate
        (
            rw(
                at("accumulate-3", "probe-n3-1", "run.json"),
                lambda r: r["config"].update(eval_take=4),
            ),
            ValueError,
            "accumulate-3/probe-n3-1: eval take 4 on n3, its variant's 0",
        ),
        (
            rw(
                at("round-2", "probe-n2-long-2", "run.json"),
                lambda r: r["config"].update(p_samples=999),
            ),
            ValueError,
            "round-2/probe-n2-long-2: 999 samples, the round's p_next 1000",
        ),
        # every run of a variant on one system, any chain, round or role
        (
            rw(at("replace-3", "probe-n3-2", "run.json"), lambda r: r.update(gpu="other")),
            ValueError,
            "replace-3/probe-n3-2: other system than its variant's",
        ),
        (
            sys2,
            ValueError,
            "round-2/rl-1: other system than its variant's",
        ),
        # the review's probe edits: fine-tune config, rl data, round config
        (
            tuned("accumulate-3", 0, lambda r: r["config"].update(batch_size=32, n_layer=12)),
            ValueError,
            "accumulate-3/sft-0: other fine-tune than its variant's",
        ),
        (
            rw(at("accumulate-3", "sft-1", "run.json"), lambda r: r["config"].update(seed=7)),
            ValueError,
            "accumulate-3/sft-1: seed 7, its chain's 1",
        ),
        (n2_other, ValueError, "replace-3/rl-0: other data than its variant's"),
        (
            tuned("replace-3", 0, lambda r: r["config"].update(lr_decay_iters=9)),
            ValueError,
            "replace-3/sft-0: max and decay iters (6, 9), its 6 steps",
        ),
        (
            rw(at("round-2", "round.json"), lambda r: r["config"].update(p_next=1)),
            ValueError,
            "round-2: other round config than its variant's",
        ),
        (
            tuned("replace-3", 0, lambda r: r["data"]["val"].update(sha256=sha("v"))),
            ValueError,
            "replace-3/sft-0: other fine-tune than its variant's",
        ),
        (
            rw(
                at("round-1", "base-n2-0", "run.json"),
                lambda r: r["data"].update(n2=entry("n3.jsonl")),
            ),
            ValueError,
            "round-1/base-n2-0: other data than its variant's",
        ),
        # each round on its rung, each chain its own seed and its start probed on the rung
        (
            rw(at("round-2", "rl-1", "run.json"), lambda r: r["config"].update(bucket="n3")),
            ValueError,
            "round-2/rl-1: bucket n3, round 2's rung n2-long",
        ),
        (
            rw(
                at("round-2", "probe-n2-long-0", "run.json"),
                lambda r: r["config"].update(bucket="n3"),
            ),
            ValueError,
            "round-2/probe-n2-long-0: bucket n3, init sha256 ",
        ),
        (
            rw(at("round-1", "rl-2", "run.json"), lambda r: r.update(seed=5)),
            ValueError,
            "round-1/rl-2: seed 5, its chain's 2",
        ),
        (
            rw(at("round-2", "round.json"), ch(1, seed=2)),
            ValueError,
            "round-2: chains of seeds [0, 2, 2], not their places",
        ),
        (
            rw(at("round-2", "round.json"), ch(2, sft=None, none=None)),
            ValueError,
            "round-2: run files without first events ['none-0', 'none-1', 'none-2', 'ref-sft-0', "
            "'ref-sft-1', 'ref-sft-2', 'sft-0', 'sft-1', 'sft-2'], not ['none-0', 'none-1', "
            "'ref-sft-0', 'ref-sft-1', 'ref-sft-2', 'sft-0', 'sft-1']",
        ),
        (unsup, ValueError, "round-2: seed 2 has no supervised run"),
        (
            nodata,
            ValueError,
            "replace-3: seed 1 has no discoveries, its start not the init",
        ),
        # a fine-tune without its none arm, or one not its fine-tune's on training rows alone
        (
            rw(at("round-2", "round.json"), ch(2, none=None)),
            ValueError,
            "round-2: seed 2 has one of a fine-tune and its none arm",
        ),
        (
            rw(at("round-2", "none-1", "run.json"), lambda r: r.update(clean=False)),
            ValueError,
            "round-2/none-1: unfinished or not from a clean tree",
        ),
        (
            rw(at("round-2", "none-1", "run.json"), lambda r: r.update(commit="9" * 40)),
            ValueError,
            f"round-2/none-1: at commit {'9' * 40}, the round's",
        ),
        (
            rw(at("round-2", "none-1", "run.json"), lambda r: r["config"].update(none_rows=10)),
            ValueError,
            "round-2/none-1: not round-2/sft-1's config on training rows alone for its 11",
        ),
        (
            rw(at("round-2", "none-1", "run.json"), lambda r: r["config"].update(aug_file="x")),
            ValueError,
            "round-2/none-1: not round-2/sft-1's config on training rows alone for its 11",
        ),
        (
            rw(at("accumulate-3", "none-2", "run.json"), lambda r: r["config"].update(max_iters=3)),
            ValueError,
            "accumulate-3/none-2: not accumulate-3/sft-2's config on training rows alone for",
        ),
        (
            rw(at("round-2", "none-0", "run.json"), lambda r: r["init"].update(sha256=sha("o"))),
            ValueError,
            "round-2/none-0: other init or data than round-2/sft-0's",
        ),
        (
            rw(at("round-2", "none-0", "run.json"), lambda r: r["data"].update(aug=entry("a"))),
            ValueError,
            "round-2/none-0: other init or data than round-2/sft-0's",
        ),
        # a fine-tune or none arm whose evals are not from 0 to its last step
        (
            tuned("round-2", 0, lambda r: r["evals"][-1].update(iter=3)),
            ValueError,
            "round-2/sft-0: evals at [0, 3], not 0 to its last step",
        ),
        (
            rw(at("replace-3", "none-2", "run.json"), lambda r: r["evals"][0].update(iter=1)),
            ValueError,
            "replace-3/none-2: evals at [1, 6], not 0 to its last step",
        ),
        # a fixed-size fine-tune before round 3, of another k0 than round 2's rows, missing at
        # k0 rows, off its sample, or its none arm off its steps
        (
            rw(at("round-2", "round.json"), ch(0, k0=10)),
            ValueError,
            "round-2: seed 0 has a fixed-size fine-tune before round 3",
        ),
        (
            rw(at("accumulate-3", "round.json"), ch(0, k0=9)),
            ValueError,
            "accumulate-3: seed 0 k0 9, its round 2 rows 10",
        ),
        (
            unfixed,
            ValueError,
            "accumulate-3: seed 1 fixed-size runs [None, None] at 31 rows, its k0 11",
        ),
        (
            rw(at("accumulate-3", "round.json"), ch(0, fixed=entry("h3-accumulate-3-0-k0.jsonl"))),
            ValueError,
            "accumulate-3: seed 0 sample of 12 rows, k0 10",
        ),
        (
            rw(
                at("replace-3", "fixed-sft-0", "run.json"),
                lambda r: r["config"].update(aug_file="h3-replace-3-0.jsonl"),
            ),
            ValueError,
            "replace-3/fixed-sft-0: on h3-replace-3-0.jsonl, not h3-replace-3-0-k0.jsonl",
        ),
        (
            rw(at("replace-3", "fixed-sft-1", "run.json"), lambda r: r.update(stopped=None)),
            ValueError,
            "replace-3/fixed-sft-1: unfinished or not from a clean tree",
        ),
        # a k0 file without its reference arm, or one off its file, seed, config or keys
        (
            rw(at("round-2", "round.json"), ch(0, ref=None)),
            ValueError,
            "round-2: seed 0 reference None, run ",
        ),
        (
            rw(at("replace-3", "round.json"), ch(2, ref_sft=None)),
            ValueError,
            "replace-3: run files without first events ['fixed-sft-0', 'fixed-sft-1', ",
        ),
        (
            rw(
                at("replace-3", "ref-sft-1", "run.json"),
                lambda r: r["config"].update(aug_file="h3-replace-3-1-k0.jsonl"),
            ),
            ValueError,
            "replace-3/ref-sft-1: on h3-replace-3-1-k0.jsonl, not h3-replace-3-1-k0-ref.jsonl",
        ),
        (
            rw(at("round-2", "ref-sft-1", "run.json"), lambda r: r["config"].update(seed=7)),
            ValueError,
            "round-2/ref-sft-1: seed 7, its chain's 1",
        ),
        (
            rw(
                at("accumulate-3", "ref-sft-2", "run.json"),
                lambda r: r["config"].update(n_layer=2),
            ),
            ValueError,
            "accumulate-3/ref-sft-2: other fine-tune than its variant's",
        ),
        (
            unref,
            ValueError,
            f"round-2/ref-sft-0: {Path('data', 'h3-2-0-ref.jsonl')} has sha256 ",
        ),
        (
            tuned("accumulate-3", 0, lambda r: r["config"].update(batch_size=32), "fixed-"),
            ValueError,
            "accumulate-3/fixed-sft-0: other fine-tune than its variant's",
        ),
        (
            tuned("replace-3", 2, lambda r: r["evals"][-1].update(iter=3), "fixed-"),
            ValueError,
            "replace-3/fixed-sft-2: evals at [0, 3], not 0 to its last step",
        ),
    ]
    card = sft.CARD.read_bytes()
    for i, (f, err, msg) in enumerate(cases):
        sft.CARD.write_bytes(card)
        root = tmp_path / str(i) / "h3"
        root.parent.mkdir()
        tree(root)
        h3.h3(root)
        f(root)
        with pytest.raises(err, match=re.escape(msg)):
            h3.h3(root)


def test_h3_baseline_draw(tmp_path: Path):
    # a baseline drawn at another seed, in another chunk or on another gpu than its chains' rl
    # runs refused, as figures refuses an h1 one
    p = Path("round-1", "base-n2-0", "run.json")
    for i, (f, msg) in enumerate(
        (
            (lambda r: r.update(seed=7), "round-1/rl-0: its baseline at seed 7, not 0"),
            (
                lambda r: r["config"].update(eval_chunk=1024),
                "round-1/rl-0: its baseline in chunks of 1024, not 200",
            ),
            (lambda r: r.update(gpu="other"), "round-1/rl-0: gpu None, its baseline's other"),
        )
    ):
        root = tmp_path / str(i) / "h3"
        root.parent.mkdir()
        tree(root)
        edit(root / p, f)
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.h3(root)
    # the chains of one start name its one baseline
    root = tmp_path / "both"
    tree(root, empty={("replace-3", 0), ("replace-3", 2)})
    edit(root / "replace-3" / "round.json", lambda r: r["chains"][2].update(base=None))
    b = str(root / "replace-3" / "base-n3-0")
    msg = f"replace-3: seeds [0, 2] of one start name baselines {sorted(['None', b])}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root)
    # round 1 solving none: no baseline, each chain 0 as figures counts it, missing cells
    root = tmp_path / "none"
    tree(root, {"round-1": (0, 0, 0)})
    assert not list((root / "round-1").glob("base-*"))
    r1 = h3.h3(root)["h3"][0]["round"][0]
    assert [(z["N"], z["bounded"], z["both"]) for z in r1["reach"]["rows"]] == [(None, None, 0)] * 3
    assert (r1["reach"]["found"], r1["cost"]["base"]) == (0, 0)
    row = "| 1 | 0 | 0 | 100 | 0.000 | 0.333 | 0.000 | missing | missing | 0 |"
    assert row in h3.md(h3.h3(root))


# round 3 of each variant
THREE: list[str] = ["accumulate-3", "replace-3"]


def test_collapse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # forgetting: each fine-tune's rise in validation loss from its start less its none arm's, on
    # every row the variant reads; at k0, round 2's rows, less its reference arm's; collapse from
    # round 3: each chain's rise at k0 from round 2, over the chains a 95% t interval, collapsed
    # when it lies above 0
    root = tmp_path / "flat"
    tree(root)
    for x in h3.h3(root)["h3"]:
        r1, r2, r3 = x["round"]
        assert [r["k0"] for r in x["round"]] == [[None] * 3, [10, 11, 12], [10, 11, 12]]
        assert [r["at k0"] for r in x["round"]] == [[None] * 3, [0.0] * 3, [0.0] * 3]
        for r in (r1, r2):
            assert r["collapse"] == [None] * 3
            assert (r["collapse interval"], r["collapsed"]) == (None, None)
        assert (r3["forgetting"], r3["collapse"]) == ([0.0] * 3, [0.0] * 3)
        assert (r3["collapse interval"], r3["collapsed"]) == (h2.interval([0.0] * 3), False)
    # the null: each chain's rise only noise and the spread between sets of one size, some up,
    # some down, while the regime's forgetting grows with its rows: not collapsed
    two = {"round-2": (1.19, 1.21, 1.2)}
    null: dict[str, tuple[float, ...]] = dict.fromkeys(THREE, (1.21, 1.18, 1.215))
    root = tmp_path / "null"
    tree(root, loss={**two, "accumulate-3": (1.5,) * 3}, at=null)
    acc, rep = h3.h3(root)["h3"]
    for x in (acc, rep):
        r2, r3 = x["round"][1:]
        assert r2["at k0"] == pytest.approx([0.19, 0.21, 0.2])
        assert r3["at k0"] == pytest.approx([0.21, 0.18, 0.215])
        assert r3["collapse"] == pytest.approx([0.02, -0.03, 0.015])
        cv = r3["collapse interval"]
        assert cv == pytest.approx(h2.interval([0.02, -0.03, 0.015]))
        assert cv["low"] < 0 < cv["mean"]
        assert r3["collapsed"] is False
    assert acc["round"][2]["forgetting"] == pytest.approx([0.5] * 3)
    # an interval reaching 0 does not tell against collapse
    assert f"| {h2.cell(acc['round'][2]['collapse interval'], 3)} | not detected |" in h3.md(
        h3.h3(root)
    )
    # a steady rise in every chain: collapsed, the regime's forgetting unchanged
    up: dict[str, tuple[float, ...]] = dict.fromkeys(THREE, (1.29, 1.31, 1.305))
    root = tmp_path / "rise"
    tree(root, loss=two, at=up)
    acc, rep = h3.h3(root)["h3"]
    for x in (acc, rep):
        r3 = x["round"][2]
        assert r3["collapse"] == pytest.approx([0.1, 0.1, 0.105])
        assert r3["collapse interval"]["low"] > 0
        assert r3["collapsed"] is True
        assert r3["forgetting"] == [0.0] * 3
    text = h3.md(h3.h3(root))
    cell = h2.cell(acc["round"][2]["collapse interval"], 3)
    assert f"| {cell} | yes | 100 |" in text
    assert "| not measured | not measured | 100 |" in text
    head = "| both | forgetting, accumulate | k0 | forgetting at k0 over reference | rise from "
    assert head + "round 2 | distinct texts at k0, reference |" in text
    assert "| forgetting, replace |" in text
    # rounds 1, 2 and 3 of seed 0, each k0 file and its reference of one distinct text
    assert "| 0.000 | not measured | not measured | not measured | not measured |" in text
    assert "| 0.190 | 10 | 0.190 | not measured | 1, 1 |" in text
    assert "| 0.000 | 10 | 0.290 | 0.100 | 1, 1 |" in text
    assert [r["texts at k0"] for r in acc["round"]] == [[None] * 3, [[1, 1]] * 3, [[1, 1]] * 3]
    # round 3's rows of the length rung raising the loss as much in the reference arm, so by their
    # rung and length alone: not collapsed, where the k0 fine-tune alone reads collapsed
    long: dict[str, tuple[float, ...]] = dict.fromkeys(THREE, (1.1, 1.1, 1.1))
    root = tmp_path / "long"
    tree(root, loss=two, at=up, refs=long)
    for x in h3.h3(root)["h3"]:
        r3 = x["round"][2]
        assert r3["at k0"] == pytest.approx([0.19, 0.21, 0.205])
        assert r3["collapse"] == pytest.approx([0.0, 0.0, 0.005])
        assert r3["collapse interval"]["low"] < 0
        assert r3["collapsed"] is False
    # the reference arm subtracted in round 2 too
    root = tmp_path / "two-ref"
    tree(root, loss=two, at=up, refs={"round-2": (1.1, 1.1, 1.1)})
    r2, r3 = h3.h3(root)["h3"][0]["round"][1:]
    assert r2["at k0"] == pytest.approx([0.09, 0.11, 0.1])
    assert r3["collapse"] == pytest.approx([0.2, 0.2, 0.205])
    # the same drift a step in a fine-tune and its none arm: no forgetting, no collapse
    drift = {n: (VAL + 0.01 * i,) * 3 for n, i in ITERS.items()}
    root = tmp_path / "steps"
    tree(root, loss=drift, ref=drift)
    for x in h3.h3(root)["h3"]:
        assert [r["forgetting"] for r in x["round"]] == [[0.0] * 3] * 3
        assert [r["collapsed"] for r in x["round"]] == [None, None, False]
    # a chain without a fine-tune in round 3 or round 2: its rise not measured, nor the round's
    for e in ({("replace-3", 1)}, {("round-2", 1)}):
        root = tmp_path / f"empty-{next(iter(e))[0]}"
        tree(root, loss=two, at=up, empty=e)
        r3 = h3.h3(root)["h3"][1]["round"][2]
        assert (r3["collapse"][1], r3["at k0"][1]) == (None, None)
        assert None not in (r3["collapse"][0], r3["collapse"][2])
        assert (r3["collapse interval"], r3["collapsed"]) == (None, None)
    # fewer rows than k0: no fixed-size fine-tune, not measured
    monkeypatch.setitem(AUG, "replace-3", 5)
    with sft.CARD.open("a", encoding="utf-8") as f:
        for k in range(3):
            n = rounds.seeded("replace", 3, k)
            f.write(f"| {n} | {5 + k} | `{entry(n, 5 + k)['sha256']}` |\n")
    root = tmp_path / "short"
    tree(root, loss=two, at=up)
    assert not list((root / "replace-3").glob("fixed-*"))
    assert not list((root / "replace-3").glob("ref-*"))
    r3 = h3.h3(root)["h3"][1]["round"][2]
    assert [m["rows"] for m in r3["runs"]] == [5, 6, 7]
    assert (r3["k0"], r3["at k0"], r3["collapse"]) == ([10, 11, 12], [None] * 3, [None] * 3)
    assert (r3["collapse interval"], r3["collapsed"]) == (None, None)
    assert "| 0.000 | 10 | not measured | not measured |" in h3.md(h3.h3(root))
    # two chains: not measured
    root = tmp_path / "two"
    tree(root, TWO, loss=two, at=up)
    for x in h3.h3(root)["h3"]:
        assert [r["collapsed"] for r in x["round"]] == [None] * 3


def test_baseline_below_need(tmp_path: Path):
    # round 1's baseline at 120 samples, b 100 and below n_m 123 for its two keys: not measured,
    # never a measured 0
    root = tmp_path / "h3"
    tree(root)
    p = root / "round-1" / "base-n2-0" / "run.json"
    edit(p, lambda r: [v.update(n=120) for v in r["evals"][0]["theorem"].values()])
    assert figures.need(2, 100) == 123
    for x in h3.h3(root)["h3"]:
        r1 = x["round"][0]
        rows = [(z["N"], z["bounded"], z["both"], z["short"]) for z in r1["reach"]["rows"]]
        assert rows == [(120, None, None, "N 120 below N_m 123 for 2 solved")] * 3
        assert (r1["reach"]["found"], r1["plateau"]["found"], r1["saturation"]) == (None,) * 3
        assert x["compounded"]["found"] is None
    text = h3.md(h3.h3(root))
    assert "| 1 | 0 | 0 | 100 | 0.667 | 1.000 | 0.000 | 120 | not measured | not measured |" in text
    row = r"^\| 1 \| n2 \| nesting \|( [^|]+ \|){5} not measured \| not measured \|"
    assert re.search(row, text, re.M)
    # left out of the figure, not drawn as a ratio of none: round 1's ring has none
    rings: list[Any] = []

    def svg(series: Any, *a: Any) -> str:
        rings.extend(s for s in series if s[3] == "ring")
        return ""

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(figures, "svg", svg)
        h3.draw(h3.h3(root))
    assert [sorted({t for t, _ in s[2]}) for s in rings] == [[2.0, 3.0]] * 2


def test_sweep_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a sweep of another batch size or training file than the fine-tunes' refused, naming the key
    root = tmp_path / "runs"
    tree(root)
    out = f"--out={tmp_path / 'a'}"
    assert h3.main([str(root), out, f"--ft_sweep={choice(root)}"]) == h3.h3(root)
    other = {"path": "data/train.jsonl", "rows": 99, "sha256": sha("other")}
    for over, key in (({"batch_size": 8}, "batch_size"), ({"train": other}, "train")):
        msg = f"round-2/sft-0: of other recipe than the peak sweep's: {key}"
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.main([str(root), out, f"--ft_sweep={choice(root, PEAK, **over)}"])
    # a fine-tune on another gpu, or at a commit whose code a fine-tune runs changed since the
    # sweep's, the card alone at round 2's
    recipe = sweep.peak(choice(root))[2]
    assert recipe["commit"] == "1" * 40
    with monkeypatch.context() as m:
        m.setattr(sft, "git", lambda *a: "docs/data.md\nnd_sandbox/model/sft.py")
        msg = "round-2/sft-0: of other recipe than the peak sweep's: nd_sandbox/model/sft.py"
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.h3(root, recipe=recipe)
    p = root / "round-2" / "sft-0" / "run.json"
    edit(p, lambda r: r.update(gpu="other"))
    with pytest.raises(ValueError, match=re.escape("round-2/sft-0: of other recipe than the peak")):
        h3.h3(root, recipe=recipe)
    edit(p, lambda r: r.pop("gpu"))
    # the none arms too, their system the sweep's
    edit(root / "replace-3" / "none-1" / "run.json", lambda r: r.update(deterministic=True))
    msg = "replace-3/none-1: of other recipe than the peak sweep's: deterministic"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root, recipe=recipe)
    edit(root / "replace-3" / "none-1" / "run.json", lambda r: r.pop("deterministic"))
    # the fixed-size fine-tunes and reference arms too
    for n in ("fixed-sft-0", "ref-sft-0"):
        p = root / "accumulate-3" / n / "run.json"
        edit(p, lambda r: r["data"]["val"].update(sha256=sha("v")))
    msg = "accumulate-3/fixed-sft-0: of other recipe than the peak sweep's: val"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root, recipe=recipe)
    edit(root / "accumulate-3" / "fixed-sft-0" / "run.json", lambda r: r["data"].update(val=VALS))
    msg = "accumulate-3/ref-sft-0: of other recipe than the peak sweep's: val"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root, recipe=recipe)


def test_reference_keys(tmp_path: Path):
    # a reference file of other keys than its k0 file's, or in another order, refused; each file's
    # distinct texts as the round records them, refused otherwise
    a = held("h3-2-0.jsonl", 3)
    put(a)
    b: dict[str, Any] = {"path": "data/h3-2-0-ref.jsonl", "rows": 3, "texts": 1}
    p = Path(b["path"])
    for ks in (["k0", "k1", "k3"], ["k1", "k0", "k2"]):
        p.write_bytes("".join(json.dumps({"key": x, "text": "t"}) + "\n" for x in ks).encode())
        b["sha256"] = digest(p)
        msg = "r: on other keys than data/h3-2-0.jsonl, in order"
        with pytest.raises(ValueError, match=re.escape(msg)):
            h3.keyed("r", a, b)
    p.write_bytes(body("other", 3))
    assert h3.keyed("r", a, {**b, "sha256": digest(p)}) == [1, 1]
    # two distinct texts, one recorded
    two = [{"key": f"k{i}", "text": f"t{i % 2}"} for i in range(3)]
    p.write_bytes("".join(json.dumps(x) + "\n" for x in two).encode())
    b["sha256"] = digest(p)
    with pytest.raises(ValueError, match=re.escape(f"r: {p} has 2 distinct texts, the round's 1")):
        h3.keyed("r", a, b)
    with pytest.raises(ValueError, match=re.escape("has 1 distinct texts, the round's None")):
        h3.keyed("r", {k: v for k, v in a.items() if k != "texts"}, b)
    assert h3.keyed("r", a, {**b, "texts": 2}) == [1, 2]


def test_original_val(tmp_path: Path):
    # every fine-tune on round 1's base run's validation file, by sha256
    root = tmp_path / "runs"
    tree(root)
    edit(tmp_path / "run.json", lambda r: r["data"]["val"].update(sha256=sha("other")))
    msg = f"round-2/sft-0: validation sha256 {VALS['sha256']}, round 1's base run's"
    msg += f" {sha('other')}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root)


def test_ft_peak_refused(tmp_path: Path):
    # a fine-tune at another peak than the choice, of another warm-up than its steps', or variants
    # at two peaks
    root = tmp_path / "runs"
    tree(root)
    assert h3.h3(root, peak=PEAK) == h3.h3(root)
    with pytest.raises(ValueError, match=r"round-2/sft-0: ft_peak 1\.0, the sweep's 0\.5"):
        h3.h3(root, peak=0.5)
    # from another init than the sweep's
    init = digest(tmp_path / "runs-sft-m.pt")
    msg = f"round-2/sft-0: from init sha256 {init}, the sweep's {sha('x')}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root, peak=PEAK, init=sha("x"))
    assert h3.h3(root, peak=PEAK, init=init) == h3.h3(root)
    for n in ("sft", "none"):
        edit(root / "round-2" / f"{n}-1" / "run.json", lambda r: r["config"].update(warmup_iters=0))
    with pytest.raises(ValueError, match="round-2/sft-1: warmup_iters 0, 1% of its 5 steps"):
        h3.h3(root)
    # round 2 without fine-tunes, so each variant's round 3 alone has one
    root = tmp_path / "two"
    tree(root, empty={("round-2", k) for k in range(3)})
    for k in range(3):
        for n in ("sft", "none"):
            p = root / "replace-3" / f"{n}-{k}" / "run.json"
            edit(p, lambda r: r["config"].update(ft_peak=2.0))
    with pytest.raises(ValueError, match="fine-tunes at 2 ft_peaks"):
        h3.h3(root)
    with pytest.raises(ValueError, match=r"replace-3/sft-0: ft_peak 2\.0, the sweep's 1\.0"):
        h3.h3(root, peak=PEAK)
    # the command: the choice file required, a peak chosen
    out = f"--out={tmp_path / 'a'}"
    with pytest.raises(SystemExit):
        h3.main([str(root), out])
    with pytest.raises(ValueError, match=r"sweep-None.ft\.json: no peak chosen"):
        h3.main([str(root), out, f"--ft_sweep={choice(root, None)}"])
    with pytest.raises(ValueError, match=r"replace-3/sft-0: ft_peak 2\.0, the sweep's 1\.0"):
        h3.main([str(root), out, f"--ft_sweep={choice(root)}"])


def test_main(tmp_path: Path):
    root = tmp_path / "runs"
    tree(root)
    # not a round directory of either variant
    (root / "notes").mkdir()
    (root / "round-3").mkdir()
    sw = f"--ft_sweep={choice(root)}"
    ret = h3.main([str(root), f"--out={tmp_path / 'a'}", sw])
    h3.main([str(root), f"--out={tmp_path / 'b'}", sw])
    names = ["h3-probe.svg", "h3-reach.svg", "h3.json", "h3.md"]
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == names
    for f in names:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    got = json.loads((tmp_path / "a" / "h3.json").read_text(encoding="utf-8"))
    assert got == json.loads(json.dumps(ret)) == json.loads(json.dumps(h3.h3(root)))
    assert got["skipped"] == ["notes", "round-3"]
    text = (tmp_path / "a" / "h3.md").read_text(encoding="utf-8")
    assert text == h3.md(got)
    assert text.startswith(
        "## accumulate\n\nrounds run 3, the contract asks 3\n\n"
        "rungs per round by seed 1, 0, 1, the contract asks 1\n\n"
        "chains compounding 2 of 3 (0.67), each reaching its rung at every round from 1 to 3, "
        "with discoveries at every round from 2\n\n"
        "| round | rung | kind | seeds |"
    )
    assert "\n## replace\n" in text
    assert text.endswith("skipped: notes, round-3\n")
    reach = (tmp_path / "a" / "h3-reach.svg").read_text(encoding="utf-8")
    nxt = (tmp_path / "a" / "h3-probe.svg").read_text(encoding="utf-8")
    for v in ("accumulate", "replace"):
        for k in ("mean", "seeds", "bounded and solved", "chains reaching"):
            assert f">{v} {k}</text>" in reach
    for label in ("accumulate upper bound", "replace upper bound", "saturation / B"):
        assert f">{label}</text>" in nxt
    # the ladder's rungs as ticks
    for s in (reach, nxt):
        for tick in ("1 n2 (nesting)", "2 n2-long (length)", "3 n3 (nesting)"):
            assert f">{tick}</text>" in s
