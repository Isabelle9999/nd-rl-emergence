"""the h3 figure and the saturation analysis from round files written by hand in the round driver's
shape: reach per round, the plateau, the next rungs against saturation over b, the compute, the
chain refused, the command"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.eval import figures, h2, h3
from nd_sandbox.eval.contract import (
    AUG_PASSES,
    AUG_SHARE,
    P_SAMPLES,
    P_TEMPERATURE,
    ROUNDS,
    RUNGS_PER_ROUND,
)
from nd_sandbox.eval.reach import upper
from nd_sandbox.model import sft
from nd_sandbox.rl import rounds

# rl-test theorems solved per seed
SOLVED = {
    "round-1": (1, 1, 2),
    "round-2": (2, 2, 3),
    "accumulate-3": (3, 3, 3),
    "replace-3": (2, 1, 2),
}
ITERS = {"round-2": 5, "accumulate-3": 7, "replace-3": 6}
AUG = {"h3-2.jsonl": 10, "h3-accumulate-3.jsonl": 30, "h3-replace-3.jsonl": 20}
ORDER = (("accumulate", 1), ("accumulate", 2), ("accumulate", 3), ("replace", 3))
P_NEXT = 1000
RUNGS = ("n3", "n2-long")
# samples per theorem of each round's baseline, at least b; a accepted from every start, b too
# from replace-3's
BASE_N = 400
BASE = {"replace-3": {"a": 1, "b": 1}}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def entry(f: str, rows: int = 12) -> dict[str, Any]:
    return {"path": f"data/{f}", "rows": rows, "sha256": sha(f)}


@pytest.fixture(autouse=True)
def few(monkeypatch: pytest.MonkeyPatch) -> None:
    # three rl-test theorems per run file here
    monkeypatch.setattr(h2, "RL_TEST_MIN", 3)
    monkeypatch.setattr(figures, "RL_TEST_MIN", 3)


@pytest.fixture(autouse=True)
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the buckets and each round's discoveries
    md = tmp_path / "card.md"
    fs = [(f"{b}.jsonl", 12) for b in ("n2", *RUNGS)] + list(AUG.items())
    md.write_text("".join(f"| {f} | {n} | `{sha(f)}` |\n" for f, n in fs), "utf-8")
    monkeypatch.setattr(sft, "CARD", md)


def write(d: Path, r: dict[str, Any], name: str = "run.json") -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(r, indent=2), encoding="utf-8")


def edit(path: Path, f: Any) -> None:
    r = json.loads(path.read_text(encoding="utf-8"))
    f(r)
    path.write_text(json.dumps(r), encoding="utf-8")


def rl(out: Path, seed: int, k: int, start: Path, commit: str) -> None:
    # k of a, b, c solved at the last eval, the next one reached; a reached at step 0 on odd seeds
    last = {x: 150 if i < k else 5 if i == k else 0 for i, x in enumerate("abc")}
    evals = ({"a": seed % 2, "b": 0, "c": 0, "d": 0}, {**last, "d": 0})
    out.mkdir(parents=True)
    pol = out / "ckpt-1.pt"
    pol.write_bytes(f"policy {out}".encode())
    c = {"bucket": "n2", "init": str(start), "seed": seed, "out_dir": str(out), "max_steps": 1}
    r = {
        "config": {**c, "p_samples": P_SAMPLES, "p_temperature": P_TEMPERATURE, "group": 4},
        "commit": commit,
        "clean": True,
        "init": {"path": str(start), "sha256": digest(start)},
        "data": {"n2": entry("n2.jsonl")},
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
    # one eval at step 0 of the rl-test theorems of cs, n samples and its count accepted of each
    cfg = {"bucket": b, "init": str(pol), "seed": seed, "out_dir": str(out), "max_steps": 0}
    r = {
        "config": {**cfg, "p_samples": n, "p_temperature": P_TEMPERATURE},
        "commit": commit,
        "clean": True,
        "init": {"path": str(pol), "sha256": digest(pol)},
        "data": {b: entry(f"{b}.jsonl")},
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


def sup(d: Path, f: str, init: Path, commit: str) -> Path:
    # the fine-tune of sft-m on the round's discoveries, in sft's run file shape
    cfg = {
        "seed": 0,
        "out_dir": str(d / "sft"),
        "init": str(init),
        "arm": "",
        "aug_file": f,
        "aug_share": AUG_SHARE,
        "aug_passes": AUG_PASSES,
        "n_layer": 6,
        "max_iters": ITERS[d.name],
        "lr_decay_iters": ITERS[d.name],
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
    }
    aug = {**entry(f, AUG[f]), "tokens": 30, "share": 0.25, "passes": AUG_PASSES}
    aug["steps"] = ITERS[d.name]
    r = {
        "config": cfg,
        "commit": commit,
        "clean": True,
        "stopped": "max_iters",
        "seed": 0,
        "init": {"path": str(init), "sha256": digest(init)},
        "data": {"train": entry("train.jsonl", 100), "val": entry("val.jsonl", 10), "aug": aug},
    }
    write(d / "sft", r)
    ck = d / "sft" / "ckpt.pt"
    ck.write_bytes(f"sft {d.name}".encode())
    return ck


def tree(
    root: Path,
    solved: dict[str, tuple[int, ...]] = SOLVED,
    hits: dict[tuple[str, str, int], int] | None = None,
) -> None:
    # rounds 1 and 2 shared, round 3 of each variant; every seed's policy probed on both rungs
    hits = hits or {}
    init = root.with_name(f"{root.name}-sft-m.pt")
    init.write_bytes(b"sft-m")
    for v, t in ORDER:
        d = rounds.where(root, v, t)
        ks = {**SOLVED, **solved}[d.name]
        commit = str(t) * 40
        f = rounds.name(v, t)
        start = sup(d, f, init, commit) if t >= 2 else init
        ps = [d / f"rl-{s}" for s in range(len(ks))]
        for s, k in enumerate(ks):
            rl(ps[s], s, k, start, commit)
        # the start on n2's rl-test theorems
        cs = {x: BASE.get(d.name, {"a": 1}).get(x, 0) for x in "abc"}
        probe(d / "base-n2", 0, "n2", start, commit, cs, BASE_N)
        ns: list[Path] = []
        for s in range(len(ks)):
            for b in RUNGS:
                ns.append(d / f"next-{b}-{s}")
                c = dict.fromkeys("pqr", hits.get((d.name, b, s), 0))
                probe(ns[-1], s, b, ps[s] / "ckpt-1.pt", commit, c)
        read = [
            {
                "round": e,
                "path": str(p),
                "run": digest(p / "run.json"),
                "proofs": digest(p / "proofs.jsonl"),
            }
            for e in rounds.earlier(v, t)
            for p in map(Path, rounds.state(rounds.where(root, v, e))["rl"])
        ]
        r = {
            "t": t,
            "variant": "shared" if t <= rounds.SHARED else v,
            "config": {"variant": v, "t": t},
            "commit": commit,
            "clean": True,
            "changed": ["docs/data.md"] if t >= 2 else [],
            "read": read,
            "data": entry(f, AUG[f]) if t >= 2 else None,
            "init": {"path": str(init), "sha256": digest(init)},
            "sft": str(d / "sft") if t >= 2 else None,
            "start": {"path": str(start), "sha256": digest(start)},
            "base": str(d / "base-n2"),
            "rl": [str(p) for p in ps],
            "next": [str(p) for p in ns],
            "finished": True,
        }
        write(d, r, "round.json")


def test_reach(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    f = h3.h3(root)
    acc, rep = f["h3"]
    assert [(x["variant"], x["rounds"], x["required"]) for x in f["h3"]] == [
        ("accumulate", 3, ROUNDS),
        ("replace", 3, ROUNDS),
    ]
    # rl on n2 every round: no rung per round measured
    for x in f["h3"]:
        assert (x["rungs per round"], x["rungs required"]) == (None, RUNGS_PER_ROUND)
    # per seed, by hand
    want = {
        "round-1": ([1 / 3, 1 / 3, 2 / 3], [2 / 3, 2 / 3, 1.0]),
        "round-2": ([2 / 3, 2 / 3, 1.0], [1.0, 1.0, 1.0]),
        "accumulate-3": ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
        "replace-3": ([2 / 3, 1 / 3, 2 / 3], [1.0, 2 / 3, 1.0]),
    }
    start = [0.0, 1 / 3, 0.0]
    assert [r["dir"] for r in acc["round"]] == ["round-1", "round-2", "accumulate-3"]
    assert [r["dir"] for r in rep["round"]] == ["round-1", "round-2", "replace-3"]
    # per seed theorems both bounded by the round's own start and solved, and seeds with one
    both = {
        "round-1": ([0, 0, 1], 2, 1),
        "round-2": ([1, 1, 2], 2, 3),
        "accumulate-3": ([2, 2, 2], 2, 3),
        "replace-3": ([0, 0, 0], 1, 0),
    }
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
            bs, bounded, n = both[r["dir"]]
            ks = [round(3 * s) for s in solved]
            assert r["reach"] == {
                "rows": [
                    {
                        "seed": s,
                        "B": 100,
                        "N": BASE_N,
                        "evaluated": 3,
                        "bounded": bounded,
                        "solved": ks[s],
                        "both": bs[s],
                    }
                    for s in range(3)
                ],
                "found": n,
                "fraction": n / 3,
            }
    assert [r["rows"] for r in acc["round"]] == [0, 10, 30]
    assert [r["rows"] for r in rep["round"]] == [0, 10, 20]
    # the shared rounds alike in both
    assert acc["round"][:2] == rep["round"][:2]
    assert f["skipped"] == []
    text = h3.md(f)
    row = r"^\| 1 \| 3 of 3 \| 0 \|( [^|]+ \|){3} 1 of 3 \(0\.33\) \| not measured \|"
    assert re.search(row, text, re.M)
    assert "| 3 | 1 | 100 | 0.333 | 0.667 | 0.333 | 400 | 1 | 0 |" in text
    # a baseline of fewer samples than b refused
    root = tmp_path / "short"
    tree(root)
    for p in root.glob("*/base-n2/run.json"):
        edit(p, lambda r: [v.update(n=99) for v in r["evals"][0]["theorem"].values()])
    with pytest.raises(ValueError, match="baseline N 99 below the budget 100"):
        h3.h3(root)


def test_plateau(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    acc, rep = h3.h3(root)["h3"]
    # round 2's low at or below round 1's mean; accumulate-3's low, 1, above round 2's mean
    r1, r2, a3 = acc["round"]
    assert r2["solved"]["low"] <= r1["solved"]["mean"]
    assert a3["solved"]["low"] > r2["solved"]["mean"]
    assert [r["plateau"] for r in acc["round"]] == [None, True, False]
    assert [r["plateau"] for r in rep["round"]] == [None, True, True]
    # a low exactly at the previous mean is a plateau
    root = tmp_path / "tie"
    tree(root, {"round-1": (1, 1, 1), "round-2": (1, 1, 1)})
    r1, r2, _ = h3.h3(root)["h3"][0]["round"]
    assert r2["solved"]["low"] == r1["solved"]["mean"]
    assert r2["plateau"] is True
    # two seeds in round 2: not measured there, nor in the round after it
    root = tmp_path / "two"
    tree(root, {"round-2": (2, 2)})
    for x in h3.h3(root)["h3"]:
        r1, r2, r3 = x["round"]
        assert (r2["seeds"], r2["solved"], r2["start"], r2["accepted any"]) == (2, None, None, None)
        assert (r2["reach"]["found"], r2["reach"]["fraction"]) == (None, None)
        assert [m["seed"] for m in r2["runs"]] == [0, 1]
        assert [r["plateau"] for r in x["round"]] == [None, None, None]
        assert r1["solved"] is not None
        assert r3["solved"] is not None
    text = h3.md(h3.h3(root))
    assert "| 2 | 2 of 3 | 10 | not measured | not measured | not measured | not measured |" in text
    assert "| 1 | 3 of 3 | 0 | 0.444 [" in text


def test_next_rung(tmp_path: Path):
    root = tmp_path / "h3"
    hits = {("accumulate-3", "n3", 1): 20, ("replace-3", "n2-long", 0): 20}
    tree(root, hits=hits)
    acc, rep = h3.h3(root)["h3"]
    for x in (acc, rep):
        for r in x["round"]:
            assert [(y["rung"], y["kind"]) for y in r["next"]] == [
                ("n3", "rule"),
                ("n2-long", "length"),
            ]
            for y in r["next"]:
                assert [z["seed"] for z in y["runs"]] == [0, 1, 2]
                for z in y["runs"]:
                    c = 3 * hits.get((r["dir"], y["rung"], z["seed"]), 0)
                    assert (z["n"], z["c"], z["p"]) == (3 * P_NEXT, c, c / (3 * P_NEXT))
                    assert z["upper"] == upper(3 * P_NEXT, c)
                    # b 100: saturation over b at 0.01
                    assert z["threshold"] == 0.01
                    # none accepted of 3000 below it, 60 neither below nor at a point below
                    assert (z["below"], z["point"]) == ((True, True) if c == 0 else (False, False))
    # round 1: no plateau, so no saturation
    assert [(y["bounded"], y["point"], y["saturated"]) for y in acc["round"][0]["next"]] == [
        (True, True, None)
    ] * 2
    # round 2: a plateau and every seed below
    assert [y["saturated"] for y in acc["round"][1]["next"]] == [True, True]
    # accumulate-3: no plateau; one seed above on n3
    assert [(y["bounded"], y["point"], y["saturated"]) for y in acc["round"][2]["next"]] == [
        (False, False, False),
        (True, True, False),
    ]
    # replace-3: a plateau; saturated on n3 alone
    assert [(y["bounded"], y["point"], y["saturated"]) for y in rep["round"][2]["next"]] == [
        (True, True, True),
        (False, False, False),
    ]
    text = h3.md(h3.h3(root))
    assert "| 3 | n3 | rule | 1 | 3000 | 60 | 0.02 |" in text
    assert "| 3 | n3 | rule | yes | yes | yes |" in text
    assert "| 1 | n2-long | length | yes | yes | not measured |" in text
    # a probe from no rl run's last policy
    p = rounds.where(root, "accumulate", 1) / "next-n3-1" / "run.json"
    edit(p, lambda r: r["init"].update(sha256="1" * 64))
    msg = f"round-1/next-n3-1: init sha256 {'1' * 64}, the last policy of 0 rl runs of its round"
    with pytest.raises(ValueError, match=re.escape(msg)):
        h3.h3(root)
    # k samples per theorem, 3 k pooled against 3 b = 300: from 300 measured, below it not
    for k, want in ((100, (True, True, True)), (99, (None, None, None))):
        root = tmp_path / str(k)
        tree(root)
        for p in root.glob("*/next-*/run.json"):
            edit(p, lambda r, k=k: [v.update(n=k) for v in r["evals"][0]["theorem"].values()])
        r2 = h3.h3(root)["h3"][0]["round"][1]
        assert r2["plateau"] is True
        for y in r2["next"]:
            assert [(z["n"], z["below"], z["point"]) for z in y["runs"]] == [(3 * k, *want[:2])] * 3
            assert (y["bounded"], y["point"], y["saturated"]) == want
    assert "| 2 | n3 | rule | 0 | 297 | 0 | 0 | 0.01 | 0.01 | not measured | not measured |" in (
        h3.md(h3.h3(root))
    )
    # two seeds in round 2: not measured, though each seed is
    root = tmp_path / "two"
    tree(root, {"round-2": (2, 2)})
    for x in h3.h3(root)["h3"]:
        for y in x["round"][1]["next"]:
            assert [(z["below"], z["point"]) for z in y["runs"]] == [(True, True)] * 2
            assert (y["bounded"], y["point"], y["saturated"]) == (None, None, None)


def test_cost(tmp_path: Path):
    root = tmp_path / "h3"
    tree(root)
    acc, rep = h3.h3(root)["h3"]
    # 3 seeds of b 100; 2 evals of 4 theorems at 200 a seed; a baseline of 3 theorems at 400;
    # 3 seeds by 2 rungs by 3 theorems at 1000; fine-tune iterations by 4 rows by 2 accumulation
    # steps
    one = {"rl": 300, "evals": 4800, "base": 1200, "probes": 18000, "calls": 24300}
    for x, rows in ((acc, [0, 40, 56]), (rep, [0, 40, 48])):
        assert [r["cost"]["rows"] for r in x["round"]] == rows
        for r in x["round"]:
            assert {k: r["cost"][k] for k in one} == one
        cum = [r["cost"]["cumulative"] for r in x["round"]]
        assert [c["calls"] for c in cum] == [24300, 48600, 72900]
        assert [c["rows"] for c in cum] == [0, 40, 40 + rows[2]]
    text = h3.md(h3.h3(root))
    assert "| 100 | 4800 | 1200 | 18000 | 56 | 24300 | 72900 | 96 |" in text
    assert "| 100 | 4800 | 1200 | 18000 | 48 | 24300 | 72900 | 88 |" in text


def test_chain_refuses(tmp_path: Path):
    def at(*p: str) -> Path:
        return Path(*p)

    def rw(p: Path, f: Any) -> Any:
        return lambda root: edit(root / p, f)

    def read_one(root: Path) -> None:
        edit(
            root / "replace-3" / "round.json",
            lambda r: r.update(read=rounds.state(root / "accumulate-3")["read"][:3]),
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

    def stray(root: Path) -> None:
        write(root / "round-1" / "stray", {})

    def n2_other(root: Path) -> None:
        # another carded n2 file in one rl run of round 3
        with sft.CARD.open("a", encoding="utf-8") as f:
            f.write(f"| n2.jsonl | 13 | `{sha('n2 other')}` |\n")
        new = {"path": "data/n2.jsonl", "rows": 13, "sha256": sha("n2 other")}
        edit(root / "replace-3" / "rl-0" / "run.json", lambda r: r["data"].update(n2=new))

    def share(root: Path) -> None:
        # rl-1's last policy rl-0's
        d = root / "round-1"
        pol = json.loads((d / "rl-0" / "run.json").read_text(encoding="utf-8"))["evals"][-1]
        edit(d / "rl-1" / "run.json", lambda r: r["evals"][-1].update(policy=pol["policy"]))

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
        (read_one, ValueError, "replace-3: read names other runs than the rl runs of [2]"),
        (append, ValueError, "round-2: round-1/rl-0/run.json changed since it was read"),
        (
            rw(at("round-1", "rl-1", "run.json"), lambda r: r["init"].update(sha256="1" * 64)),
            ValueError,
            f"round-1/rl-1: init sha256 {'1' * 64}, the round's start ",
        ),
        (
            rw(at("round-2", "sft", "run.json"), lambda r: r["config"].update(aug_share=0.5)),
            ValueError,
            "round-2: share and passes (0.5, 4), the contract's (0.3, 4)",
        ),
        (
            rw(at("accumulate-3", "sft", "run.json"), lambda r: r["init"].update(sha256=sha("o"))),
            ValueError,
            f"accumulate-3: its supervised run from init sha256 {sha('o')}, round 1's ",
        ),
        (
            rw(at("round-2", "sft", "run.json"), other),
            ValueError,
            f"round-2: its supervised run on 10 rows, sha256 {sha('x')}, the round's 10 rows, "
            f"sha256 {sha('h3-2.jsonl')}",
        ),
        (uncard, RuntimeError, "h3-replace-3.jsonl: 20 rows, sha256 "),
        (
            rw(at("accumulate-3", "rl-2", "run.json"), lambda r: r["config"].update(group=8)),
            ValueError,
            "accumulate-3/rl-2: other config than its variant's",
        ),
        (rename, ValueError, "accumulate-4 without accumulate-3"),
        (
            rw(at("round-2", "sft", "run.json"), lambda r: r.update(commit="9" * 40)),
            ValueError,
            f"round-2: its supervised run at commit {'9' * 40}, the round's",
        ),
        (
            rw(at("round-1", "round.json"), lambda r: r.update(commit="9" * 40)),
            ValueError,
            f"round-1/base-n2: commit {'1' * 40}, its round's {'9' * 40}",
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
            rw(at("round-1", "round.json"), lambda r: r.update(data=entry("h3-2.jsonl", 10))),
            ValueError,
            "round-1: round 1 fine-tuned or not from its init",
        ),
        (
            rw(at("round-1", "round.json"), lambda r: r.update(next=r["next"][:-1])),
            ValueError,
            "round-1: next runs ['next-n2-long-0', 'next-n2-long-1', 'next-n2-long-2', "
            "'next-n3-0', 'next-n3-1', 'next-n3-2'], the round names ['next-n2-long-0', "
            "'next-n2-long-1', 'next-n3-0', 'next-n3-1', 'next-n3-2']",
        ),
        (stray, ValueError, "round-1: run files without first events ['stray'], not []"),
        (
            rw(
                at("round-2", "sft", "run.json"),
                lambda r: r["config"].update(aug_file="h3-accumulate-3.jsonl"),
            ),
            ValueError,
            "round-2: its supervised run on h3-accumulate-3.jsonl, not h3-2.jsonl",
        ),
        (share, ValueError, ", the last policy of 2 rl runs of its round"),
        (
            rw(at("round-2", "round.json"), lambda r: r.update(base=None)),
            ValueError,
            "round-2: no baseline of its start",
        ),
        (
            rw(at("round-2", "round.json"), lambda r: r.update(base=r["next"][0])),
            ValueError,
            "round-2: next runs ['base-n2', ",
        ),
        (
            rw(at("round-2", "base-n2", "run.json"), lambda r: r["init"].update(sha256="1" * 64)),
            ValueError,
            f"round-2/base-n2: bucket n2, init sha256 {'1' * 64}, not the rl bucket from the "
            "round's start",
        ),
        (
            rw(
                at("accumulate-3", "base-n2", "run.json"),
                lambda r: r["config"].update(eval_take=4),
            ),
            ValueError,
            "accumulate-3/base-n2: other config than its variant's",
        ),
        # the review's probe edits: fine-tune config, rl data, round config
        (
            rw(
                at("accumulate-3", "sft", "run.json"),
                lambda r: r["config"].update(batch_size=32, seed=7, n_layer=12),
            ),
            ValueError,
            "accumulate-3/sft: other fine-tune than its variant's",
        ),
        (n2_other, ValueError, "replace-3/rl-0: other data than its variant's"),
        (
            rw(at("replace-3", "sft", "run.json"), lambda r: r["config"].update(lr_decay_iters=9)),
            ValueError,
            "replace-3/sft: max and decay iters (6, 9), its 6 steps",
        ),
        (
            rw(at("round-2", "round.json"), lambda r: r["config"].update(p_next=1)),
            ValueError,
            "round-2: other round config than its variant's",
        ),
        (
            rw(
                at("replace-3", "sft", "run.json"),
                lambda r: r["data"]["val"].update(sha256=sha("v")),
            ),
            ValueError,
            "replace-3/sft: other fine-tune than its variant's",
        ),
        (
            rw(
                at("round-1", "base-n2", "run.json"),
                lambda r: r["data"].update(n2=entry("n3.jsonl")),
            ),
            ValueError,
            "round-1/base-n2: other data than its variant's",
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


def test_main(tmp_path: Path):
    root = tmp_path / "runs"
    tree(root)
    # not a round directory of either variant
    (root / "notes").mkdir()
    (root / "round-3").mkdir()
    ret = h3.main([str(root), f"--out={tmp_path / 'a'}"])
    h3.main([str(root), f"--out={tmp_path / 'b'}"])
    names = ["h3-next.svg", "h3-reach.svg", "h3.json", "h3.md"]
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
        "rungs per round not measured, the contract asks 1\n\n| round | seeds |"
    )
    assert "\n## replace\n" in text
    assert text.endswith("skipped: notes, round-3\n")
    reach = (tmp_path / "a" / "h3-reach.svg").read_text(encoding="utf-8")
    nxt = (tmp_path / "a" / "h3-next.svg").read_text(encoding="utf-8")
    for v in ("accumulate", "replace"):
        for k in ("mean", "seeds", "bounded and solved", "seeds reaching"):
            assert f">{v} {k}</text>" in reach
    for label in ("accumulate n3", "accumulate n2-long", "replace n2-long", "saturation / B"):
        assert f">{label}</text>" in nxt
    # rounds as ticks
    assert ">3</text>" in reach
