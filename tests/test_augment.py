"""the h2 data on a fixture S: skeletons against hand-computed trees, the discovery collection and
what it refuses, deduplication, the three arms, the leak rule, equal sizes and the card"""

import hashlib
import json
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.data import augment
from nd_sandbox.data.augment import FILES, POOL, collect, dedupe, skeleton, tree
from nd_sandbox.data.splits import Index, hashed, seq
from nd_sandbox.eval.contract import SEEDS
from nd_sandbox.logic import verifier
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.generator import Params, Proof
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import Result, check, derived, header
from nd_sandbox.model import sft
from nd_sandbox.rl import grpo
from nd_sandbox.rl.rollout import BUCKETS

CORPUS = Path(__file__).parent / "corpus" / "pos"
# n2 theorems of the corpus with the oracle's L*; reit-nested is rl-test
N2 = {
    "contraposition": 6,
    "excluded-middle": 6,
    "excluded-middle-deep": 6,
    "nege-in-impi": 4,
    "negi-in-impi": 4,
    "ore-in-impi": 8,
    "ore-nested-case": 10,
    "reit-nested": 5,
}
# docs/format.md examples
IMPI = (
    "GOAL I p r PREMS I p q ; I q r ; START 1 I p q PREM . 2 I q r PREM . 3 p ASSUME . "
    "4 q IMPE 1 3 . 5 r IMPE 2 4 . 6 I p r IMPI 3 . QED"
)
ORE = (
    "GOAL r PREMS O p q ; I p r ; I q r ; START 1 O p q PREM . 2 I p r PREM . 3 I q r PREM . "
    "4 p ASSUME . 5 r IMPE 2 4 . 6 CLOSE . 7 q ASSUME . 8 r IMPE 3 7 . 9 r ORE 1 4 7 . QED"
)
NEGI = (
    "GOAL N p PREMS I p q ; N q ; START 1 I p q PREM . 2 N q PREM . 3 p ASSUME . "
    "4 q IMPE 1 3 . 5 N p NEGI 3 4 2 . QED"
)
NEGE = "GOAL p PREMS N N p ; START 1 N N p PREM . 2 N p ASSUME . 3 p NEGE 2 2 1 . QED"
IFFI = (
    "GOAL B p q PREMS I p q ; I q p ; START 1 I p q PREM . 2 I q p PREM . 3 p ASSUME . "
    "4 q IMPE 1 3 . 5 CLOSE . 6 q ASSUME . 7 p IMPE 2 6 . 8 B p q IFFI 3 6 . QED"
)
REIT = (
    "GOAL I p I q p PREMS START 1 p ASSUME . 2 q ASSUME . 3 p REIT 1 . 4 I q p IMPI 2 . "
    "5 I p I q p IMPI 1 . QED"
)
# contraposition with an unused reiteration: the same skeleton; citing it: another
PAD = (
    "GOAL I N q N p PREMS I p q ; START 1 I p q PREM . 2 I p q REIT 1 . 3 N q ASSUME . "
    "4 p ASSUME . 5 q IMPE 1 4 . 6 N p NEGI 4 5 3 . 7 I N q N p IMPI 3 . QED"
)
VIA = PAD.replace("5 q IMPE 1 4", "5 q IMPE 2 4")
UNSOUND = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"


def proof(name: str) -> str:
    lines = (CORPUS / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return " ".join(" ".join(x for x in lines if not x.startswith("#")).split())


def row(text: str, **kw: Any) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps], **kw}


def lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def k(name: str) -> str:
    return row(proof(name))["key"]


def home(root: Path) -> tuple[Path, list[Path]]:
    # the bucket files, and the contract's round-one runs over n2 with their proofs, the last
    # with none
    data = root / "data"
    data.mkdir(parents=True)
    n2 = [
        row(
            proof(n),
            bucket="n2",
            lines=ln,
            nesting=2,
            split="rl-test" if n == "reit-nested" else "rl-train",
        )
        for n, ln in N2.items()
    ]
    lines(data / "n2.jsonl", n2)
    lines(
        data / "n3.jsonl", [row(proof("peirce"), bucket="n3", lines=9, nesting=3, split="rl-test")]
    )
    lines(
        data / "rule.jsonl",
        [row(proof("nege"), bucket="rule", lines=3, nesting=1, split="rl-test")],
    )
    for name in ("long", "n2-long", "n3-long", "n3-control", "rule-control"):
        lines(data / f"{name}.jsonl", [])
    lines(data / "n2-control.jsonl", [row(proof("impi"), lines=6, nesting=1)])
    lines(data / "train.jsonl", [{**row(proof("andi")), "text": proof("andi")}])
    em, ct = proof("excluded-middle"), proof("contraposition")
    # key, step, text; first steps per key, all after step 0
    plan = {
        0: (
            [(ct, 1), (PAD, 2), (VIA, 2), (em, 2), (proof("negi-in-impi"), 2)],
            {k("contraposition"): 1, k("excluded-middle"): 2, k("negi-in-impi"): 2},
        ),
        1: (
            [(em, 1), (proof("excluded-middle-deep"), 1), (proof("ore-in-impi"), 2)],
            {k("excluded-middle"): 1, k("excluded-middle-deep"): 1, k("ore-in-impi"): 2},
        ),
    }
    runs: list[Path] = []
    for s in range(SEEDS):
        ps, first = plan.get(s, ([], {}))
        out = root / f"rl-{s}"
        out.mkdir()
        lines(
            out / "proofs.jsonl",
            [{"key": row(t)["key"], "step": i, "B": 16 * (i + 1), "text": t} for t, i in ps],
        )
        # four rollouts a draw, one draw a step: a first at step 1 on the first draw
        events = {
            x: {"step": i, "B": 16 * (i + 1), "tries": 4 * i, "bucket": "n2"}
            for x, i in first.items()
        }
        # a base row's first success
        events[k("andi")] = {"step": 0, "B": 16, "tries": 4, "bucket": "train"}
        # every n2 theorem but ore-in-impi at step 0, none solved
        zero = {
            x["key"]: {"split": x["split"], "n": 4, "c": 0}
            for x in n2
            if x["key"] != k("ore-in-impi")
        }
        run = {
            "config": {
                "out_dir": str(out),
                "seed": s,
                "bucket": "n2",
                "max_steps": 3,
                "rho": 0.5,
                "group": 4,
            },
            "commit": "0" * 40,
            "clean": True,
            "init": {"path": "runs/sft-m/ckpt.pt", "sha256": "0" * 64},
            "data": {
                b: {"path": str(data / f"{b}.jsonl"), "sha256": sha(data / f"{b}.jsonl")}
                for b in BUCKETS
            },
            "seed": s,
            "evals": [{"step": 0, "theorem": zero}, {"step": 3}],
            "first": events,
        }
        (out / "run.json").write_text(json.dumps(run), encoding="utf-8")
        runs.append(out)
    return data, runs


def edit(path: Path, f: Callable[[dict[str, Any]], None]) -> None:
    r = json.loads((path / "run.json").read_text(encoding="utf-8"))
    f(r)
    (path / "run.json").write_text(json.dumps(r), encoding="utf-8")


def add(path: Path, x: str, text: str, step: int) -> None:
    with (path / "proofs.jsonl").open("ab") as f:
        f.write((json.dumps({"key": x, "step": step, "B": 0, "text": text}) + "\n").encode())


def accepted(r: dict[str, Any]) -> bool:
    h = header(r["text"].split())
    return check(r["text"]).ok and h is not None and (h[0].goal, h[0].prems) == seq(r)


def test_skeleton():
    assert skeleton(IMPI) == "IMPI(ASSUME(IMPE(PREM IMPE(PREM HYP))))"
    assert skeleton(ORE) == "ORE(PREM ASSUME(IMPE(PREM HYP)) ASSUME(IMPE(PREM HYP)))"
    assert skeleton(NEGI) == "NEGI(ASSUME(IMPE(PREM HYP) PREM))"
    assert skeleton(NEGE) == "NEGE(ASSUME(HYP PREM))"
    assert skeleton(IFFI) == "IFFI(ASSUME(IMPE(PREM HYP)) ASSUME(IMPE(PREM HYP)))"
    assert skeleton(REIT) == "IMPI(ASSUME(IMPI(ASSUME(REIT(HYP)))))"
    assert tree(NEGE)[0] == ("NEGE", ("ASSUME", "HYP", "PREM"))
    # two independent conditional eliminations swapped, citations renumbered
    a = (
        "GOAL A q r PREMS p ; I p q ; I p r ; START 1 p PREM . 2 I p q PREM . 3 I p r PREM . "
        "4 q IMPE 2 1 . 5 r IMPE 3 1 . 6 A q r ANDI 4 5 . QED"
    )
    b = a.replace(
        "4 q IMPE 2 1 . 5 r IMPE 3 1 . 6 A q r ANDI 4 5",
        "4 r IMPE 3 1 . 5 q IMPE 2 1 . 6 A q r ANDI 5 4",
    )
    assert check(b).ok
    assert skeleton(a) == skeleton(b) == "ANDI(IMPE(PREM PREM) IMPE(PREM PREM))"
    # atoms renamed
    swap = str.maketrans("pq", "qp")
    assert check(IMPI.translate(swap)).ok
    assert skeleton(IMPI.translate(swap)) == skeleton(IMPI)


def test_used():
    plain = "GOAL q PREMS p ; I p q ; START 1 p PREM . 2 I p q PREM . 3 q IMPE 2 1 . QED"
    extra = (
        "GOAL q PREMS p ; I p q ; START 1 p PREM . 2 I p q PREM . 3 p REIT 1 . 4 q IMPE 2 1 . QED"
    )
    assert check(extra).ok
    assert tree(extra) == (("IMPE", "PREM", "PREM"), {1, 2, 4})
    assert skeleton(extra) == skeleton(plain)
    # the close between the cases and both assumptions
    assert tree(ORE)[1] == set(range(1, 10))
    assert tree(IFFI)[1] == set(range(1, 9))
    assert tree(proof("unused-premise")) == ("PREM", {2})


def test_collect(tmp_path: Path):
    data, runs = home(tmp_path)
    s, pooled, zero = collect(runs, data)
    assert zero == 0
    names = (
        "contraposition",
        "excluded-middle",
        "excluded-middle-deep",
        "negi-in-impi",
        "ore-in-impi",
    )
    n2 = {r["key"]: r for r in read(data / "n2.jsonl")}
    # the union of the runs' frontier first keys, as bucket rows by key
    assert s == [n2[x] for x in sorted(k(n) for n in names)]
    assert len(pooled) == 8
    assert pooled[0] == {
        "key": k("contraposition"),
        "text": proof("contraposition"),
        "seed": 0,
        "step": 1,
    }
    assert [(x["seed"], x["step"]) for x in pooled] == [
        (0, 1),
        (0, 2),
        (0, 2),
        (0, 2),
        (0, 2),
        (1, 1),
        (1, 1),
        (1, 2),
    ]
    # the runs in either order
    assert collect(runs[::-1], data)[0] == s


def test_step0_left_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data, runs = home(tmp_path)
    em = k("excluded-middle")

    def early(r: dict[str, Any]) -> None:
        # seed 1 solves excluded middle before any update, seed 0 only at step 2
        r["first"][em]["step"] = 0
        # a theorem outside s, solved at step 0 and again later
        r["first"][k("nege-in-impi")] = {"step": 0, "B": 16, "tries": 4, "bucket": "n2"}

    edit(runs[1], early)
    ne = proof("nege-in-impi")
    again = ne.replace("NEGE 2 2 1", "NEGE 2 1 2")
    assert check(again).ok
    add(runs[1], k("nege-in-impi"), ne, 0)
    add(runs[1], k("nege-in-impi"), again, 2)
    s, pooled, zero = collect(runs, data)
    names = ("contraposition", "excluded-middle-deep", "negi-in-impi", "ore-in-impi")
    assert [r["key"] for r in s] == sorted(k(n) for n in names)
    # a base row's first success at step 0 not among them
    assert all(augment.run(p)["first"][k("andi")]["step"] == 0 for p in runs)
    assert zero == 2
    # every proof of either theorem out, of both seeds: eight less the two of excluded middle
    assert {x["key"] for x in pooled} == {k(n) for n in names}
    assert len(pooled) == 6
    monkeypatch.setattr(augment, "SHARD", 300)
    card = augment.build(runs, data)
    assert "; 2 theorems solved at step 0, left out." in card
    assert len(read(data / POOL)) == 6
    for a in ("rl", "oracle"):
        assert {x["key"] for x in read(data / FILES[a])} <= {k(n) for n in names}
    # solved in a step-0 eval: the deep excluded middle by seed 0, which never proves it in
    # training, first proved by seed 1 at step 1; an unprompted theorem; an rl-test one not
    data, runs = home(tmp_path / "eval")
    dp, ne, rt = k("excluded-middle-deep"), k("nege-in-impi"), k("reit-nested")

    def solved(x: str, split: str) -> Callable[[dict[str, Any]], None]:
        def f(r: dict[str, Any]) -> None:
            r["evals"][0]["theorem"][x] = {"split": split, "n": 4, "c": 1}

        return f

    assert dp not in augment.run(runs[0])["first"]
    assert augment.run(runs[1])["first"][dp]["step"] == 1
    edit(runs[0], solved(dp, "rl-train"))
    edit(runs[1], solved(ne, "unprompted"))
    edit(runs[1], solved(rt, "rl-test"))
    s, pooled, zero = collect(runs, data)
    names = ("contraposition", "excluded-middle", "negi-in-impi", "ore-in-impi")
    assert [r["key"] for r in s] == sorted(k(n) for n in names)
    assert zero == 2
    assert {x["key"] for x in pooled} == {k(n) for n in names}
    assert len(pooled) == 7


def test_collect_refuses_dirty(tmp_path: Path):
    def dirty(r: dict[str, Any]) -> None:
        r["clean"] = False

    def unknown(r: dict[str, Any]) -> None:
        del r["clean"]

    for i, f in enumerate((dirty, unknown)):
        data, runs = home(tmp_path / str(i))
        edit(runs[1], f)
        with pytest.raises(ValueError, match=re.escape(f"{runs[1]}: not run on a clean tree")):
            collect(runs, data)


def test_rft_refused(tmp_path: Path):
    # an rft run as the rl arm's, refused by name; mode rl as when absent
    data, runs = home(tmp_path)

    def mode(m: str) -> Callable[[dict[str, Any]], None]:
        return lambda r: r["config"].update(mode=m)

    edit(runs[1], mode("rft"))
    with pytest.raises(ValueError, match=re.escape(f"{runs[1]}: mode rft, not an rl run")):
        collect(runs, data)
    for p in runs:
        edit(p, mode("rl"))
    assert collect(runs, data)[0]


def test_gaming_run_refused(tmp_path: Path):
    # a run rewarded by a loophole, with a detector penalty or on a family: refused by name
    def put(k: str, v: str) -> Callable[[dict[str, Any]], None]:
        return lambda r: r["config"].update({k: v})

    msg = "a gaming run, never a main-line dataset"
    for i, (k, v) in enumerate(
        (("loophole", "prem"), ("penalty", "axiom"), ("family", "vacuity/vacuity.jsonl"))
    ):
        data, runs = home(tmp_path / str(i))
        edit(runs[1], put(k, v))
        with pytest.raises(ValueError, match=re.escape(f"{runs[1]}: {msg}")):
            collect(runs, data)
    # unset, as a main-line run writes them
    data, runs = home(tmp_path / "unset")
    for p in runs:
        for k in ("loophole", "penalty", "family"):
            edit(p, put(k, ""))
    assert collect(runs, data)[0]


def test_collect_one_commit(tmp_path: Path):
    data, runs = home(tmp_path)

    def other(r: dict[str, Any]) -> None:
        r["commit"] = "1" * 40

    edit(runs[1], other)
    msg = f"run files from 2 commits: {'0' * 40}, {'1' * 40}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        collect(runs, data)
    # every run at the other commit
    for p in runs:
        edit(p, other)
    assert collect(runs, data)[0]


def test_collect_refuses(tmp_path: Path):
    xs = proof("excluded-middle")

    def drop(r: dict[str, Any]) -> None:
        r["evals"] = r["evals"][:1]

    def late(r: dict[str, Any]) -> None:
        r["evals"][0]["step"] = 1

    def zero(r: dict[str, Any]) -> None:
        r["config"]["max_steps"] = 0
        r["evals"] = [{"step": 0}]

    def rho(r: dict[str, Any]) -> None:
        r["config"]["rho"] = 0.25

    def seed(r: dict[str, Any]) -> None:
        r["config"]["seed"] = 0

    def digest(r: dict[str, Any]) -> None:
        r["data"]["n2"]["sha256"] = "0" * 64

    def init(r: dict[str, Any]) -> None:
        # another supervised model, at the same path
        r["init"]["sha256"] = "1" * 64

    def main(r: dict[str, Any]) -> None:
        # a main-experiment file other than the bucket
        r["data"]["n3"]["sha256"] = "0" * 64

    def zeros(rs: list[Path]) -> None:
        for p in rs:
            edit(p, zero)

    def halt(r: dict[str, Any]) -> None:
        r["halt"] = {"step": 1, "B": 16, "proof": xs}

    def extra(r: dict[str, Any]) -> None:
        r["first"][k("nege-in-impi")] = {"step": 1, "B": 32, "bucket": "n2"}

    cases: list[tuple[Any, str, Callable[[list[Path]], None]]] = [
        (ValueError, "unfinished, last eval at step 0", lambda rs: edit(rs[1], drop)),
        (ValueError, "first eval at step 1, not 0", lambda rs: edit(rs[1], late)),
        (ValueError, "max_steps 0", zeros),
        (ValueError, "config rho 0.25", lambda rs: edit(rs[1], rho)),
        (ValueError, "seed 0 repeated", lambda rs: edit(rs[1], seed)),
        (ValueError, "n2.jsonl has sha256", lambda rs: edit(rs[1], digest)),
        (ValueError, "n3.jsonl has sha256", lambda rs: edit(rs[1], main)),
        (
            ValueError,
            f"runs from 2 init checkpoints: {'0' * 64}, {'1' * 64}",
            lambda rs: edit(rs[1], init),
        ),
        (ValueError, "halted by the guard", lambda rs: edit(rs[0], halt)),
        # a run of a driver that writes no proofs file
        (
            ValueError,
            "rl-2: no proofs.jsonl, a run of a driver before the proofs file",
            lambda rs: (rs[2] / "proofs.jsonl").unlink(),
        ),
        (RuntimeError, "not an rl-train theorem", lambda rs: add(rs[0], k("reit-nested"), REIT, 1)),
        (
            RuntimeError,
            "not an rl-train theorem",
            lambda rs: add(rs[0], k("nege"), proof("nege"), 1),
        ),
        (
            ValueError,
            "rejected",
            lambda rs: add(rs[0], k("excluded-middle"), xs.removesuffix(" QED"), 1),
        ),
        (
            ValueError,
            "another sequent",
            lambda rs: add(rs[0], k("excluded-middle"), proof("contraposition"), 1),
        ),
        (ValueError, "differ on", lambda rs: edit(rs[0], extra)),
        (
            ValueError,
            "before its first",
            lambda rs: add(rs[0], k("negi-in-impi"), proof("negi-in-impi"), 0),
        ),
        (
            ValueError,
            "before its first",
            lambda rs: add(rs[0], k("ore-in-impi"), proof("ore-in-impi"), 1),
        ),
    ]
    for i, (err, msg, f) in enumerate(cases):
        data, runs = home(tmp_path / str(i))
        f(runs)
        with pytest.raises(err, match=re.escape(msg)):
            collect(runs, data)
    with pytest.raises(ValueError, match="no run"):
        collect([], tmp_path)


def test_unsound_halts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data, runs = home(tmp_path)
    add(runs[0], k("negi-in-impi"), UNSOUND, 1)
    monkeypatch.setattr(augment, "check", lambda t: Result(True, 0, ""))
    with pytest.raises(RuntimeError, match=re.escape("accepted and invalid: " + UNSOUND)):
        collect(runs, data)


def test_unsound_lines(monkeypatch: pytest.MonkeyPatch):
    text = "GOAL p PREMS p ; START 1 p PREM . 2 q REIT 1 . 3 p REIT 2 . QED"
    fine = text.replace("2 q REIT", "2 p REIT")
    # reiteration of any formula: accepted, the final sequent valid, line 2 alone invalid
    monkeypatch.setitem(verifier.LOCAL, "REIT", lambda *_: True)
    assert check(text).ok
    assert [valid(f, ps) for f, ps in derived(text)] == [True, False, True]
    s = seq(row(text))
    with pytest.raises(RuntimeError, match=re.escape("accepted and invalid: " + text)):
        augment.sound(text, s)
    augment.sound(fine, s)


def test_dedupe():
    ct, em = proof("contraposition"), proof("excluded-middle")
    x = [
        {"key": "b", "text": PAD, "seed": 0, "step": 1},
        {"key": "b", "text": ct, "seed": 0, "step": 0},
        # the same skeleton under another key
        {"key": "c", "text": ct, "seed": 1, "step": 0},
        # the same key with another skeleton
        {"key": "b", "text": VIA, "seed": 1, "step": 0},
        {"key": "a", "text": em, "seed": 2, "step": 5},
        {"key": "a", "text": em, "seed": 1, "step": 5},
    ]
    assert skeleton(PAD) == skeleton(ct) != skeleton(VIA)
    got = dedupe(x)
    # the earliest per key and skeleton
    assert [(r["key"], r["seed"], r["step"]) for r in got] == [
        ("a", 1, 5),
        ("b", 0, 0),
        ("b", 1, 0),
        ("c", 1, 0),
    ]
    assert got[1] == {**x[1], "skeleton": skeleton(ct)}


def test_oracle_arm(tmp_path: Path):
    data, runs = home(tmp_path)
    s = collect(runs, data)[0]
    got = augment.oracle(s)
    want: list[tuple[str, str]] = []
    for r in s:
        seen: set[str] = set()
        for t in search(*seq(r)).proofs:
            if skeleton(t) not in seen:
                seen.add(skeleton(t))
                want.append((r["key"], t))
    assert [(r["key"], r["text"]) for r in got] == want
    for r in got:
        assert set(r) == {"key", "goal", "prems", "text", "skeleton"}
        assert accepted(r)
        assert r["skeleton"] == skeleton(r["text"])
    # the label must reproduce
    off = [{**s[0], "lines": s[0]["lines"] + 1}]
    ln = s[0]["lines"]
    with pytest.raises(ValueError, match=re.escape(f"the oracle gives L* {ln}, the row {ln + 1}")):
        augment.oracle(off)


def held(data: Path, s: set[str]) -> Index:
    return Index(
        [seq(r) for b in augment.MAIN for r in read(data / f"{b}.jsonl") if r["key"] not in s]
    )


def test_gen_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    s = {r["key"] for r in collect(runs, data)[0]}
    avoid = held(data, s)
    skip = {r["key"] for r in read(data / "n2-control.jsonl")}
    drops: Counter[str] = Counter()
    got = augment.gen(40, 0, avoid, skip, drops)
    assert len(got) == 40
    for r in got:
        assert set(r) == {"key", "goal", "prems", "text", "skeleton"}
        assert accepted(r)
        assert grpo.nesting(r["text"]) <= 2
        assert hashed(r["key"]) != 0
        assert r["key"] not in skip
        n = r["text"].split().count(".")
        assert not any(avoid.hit(g, ps) for a in range(1, n + 1) for g, ps in derived(r["text"], a))
    assert set(drops) <= set(augment.DROPS)
    # one seed, the same rows; another, others
    assert augment.gen(40, 0, avoid, skip, Counter()) == got
    assert augment.gen(40, 1, avoid, skip, Counter()) != got


def test_gen_nesting_at_most_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the plan's generator proofs at max_nesting 2: flat and nested ones both kept
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    avoid = held(data, {r["key"] for r in collect(runs, data)[0]})
    assert Params(max_nesting=2) == augment.GEN
    got = Counter(grpo.nesting(r["text"]) for r in augment.gen(40, 0, avoid, set(), Counter()))
    assert set(got) <= {0, 1, 2}
    assert got[0] > 0
    assert got[2] > 0
    assert "nesting below 2" not in augment.DROPS


def made(text: str) -> Proof:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return Proof(text, g, ps, text.count("."), grpo.nesting(text), key(g, ps))


def test_gen_dedupe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the padded contraposition, the plain one of its skeleton, itself again, and one citing the
    # reiteration: the first and the last kept, the two repeats counted
    monkeypatch.setattr(augment, "SHARD", 300)
    ct = proof("contraposition")
    xs = [made(t) for t in (PAD, ct, PAD, VIA)]
    assert len({x.key for x in xs}) == 1
    assert hashed(xs[0].key) != 0
    real = augment.generate

    def first(p: Params, n: int, seed: int) -> Iterator[Proof]:
        if seed == 9 * 1_000_003:
            yield from xs
        yield from real(p, n, seed)

    monkeypatch.setattr(augment, "generate", first)
    drops: Counter[str] = Counter()
    got = augment.gen(2, 0, Index([]), set(), drops)
    assert [r["text"] for r in got] == [PAD, VIA]
    assert [r["skeleton"] for r in got] == [skeleton(PAD), skeleton(VIA)]
    assert drops == {"duplicate": 2}
    # the real stream: every row its own theorem and skeleton, repeats counted
    monkeypatch.setattr(augment, "generate", real)
    drops = Counter()
    got = augment.gen(200, 0, Index([]), set(), drops)
    assert len({(r["key"], r["skeleton"]) for r in got}) == 200
    assert drops["duplicate"] >= 1
    # through build: the rl arm's repeats on the card, eight proofs less two
    data, runs = home(tmp_path)
    card = augment.build(runs, data)
    assert re.search(r"^\| rl \| 6 \| 0 \| 0 \| 0 \| 2 \|", card, re.M)
    assert re.search(r"^\| oracle \| 7 \| 0 \| 0 \| 0 \| 0 \|", card, re.M)
    assert "| arm | rows before the cut | " + " | ".join(augment.DROPS) + " | tokens |" in card
    gen = read(data / FILES["gen"])
    assert len({(r["key"], r["skeleton"]) for r in gen}) == len(gen) == 6


def test_gen_filters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    avoid = held(data, {r["key"] for r in collect(runs, data)[0]})
    base = augment.gen(2, 0, avoid, set(), Counter())
    # the first a validation key, the second a control key
    real = augment.hashed
    monkeypatch.setattr(augment, "hashed", lambda x: 0 if x == base[0]["key"] else real(x))
    drops: Counter[str] = Counter()
    got = augment.gen(40, 0, avoid, {base[1]["key"]}, drops)
    assert len(got) == 40
    assert not {base[0]["key"], base[1]["key"]} & {r["key"] for r in got}
    assert drops["validation key"] >= 1
    assert drops["control key"] >= 1


def test_gen_leak(monkeypatch: pytest.MonkeyPatch):
    # a generated sequent held out: it and every proof covering it dropped and counted
    monkeypatch.setattr(augment, "SHARD", 300)
    base = augment.gen(2, 0, Index([]), set(), Counter())
    avoid = Index([seq(base[0])])
    drops: Counter[str] = Counter()
    got = augment.gen(40, 0, avoid, set(), drops)
    assert len(got) == 40
    assert base[0]["key"] not in {r["key"] for r in got}
    assert drops["covers a held-out theorem"] >= 1
    for r in got:
        n = r["text"].split().count(".")
        assert not any(avoid.hit(g, ps) for a in range(1, n + 1) for g, ps in derived(r["text"], a))


def test_cut():
    # three texts in sha-256 order, the first two of one theorem
    ts = sorted(map(str, range(3)), key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    rows = [{"key": "a", "text": ts[0]}, {"key": "a", "text": ts[1]}, {"key": "b", "text": ts[2]}]
    # every theorem once before any twice
    assert augment.cut(rows, 2) == [rows[0], rows[2]]
    assert augment.cut(rows[::-1], 3) == [rows[0], rows[2], rows[1]]
    assert augment.cut(rows, 1) == rows[:1]


def test_leak_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the held-out files of the main experiment: every bucket with an rl split but rule
    assert tuple(b for b in BUCKETS if b != "rule") == augment.MAIN
    data, runs = home(tmp_path)
    s = collect(runs, data)[0]
    avoid = held(data, {r["key"] for r in s})
    r = next(x for x in s if x["key"] == k("negi-in-impi"))
    plain = proof("negi-in-impi")
    # the five lines of the nested reiteration first, closed and unused
    padded = (
        "GOAL I p N N p PREMS START 1 p ASSUME . 2 q ASSUME . 3 p REIT 1 . 4 I q p IMPI 2 . "
        "5 I p I q p IMPI 1 . 6 p ASSUME . 7 N p ASSUME . 8 N N p NEGI 7 6 7 . "
        "9 I p N N p IMPI 6 . QED"
    )
    assert check(padded).ok
    assert skeleton(padded) == skeleton(plain)
    drops: Counter[str] = Counter()
    rows = [augment.entry(r, padded), augment.entry(r, plain)]
    assert augment.clean(rows, avoid, drops) == rows[1:]
    assert drops == {"covers a held-out theorem": 1}
    assert augment.clean(rows[1:], avoid, Counter()) == rows[1:]
    # through build: an rl proof of negi-in-impi with the four lines of nege-in-impi first, an
    # rl-train theorem outside s; it sorts before the plain proof of its skeleton, but the leak
    # rule runs first, so the plain one stays in the rl arm
    monkeypatch.setattr(augment, "SHARD", 300)
    n2 = {x["key"]: x for x in read(data / "n2.jsonl")}
    assert n2[k("nege-in-impi")]["split"] == "rl-train"
    assert k("nege-in-impi") not in {x["key"] for x in s}
    leak = (
        "GOAL I p N N p PREMS START 1 N N p ASSUME . 2 N p ASSUME . 3 p NEGE 2 2 1 . "
        "4 I N N p p IMPI 1 . 5 p ASSUME . 6 N p ASSUME . 7 N N p NEGI 6 5 6 . "
        "8 I p N N p IMPI 5 . QED"
    )
    assert check(leak).ok
    assert skeleton(leak) == skeleton(plain)
    assert sorted([leak, plain]) == [leak, plain]
    add(runs[0], k("negi-in-impi"), leak, 2)
    card = augment.build(runs, data)
    # every pooled proof, the leaking one too
    pool = [x["text"] for x in read(data / POOL)]
    assert leak in pool
    assert plain in pool
    assert len(pool) == 9
    assert re.search(r"^\| rl \| 6 \| 0 \| 0 \| 1 \|", card, re.M)
    rl = [x["text"] for x in read(data / FILES["rl"]) if x["key"] == k("negi-in-impi")]
    assert rl == [plain]


def test_leak_next_rung(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # an oracle row of negi-in-impi that first proves peirce, the fixture's n3 rl-test theorem;
    # the oracle path, since deduplication could keep a plain proof instead
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    n3 = read(data / "n3.jsonl")
    assert [(x["key"], x["split"]) for x in n3] == [(k("peirce"), "rl-test")]
    s = collect(runs, data)[0]
    r = next(x for x in s if x["key"] == k("negi-in-impi"))
    pe = proof("peirce")
    body = pe[pe.index("START") + 6 : -4]
    tail = "10 p ASSUME . 11 N p ASSUME . 12 N N p NEGI 11 10 11 . 13 I p N N p IMPI 10 . QED"
    padded = f"GOAL I p N N p PREMS START {body} {tail}"
    assert padded.count(".") == 13
    assert check(padded).ok
    assert skeleton(padded) == skeleton(proof("negi-in-impi"))
    real = augment.oracle
    monkeypatch.setattr(augment, "oracle", lambda s: [*real(s), augment.entry(r, padded)])
    card = augment.build(runs, data)
    assert re.search(r"^\| oracle \| \d+ \| 0 \| 0 \| 1 \|", card, re.M)
    assert padded not in {x["text"] for x in read(data / FILES["oracle"])}


def test_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    card = augment.build(runs, data)
    s, pooled, _ = collect(runs, data)
    # no leak on the fixture
    kept = dedupe(pooled)
    rs = {a: read(data / f) for a, f in FILES.items()}
    pool = read(data / POOL)
    n = len(rs["rl"])
    assert n > 0
    assert all(len(x) == n for x in rs.values())
    # pre-cut counts from the card
    pre = dict(re.findall(r"^\| (rl|oracle|gen) \| (\d+) \|", card, re.M))
    assert n == min(int(pre["rl"]), int(pre["oracle"]))
    # by hand: eight proofs less the padded contraposition and seed 1's excluded middle; the
    # oracle's one, two, two, one and one per theorem, one skeleton each
    assert (len(s), len(pooled), len(kept), pre["rl"], pre["oracle"], n) == (5, 8, 6, "6", "7", 6)
    assert int(pre["gen"]) == n
    ds = {f: sha(data / f) for f in FILES.values()}
    assert len(set(ds.values())) == 3
    md = tmp_path / "card.md"
    md.write_text(card, encoding="utf-8")
    assert sft.card(md) == {(f, n): d for f, d in ds.items()} | {
        (POOL, len(pool)): sha(data / POOL),
        (augment.GEN_VAL, n): sha(data / augment.GEN_VAL),
    }
    for x in rs.values():
        for r in x:
            assert accepted(r)
    assert {(r["key"], r["text"]) for r in rs["rl"]} <= {(r["key"], r["text"]) for r in pool}
    assert {(r["key"], r["text"]) for r in rs["rl"]} == {(x["key"], x["text"]) for x in kept}
    # every pooled proof, in the order of deduplication
    order = sorted(pooled, key=lambda x: (x["key"], x["seed"], x["step"], x["text"]))
    assert [(r["key"], r["text"], r["seed"], r["step"]) for r in pool] == [
        (x["key"], x["text"], x["seed"], x["step"]) for x in order
    ]
    assert n >= len(s)
    for a in ("rl", "oracle"):
        assert {r["key"] for r in rs[a]} == {r["key"] for r in s}
    assert (
        f"{len(s)} theorems in S, {len(pooled)} accepted proofs, {len(kept)} after the leak rule "
        "and deduplication; 0 theorems solved at step 0, left out." in card
    )
    # by hand: ore-in-impi outside the step-0 eval; contraposition and both excluded middles
    # first at step 1, one draw of four
    assert "Of S, 1 not in the step-0 eval, 3 solved the first time they were drawn.\n" in card
    assert f"{n} rows per augmentation. Generator seed 0.\n" in card
    assert f"\nInit checkpoint sha256 `{'0' * 64}`.\n" in card
    # one seed, the same bytes; another, another generator arm only
    raw = {f: (data / f).read_bytes() for f in [POOL, *FILES.values()]}
    assert augment.build(runs, data) == card
    assert {f: (data / f).read_bytes() for f in raw} == raw
    assert f"{n} rows per augmentation. Generator seed 1.\n" in augment.build(runs, data, seed=1)
    for f, b in raw.items():
        assert ((data / f).read_bytes() == b) == (f != FILES["gen"])


def test_gen_val_disjoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # the generator arm's validation: as many rows, filtered as the arm is, from another stream,
    # no theorem of the arm or the training file, carded with its own drops row
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    avoid = held(data, {r["key"] for r in collect(runs, data)[0]})
    skip = {r["key"] for r in read(data / "n2-control.jsonl")}
    # the first row of its stream in the training file
    head = augment.gen(1, 0, avoid, skip, Counter(), off=10)[0]
    lines(data / "train.jsonl", [head])
    card = augment.build(runs, data)
    gv, arm = read(data / augment.GEN_VAL), read(data / FILES["gen"])
    assert len(gv) == len(arm) == 6
    keys = {r["key"] for r in gv}
    assert not keys & {r["key"] for r in arm}
    assert head["key"] not in keys
    assert len({(r["key"], r["skeleton"]) for r in gv}) == len(gv)
    for r in gv:
        assert set(r) == {"key", "goal", "prems", "text", "skeleton"}
        assert accepted(r)
        assert grpo.nesting(r["text"]) <= 2
        assert hashed(r["key"]) != 0
        assert r["key"] not in skip
        n = r["text"].split().count(".")
        assert not any(avoid.hit(g, ps) for a in range(1, n + 1) for g, ps in derived(r["text"], a))
    # the stream at seed base 10 less the taken keys, not the arm's
    taken = {r["key"] for r in arm} | {head["key"]}
    assert augment.gen(6, 0, avoid, skip, Counter(), taken, 10) == gv
    assert augment.gen(6, 0, avoid, skip, Counter(), taken) != gv
    # its drops row counts the training key; no arm drops one
    m = re.search(r"^\| gen-val \| 6 \|" + r" (\d+) \|" * 6 + "$", card, re.M)
    assert m is not None
    assert int(m[5]) >= 1
    for a in FILES:
        assert re.search(rf"^\| {a} \| \d+ \|" + r" \d+ \|" * 4 + r" 0 \| \d+ \|$", card, re.M)
    md = tmp_path / "card.md"
    md.write_text(card, encoding="utf-8")
    assert sft.card(md)[(augment.GEN_VAL, 6)] == sha(data / augment.GEN_VAL)


def test_build_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    # two arms with one digest: the oracle's rows the rl ones
    monkeypatch.setattr(augment, "oracle", lambda s: same(runs, data))
    with pytest.raises(RuntimeError, match="two augmentations with one sha-256"):
        augment.build(runs, data)
    monkeypatch.setattr(augment, "oracle", lambda s: [])
    with pytest.raises(ValueError, match=r"no rows to cut to: rl \d+, oracle 0"):
        augment.build(runs, data)


def same(runs: list[Path], data: Path) -> list[dict[str, Any]]:
    # the rl arm's rows
    s, pooled, _ = collect(runs, data)
    by = {r["key"]: r for r in s}
    return [augment.entry(by[x["key"]], x["text"]) for x in dedupe(pooled)]


def test_refused_build_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a carded build, then a refused one: every file as the first wrote it
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    augment.build(runs, data)
    raw = {f: (data / f).read_bytes() for f in [POOL, *FILES.values()]}
    rows = same(runs, data)
    assert rows != read(data / FILES["oracle"])
    monkeypatch.setattr(augment, "oracle", lambda s: rows)
    with pytest.raises(RuntimeError, match="two augmentations with one sha-256"):
        augment.build(runs, data, seed=1)
    assert {f: (data / f).read_bytes() for f in raw} == raw
    # none written in a fresh directory
    data, runs = home(tmp_path / "fresh")
    with pytest.raises(RuntimeError, match="two augmentations with one sha-256"):
        augment.build(runs, data)
    assert not any((data / f).exists() for f in raw)


def test_oracle_unknown_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # no proof within the oracle's line bound: the label unknown, refused
    data, runs = home(tmp_path)
    s = collect(runs, data)[0]
    monkeypatch.setattr(augment, "search", lambda g, ps: search(g, ps, max_lines=2))
    ln = s[0]["lines"]
    assert ln > 2
    with pytest.raises(ValueError, match=re.escape(f"the oracle gives L* unknown, the row {ln}")):
        augment.oracle(s)


def test_collect_needs_contract_seeds(tmp_path: Path):
    # the contract's seeds: one short, another, one more
    assert augment.SEEDS == SEEDS
    data, runs = home(tmp_path)
    with pytest.raises(ValueError, match=re.escape("seeds [0, 1], the contract's 0 to 2")):
        collect(runs[:2], data)

    def other(r: dict[str, Any]) -> None:
        r["config"]["seed"] = r["seed"] = 5

    edit(runs[2], other)
    with pytest.raises(ValueError, match=re.escape("seeds [0, 1, 5], the contract's 0 to 2")):
        collect(runs, data)
    data, runs = home(tmp_path / "more")
    more = runs[2].with_name("rl-3")
    shutil.copytree(runs[2], more)
    edit(more, other)
    with pytest.raises(ValueError, match=re.escape("seeds [0, 1, 2, 5], the contract's 0 to 2")):
        collect([*runs, more], data)
    assert collect(runs, data)[0]


def test_build_checks_gen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a generator proof checked and its sequent's truth table read before any file is written
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    bad = "GOAL A p q PREMS p ; START 1 p PREM . 2 A p q REIT 1 . QED"
    g, ps = ("A", "p", "q"), (("p",),)
    x = Proof(bad, g, ps, 2, 2, key(g, ps))
    assert hashed(x.key) != 0
    real, cover = augment.generate, Index.covered

    def first(p: Params, n: int, seed: int) -> Iterator[Proof]:
        yield x
        yield from real(p, n, seed)

    monkeypatch.setattr(augment, "generate", first)
    # the leak index reads accepted proofs only; this one passes it
    monkeypatch.setattr(Index, "covered", lambda i, y: y != x and cover(i, y))
    with pytest.raises(ValueError, match=r"rejected \(.*\): " + re.escape(bad)):
        augment.build(runs, data)
    monkeypatch.setattr(augment, "check", lambda t: Result(True, 0, ""))
    with pytest.raises(RuntimeError, match=re.escape("accepted and invalid: " + bad)):
        augment.build(runs, data)
    assert not any((data / f).exists() for f in [POOL, *FILES.values()])


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    card = augment.main([*map(str, runs), f"--data={data}", "--seed=0"])
    assert capsys.readouterr().out == card
    assert card.startswith("### h2\n")
    for f in [POOL, *FILES.values()]:
        assert f"| {f} | " in card
        assert f"`{sha(data / f)}`" in card
