"""the h3 round driver on fixture rounds: directories and files per variant and seed, each seed's
discoveries of earlier rounds collected as s is under the leak rule, the collect step, the runs of
a round with the trainers stood in, the rung per round, its refusals, and a real round 1 on cpu"""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from nd_sandbox.data import augment
from nd_sandbox.data.splits import Index, Row, seq
from nd_sandbox.eval import figures
from nd_sandbox.eval.contract import (
    RL_TEST_MIN,
    RULE_OF_THREE,
    SAMPLES_PER_CALL,
    SATURATION,
    SEEDS,
)
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.generator import Proof
from nd_sandbox.logic.verifier import Result, check, header
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.rl import grpo, rounds
from nd_sandbox.rl.rollout import BUCKETS

ROOT = Path(__file__).parent.parent
CORPUS = Path(__file__).parent / "corpus" / "pos"
CONFIGS = ROOT / "configs"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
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
REIT = (
    "GOAL I p I q p PREMS START 1 p ASSUME . 2 q ASSUME . 3 p REIT 1 . 4 I q p IMPI 2 . "
    "5 I p I q p IMPI 1 . QED"
)
UNSOUND = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
# contraposition with an unused reiteration: the same skeleton
PAD = (
    "GOAL I N q N p PREMS I p q ; START 1 I p q PREM . 2 I p q REIT 1 . 3 N q ASSUME . "
    "4 p ASSUME . 5 q IMPE 1 4 . 6 N p NEGI 4 5 3 . 7 I N q N p IMPI 3 . QED"
)
# negi-in-impi with the four lines of nege-in-impi first
LEAK = (
    "GOAL I p N N p PREMS START 1 N N p ASSUME . 2 N p ASSUME . 3 p NEGE 2 2 1 . "
    "4 I N N p p IMPI 1 . 5 p ASSUME . 6 N p ASSUME . 7 N N p NEGI 6 5 6 . "
    "8 I p N N p IMPI 5 . QED"
)
# negi-in-impi with its assumption reiterated: another skeleton
REITED = (
    "GOAL I p N N p PREMS START 1 p ASSUME . 2 N p ASSUME . 3 p REIT 1 . "
    "4 N N p NEGI 2 3 2 . 5 I p N N p IMPI 1 . QED"
)
Z = "0" * 64
# samples per listed theorem of a stood-in keys file
LISTED = 300
# the peak sweep's choice
PEAK = 1.0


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


def counted(path: Path) -> dict[str, int]:
    # a data file's distinct texts, as the round file records them
    return {"texts": len({r["text"] for r in read(path)})}


def k(name: str) -> str:
    return row(proof(name))["key"]


def home(root: Path) -> Path:
    # the bucket files: the corpus n2 theorems, ore-in-impi an n2-long rl-train theorem too, peirce
    # the n3 rl-test theorem, nege in rule; each with its corpus proof as the oracle's
    data = root / "data"
    data.mkdir(parents=True)
    n2 = [
        row(
            proof(n),
            bucket="n2",
            lines=ln,
            nesting=2,
            split="rl-test" if n == "reit-nested" else "rl-train",
            proof=proof(n),
        )
        for n, ln in N2.items()
    ]
    lines(data / "n2.jsonl", n2)
    ore = row(proof("ore-in-impi"), bucket="n2-long", lines=8, nesting=2, split="rl-train")
    lines(data / "n2-long.jsonl", [{**ore, "proof": proof("ore-in-impi")}])
    peirce = row(proof("peirce"), bucket="n3", lines=9, nesting=3, split="rl-test")
    lines(data / "n3.jsonl", [{**peirce, "proof": proof("peirce")}])
    nege = row(proof("nege"), bucket="rule", lines=3, nesting=1, split="rl-test")
    lines(data / "rule.jsonl", [{**nege, "proof": proof("nege")}])
    for name in ("long", "n3-long", "n3-control", "rule-control"):
        lines(data / f"{name}.jsonl", [])
    lines(data / "n2-control.jsonl", [row(proof("impi"), lines=6, nesting=1)])
    return data


def one(out: Path, data: Path, ps: list[tuple[str, int]], start: str, c: dict[str, Any]) -> None:
    # a finished rl run: its proofs by text and step, first successes from them
    out.mkdir(parents=True, exist_ok=True)
    lines(
        out / "proofs.jsonl",
        [{"key": row(t)["key"], "step": i, "B": 16 * (i + 1), "text": t} for t, i in ps],
    )
    first: dict[str, int] = {}
    for t, i in ps:
        x = row(t)["key"]
        first[x] = min(first.get(x, i), i)
    events = {
        x: {"step": i, "B": 16 * (i + 1), "tries": 4 * i, "bucket": c["bucket"]}
        for x, i in first.items()
    }
    run = {
        "config": c,
        "commit": "0" * 40,
        "clean": True,
        "init": {"path": c.get("init", "runs/sft-m/ckpt.pt"), "sha256": start},
        "data": {b: {"sha256": sha(data / f"{b}.jsonl")} for b in BUCKETS},
        "seed": c["seed"],
        "evals": [{"step": 0, "theorem": {}}, {"step": c["max_steps"]}],
        "first": events,
    }
    (out / "run.json").write_text(json.dumps(run), encoding="utf-8")


def write(
    d: Path,
    data: Path,
    plan: dict[int, list[tuple[str, int]]],
    start: str = Z,
    finished: bool = True,
    commit: str = "0" * 40,
) -> list[Path]:
    # a round: a chain per contract seed over n2, every one from one start, round 1's init, and
    # its round file, from round 2 with no discoveries, so k0 0
    ps: list[Path] = []
    for s in range(SEEDS):
        c = {"out_dir": str(d / f"rl-{s}"), "seed": s, "bucket": "n2", "max_steps": 3, "group": 4}
        one(d / f"rl-{s}", data, plan.get(s, []), start, c)
        ps.append(d / f"rl-{s}")
    got = None if d.name == "round-1" else rounds.NONE
    r = {
        "commit": commit,
        "init": {"path": "init.pt", "sha256": start},
        "chains": [
            {"seed": s, "data": got, "start": {"path": "ckpt.pt", "sha256": start}, "rl": str(p)}
            for s, p in enumerate(ps)
        ],
        "finished": finished,
    }
    (d / "round.json").write_text(json.dumps(r), encoding="utf-8")
    return ps


def every(*ps: tuple[str, int]) -> dict[int, list[tuple[str, int]]]:
    # one plan for each seed
    return {s: list(ps) for s in range(SEEDS)}


def edit(path: Path, f: Any) -> None:
    r = json.loads(path.read_text(encoding="utf-8"))
    f(r)
    path.write_text(json.dumps(r), encoding="utf-8")


def add(path: Path, x: str, text: str, step: int) -> None:
    with (path / "proofs.jsonl").open("ab") as f:
        f.write((json.dumps({"key": x, "step": step, "B": 0, "text": text}) + "\n").encode())


def config(root: Path, data: Path, v: str, t: int, *over: str) -> dict[str, Any]:
    args = [f"--out_dir={root}", f"--data_dir={data}", f"--variant={v}", f"--t={t}", *over]
    return sft.configure(args, rounds.CONFIG)


def argv(root: Path, data: Path, v: str, t: int, *over: str) -> list[str]:
    # every round at the sweep's peak
    a = [f"--out_dir={root}", f"--data_dir={data}", f"--variant={v}", f"--t={t}"]
    return [*a, f"--ft_peak={PEAK}", *over]


def accepted(r: Row) -> bool:
    h = header(r["text"].split())
    return check(r["text"]).ok and h is not None and (h[0].goal, h[0].prems) == seq(r)


def banned(data: Path) -> set[str]:
    return {r["key"] for b in BUCKETS for r in read(data / f"{b}.jsonl") if r["split"] == "rl-test"}


def covered(data: Path, rows: list[Row]) -> bool:
    # a row covering a held-out theorem of the main experiment outside the file's theorems
    own = {r["key"] for r in rows}
    held = [r for b in augment.MAIN for r in read(data / f"{b}.jsonl") if r["key"] not in own]
    idx = Index([seq(r) for r in held])
    for r in rows:
        g, ps = seq(r)
        if idx.covered(Proof(r["text"], g, ps, r["text"].count("."), 0, r["key"])):
            return True
    return False


def test_dirs():
    r = Path("r")
    assert [rounds.where(r, "accumulate", t) for t in range(1, 5)] == [
        r / "round-1",
        r / "round-2",
        r / "accumulate-3",
        r / "accumulate-4",
    ]
    assert [rounds.where(r, "replace", t) for t in range(1, 5)] == [
        r / "round-1",
        r / "round-2",
        r / "replace-3",
        r / "replace-4",
    ]
    assert [rounds.earlier("accumulate", t) for t in range(1, 5)] == [[], [1], [1, 2], [1, 2, 3]]
    assert [rounds.earlier("replace", t) for t in range(1, 5)] == [[], [1], [2], [3]]
    assert [rounds.name("accumulate", t) for t in range(1, 5)] == [
        "h3-1.jsonl",
        "h3-2.jsonl",
        "h3-accumulate-3.jsonl",
        "h3-accumulate-4.jsonl",
    ]
    assert [rounds.name("replace", t) for t in range(1, 5)] == [
        "h3-1.jsonl",
        "h3-2.jsonl",
        "h3-replace-3.jsonl",
        "h3-replace-4.jsonl",
    ]
    assert [rounds.seeded("replace", t, 2) for t in (2, 3)] == [
        "h3-2-2.jsonl",
        "h3-replace-3-2.jsonl",
    ]
    with pytest.raises(ValueError, match="variant 'other'"):
        rounds.where(r, "other", 1)
    with pytest.raises(ValueError, match="variant 'other'"):
        rounds.earlier("other", 2)
    with pytest.raises(ValueError, match="round 0"):
        rounds.earlier("accumulate", 0)
    with pytest.raises(ValueError, match="round 0"):
        rounds.name("replace", 0)
    with pytest.raises(ValueError, match="round 0"):
        rounds.seeded("replace", 0, 1)
    with pytest.raises(ValueError, match="round 0"):
        rounds.where(r, "replace", 0)


def test_discoveries_variants(tmp_path: Path):
    data = home(tmp_path)
    root = tmp_path / "h3"
    ct, em, ore = proof("contraposition"), proof("excluded-middle-deep"), proof("ore-in-impi")
    write(root / "round-1", data, {0: [(ct, 1), (em, 2)]})
    # the same text again, and another text of a round-1 skeleton
    assert augment.skeleton(PAD) == augment.skeleton(ct)
    write(root / "round-2", data, {0: [(em, 1), (PAD, 2), (ore, 2)]})
    acc = rounds.discoveries(config(root, data, "accumulate", 3), 0)[0]
    rep = rounds.discoveries(config(root, data, "replace", 3), 0)[0]
    # the excluded middle and contraposition once, from round 1
    assert sorted((r["key"], r["round"]) for r in acc) == sorted(
        [(k("contraposition"), 1), (k("excluded-middle-deep"), 1), (k("ore-in-impi"), 2)]
    )
    assert PAD not in {r["text"] for r in acc}
    assert sorted((r["key"], r["round"], r["text"]) for r in rep) == sorted(
        [
            (k("contraposition"), 2, PAD),
            (k("excluded-middle-deep"), 2, em),
            (k("ore-in-impi"), 2, ore),
        ]
    )
    assert augment.lines(acc) != augment.lines(rep)
    for rs in (acc, rep):
        for r in rs:
            assert set(r) == {"key", "goal", "prems", "text", "skeleton", "round", "seed", "step"}
            assert r["seed"] == 0
            assert accepted(r)
            assert r["key"] not in banned(data)
        assert not covered(data, rs)
    # round 2 reads round 1 alone in both
    two = [rounds.discoveries(config(root, data, v, 2), 0) for v in rounds.VARIANTS]
    assert two[0] == two[1]
    assert rounds.seeded("accumulate", 2, 0) == rounds.seeded("replace", 2, 0)
    assert [r["key"] for r in two[0][0]] == sorted([k("contraposition"), k("excluded-middle-deep")])


def test_chains_independent(tmp_path: Path):
    data = home(tmp_path)
    root = tmp_path / "h3"
    names = ("contraposition", "excluded-middle-deep", "ore-in-impi")
    ps = [proof(n) for n in names]
    # seed s proves theorem s in round 1 and theorem s + 1 in round 2
    write(root / "round-1", data, {s: [(ps[s], 1)] for s in range(SEEDS)})
    write(root / "round-2", data, {s: [(ps[(s + 1) % SEEDS], 2)] for s in range(SEEDS)})
    for v in rounds.VARIANTS:
        rounds.main(argv(root, data, v, 2, "--collect=True"))
        rounds.main(argv(root, data, v, 3, "--collect=True"))
        for s in range(SEEDS):
            mine, next_ = k(names[s]), k(names[(s + 1) % SEEDS])
            # its own round-1 discovery, no other seed's
            two = read(data / rounds.seeded(v, 2, s))
            assert [(r["key"], r["round"], r["seed"]) for r in two] == [(mine, 1, s)]
            three = read(data / rounds.seeded(v, 3, s))
            want = {(next_, 2)} | ({(mine, 1)} if v == "accumulate" else set())
            assert {(r["key"], r["round"]) for r in three} == want
            assert {r["seed"] for r in three} == {s}
    assert read(data / "h3-accumulate-3-0.jsonl") != read(data / "h3-replace-3-0.jsonl")


def test_collect_one_seed(tmp_path: Path):
    data = home(tmp_path)
    ct, em, ore = proof("contraposition"), proof("excluded-middle-deep"), proof("ore-in-impi")
    runs = write(tmp_path / "r", data, {0: [(ct, 1)], 1: [(em, 1), (ore, 2)], 2: [(ore, 1)]})
    s, pooled, zero = augment.collect([runs[1]], data, [1])
    assert [r["key"] for r in s] == sorted([k("excluded-middle-deep"), k("ore-in-impi")])
    assert sorted((x["text"], x["seed"]) for x in pooled) == sorted([(em, 1), (ore, 1)])
    assert zero == 0
    # the contract's seeds by default
    assert len(augment.collect(runs, data)[1]) == 4
    with pytest.raises(ValueError, match=re.escape("seeds [0], not [1]")):
        augment.collect([runs[0]], data, [1])
    with pytest.raises(ValueError, match=re.escape("seeds [0, 1, 2], not [1]")):
        augment.collect(runs, data, [1])
    with pytest.raises(ValueError, match=re.escape("seeds [1], the contract's 0 to 2")):
        augment.collect([runs[1]], data)


def test_dedupe_keeps_new_skeleton(tmp_path: Path):
    data = home(tmp_path)
    root = tmp_path / "h3"
    plain = proof("negi-in-impi")
    assert check(REITED).ok
    assert row(REITED)["key"] == k("negi-in-impi")
    assert augment.skeleton(REITED) != augment.skeleton(plain)
    write(root / "round-1", data, {0: [(plain, 1)]})
    # a new skeleton of round 1's theorem, and round 1's again
    write(root / "round-2", data, {0: [(REITED, 1), (plain, 2)]})
    acc = rounds.discoveries(config(root, data, "accumulate", 3), 0)[0]
    assert [(r["text"], r["round"]) for r in acc] == [(plain, 1), (REITED, 2)]
    rep = rounds.discoveries(config(root, data, "replace", 3), 0)[0]
    assert sorted(r["text"] for r in rep) == sorted([plain, REITED])


def test_discoveries_leak(tmp_path: Path):
    data = home(tmp_path)
    ct, plain = proof("contraposition"), proof("negi-in-impi")
    # peirce, the n3 rl-test theorem, proved first
    pe = proof("peirce")
    body = pe[pe.index("START") + 6 : -4]
    tail = "10 p ASSUME . 11 N p ASSUME . 12 N N p NEGI 11 10 11 . 13 I p N N p IMPI 10 . QED"
    padded = f"GOAL I p N N p PREMS START {body} {tail}"
    assert check(padded).ok
    assert augment.skeleton(padded) == augment.skeleton(plain)
    root = tmp_path / "pe"
    write(root / "round-1", data, {0: [(ct, 1)]})
    write(root / "round-2", data, {0: [(padded, 1), (plain, 2)]})
    for v in rounds.VARIANTS:
        rows, card = rounds.discoveries(config(root, data, v, 3), 0)
        assert padded not in {r["text"] for r in rows}
        assert plain in {r["text"] for r in rows}
        assert f"| {augment.DROPS[2]} |" in card
        assert re.search(r"^\| 2 \| 1 \| 2 \| 1 \| 1 \| 1 \| 0 \| 1 \|$", card, re.M)
    # nege-in-impi discovered in round 1 alone: its cover held out from replace only
    assert check(LEAK).ok
    assert augment.skeleton(LEAK) == augment.skeleton(plain)
    assert sorted([LEAK, plain]) == [LEAK, plain]
    root = tmp_path / "ne"
    write(root / "round-1", data, {0: [(proof("nege-in-impi"), 1)]})
    write(root / "round-2", data, {0: [(LEAK, 1), (plain, 2)]})
    neg = k("negi-in-impi")
    acc, card = rounds.discoveries(config(root, data, "accumulate", 3), 0)
    assert [r["text"] for r in acc if r["key"] == neg] == [LEAK]
    assert re.search(r"^\| 2 \| 1 \| 2 \| 0 \| 2 \| 1 \| 0 \| 1 \|$", card, re.M)
    rep, card = rounds.discoveries(config(root, data, "replace", 3), 0)
    # the leak rule before deduplication, so the plain proof of its skeleton stays
    assert [r["text"] for r in rep if r["key"] == neg] == [plain]
    assert re.search(r"^\| 2 \| 1 \| 2 \| 1 \| 1 \| 1 \| 0 \| 1 \|$", card, re.M)


def test_discoveries_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    plan = {0: [(ct, 1), (em, 2)], 1: [(em, 1)], 2: [(ct, 2)]}

    def unfinished(r: dict[str, Any]) -> None:
        r["finished"] = False

    def start(r: dict[str, Any]) -> None:
        r["chains"][0]["start"]["sha256"] = "1" * 64

    def swapped(r: dict[str, Any]) -> None:
        r["chains"][1]["rl"] = r["chains"][0]["rl"]

    def dirty(r: dict[str, Any]) -> None:
        r["clean"] = False

    cases: list[tuple[Any, str, Any]] = [
        (ValueError, "round 1 unfinished", lambda d: edit(d / "round.json", unfinished)),
        (ValueError, f"init sha256 {Z}, seed 0 of round 1 started from {'1' * 64}", None),
        (ValueError, "not run on a clean tree", lambda d: edit(d / "rl-1" / "run.json", dirty)),
        # another seed's run in a chain
        (ValueError, "seeds [0], not [1]", lambda d: edit(d / "round.json", swapped)),
        (
            RuntimeError,
            "not an rl-train theorem",
            lambda d: add(d / "rl-0", k("reit-nested"), REIT, 1),
        ),
        (RuntimeError, "accepted and invalid: " + UNSOUND, None),
    ]
    for i, (err, msg, f) in enumerate(cases):
        data = home(tmp_path / str(i))
        root = tmp_path / str(i) / "h3"
        d = root / "round-1"
        write(d, data, plan)
        if f is not None:
            f(d)
        if "started from" in msg:
            edit(d / "round.json", start)
        with pytest.MonkeyPatch.context() as mp:
            if "invalid" in msg:
                add(d / "rl-0", k("negi-in-impi"), UNSOUND, 1)
                mp.setattr(augment, "check", lambda t: Result(True, 0, ""))
            with pytest.raises(err, match=re.escape(msg)):
                rounds.main(argv(root, data, "accumulate", 2, "--collect=True"))
        assert not list(data.glob("h3-*"))
        assert not (root / "round-2").exists()


def test_collect_writes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    data = home(tmp_path)
    root = tmp_path / "h3"
    ct, em, ore = proof("contraposition"), proof("excluded-middle-deep"), proof("ore-in-impi")
    write(root / "round-1", data, {0: [(ct, 1), (em, 2)], 1: [(em, 1)]})
    write(root / "round-2", data, {0: [(em, 1)], 2: [(ore, 2)]})
    a = argv(root, data, "accumulate", 3, "--collect=True")
    card = rounds.main(a)
    assert isinstance(card, str)
    assert capsys.readouterr().out == card
    fs = [data / f"h3-accumulate-3-{s}.jsonl" for s in range(SEEDS)]
    for s, f in enumerate(fs):
        rows = rounds.discoveries(config(root, data, "accumulate", 3), s)[0]
        assert f.read_bytes() == augment.lines(rows)
        assert {r["seed"] for r in rows} == {s}
    assert card.startswith("### h3 h3-accumulate-3-0\n")
    md = tmp_path / "card.md"
    md.write_text(card, encoding="utf-8")
    assert sft.card(md) == {(f.name, len(read(f))): sha(f) for f in fs}
    assert not rounds.where(root, "accumulate", 3).exists()
    assert sorted(p.name for p in data.glob("h3-*")) == [f.name for f in fs]
    raw = [f.read_bytes() for f in fs]
    assert rounds.main(a) == card
    assert [f.read_bytes() for f in fs] == raw
    # one seed's file other: none written
    fs[0].unlink()
    fs[2].write_bytes(raw[2] + raw[2])
    with pytest.raises(ValueError, match="exists with other bytes"):
        rounds.main(a)
    assert not fs[0].exists()
    assert fs[2].read_bytes() == raw[2] + raw[2]
    with pytest.raises(ValueError, match="round 1 has no discoveries"):
        rounds.main(argv(root, data, "accumulate", 1, "--collect=True"))


def test_reference(tmp_path: Path):
    # each k0 row's theorem with an oracle proof, not the row's, in order, from the bucket of seed
    # k's rl run of the row's round; refused without a bucket proof, with one of another theorem
    # or with one the oracle does not find
    data = home(tmp_path)
    root = tmp_path / "h3"
    write(root / "round-1", data, every((PAD, 1), (proof("excluded-middle"), 2)))
    c = config(root, data, "accumulate", 2)
    rows = rounds.discoveries(c, 0)[0]
    by = {r["key"]: r for r in read(data / "n2.jsonl")}
    got = rounds.reference(c, 0, rows)
    assert got == [augment.entry(by[r["key"]], by[r["key"]]["proof"]) for r in rows]
    assert [r["key"] for r in got] == [r["key"] for r in rows]
    assert PAD in [r["text"] for r in rows]
    assert PAD not in [r["text"] for r in got]
    assert rounds.reference(c, 0, []) == []
    # a theorem's rows cycle over its bucket file's proof, then the oracle's of its other
    # skeletons: excluded-middle has two, negi-in-impi one, as two discovery skeletons give it
    em, ni = by[k("excluded-middle")], by[k("negi-in-impi")]
    es = augment.oracle([em])
    assert len(es) == 2
    assert em["proof"] in [e["text"] for e in es]
    other = next(e["text"] for e in es if e["text"] != em["proof"])
    xs = [{"round": 1, "key": x["key"]} for x in (em, ni, em, ni, em)]
    got = [r["text"] for r in rounds.reference(c, 0, xs)]
    assert got == [em["proof"], ni["proof"], other, ni["proof"], em["proof"]]
    # a bucket proof of the theorem the oracle does not find
    ns = read(data / "n2.jsonl")
    ct = k("contraposition")
    lines(data / "n2.jsonl", [{**r, "proof": PAD} if r["key"] == ct else r for r in ns])
    msg = f"{ct}: the bucket file's proof is not the oracle's"
    with pytest.raises(ValueError, match=re.escape(msg)):
        rounds.reference(c, 0, rows)
    lines(data / "n2.jsonl", ns)
    p = root / "round-1" / "rl-0" / "run.json"
    edit(p, lambda r: r["config"].update(bucket="n2-long"))
    with pytest.raises(ValueError, match="no proof in the bucket file of round 1"):
        rounds.reference(c, 0, rows)
    edit(p, lambda r: r["config"].update(bucket="n2"))
    for x, err in (("", "no proof in the bucket file"), (proof("impi"), "a proof of another")):
        lines(data / "n2.jsonl", [{**r, "proof": x} if r["key"] == ct else r for r in ns])
        with pytest.raises(ValueError, match=err):
            rounds.reference(c, 0, rows)


def test_reference_others_sound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # each oracle proof past the bucket file's through check and the truth table too: one of
    # another sequent refused
    data = home(tmp_path)
    root = tmp_path / "h3"
    write(root / "round-1", data, every((PAD, 1), (proof("excluded-middle"), 2)))
    c = config(root, data, "accumulate", 2)
    em = {r["key"]: r for r in read(data / "n2.jsonl")}[k("excluded-middle")]
    xs = [{"round": 1, "key": em["key"]}]
    es = [augment.entry(em, em["proof"]), augment.entry(em, proof("impi"))]
    monkeypatch.setattr(rounds.augment, "oracle", lambda rows: es)
    with pytest.raises(ValueError, match="a proof of another sequent"):
        rounds.reference(c, 0, xs)


class Stand:
    """the trainers stood in: each config recorded, a run directory written, rl runs with
    proofs; the keys file from the plan, a start's chains solving when one has proofs"""

    def __init__(self, data: Path, plan: dict[int, list[tuple[str, int]]]) -> None:
        self.data, self.plan = data, plan
        self.sft: list[dict[str, Any]] = []
        self.rl: list[dict[str, Any]] = []
        self.diff = "docs/data.md"
        # the files changed since a commit, by commit
        self.diffs: dict[str, str] = {}
        self.status = ""
        self.calls: list[tuple[str, ...]] = []
        self.keys: list[tuple[Path, str, str, Path, list[int]]] = []
        # rl runs and keys files by name, in call order
        self.order: list[str] = []

    def train_sft(self, c: dict[str, Any]) -> dict[str, Any]:
        self.sft.append(c)
        out = Path(c["out_dir"])
        out.mkdir(parents=True)
        (out / "ckpt.pt").write_bytes(f"sft {out}".encode())
        return {}

    def train_rl(self, c: dict[str, Any]) -> dict[str, Any]:
        self.rl.append(c)
        out = Path(c["out_dir"])
        self.order.append(out.name)
        ps = self.plan.get(c["seed"], []) if c["max_steps"] else []
        one(out, self.data, ps, sha(Path(c["init"])), c)
        (out / f"ckpt-{c['max_steps']}.pt").write_bytes(f"policy {out}".encode())
        return {}

    def solved(
        self, root: Path, bucket: str, init: str, out: Path, seeds: Sequence[int]
    ) -> dict[str, Any] | None:
        self.keys.append((root, bucket, init, out, list(seeds)))
        self.order.append(out.name)
        if not any(self.plan.get(s) for s in seeds):
            return None
        x = {"bucket": bucket, "init": init, "keys": [bucket], "n": LISTED}
        out.write_bytes(json.dumps(x).encode())
        return x

    def git(self, *a: str) -> str:
        self.calls.append(a)
        if a[0] == "diff":
            return self.diffs.get(a[2], self.diff)
        return {"rev-parse": "1" * 40, "status": self.status}[a[0]]


def stood(mp: pytest.MonkeyPatch, data: Path) -> Stand:
    # ore-in-impi in n2 and n2-long, so a stood-in run of either rung discovers it
    x = Stand(data, every((proof("ore-in-impi"), 2)))
    mp.setattr(sft, "train", x.train_sft)
    mp.setattr(grpo, "train", x.train_rl)
    mp.setattr(rounds, "git", x.git)
    mp.setattr(grpo, "keys", x.solved)
    return x


def test_ft_peak_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # no usable default, none in the configs: a round without the sweep's peak refused before
    # anything is read, run or written, round 1 too, as h3 reads one config per variant
    monkeypatch.chdir(ROOT)
    for v in rounds.VARIANTS:
        assert sft.configure([f"configs/h3_{v}.py"], rounds.CONFIG)["ft_peak"] == 0.0
    x = stood(monkeypatch, tmp_path / "data")
    root = tmp_path / "h3"
    msg = "ft_peak 0.0: unset, give --ft_peak=<the peak sweep's choice>"
    for t in (1, 2):
        a = [f"--out_dir={root}", f"--data_dir={tmp_path / 'data'}", f"--t={t}", "--device=cpu"]
        with pytest.raises(ValueError, match=re.escape(msg)):
            rounds.main(a)
    assert (x.calls, x.sft, x.rl, x.keys) == ([], [], [], [])
    assert not root.exists()


def rlc(*a: str) -> dict[str, Any]:
    return sft.configure(list(a), grpo.CONFIG)


def test_round_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    plan = {0: [(ct, 1), (em, 2)], 1: [(em, 1)], 2: [(ct, 2)]}
    one_runs = write(root / "round-1", data, plan, start=sha(init))
    x = stood(monkeypatch, data)
    base = (f"--init={init}", "--device=cpu")
    card = rounds.main(argv(root, data, "accumulate", 2, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    run = rounds.main(argv(root, data, "accumulate", 2, *base))
    d = root / "round-2"
    assert json.loads((d / "round.json").read_text(encoding="utf-8")) == run
    assert isinstance(run, dict)
    over = {"data_dir": str(data), "device": "cpu"}
    want = sft.configure(["configs/sft_m.py"])
    # each seed's fine-tune from round 1's init on its own discoveries, at its seed, then its none
    # arm on training rows alone for the steps of its discoveries' rows, then its reference arm on
    # their reference proofs
    mine = {**want, "init": str(init), **over}
    assert x.sft == [
        y
        for s in range(SEEDS)
        for y in (
            {**mine, "aug_file": f"h3-2-{s}.jsonl", "seed": s, "out_dir": str(d / f"sft-{s}")},
            {
                **mine,
                "none_rows": len(read(data / f"h3-2-{s}.jsonl")),
                "seed": s,
                "out_dir": str(d / f"none-{s}"),
            },
            {
                **mine,
                "aug_file": f"h3-2-{s}-ref.jsonl",
                "seed": s,
                "out_dir": str(d / f"ref-sft-{s}"),
            },
        )
    ]
    assert all(c["none_rows"] > 0 for c in x.sft[1::3])
    # per chain rl on n2-long; after every chain, its start's baseline on n2-long at seed 0 on
    # its keys file at the file's n; then each chain's probe of its start on n2-long at its seed
    bc = rlc("configs/rl_n2_long.py", "configs/baseline.py")
    rl = rlc("configs/rl_n2_long.py")
    pc = rlc("configs/rl_n2_long.py", "configs/baseline.py", f"--p_samples={rounds.p_next}")
    start = [str(d / f"sft-{s}" / "ckpt.pt") for s in range(SEEDS)]
    kf = [d / f"keys-n2-long-{s}.json" for s in range(SEEDS)]
    listed = {"seed": 0, "p_samples": LISTED}
    ss = range(SEEDS)
    assert x.rl == [
        *({**rl, "init": start[s], "seed": s, "out_dir": str(d / f"rl-{s}"), **over} for s in ss),
        *(
            {**bc, "init": start[s], **listed, "eval_keys": str(kf[s]), **over}
            | {"out_dir": str(d / f"base-n2-long-{s}")}
            for s in ss
        ),
        *(
            {**pc, "init": start[s], "seed": s, "out_dir": str(d / f"probe-n2-long-{s}")} | over
            for s in ss
        ),
    ]
    assert x.keys == [(d, "n2-long", start[s], kf[s], [s]) for s in range(SEEDS)]
    assert run["t"] == 2
    assert run["variant"] == "shared"
    assert run["commit"] == "1" * 40
    assert run["clean"] is True
    assert run["changed"] == ["docs/data.md"]
    assert ("diff", "--name-only", "0" * 40, "HEAD") in x.calls
    assert run["init"] == {"path": str(init), "sha256": sha(init)}
    for s, ch in enumerate(run["chains"]):
        f, p = data / f"h3-2-{s}.jsonl", one_runs[s]
        # its rows' keys in order, each the proof its bucket file holds
        g = data / rounds.referred("accumulate", 2, s)
        by = {r["key"]: r for r in read(data / "n2.jsonl")}
        refs = [augment.entry(by[r["key"]], by[r["key"]]["proof"]) for r in read(f)]
        assert read(g) == refs
        assert ch == {
            "seed": s,
            "read": [
                {
                    "round": 1,
                    "path": str(p),
                    "run": sha(p / "run.json"),
                    "proofs": sha(p / "proofs.jsonl"),
                }
            ],
            "data": {"path": str(f), "rows": len(read(f)), "sha256": sha(f), **counted(f)},
            "sft": str(d / f"sft-{s}"),
            "none": str(d / f"none-{s}"),
            # no fixed-size fine-tune before round 3
            **dict.fromkeys(("k0", "fixed", "fixed_sft")),
            "ref": {"path": str(g), "rows": len(read(g)), "sha256": sha(g), **counted(g)},
            "ref_sft": str(d / f"ref-sft-{s}"),
            "start": {"path": start[s], "sha256": sha(Path(start[s]))},
            "base": str(d / f"base-n2-long-{s}"),
            "rl": str(d / f"rl-{s}"),
            "probe": str(d / f"probe-n2-long-{s}"),
        }
    assert len({ch["start"]["sha256"] for ch in run["chains"]}) == SEEDS
    assert run["finished"] is True
    # round 1: no fine-tuning, rl from init, one baseline of the one start after every chain, no
    # probe
    x.sft.clear()
    x.rl.clear()
    x.keys.clear()
    first = rounds.main(argv(tmp_path / "fresh", data, "replace", 1, *base))
    assert isinstance(first, dict)
    assert x.sft == []
    assert [Path(c["out_dir"]).name for c in x.rl] == ["rl-0", "rl-1", "rl-2", "base-n2-0"]
    assert [c["init"] for c in x.rl] == [str(init)] * (SEEDS + 1)
    assert [ch["probe"] for ch in first["chains"]] == [None] * SEEDS
    f1 = tmp_path / "fresh" / "round-1"
    b1 = f1 / "base-n2-0"
    assert (x.rl[3]["max_steps"], x.rl[3]["seed"]) == (0, 0)
    assert x.rl[3]["eval_keys"] == str(f1 / "keys-n2-0.json")
    assert x.keys == [(f1, "n2", str(init), f1 / "keys-n2-0.json", list(range(SEEDS)))]
    for ch in first["chains"]:
        assert (ch["data"], ch["read"], ch["sft"], ch["none"]) == (None, [], None, None)
        assert ch["base"] == str(b1)
        assert ch["start"] == {"path": str(init), "sha256": sha(init)}
    assert first["changed"] == []
    # round 2 is shared
    with pytest.raises(ValueError, match=re.escape("round.json exists")):
        rounds.main(argv(root, data, "replace", 2, *base))
    # replace at 3 reads each seed's round 2 alone
    card = rounds.main(argv(root, data, "replace", 3, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(md.read_text(encoding="utf-8") + card, encoding="utf-8")
    x.rl.clear()
    three = rounds.main(argv(root, data, "replace", 3, *base))
    assert isinstance(three, dict)
    assert three["variant"] == "replace"
    for s, ch in enumerate(three["chains"]):
        p = d / f"rl-{s}"
        h = {"run": sha(p / "run.json"), "proofs": sha(p / "proofs.jsonl")}
        assert ch["read"] == [{"round": 2, "path": str(p), **h}]
        rows = read(data / f"h3-replace-3-{s}.jsonl")
        assert {(r["round"], r["seed"]) for r in rows} == {(2, s)}
    assert (root / "replace-3" / "round.json").exists()
    assert x.rl[0]["init"] == str(root / "replace-3" / "sft-0" / "ckpt.pt")


def test_fixed_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # from round 3 each seed also fine-tunes on a uniform sample of k0 of its rows, k0 its round 2
    # rows, by its seed and the round, beside a none arm for k0's steps; none below k0
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    write(root / "round-1", data, {0: [(ct, 1), (em, 2)], 1: [(em, 1)], 2: [(ct, 2)]}, sha(init))
    x = stood(monkeypatch, data)
    base = (f"--init={init}", "--device=cpu")
    card = rounds.main(argv(root, data, "accumulate", 2, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    two = rounds.main(argv(root, data, "accumulate", 2, *base))
    assert isinstance(two, dict)
    k0 = [ch["data"]["rows"] for ch in two["chains"]]
    assert k0 == [2, 1, 1]
    for v in rounds.VARIANTS:
        a = argv(root, data, v, 3, *base)
        card = rounds.main([*a, "--collect=True"])
        assert isinstance(card, str)
        md.write_text(md.read_text(encoding="utf-8") + card, encoding="utf-8")
        c = config(root, data, v, 3, *base)
        for k in range(SEEDS):
            rows = read(data / rounds.seeded(v, 3, k))
            f = data / rounds.sampled(v, 3, k)
            g = data / rounds.referred(v, 3, k)
            if len(rows) < k0[k]:
                # replace-3's seed 0 has one row: no sample, no reference, its card lines say so
                assert (v, k, f.exists(), g.exists()) == ("replace", 0, False, False)
                assert f"| {f.name} | 0 | not written |\n| {g.name} | 0 | not written |\n" in card
                continue
            got = read(f)
            assert len(got) == k0[k]
            # a subset in its order, the one its seed and round draw
            assert [r for r in rows if r in got] == got
            assert got == rounds.fixed(c, k, rows)[1]
            assert f"| {f.name} | {k0[k]} | `{sha(f)}` |\n" in card
            assert f"| {g.name} | {k0[k]} | `{sha(g)}` |\n" in card
        x.sft.clear()
        run = rounds.main(a)
        assert isinstance(run, dict)
        d = rounds.where(root, v, 3)
        for k, ch in enumerate(run["chains"]):
            f = data / rounds.sampled(v, 3, k)
            assert ch["k0"] == k0[k]
            g = data / rounds.referred(v, 3, k)
            if not f.exists():
                assert not g.exists()
                assert [ch[n] for n in ("fixed", "fixed_sft", "ref", "ref_sft")] == [None] * 4
                continue
            assert ch["fixed"] == {"path": str(f), "rows": k0[k], "sha256": sha(f), **counted(f)}
            # the sample's keys in order, each the proof its bucket file holds
            by = {r["key"]: r for b in ("n2", "n2-long") for r in read(data / f"{b}.jsonl")}
            assert [r["key"] for r in read(g)] == [r["key"] for r in read(f)]
            assert [r["text"] for r in read(g)] == [by[r["key"]]["proof"] for r in read(f)]
            assert ch["ref"] == {"path": str(g), "rows": k0[k], "sha256": sha(g), **counted(g)}
            assert (ch["fixed_sft"], ch["ref_sft"]) == (
                str(d / f"fixed-sft-{k}"),
                str(d / f"ref-sft-{k}"),
            )
        # per seed its fine-tune, its none arm, then its fixed-size fine-tune and reference arm
        mine = sft.configure(["configs/sft_m.py"])
        mine |= {"init": str(init), "data_dir": str(data), "device": "cpu"}
        want: list[dict[str, Any]] = []
        for k, ch in enumerate(run["chains"]):
            s = {**mine, "seed": k}
            want += [
                {**s, "aug_file": rounds.seeded(v, 3, k), "out_dir": ch["sft"]},
                {**s, "none_rows": ch["data"]["rows"], "out_dir": ch["none"]},
            ]
            if ch["fixed"]:
                want += [
                    {**s, "aug_file": rounds.sampled(v, 3, k), "out_dir": ch["fixed_sft"]},
                    {**s, "aug_file": rounds.referred(v, 3, k), "out_dir": ch["ref_sft"]},
                ]
        assert x.sft == want
    # a sample other than the draw, or one where none is drawn, refused before anything runs
    for v in rounds.VARIANTS:
        shutil.rmtree(rounds.where(root, v, 3))
    x.sft.clear()
    f = data / rounds.sampled("accumulate", 3, 0)
    raw = f.read_bytes()
    f.write_bytes(raw + b"\n")
    msg = f"{f}: not the sample, run with --collect=True"
    with pytest.raises(ValueError, match=re.escape(msg)):
        rounds.main(argv(root, data, "accumulate", 3, *base))
    f.write_bytes(raw)
    # a reference other than the sample's, or one where no sample is drawn
    f = data / rounds.referred("accumulate", 3, 1)
    raw = f.read_bytes()
    f.write_bytes(raw + b"\n")
    msg = f"{f}: not the reference, run with --collect=True"
    with pytest.raises(ValueError, match=re.escape(msg)):
        rounds.main(argv(root, data, "accumulate", 3, *base))
    f.write_bytes(raw)
    g = data / rounds.referred("replace", 3, 0)
    g.write_bytes(b"")
    with pytest.raises(ValueError, match=re.escape(f"{g}: exists, the reference has no rows")):
        rounds.main(argv(root, data, "replace", 3, *base))
    g.unlink()
    g = data / rounds.sampled("replace", 3, 0)
    g.write_bytes(b"")
    with pytest.raises(ValueError, match=re.escape(f"{g}: exists, the sample has no rows")):
        rounds.main(argv(root, data, "replace", 3, *base))
    with pytest.raises(ValueError, match=re.escape(f"{g}: exists, the collection has no rows")):
        rounds.main(argv(root, data, "replace", 3, *base, "--collect=True"))
    assert x.sft == []
    assert not any(rounds.where(root, v, 3).exists() for v in rounds.VARIANTS)


def test_seed_without_discoveries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    ct, em, ore = proof("contraposition"), proof("excluded-middle-deep"), proof("ore-in-impi")
    # seed 1 discovers nothing in round 1, nor in round 2
    write(root / "round-1", data, {0: [(ct, 1)], 2: [(em, 1)]}, start=sha(init))
    x = stood(monkeypatch, data)
    x.plan = {0: [(ore, 2)], 2: [(ore, 2)]}
    base = (f"--init={init}", "--device=cpu")
    a = argv(root, data, "replace", 2, *base)
    card = rounds.main([*a, "--collect=True"])
    assert isinstance(card, str)
    # its card, no file
    assert "### h3 h3-2-1\n" in card
    assert "| h3-2-1.jsonl | 0 | not written |\n" in card
    assert "| h3-2-1-ref.jsonl | 0 | not written |\n" in card
    got = sorted(p.name for p in data.glob("h3-*"))
    assert got == ["h3-2-0-ref.jsonl", "h3-2-0.jsonl", "h3-2-2-ref.jsonl", "h3-2-2.jsonl"]
    md.write_text(card, encoding="utf-8")
    # a file for it refused, by the collect step and by the round
    f = data / "h3-2-1.jsonl"
    f.write_bytes(b"")
    for over in (["--collect=True"], []):
        with pytest.raises(ValueError, match=re.escape(f"{f}: exists, the collection has no rows")):
            rounds.main([*a, *over])
    assert not (root / "round-2").exists()
    assert (x.sft, x.rl) == ([], [])
    f.unlink()
    for t in (2, 3):
        if t == 3:
            card = rounds.main(argv(root, data, "replace", 3, *base, "--collect=True"))
            assert isinstance(card, str)
            assert "| h3-replace-3-1.jsonl | 0 | not written |\n" in card
            assert not (data / "h3-replace-3-1.jsonl").exists()
            md.write_text(md.read_text(encoding="utf-8") + card, encoding="utf-8")
        x.sft.clear()
        x.rl.clear()
        run = rounds.main(argv(root, data, "replace", t, *base))
        assert isinstance(run, dict)
        assert run["finished"] is True
        d = rounds.where(root, "replace", t)
        # the other chains fine-tuned, each beside its none arm and in round 2 its reference arm,
        # this one not; in round 3 their fixed-size fine-tunes and reference arms, at k0 1 of their
        # 1 row
        assert [c["seed"] for c in x.sft] == ([0] * 3 + [2] * 3 if t == 2 else [0] * 4 + [2] * 4)
        if t == 3:
            assert [ch["k0"] for ch in run["chains"]] == [1, 0, 1]
            assert run["chains"][1]["fixed"] is None
        ch = run["chains"][1]
        assert (ch["data"], ch["sft"], ch["none"]) == (rounds.NONE, None, None)
        assert [z["round"] for z in ch["read"]] == [t - 1]
        assert ch["start"] == {"path": str(init), "sha256": sha(init)}
        # its rl from the init on the rung, as in round 1, and its probe of the init, its start;
        # solving none, its start no baseline
        b = rounds.RUNGS[t - 1][0]
        mine = [c for c in x.rl if c["seed"] == 1]
        assert [(Path(c["out_dir"]).name, c["init"]) for c in mine] == [
            ("rl-1", str(init)),
            (f"probe-{b}-1", str(init)),
        ]
        assert ch["base"] is None
        assert (d / f"keys-{b}-1.json", [1]) in [(f, ks) for _, _, _, f, ks in x.keys]
        assert not (d / f"keys-{b}-1.json").exists()
        assert ch["probe"] == str(d / f"probe-{b}-1")
        assert run["chains"][0]["start"]["path"] == str(d / "sft-0" / "ckpt.pt")


def test_zero_rows_share_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    # seeds 1 and 2 discover nothing in round 1
    write(root / "round-1", data, {0: [(proof("contraposition"), 1)]}, start=sha(init))
    x = stood(monkeypatch, data)
    base = (f"--init={init}", "--device=cpu")
    card = rounds.main(argv(root, data, "accumulate", 2, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    run = rounds.main(argv(root, data, "accumulate", 2, *base))
    assert isinstance(run, dict)
    d = root / "round-2"
    # seed 0's own start, and the init sampled once, at seed 0 under seed 1's name, for both
    # chains from it, on the keys of both
    bases = [c for c in x.rl if Path(c["out_dir"]).name.startswith("base-")]
    assert [(Path(c["out_dir"]).name, c["init"], c["seed"]) for c in bases] == [
        ("base-n2-long-0", str(d / "sft-0" / "ckpt.pt"), 0),
        ("base-n2-long-1", str(init), 0),
    ]
    assert [(f.name, ks) for _, _, _, f, ks in x.keys] == [
        ("keys-n2-long-0.json", [0]),
        ("keys-n2-long-1.json", [1, 2]),
    ]
    assert [ch["base"] for ch in run["chains"]] == [
        str(d / "base-n2-long-0"),
        str(d / "base-n2-long-1"),
        str(d / "base-n2-long-1"),
    ]
    assert [ch["start"]["sha256"] for ch in run["chains"][1:]] == [sha(init)] * 2
    # each chain its own rl run and probe of its start, at its seed, two of the one init
    rls = [c for c in x.rl if not Path(c["out_dir"]).name.startswith("base-")]
    assert [Path(c["out_dir"]).name for c in rls] == [
        f"{n}-{s}" for n in ("rl", "probe-n2-long") for s in range(SEEDS)
    ]
    assert [(c["init"], c["seed"]) for c in rls[SEEDS:]] == [
        (str(d / "sft-0" / "ckpt.pt"), 0),
        (str(init), 1),
        (str(init), 2),
    ]


def test_baseline_after_rl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # every chain's rl first, then per start its keys file and its one baseline at seed 0 on it,
    # then the probes, so no baseline is drawn before rl results nor a keys file reads a probe
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    # seeds 1 and 2 discover nothing in round 1, so start from the init in round 2
    write(root / "round-1", data, {0: [(proof("contraposition"), 1)]}, start=sha(init))
    x = stood(monkeypatch, data)
    base = (f"--init={init}", "--device=cpu")
    card = rounds.main(argv(root, data, "accumulate", 2, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    run = rounds.main(argv(root, data, "accumulate", 2, *base))
    assert isinstance(run, dict)
    d = root / "round-2"
    assert x.order == [
        "rl-0",
        "rl-1",
        "rl-2",
        "keys-n2-long-0.json",
        "base-n2-long-0",
        "keys-n2-long-1.json",
        "base-n2-long-1",
        "probe-n2-long-0",
        "probe-n2-long-1",
        "probe-n2-long-2",
    ]
    # each start's seeds, its init path as its chains' rl runs were given it
    sft0 = str(d / "sft-0" / "ckpt.pt")
    assert x.keys == [
        (d, "n2-long", sft0, d / "keys-n2-long-0.json", [0]),
        (d, "n2-long", str(init), d / "keys-n2-long-1.json", [1, 2]),
    ]
    bases = [c for c in x.rl if Path(c["out_dir"]).name.startswith("base-")]
    assert [(c["init"], c["seed"], c["eval_keys"], c["p_samples"]) for c in bases] == [
        (sft0, 0, str(d / "keys-n2-long-0.json"), LISTED),
        (str(init), 0, str(d / "keys-n2-long-1.json"), LISTED),
    ]
    assert [c["init"] for c in x.rl if c["max_steps"] > 0] == [sft0, str(init), str(init)]
    want = [str(d / "base-n2-long-0"), *[str(d / "base-n2-long-1")] * 2]
    assert [ch["base"] for ch in rounds.state(d)["chains"]] == want


def test_no_solved_no_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # a start whose chains solve nothing: no baseline, no keys file, base none in the round file;
    # another start's chains solving, its baseline run
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    x = stood(monkeypatch, data)
    x.plan = {}
    base = (f"--init={init}", "--device=cpu")
    run = rounds.main(argv(tmp_path / "none", data, "accumulate", 1, *base))
    assert isinstance(run, dict)
    d = tmp_path / "none" / "round-1"
    assert x.keys == [(d, "n2", str(init), d / "keys-n2-0.json", list(range(SEEDS)))]
    assert [c for c in x.rl if c["bucket"] == "n2" and c["max_steps"] == 0] == []
    assert not (d / "keys-n2-0.json").exists()
    assert not (d / "base-n2-0").exists()
    assert [ch["base"] for ch in rounds.state(d)["chains"]] == [None] * SEEDS
    assert run["finished"] is True
    # round 2: seed 0 fine-tuned and solving, seeds 1 and 2 from the init solving nothing
    root = tmp_path / "h3"
    write(root / "round-1", data, {0: [(proof("contraposition"), 1)]}, start=sha(init))
    card = rounds.main(argv(root, data, "accumulate", 2, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    x.plan = {0: [(proof("ore-in-impi"), 2)]}
    x.rl.clear()
    two = rounds.main(argv(root, data, "accumulate", 2, *base))
    assert isinstance(two, dict)
    d = root / "round-2"
    got = [ch["base"] for ch in rounds.state(d)["chains"]]
    assert got == [str(d / "base-n2-long-0"), None, None]
    assert sorted(p.name for p in d.glob("keys-*")) == ["keys-n2-long-0.json"]
    assert [Path(c["out_dir"]).name for c in x.rl if c["bucket"] == "n2-long"] == [
        "rl-0",
        "rl-1",
        "rl-2",
        "base-n2-long-0",
        *(f"probe-n2-long-{s}" for s in range(SEEDS)),
    ]


def test_dirty_refused_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    write(root / "round-1", data, every((proof("contraposition"), 1)), start=sha(init))
    x = stood(monkeypatch, data)
    base = (f"--init={init}", "--device=cpu")
    card = rounds.main(argv(root, data, "accumulate", 2, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    x.status = " M nd_sandbox/rl/grpo.py"
    for r, t in ((tmp_path / "fresh", 1), (root, 2)):
        with pytest.raises(ValueError, match=re.escape(f"round-{t}: not from a clean tree")):
            rounds.main(argv(r, data, "accumulate", t, *base))
        assert not rounds.where(r, "accumulate", t).exists()
    # the status asked before anything else, no run started
    assert x.calls == [("status", "--porcelain")] * 2
    assert (x.sft, x.rl) == ([], [])
    x.status = ""
    run = rounds.main(argv(root, data, "accumulate", 2, *base))
    assert isinstance(run, dict)
    assert run["clean"] is True


def test_rung_per_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    assert [b for b, _ in rounds.RUNGS] == ["n2", "n2-long", "n3"]
    data = home(tmp_path)
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    x = stood(monkeypatch, data)
    base = (f"--init={init}", "--device=cpu")
    for t in (1, 2, 3):
        if t > 1:
            card = rounds.main(argv(root, data, "accumulate", t, *base, "--collect=True"))
            assert isinstance(card, str)
            md.write_text(md.read_text(encoding="utf-8") + card, encoding="utf-8")
        x.rl.clear()
        run = rounds.main(argv(root, data, "accumulate", t, *base))
        assert isinstance(run, dict)
        d = rounds.where(root, "accumulate", t)
        b, cf = rounds.RUNGS[t - 1]
        # rung t's config but for start, seed, output and data
        rl = [c for c in x.rl if c["max_steps"] > 0]
        free = ("init", "seed", "out_dir", "data_dir", "device")
        assert [{a: y for a, y in c.items() if a not in free} for c in rl] == [
            {a: y for a, y in rlc(cf).items() if a not in free}
        ] * SEEDS
        assert [c["bucket"] for c in rl] == [b] * SEEDS
        bases = [c for c in x.rl if Path(c["out_dir"]).name.startswith("base-")]
        assert {c["bucket"] for c in bases} == {b}
        # from round 2 each chain's start probed on the round's rung, the last round's too, of
        # the rung's config and the baseline's settings at p_next
        probes = [c for c in x.rl if Path(c["out_dir"]).name.startswith("probe-")]
        pc = rlc(cf, rounds.baseline, f"--p_samples={rounds.p_next}")
        free = ("init", "seed", "out_dir", "data_dir", "device")
        assert [{a: y for a, y in c.items() if a not in free} for c in probes] == [
            {a: y for a, y in pc.items() if a not in free}
        ] * (SEEDS if t >= 2 else 0)
        assert [c["init"] for c in probes] == [ch["start"]["path"] for ch in run["chains"]][
            : len(probes)
        ]
        assert [ch["probe"] for ch in run["chains"]] == [
            str(d / f"probe-{b}-{s}") if t >= 2 else None for s in range(SEEDS)
        ]
    for over in (["--collect=True"], []):
        with pytest.raises(ValueError, match=re.escape("round 4, the ladder has 3 rungs")):
            rounds.main(argv(root, data, "accumulate", 4, *base, *over))
    assert not rounds.where(root, "accumulate", 4).exists()
    assert not list(data.glob("h3-accumulate-4-*"))


def test_init_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    root = tmp_path / "h3"
    init, other = tmp_path / "init.pt", tmp_path / "other.pt"
    init.write_bytes(b"init")
    other.write_bytes(b"other")
    write(root / "round-1", data, every((proof("contraposition"), 1)), start=sha(init))
    md = tmp_path / "data.md"
    monkeypatch.setattr(sft, "CARD", md)
    x = stood(monkeypatch, data)
    a = argv(root, data, "accumulate", 2, "--device=cpu")
    card = rounds.main([*a, f"--init={other}", "--collect=True"])
    assert isinstance(card, str)
    md.write_text(card, encoding="utf-8")
    msg = f"init sha256 {sha(other)}, round 1's {sha(init)}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        rounds.main([*a, f"--init={other}"])
    assert not (root / "round-2").exists()
    assert (x.sft, x.rl) == ([], [])
    run = rounds.main([*a, f"--init={init}"])
    assert isinstance(run, dict)
    assert [c["init"] for c in x.sft] == [str(init)] * 3 * SEEDS


def test_diff_against_last_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    data = home(tmp_path)
    root = tmp_path / "h3"
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    one_, two = "a" * 40, "b" * 40
    write(root / "round-1", data, every((ct, 1)), start=sha(init), commit=one_)
    write(root / "round-2", data, every((em, 1)), start=sha(init), commit=two)
    md = tmp_path / "data.md"
    monkeypatch.setattr(sft, "CARD", md)
    x = stood(monkeypatch, data)
    cards = ""
    for v in rounds.VARIANTS:
        card = rounds.main(argv(root, data, v, 3, f"--init={init}", "--collect=True"))
        assert isinstance(card, str)
        cards += card
    md.write_text(cards, encoding="utf-8")
    # the driver changed since round 1, round 2 run after it
    x.diffs = {one_: "docs/data.md\nnd_sandbox/rl/grpo.py", two: "docs/data.md"}
    run = rounds.main(argv(root, data, "accumulate", 3, f"--init={init}", "--device=cpu"))
    assert isinstance(run, dict)
    assert run["changed"] == ["docs/data.md"]
    assert [c for c in x.calls if c[0] == "diff"] == [("diff", "--name-only", two, "HEAD")]
    # the driver changed since round 2
    x.diffs = {one_: "docs/data.md", two: "docs/data.md\nnd_sandbox/rl/grpo.py"}
    x.rl.clear()
    msg = f"changed since round 2 at {two}: nd_sandbox/rl/grpo.py"
    with pytest.raises(ValueError, match=re.escape(msg)):
        rounds.main(argv(root, data, "replace", 3, f"--init={init}", "--device=cpu"))
    assert not (root / "replace-3").exists()
    assert x.rl == []


def test_round_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    cases = ("missing", "other", "uncarded", "diff", "unfinished")
    for i, case in enumerate(cases):
        data = home(tmp_path / str(i))
        root = tmp_path / str(i) / "h3"
        plan = {0: [(ct, 1), (em, 2)], 1: [(em, 1)], 2: [(ct, 2)]}
        write(root / "round-1", data, plan, start=sha(init))
        md = tmp_path / str(i) / "data.md"
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sft, "CARD", md)
            x = stood(mp, data)
            a = argv(root, data, "accumulate", 2, f"--init={init}", "--device=cpu")
            md.write_text("", encoding="utf-8")
            if case != "missing":
                card = rounds.main([*a, "--collect=True"])
                assert isinstance(card, str)
                if case != "uncarded":
                    md.write_text(card, encoding="utf-8")
            f = data / "h3-2-0.jsonl"
            if case == "other":
                f.write_bytes(f.read_bytes() + f.read_bytes())
            if case == "diff":
                x.diff = "docs/data.md\nnd_sandbox/rl/grpo.py"
            if case == "unfinished":
                edit(root / "round-1" / "round.json", lambda r: r.update(finished=False))
            msg = {
                "missing": "h3-2-0.jsonl: not the collection, run with --collect=True",
                "other": "h3-2-0.jsonl: not the collection, run with --collect=True",
                "uncarded": "not in the card",
                "diff": "changed since round 1 at " + "0" * 40 + ": nd_sandbox/rl/grpo.py",
                "unfinished": "round 1 unfinished",
            }[case]
            err = RuntimeError if case == "uncarded" else ValueError
            with pytest.raises(err, match=re.escape(msg)):
                rounds.main(a)
            assert not (root / "round-2").exists()
            assert (x.sft, x.rl) == ([], [])


def bucket(data: Path, mp: pytest.MonkeyPatch) -> tuple[Path, Path]:
    # each bucket file twelve corpus theorems, every other one rl-test; the rest train; carded
    rs: dict[str, dict[str, Any]] = {}
    for p in sorted(CORPUS.glob("*.txt")):
        t = proof(p.stem)
        rs.setdefault(row(t)["key"], {**row(t), "text": t})
    rows = list(rs.values())
    split = ["rl-test" if i % 2 else "rl-train" for i in range(12)]
    held = [{**row(r["text"]), "split": s} for r, s in zip(rows, split, strict=False)]
    for name in BUCKETS:
        lines(data / f"{name}.jsonl", [{**r, "bucket": name} for r in held])
    tr = [r for r, h in zip(rows, held, strict=False) if h["split"] == "rl-train"] + rows[12:]
    idx = Index([seq(h) for h in held if h["split"] == "rl-test"])
    tr = [r for r in tr if not idx.hit(*seq(r))]
    lines(data / "train.jsonl", tr)
    lines(data / "val.jsonl", tr)
    md = data / "data.md"
    fs = sorted(data.glob("*.jsonl"))
    md.write_text("".join(f"| {p.name} | {len(read(p))} | `{sha(p)}` |\n" for p in fs), "utf-8")
    mp.setattr(sft, "CARD", md)
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=64)).eval()
    ck = data.parent / "init.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)
    rc = data.parent / "rl.py"
    rc.write_text(
        'bucket = "n2"\nn_prompts = 4\ngroup = 4\nmax_new = 64\nmax_steps = 3\n'
        "eval_interval = 1\neval_take = 4\np_samples = 8\neval_chunk = 3\nrho = 0.5\n"
        "mix_size = 8\n",
        encoding="utf-8",
    )
    return ck, rc


def test_round_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data = tmp_path / "data"
    data.mkdir()
    ck, rc = bucket(data, monkeypatch)
    nx = tmp_path / "n3.py"
    # the fixture's mix file, read though never drawn from
    nx.write_text('bucket = "n3"\neval_take = 4\nmix_size = 8\n', encoding="utf-8")
    # the fixture ladder: rung 1 n2, rung 2 n3
    monkeypatch.setattr(rounds, "RUNGS", (("n2", str(rc)), ("n3", str(nx))))
    # the baseline's settings at the fixture rung's budget of 3 steps of 4 prompts in groups of 4
    bl = tmp_path / "baseline.py"
    bl.write_text('max_steps = 0\neval_split = "rl-test"\np_samples = 48\n', encoding="utf-8")
    prompts: list[Row] = []
    real = grpo.Mixture.draw

    def draw(self: grpo.Mixture, n: int) -> list[Row]:
        out = real(self, n)
        prompts.extend(out)
        return out

    monkeypatch.setattr(grpo.Mixture, "draw", draw)
    # the driver's tree and its runs' clean, so the round runs on a working copy with edits
    gt = rounds.git
    monkeypatch.setattr(rounds, "git", lambda *a: "" if a[0] == "status" else gt(*a))
    monkeypatch.setattr(grpo, "git", lambda *a: "" if a[0] == "status" else gt(*a))
    # p at the fixture's samples, so its rl runs' solved are listed; every rl-test theorem solved,
    # so the start's baseline runs on them
    monkeypatch.setattr(grpo, "P_SAMPLES", 8)
    monkeypatch.setattr(grpo, "SOLVED", 0.0)
    root = tmp_path / "h3"
    run = rounds.main(
        [
            f"--out_dir={root}",
            "--t=1",
            f"--ft_peak={PEAK}",
            f"--data_dir={data}",
            f"--init={ck}",
            f"--baseline={bl}",
            "--p_next=4",
            "--device=cpu",
        ]
    )
    assert isinstance(run, dict)
    d = root / "round-1"
    assert run["finished"] is True
    assert [ch["rl"] for ch in run["chains"]] == [str(d / f"rl-{s}") for s in range(SEEDS)]
    # no probe before round 2
    assert [ch["probe"] for ch in run["chains"]] == [None] * SEEDS
    assert not list(d.glob("probe-*"))
    for ch in run["chains"]:
        assert ch["start"] == {"path": str(ck), "sha256": sha(ck)}
    # after rl, the start itself on the n2 rl-test theorems some chain solves at its last eval,
    # at seed 0 and the keys file's n, at least the budget's samples each
    want = figures.union(figures.load(d)[0], "n2", str(ck))[1]
    assert want
    kf = d / "keys-n2-0.json"
    assert [ch["base"] for ch in run["chains"]] == [str(d / "base-n2-0")] * SEEDS
    keys = json.loads(kf.read_bytes())
    assert keys["keys"] == want
    b = augment.run(d / "base-n2-0")
    assert (b["init"]["sha256"], b["config"]["bucket"], b["B"]) == (sha(ck), "n2", 0)
    assert (b["seed"], b["eval_keys"]["path"]) == (0, str(kf))
    assert [e["step"] for e in b["evals"]] == [0]
    ts = b["evals"][0]["theorem"]
    assert sorted(ts) == want
    assert {(v["split"], v["n"]) for v in ts.values()} == {("rl-test", keys["n"])}
    assert keys["n"] >= max(augment.run(d / f"rl-{s}")["B"] for s in range(SEEDS))
    assert prompts
    ban = banned(data)
    assert not {key(*seq(r)) for r in prompts} & ban
    for s in range(SEEDS):
        r = augment.run(d / f"rl-{s}")
        assert r["seed"] == s
        assert r["init"]["sha256"] == sha(ck)


def test_configs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    for v in rounds.VARIANTS:
        c = sft.configure([f"configs/h3_{v}.py"], rounds.CONFIG)
        assert c["variant"] == v
        assert c["out_dir"] == "runs/h3"
        # each chain at its own seed, as the readme says
        with pytest.raises(ValueError, match="unknown config key: seed"):
            sft.configure([str(CONFIGS / f"h3_{v}.py"), "--seed=1"], rounds.CONFIG)
    assert not (CONFIGS / "h3_n2_long.py").exists()
    rls = [rlc(p) for _, p in rounds.RUNGS]
    assert [r["bucket"] for r in rls] == [b for b, _ in rounds.RUNGS]
    # every rl-test theorem of the rungs past n2, for the contract's rl-test minimum
    assert [r["eval_take"] for r in rls[1:]] == [0, 0]
    for (_, p), rl in zip(rounds.RUNGS, rls, strict=True):
        # the start's baseline: the rung's theorems, as many samples as the budget's calls
        bc = rlc(p, rounds.baseline)
        assert (bc["bucket"], bc["max_steps"], bc["eval_split"]) == (rl["bucket"], 0, "rl-test")
        assert bc["eval_take"] == rl["eval_take"]
        assert bc["p_samples"] >= SAMPLES_PER_CALL * grpo.budget(rl)
    for rl, (b, p) in zip(rls, rounds.RUNGS[1:], strict=False):
        pc = rlc(p, rounds.baseline, f"--p_samples={rounds.p_next}")
        assert (pc["bucket"], pc["max_steps"], pc["eval_split"]) == (b, 0, "rl-test")
        # enough samples on the next rung's rl-test theorems to bound p below saturation over b
        assert rounds.p_next * RL_TEST_MIN >= RULE_OF_THREE * grpo.budget(rl) / SATURATION
