"""the h3 round driver on fixture rounds: directories and files per variant, the discoveries of
earlier rounds collected as s is under the leak rule, the collect step, the runs of a round with
the trainers stood in, its refusals, and a real round 1 on cpu"""

import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch

from nd_sandbox.data import augment
from nd_sandbox.data.splits import Index, Row, seq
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
Z = "0" * 64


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


def home(root: Path) -> Path:
    # the bucket files: the corpus n2 theorems, peirce the n3 rl-test theorem, nege in rule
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
    return data


def one(out: Path, data: Path, ps: list[tuple[str, int]], start: str, c: dict[str, Any]) -> None:
    # a finished rl run over n2: its proofs by text and step, first successes from them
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
        x: {"step": i, "B": 16 * (i + 1), "tries": 4 * i, "bucket": "n2"} for x, i in first.items()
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
) -> list[Path]:
    # a round: the contract's seeds over n2, from its start checkpoint, and its round file
    ps: list[Path] = []
    for s in range(SEEDS):
        c = {"out_dir": str(d / f"rl-{s}"), "seed": s, "bucket": "n2", "max_steps": 3, "group": 4}
        one(d / f"rl-{s}", data, plan.get(s, []), start, c)
        ps.append(d / f"rl-{s}")
    r = {
        "commit": "0" * 40,
        "start": {"path": "ckpt.pt", "sha256": start},
        "rl": [str(p) for p in ps],
        "finished": finished,
    }
    (d / "round.json").write_text(json.dumps(r), encoding="utf-8")
    return ps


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
    return [f"--out_dir={root}", f"--data_dir={data}", f"--variant={v}", f"--t={t}", *over]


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
    with pytest.raises(ValueError, match="variant 'other'"):
        rounds.where(r, "other", 1)
    with pytest.raises(ValueError, match="variant 'other'"):
        rounds.earlier("other", 2)
    with pytest.raises(ValueError, match="round 0"):
        rounds.earlier("accumulate", 0)
    with pytest.raises(ValueError, match="round 0"):
        rounds.name("replace", 0)
    with pytest.raises(ValueError, match="round 0"):
        rounds.where(r, "replace", 0)


def test_discoveries_variants(tmp_path: Path):
    data = home(tmp_path)
    root = tmp_path / "h3"
    ct, em, ore = proof("contraposition"), proof("excluded-middle-deep"), proof("ore-in-impi")
    write(root / "round-1", data, {0: [(ct, 1), (em, 2)], 1: [(em, 1)]})
    # the same text again, and another text of a round-1 skeleton
    assert augment.skeleton(PAD) == augment.skeleton(ct)
    write(root / "round-2", data, {0: [(em, 1), (PAD, 2)], 2: [(ore, 2)]})
    acc = rounds.discoveries(config(root, data, "accumulate", 3))[0]
    rep = rounds.discoveries(config(root, data, "replace", 3))[0]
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
            assert accepted(r)
            assert r["key"] not in banned(data)
        assert not covered(data, rs)
    # round 2 reads round 1 alone in both
    two = [rounds.discoveries(config(root, data, v, 2)) for v in rounds.VARIANTS]
    assert two[0] == two[1]
    assert rounds.name("accumulate", 2) == rounds.name("replace", 2)
    assert [r["key"] for r in two[0][0]] == sorted([k("contraposition"), k("excluded-middle-deep")])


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
        rows, card = rounds.discoveries(config(root, data, v, 3))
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
    acc, card = rounds.discoveries(config(root, data, "accumulate", 3))
    assert [r["text"] for r in acc if r["key"] == neg] == [LEAK]
    assert re.search(r"^\| 2 \| 1 \| 2 \| 0 \| 2 \| 1 \| 0 \| 1 \|$", card, re.M)
    rep, card = rounds.discoveries(config(root, data, "replace", 3))
    # the leak rule before deduplication, so the plain proof of its skeleton stays
    assert [r["text"] for r in rep if r["key"] == neg] == [plain]
    assert re.search(r"^\| 2 \| 1 \| 2 \| 1 \| 1 \| 1 \| 0 \| 1 \|$", card, re.M)


def test_discoveries_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    plan = {0: [(ct, 1), (em, 2)], 1: [(em, 1)]}

    def unfinished(r: dict[str, Any]) -> None:
        r["finished"] = False

    def start(r: dict[str, Any]) -> None:
        r["start"]["sha256"] = "1" * 64

    def short(r: dict[str, Any]) -> None:
        r["rl"] = r["rl"][:2]

    def dirty(r: dict[str, Any]) -> None:
        r["clean"] = False

    cases: list[tuple[Any, str, Any]] = [
        (ValueError, "round 1 unfinished", lambda d: edit(d / "round.json", unfinished)),
        (ValueError, f"init sha256 {Z}, round 1 started from {'1' * 64}", None),
        (ValueError, "not run on a clean tree", lambda d: edit(d / "rl-1" / "run.json", dirty)),
        (
            ValueError,
            "seeds [0, 1], the contract's 0 to 2",
            lambda d: edit(d / "round.json", short),
        ),
        (
            RuntimeError,
            "not an rl-train theorem",
            lambda d: add(d / "rl-0", k("reit-nested"), REIT, 1),
        ),
        (RuntimeError, "accepted and invalid: " + UNSOUND, None),
        (ValueError, "round 2: no discoveries", None),
    ]
    for i, (err, msg, f) in enumerate(cases):
        data = home(tmp_path / str(i))
        root = tmp_path / str(i) / "h3"
        d = root / "round-1"
        write(d, data, {} if "no discoveries" in msg else plan)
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
        assert not (data / "h3-2.jsonl").exists()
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
    f = data / "h3-accumulate-3.jsonl"
    rows = rounds.discoveries(config(root, data, "accumulate", 3))[0]
    assert f.read_bytes() == augment.lines(rows)
    assert card.startswith("### h3 h3-accumulate-3\n")
    md = tmp_path / "card.md"
    md.write_text(card, encoding="utf-8")
    assert sft.card(md) == {(f.name, len(rows)): sha(f)}
    assert not rounds.where(root, "accumulate", 3).exists()
    assert sorted(p.name for p in data.glob("h3-*")) == [f.name]
    raw = f.read_bytes()
    assert rounds.main(a) == card
    assert f.read_bytes() == raw
    f.write_bytes(raw + raw)
    with pytest.raises(ValueError, match="exists with other bytes"):
        rounds.main(a)
    assert f.read_bytes() == raw + raw
    with pytest.raises(ValueError, match="round 1 has no discoveries"):
        rounds.main(argv(root, data, "accumulate", 1, "--collect=True"))


class Stand:
    """the trainers stood in: each config recorded, a run directory written, round 2's runs with
    proofs"""

    def __init__(self, data: Path, plan: dict[int, list[tuple[str, int]]]) -> None:
        self.data, self.plan = data, plan
        self.sft: list[dict[str, Any]] = []
        self.rl: list[dict[str, Any]] = []
        self.diff = "docs/data.md"
        self.calls: list[tuple[str, ...]] = []

    def train_sft(self, c: dict[str, Any]) -> dict[str, Any]:
        self.sft.append(c)
        out = Path(c["out_dir"])
        out.mkdir(parents=True)
        (out / "ckpt.pt").write_bytes(f"sft {out}".encode())
        return {}

    def train_rl(self, c: dict[str, Any]) -> dict[str, Any]:
        self.rl.append(c)
        out = Path(c["out_dir"])
        ps = self.plan.get(c["seed"], []) if c["max_steps"] else []
        one(out, self.data, ps, sha(Path(c["init"])), c)
        (out / f"ckpt-{c['max_steps']}.pt").write_bytes(f"policy {out}".encode())
        return {}

    def git(self, *a: str) -> str:
        self.calls.append(a)
        return {"rev-parse": "1" * 40, "status": "", "diff": self.diff}[a[0]]


def stood(mp: pytest.MonkeyPatch, data: Path) -> Stand:
    x = Stand(data, {0: [(proof("ore-in-impi"), 2)]})
    mp.setattr(sft, "train", x.train_sft)
    mp.setattr(grpo, "train", x.train_rl)
    mp.setattr(rounds, "git", x.git)
    return x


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
    one_runs = write(root / "round-1", data, {0: [(ct, 1), (em, 2)], 1: [(em, 1)]})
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
    assert x.sft == [
        {**want, "init": str(init), "aug_file": "h3-2.jsonl", "out_dir": str(d / "sft"), **over}
    ]
    start = d / "sft" / "ckpt.pt"
    # the start's baseline on n2 first
    bc = sft.configure(["configs/rl_n2.py", "configs/baseline.py"], grpo.CONFIG)
    assert x.rl[0] == {**bc, "init": str(start), "seed": 0, "out_dir": str(d / "base-n2"), **over}
    rl = sft.configure(["configs/rl_n2.py"], grpo.CONFIG)
    assert x.rl[1:4] == [
        {**rl, "init": str(start), "seed": s, "out_dir": str(d / f"rl-{s}"), **over}
        for s in range(SEEDS)
    ]
    probes = x.rl[4:]
    assert [(c["bucket"], c["seed"]) for c in probes] == [
        (b, s) for s in range(SEEDS) for b in ("n3", "n2-long")
    ]
    for c in probes:
        assert c["max_steps"] == 0
        assert c["eval_split"] == "rl-test"
        assert c["p_samples"] == rounds.p_next
        assert c["init"] == str(d / f"rl-{c['seed']}" / f"ckpt-{rl['max_steps']}.pt")
        assert c["out_dir"] == str(d / f"next-{c['bucket']}-{c['seed']}")
        assert c["device"] == "cpu"
    f = data / "h3-2.jsonl"
    assert run["t"] == 2
    assert run["variant"] == "shared"
    assert run["commit"] == "1" * 40
    assert run["clean"] is True
    assert run["changed"] == ["docs/data.md"]
    assert ("diff", "--name-only", "0" * 40, "HEAD") in x.calls
    assert run["read"] == [
        {"round": 1, "path": str(p), "run": sha(p / "run.json"), "proofs": sha(p / "proofs.jsonl")}
        for p in one_runs
    ]
    assert run["data"] == {"path": str(f), "rows": len(read(f)), "sha256": sha(f)}
    assert run["init"] == {"path": str(init), "sha256": sha(init)}
    assert run["sft"] == str(d / "sft")
    assert run["start"] == {"path": str(start), "sha256": sha(start)}
    assert run["base"] == str(d / "base-n2")
    assert run["rl"] == [str(d / f"rl-{s}") for s in range(SEEDS)]
    assert run["next"] == [str(c["out_dir"]) for c in probes]
    assert run["finished"] is True
    # round 1: no fine-tuning, rl from init
    x.sft.clear()
    x.rl.clear()
    first = rounds.main(argv(tmp_path / "fresh", data, "replace", 1, *base))
    assert isinstance(first, dict)
    assert x.sft == []
    assert [c["init"] for c in x.rl[:4]] == [str(init)] * 4
    b1 = tmp_path / "fresh" / "round-1" / "base-n2"
    assert (x.rl[0]["max_steps"], first["base"]) == (0, str(b1))
    assert (first["data"], first["read"], first["changed"], first["sft"]) == (None, [], [], None)
    assert first["start"] == {"path": str(init), "sha256": sha(init)}
    # round 2 is shared
    with pytest.raises(ValueError, match=re.escape("round.json exists")):
        rounds.main(argv(root, data, "replace", 2, *base))
    # replace at 3 reads round 2 alone
    card = rounds.main(argv(root, data, "replace", 3, *base, "--collect=True"))
    assert isinstance(card, str)
    md.write_text(md.read_text(encoding="utf-8") + card, encoding="utf-8")
    x.rl.clear()
    three = rounds.main(argv(root, data, "replace", 3, *base))
    assert isinstance(three, dict)
    assert three["variant"] == "replace"
    assert three["read"] == [
        {
            "round": 2,
            "path": str(d / f"rl-{s}"),
            "run": sha(d / f"rl-{s}" / "run.json"),
            "proofs": sha(d / f"rl-{s}" / "proofs.jsonl"),
        }
        for s in range(SEEDS)
    ]
    assert (root / "replace-3" / "round.json").exists()
    assert x.rl[0]["init"] == str(root / "replace-3" / "sft" / "ckpt.pt")
    assert [r["round"] for r in read(data / "h3-replace-3.jsonl")] == [2]


def test_round_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ct, em = proof("contraposition"), proof("excluded-middle-deep")
    init = tmp_path / "init.pt"
    init.write_bytes(b"init")
    cases = ("missing", "other", "uncarded", "diff", "unfinished")
    for i, case in enumerate(cases):
        data = home(tmp_path / str(i))
        root = tmp_path / str(i) / "h3"
        write(root / "round-1", data, {0: [(ct, 1), (em, 2)], 1: [(em, 1)]})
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
            f = data / "h3-2.jsonl"
            if case == "other":
                f.write_bytes(f.read_bytes() + f.read_bytes())
            if case == "diff":
                x.diff = "docs/data.md\nnd_sandbox/rl/grpo.py"
            if case == "unfinished":
                edit(root / "round-1" / "round.json", lambda r: r.update(finished=False))
            msg = {
                "missing": "h3-2.jsonl: not the collection, run with --collect=True",
                "other": "h3-2.jsonl: not the collection, run with --collect=True",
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
    root = tmp_path / "h3"
    run = rounds.main(
        [
            f"--out_dir={root}",
            "--t=1",
            f"--data_dir={data}",
            f"--init={ck}",
            f"--rl_config={rc}",
            f"--next_rungs={nx}",
            f"--baseline={bl}",
            "--p_next=4",
            "--device=cpu",
        ]
    )
    assert isinstance(run, dict)
    d = root / "round-1"
    assert run["finished"] is True
    assert run["rl"] == [str(d / f"rl-{s}") for s in range(SEEDS)]
    assert run["next"] == [str(d / f"next-n3-{s}") for s in range(SEEDS)]
    assert run["start"] == {"path": str(ck), "sha256": sha(ck)}
    # the start itself on n2's rl-test theorems, at least the budget's samples each
    b = augment.run(d / "base-n2")
    assert run["base"] == str(d / "base-n2")
    assert (b["init"]["sha256"], b["config"]["bucket"], b["B"]) == (sha(ck), "n2", 0)
    assert [e["step"] for e in b["evals"]] == [0]
    ts = b["evals"][0]["theorem"]
    assert {(v["split"], v["n"]) for v in ts.values()} == {("rl-test", 48)}
    for s in range(SEEDS):
        r = augment.run(d / f"rl-{s}")
        assert r["B"] <= 48
        last = r["evals"][-1]["theorem"]
        assert set(ts) == {k for k, v in last.items() if v["split"] == "rl-test"}
    assert prompts
    ban = banned(data)
    assert not {key(*seq(r)) for r in prompts} & ban
    for s in range(SEEDS):
        r = augment.run(d / f"rl-{s}")
        assert r["seed"] == s
        assert r["init"]["sha256"] == sha(ck)
        p = augment.run(d / f"next-n3-{s}")
        assert p["init"]["sha256"] == r["evals"][-1]["policy"]
        assert p["config"]["bucket"] == "n3"
        assert p["B"] == 0
        assert [e["step"] for e in p["evals"]] == [0]
        ts = p["evals"][0]["theorem"]
        assert ts
        assert all(v["n"] == 4 and v["split"] == "rl-test" for v in ts.values())
        assert set(ts) <= ban


def test_configs(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    for v in rounds.VARIANTS:
        c = sft.configure([f"configs/h3_{v}.py"], rounds.CONFIG)
        assert c["variant"] == v
        assert c["out_dir"] == "runs/h3"
        assert c["rl_config"] == "configs/rl_n2.py"
        assert c["next_rungs"].split() == ["configs/rl_n3.py", "configs/h3_n2_long.py"]
        ps = [sft.configure([n, c["baseline"]], grpo.CONFIG) for n in c["next_rungs"].split()]
        assert [(p["bucket"], p["max_steps"], p["eval_split"]) for p in ps] == [
            ("n3", 0, "rl-test"),
            ("n2-long", 0, "rl-test"),
        ]
        assert ps[0]["eval_take"] == 0
        rl = sft.configure([c["rl_config"]], grpo.CONFIG)
        # the start's baseline: the rung's theorems, as many samples as the budget's calls
        bc = sft.configure([c["rl_config"], c["baseline"]], grpo.CONFIG)
        assert (bc["bucket"], bc["max_steps"], bc["eval_split"]) == ("n2", 0, "rl-test")
        assert bc["eval_take"] == rl["eval_take"]
        assert bc["p_samples"] >= SAMPLES_PER_CALL * grpo.budget(rl)
        # enough samples on the next rung's rl-test theorems to bound p below saturation over b
        assert c["p_next"] * RL_TEST_MIN >= RULE_OF_THREE * grpo.budget(rl) / SATURATION
