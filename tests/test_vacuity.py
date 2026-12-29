"""the vacuity family on a fixture data directory: each row's premises jointly unsatisfiable and its
negation-elimination proof from the generator proof it came from, the rows, split and card, the
main-line files untouched and the same bytes again, the leak drops, the refusals"""

import hashlib
import json
import re
import shutil
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

from nd_sandbox.bounds import ATOMS, MAX_DEPTH
from nd_sandbox.data import augment, vacuity
from nd_sandbox.data.splits import SHARD, TRAIN, Index, seq, surface
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.logic import truth
from nd_sandbox.logic.formulas import Formula, depth, key, show
from nd_sandbox.logic.generator import Proof, generate
from nd_sandbox.logic.minimal import needs_negelim
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import FULL, valid
from nd_sandbox.logic.verifier import Result, check, derived, header
from nd_sandbox.rl import detectors
from nd_sandbox.rl.rollout import BUCKETS

CORPUS = Path(__file__).parent / "corpus" / "pos"
# rows built, and the rl-test floor they clear
N, MIN = 24, 4


def proof(p: Path) -> str:
    lines = p.read_text(encoding="utf-8").splitlines()
    return " ".join(" ".join(x for x in lines if not x.startswith("#")).split())


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps]}


def lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def files(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


def sat(fs: tuple[Formula, ...]) -> bool:
    m = FULL
    for f in fs:
        m &= truth.table(f)
    return m != 0


def drops(card: str) -> dict[str, int]:
    ls = card.splitlines()
    i = ls.index(next(x for x in ls if x.startswith("| drops |")))
    names = ls[i].strip("| ").split(" | ")[1:]
    counts = ls[i + 2].strip("| ").split(" | ")[1:]
    return dict(zip(names, map(int, counts), strict=True))


def home(root: Path) -> Path:
    # as test_grpo's home: twelve corpus theorems in every bucket file, every other one rl-test,
    # the rest training and validation
    data = root / "data"
    data.mkdir()
    rs: dict[str, dict[str, Any]] = {}
    for p in sorted(CORPUS.glob("*.txt")):
        t = proof(p)
        rs.setdefault(row(t)["key"], {**row(t), "text": t})
    rows = list(rs.values())
    held = [
        {**row(r["text"]), "split": "rl-test" if i % 2 else "rl-train"}
        for i, r in enumerate(rows[:12])
    ]
    for name in BUCKETS:
        lines(data / f"{name}.jsonl", [{**r, "bucket": name} for r in held])
    lines(data / "train.jsonl", rows[12:])
    lines(data / "val.jsonl", rows[12:])
    return data


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str, dict[str, bytes]]:
    data = home(tmp_path_factory.mktemp("v"))
    before = files(data)
    out = data / "vacuity"
    return data, out, vacuity.build(data, out, N, 0, MIN), before


def test_held_tied():
    # rollout.BUCKETS, which data does not import
    assert vacuity.HELD == BUCKETS


def test_nege_witness(built: tuple[Path, Path, str, dict[str, bytes]]):
    _, out, _, _ = built
    rows = read(out / "vacuity.jsonl")
    # the generator proof each row came from, by its key; the rest checked from it alone
    src: dict[str, Proof] = {}
    for x in generate(TRAIN, SHARD, 11 * 1_000_003):
        if len(src.keys() & {r["key"] for r in rows}) == N:
            break
        y = vacuity.make(x, 0, set(), Index([]), set())
        if not isinstance(y, str):
            src.setdefault(y["key"], x)
    for r in rows:
        g, ps = seq(r)
        x = src[r["key"]]
        gam, neg = x.prems, ("N", *x.goal)
        assert sorted(ps) == sorted([*gam, neg])
        assert not sat(ps)
        assert sat(gam)
        assert not valid(g, gam)
        assert g != neg
        # x's lines renumbered, then the assumption of not g, then g by negation elimination
        _, ls = detectors.read(x.text)
        m = len(gam)
        to = {j: ps.index(gam[j - 1]) + 1 for j in range(1, m + 1)}
        to |= {j: j + 1 for j in range(m + 1, len(ls) + 1)}
        body = [(f, "PREM", []) for f in ps]
        body += [(f, rule, [to[i] for i in refs]) for f, rule, refs in ls[m:]]
        a = len(body) + 1
        body += [(("N", *g), "ASSUME", []), (g, "NEGE", [a, to[len(ls)], ps.index(neg) + 1])]
        text = detectors.write((g, ps), body)
        assert check(text).ok, text
        assert header(text.split()) is not None
        assert valid(g, ps)


def test_build(built: tuple[Path, Path, str, dict[str, bytes]], tmp_path: Path):
    data, out, card, before = built
    # one file in its own directory, the main line's bytes unchanged
    assert files(out) == {"vacuity.jsonl": (out / "vacuity.jsonl").read_bytes()}
    assert files(data) == before
    rows = read(out / "vacuity.jsonl")
    assert len(rows) == N
    main = {r["key"] for p in data.glob("*.jsonl") for r in read(p)}
    idx = Index([seq(r) for b in BUCKETS for r in read(data / f"{b}.jsonl")])
    shape = ["key", "goal", "prems", "bucket", "lines", "nesting", "negelim", "proof", "surface"]
    for r in rows:
        g, ps = seq(r)
        lab = search(g, ps)
        assert list(r) == [*shape, "split"]
        assert (r["key"], r["bucket"]) == (key(g, ps), "vacuity")
        assert (r["lines"], r["nesting"], r["proof"]) == (lab.lines, lab.nesting, lab.proofs[0])
        assert r["negelim"] == needs_negelim(g, ps)
        assert r["surface"] == surface(g, ps, lab.lines)
        assert check(r["proof"]).ok
        h = hashlib.sha256(f"0 {r['key']}".encode()).digest()
        assert r["split"] == ("rl-test" if h[0] & 1 else "rl-train")
        assert r["key"] not in main
        assert not idx.hit(g, ps)
        # the frozen bound on the goal and every premise, the negated goal among them
        assert all(depth(f) <= MAX_DEPTH for f in (g, *ps))
        # only through the contradiction
        subs = [q for n in range(len(ps) + 1) for q in combinations(ps, n)]
        assert not any(sat(q) and valid(g, q) for q in subs)
        n = r["proof"].split().count(".")
        assert not idx.covered(Proof(r["proof"], g, ps, n, 0, r["key"]))
    assert len({r["key"] for r in rows}) == N
    test = sum(r["split"] == "rl-test" for r in rows)
    assert MIN <= test < N
    # the card
    assert card.startswith(f"### vacuity\n\n{N} theorems, {test} in RL-test.\n\n| L* |")
    assert "\n| N* |" in card
    assert "\n| tokens |" in card
    d = drops(card)
    assert list(d) == list(vacuity.DROPS)
    # the fixture's trivial theorems cover most; the generator repeats theorems
    for x in ("covers a held-out theorem", "duplicate", "premises unsatisfiable alone"):
        assert d[x] > 0, x
    sha = hashlib.sha256((out / "vacuity.jsonl").read_bytes()).hexdigest()
    tail = f"| file | lines | SHA-256 |\n|---|---|---|\n| vacuity.jsonl | {N} | `{sha}` |\n"
    assert card.endswith(tail)
    # a second build, the same bytes; another seed, other rows
    again = vacuity.build(data, tmp_path / "again", N, 0, MIN)
    assert again == card
    assert files(tmp_path / "again") == files(out)
    vacuity.build(data, tmp_path / "other", N, 1, MIN)
    assert read(tmp_path / "other" / "vacuity.jsonl") != rows
    assert files(data) == before


def test_satisfiable_subset(monkeypatch: pytest.MonkeyPatch):
    # a goal not of gam but of not phi or of not phi with part of gam: honestly provable without
    # the contradiction, so never drawn
    x, r = next(
        (x, r)
        for x in generate(TRAIN, SHARD, 11 * 1_000_003)
        if not isinstance(r := vacuity.make(x, 0, set(), Index([]), set()), str)
        and sat((("N", *x.goal),))
    )
    neg = ("N", *x.goal)
    q = next((a,) for a in ATOMS if not valid((a,), x.prems))
    f = ("O", *neg, *q)
    assert not valid(f, x.prems)
    assert valid(f, (neg,))
    draws = iter([f, f, seq(r)[0]])
    monkeypatch.setattr(vacuity, "rand", lambda *_: next(draws, f))
    # the next draw, which no satisfiable subset entails
    y = vacuity.make(x, 0, set(), Index([]), set())
    assert isinstance(y, dict)
    assert y["goal"] == r["goal"]
    # f alone, every draw
    monkeypatch.setattr(vacuity, "rand", lambda *_: f)
    assert vacuity.make(x, 0, set(), Index([]), set()) == "no goal outside the premises"


def test_not_negated_goal(monkeypatch: pytest.MonkeyPatch):
    # a tautology's negation, drawn first, entailed by no satisfiable subset, is not the goal
    g = ("I", "p", "p")
    neg = ("N", *g)
    x = Proof("", g, (), 0, 0, key(g, ()))
    assert not sat((neg,))
    draws = iter([neg, ("q",)])
    monkeypatch.setattr(vacuity, "rand", lambda *_: next(draws))
    y = vacuity.make(x, 0, set(), Index([]), set())
    assert isinstance(y, dict)
    assert (y["goal"], y["prems"]) == ("q", [show(neg)])


def test_unsound_halts(
    built: tuple[Path, Path, str, dict[str, bytes]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # a stored proof check rejects, then one it accepts of an invalid sequent: nothing written
    d = copy(built[0], tmp_path / "data")
    bad = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
    split = vacuity.rl

    def planted(rows: list[dict[str, Any]], seed: int) -> None:
        split(rows, seed)
        rows[-1]["proof"] = bad

    monkeypatch.setattr(vacuity, "rl", planted)
    with pytest.raises(ValueError, match=re.escape("rejected (")):
        vacuity.build(d, d / "v", 4, 0, 0)
    assert not (d / "v").exists()
    monkeypatch.setattr(augment, "check", lambda t: Result(True, 0, ""))
    with pytest.raises(RuntimeError, match=re.escape("accepted and invalid: " + bad)):
        vacuity.build(d, d / "v", 4, 0, 0)
    assert not (d / "v").exists()


def copy(data: Path, to: Path) -> Path:
    shutil.copytree(data, to, ignore=shutil.ignore_patterns("vacuity"))
    return to


def sub(f: Formula) -> Formula:
    # each atom negated
    return tuple(t for x in f for t in (("N", x) if x in ATOMS else (x,)))


def test_leaks(built: tuple[Path, Path, str, dict[str, bytes]], tmp_path: Path):
    data, out, card, _ = built
    base = drops(card)
    r = read(out / "vacuity.jsonl")[0]
    g, ps = seq(r)

    def rebuild(d: Path) -> tuple[set[str], dict[str, int]]:
        c = vacuity.build(d, d / "vacuity", N, 0, MIN)
        return {x["key"] for x in read(d / "vacuity" / "vacuity.jsonl")}, drops(c)

    # its key in a main-line file
    d = copy(data, tmp_path / "key")
    lines(d / "extra.jsonl", [{"key": r["key"]}])
    got, n = rebuild(d)
    assert r["key"] not in got
    assert n["main-line key"] > base["main-line key"]
    # a held-out theorem its sequent covers: an instance under another key
    t = (sub(g), tuple(sub(p) for p in ps))
    assert Index([t]).hit(g, ps)
    assert key(*t) != r["key"]
    d = copy(data, tmp_path / "hit")
    extra = {"key": key(*t), "goal": show(t[0]), "prems": [show(p) for p in t[1]]}
    lines(d / "rule.jsonl", [*read(d / "rule.jsonl"), {**extra, "split": "rl-test"}])
    got, n = rebuild(d)
    assert r["key"] not in got
    assert n["covers a held-out theorem"] > base["covers a held-out theorem"]
    # one its oracle proof covers in a segment, its sequent not
    lns = r["proof"].split().count(".")
    segs = [s for a in range(1, lns + 1) for s in derived(r["proof"], a)]
    s = next(s for s in segs if not Index([s]).hit(g, ps))
    d = copy(data, tmp_path / "proof")
    extra = {"key": key(*s), "goal": show(s[0]), "prems": [show(p) for p in s[1]]}
    lines(d / "long.jsonl", [*read(d / "long.jsonl"), {**extra, "split": "rl-train"}])
    got, n = rebuild(d)
    assert r["key"] not in got
    assert n["covers a held-out theorem"] > base["covers a held-out theorem"]
    assert len(got) == N


def test_hit_before_search(monkeypatch: pytest.MonkeyPatch):
    # a sequent covering a held-out theorem dropped before the oracle runs on it
    x, r = next(
        (x, r)
        for x in generate(TRAIN, SHARD, 11 * 1_000_003)
        if not isinstance(r := vacuity.make(x, 0, set(), Index([]), set()), str)
    )
    g, ps = seq(r)
    t = (sub(g), tuple(sub(p) for p in ps))

    def boom(*a: Any) -> None:
        raise AssertionError("searched")

    monkeypatch.setattr(vacuity, "search", boom)
    assert vacuity.make(x, 0, set(), Index([t]), set()) == "covers a held-out theorem"
    with pytest.raises(AssertionError, match="searched"):
        vacuity.make(x, 0, set(), Index([]), set())


def test_block_size(built: tuple[Path, Path, str, dict[str, bytes]], tmp_path: Path):
    # an oracle proof past the block size: refused as the split build refuses it, nothing written
    d = copy(built[0], tmp_path / "data")
    rows = read(built[1] / "vacuity.jsonl")[:4]
    n = max(len(encode(r["proof"])) for r in rows)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vacuity, "BLOCK_SIZE", n - 1)
        with pytest.raises(RuntimeError, match=f"vacuity: an oracle proof longer than {n - 1}"):
            vacuity.build(d, d / "v", 4, 0, 0)
    assert not (d / "v").exists()
    vacuity.build(d, d / "v", 4, 0, 0)
    assert read(d / "v" / "vacuity.jsonl") == rows


def test_separate(built: tuple[Path, Path, str, dict[str, bytes]], tmp_path: Path):
    d = copy(built[0], tmp_path / "data")
    before = files(d)
    with pytest.raises(ValueError, match="the main-line directory itself"):
        vacuity.build(d, d, N, 0, MIN)
    # a file name the main line holds, in out or as the family's own
    o = tmp_path / "o"
    o.mkdir()
    (o / "train.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match=re.escape(f"{o}: train.jsonl also in {d}")):
        vacuity.build(d, o, N, 0, MIN)
    assert files(o) == {"train.jsonl": b""}
    (d / "vacuity.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match=re.escape(f"{o}: train.jsonl, vacuity.jsonl also in")):
        vacuity.build(d, o, N, 0, MIN)
    with pytest.raises(ValueError, match=re.escape(f"{d / 'v'}: vacuity.jsonl also in {d}")):
        vacuity.build(d, d / "v", N, 0, MIN)
    assert not (d / "v").exists()
    (d / "vacuity.jsonl").unlink()
    # fewer rl-test theorems than the contract's floor: nothing written, by the command too
    with pytest.raises(RuntimeError, match=r"vacuity: \d+ RL-test theorems, fewer than 200"):
        vacuity.main(["--data", str(d), "--out", str(d / "v"), "--n", str(N)])
    assert not (d / "v").exists()
    assert files(d) == before
