"""the leak retrieval misses no cover, the hash split is stable, a small build keeps its promises;
the build stops where it says it does"""

import hashlib
import json
import random
from collections import Counter
from itertools import count
from pathlib import Path

import pytest

from nd_sandbox.bounds import ATOMS, BLOCK_SIZE, K_TRAIN
from nd_sandbox.data import splits
from nd_sandbox.data.splits import (
    TRAIN,
    Index,
    hashed,
    init,
    label,
    pat,
    pats,
    seq,
    smd,
    stream,
    train_shard,
)
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.logic.formulas import covers, depth, key
from nd_sandbox.logic.generator import Params, generate
from nd_sandbox.logic.search import Labels, nesting, search
from nd_sandbox.logic.verifier import derived


def test_pats(sample: list[tuple[str, ...]]):
    rng = random.Random(4)
    small = [f for f in sample if depth(f) <= 1]
    for f in sample[:300]:
        sub = {a: rng.choice(small) for a in ATOMS}
        g = tuple(x for t in f for x in sub.get(t, (t,)))
        assert pat(f) in pats(f)
        assert pat(f) in pats(g)
    assert pats(("A", "p", "p")) == {"v0", "A v0 v0", "A v0 v1"}
    assert pats(("A", "p", "q")) == {"v0", "A v0 v1"}


def test_index_finds_every_cover():
    held = [(x.goal, x.prems) for x in generate(Params(max_nesting=3, max_lines=16), 60, 1)]
    held += [(("I", "p", "p"), ()), (("p",), (("A", "p", "q"),)), (("q",), (("q",),))]
    index = Index(held)
    n = hits = 0
    for x in generate(Params(), 300, 2):
        for g, ps in (d for a in range(1, x.lines + 1) for d in derived(x.text, a)):
            n += 1
            want = any(covers(g, ps, *h) for h in held)
            hits += want
            assert index.hit(g, ps) == want
    assert n > 1000
    assert hits > 50


def test_hashed():
    keys = [f"k{i}" for i in range(20000)]
    c = Counter(hashed(k) == 0 for k in keys)
    assert 100 < c[True] < 300
    assert [hashed(k) for k in keys[:4]] == [76, 66, 38, 64]
    assert all(0 <= hashed(k) < 100 for k in keys)


def test_smd():
    assert smd([1, 2, 3], [1, 2, 3]) == 0
    assert smd([0, 2], [1, 3]) == pytest.approx(1 / 2**0.5)
    assert smd([1, 1], [1, 1]) == 0
    assert smd([1, 1], [2, 2]) == float("inf")


def test_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(splits, "SHARD", 300)
    card = splits.build(
        tmp_path, samples=1500, sizes=(100, 300), rule_size=100, val=30, ctrl=900, procs=1, rl_min=0
    )
    rows = {
        p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        for p in tmp_path.glob("*.jsonl")
    }
    assert len(rows["train"]) == 300
    assert len(rows["rule-train"]) == 100
    assert len(rows["val"]) == 30
    held = {k: v for k, v in rows.items() if k in ("n2", "n3", "n2-long", "n3-long", "long")}
    assert held
    assert all(held.values())
    for name, rs in held.items():
        for r in rs:
            lab = search(*seq(r))
            assert (lab.nesting, lab.lines) == (r["nesting"], r["lines"])
            assert (lab.nesting >= 2) == name.startswith("n")
            assert (lab.lines > K_TRAIN) == name.endswith("long")
            assert r["split"] in ("rl-train", "rl-test")
            assert len(encode(r["proof"])) <= BLOCK_SIZE
    for r in rows.get("rule", []):
        assert r["negelim"]
        assert r["nesting"] <= 1
        assert r["lines"] <= K_TRAIN
    assert all("NEGE" not in x["text"] for x in rows["rule-train"])
    seqs = [seq(r) for rs in held.values() for r in rs]
    ctl = {c["key"] for k, v in rows.items() if k.endswith("-control") for c in v}
    rseqs = [seq(r) for r in rows.get("rule", [])]
    rval = []
    for r in rows["val"]:
        assert hashed(r["key"]) == 0
        n = r["text"].split().count(".")
        segs = [d for a in range(1, n + 1) for d in derived(r["text"], a)]
        assert not any(covers(a, b, *h) for a, b in segs for h in seqs)
        if "NEGE" not in r["text"] and not any(covers(a, b, *h) for a, b in segs for h in rseqs):
            rval.append(r)
    assert rows["rule-val"] == rval
    assert 0 < len(rval) < len(rows["val"])
    for r in rows["train"]:
        g, ps = seq(r)
        assert r["key"] == key(g, ps)
        assert hashed(r["key"]) != 0
        assert r["key"] not in ctl
        assert 0 <= nesting(g, ps) <= 1
        n = r["text"].split().count(".")
        segs = [d for a in range(1, n + 1) for d in derived(r["text"], a)]
        assert not any(covers(a, b, *h) for a, b in segs for h in seqs)
    for name in ("n2", "n3", "rule"):
        for c in rows.get(f"{name}-control", []):
            mine = next(r for r in rows[name] if r["key"] == c["for"])
            assert mine["control"] == c["key"]
            assert mine["surface"][:6] == c["surface"][:6]
            assert c["nesting"] <= 1
    for line in card.splitlines():
        if line.startswith("| ") and ".jsonl |" in line:
            f, n, d = (x.strip(" `") for x in line.strip("|").split("|"))
            text = (tmp_path / f).read_bytes().splitlines(keepends=True)[: int(n)]
            assert hashlib.sha256(b"".join(text)).hexdigest() == d


def test_planted(monkeypatch: pytest.MonkeyPatch):
    proofs = [x for x in generate(Params(), 400, 9) if x.prems and x.lines >= 5][:40]
    ren: dict[str, str] = dict(zip(ATOMS, ATOMS[1:] + ATOMS[:1], strict=True))
    missed = extra = 0
    for x in proofs:
        g, ps = x.goal, x.prems
        lines = derived(x.text)
        segs = [d for a in range(1, x.lines + 1) for d in derived(x.text, a)]
        inner = next((d for d in lines[len(ps) :] if d != lines[-1]), lines[-1])
        lemma = next((d for d in reversed(segs) if d not in lines), inner)
        sub = {a: ("I", a, a) for a in ATOMS[:2]}

        def inst(f: tuple[str, ...], sub: dict[str, tuple[str, ...]] = sub) -> tuple[str, ...]:
            return tuple(y for t in f for y in sub.get(t, (t,)))

        kinds = {
            "renaming": (
                tuple(ren.get(t, t) for t in g),
                tuple(tuple(ren.get(t, t) for t in q) for q in ps),
            ),
            "instance": (inst(g), tuple(inst(q) for q in ps)),
            "sub-derivation": (inner[0], inner[1]),
            "unused premise": (g, (*ps, ("N", "N", "s"))),
            "lemma": (lemma[0], (*lemma[1], ("N", "N", "s"))),
        }
        for kind, th in kinds.items():
            assert Index([th]).covered(x), (kind, x.text)
        extra += not any(covers(a, b, *kinds["lemma"]) for a, b in lines)
        other = (("N", *g), ps)
        naive = any(covers(a, b, *other) for a, b in segs)
        assert Index([other]).covered(x) == naive
        missed += not naive
    assert missed > 20
    assert extra > 10
    monkeypatch.setattr(splits, "SHARD", 400)
    x = next(y for y in generate(Params(), 400, 9 * 1_000_003) if hashed(y.key))
    drops: Counter[str] = Counter()
    kept = list(splits.stream(Params(), 9, 50, Index([(x.goal, x.prems)]), set(), drops, 1))
    assert drops["covers a held-out theorem"] >= 1
    assert x.key not in {r["key"] for r in kept}
    assert len(kept) == 50


@pytest.mark.parametrize(
    ("block", "tol", "rl_min", "error"),
    [
        (7, 1.0, 10**6, "RL-test theorems"),
        (6, 1.0, 0, "tokens"),
        (7, 0.05, 0, "controls"),
        (7, 1.0, 0, None),
    ],
)
def test_build_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block: int,
    tol: float,
    rl_min: int,
    error: str | None,
):
    # every proof 7 tokens, every smd 0.05
    monkeypatch.setattr(splits, "SHARD", 300)
    monkeypatch.setattr(splits, "encode", lambda s: [0] * 7)
    monkeypatch.setattr(splits, "smd", lambda a, b: 0.05)
    monkeypatch.setattr(splits, "BLOCK_SIZE", block)
    monkeypatch.setattr(splits, "TOL", tol)

    def go() -> str:
        return splits.build(
            tmp_path,
            samples=1500,
            sizes=(100,),
            rule_size=10,
            val=10,
            ctrl=900,
            procs=1,
            rl_min=rl_min,
        )

    if error is None:
        go()
    else:
        with pytest.raises(RuntimeError, match=error):
            go()


@pytest.mark.parametrize("n", [9, -1])
def test_nests_less(monkeypatch: pytest.MonkeyPatch, n: int):
    init(Index([]), set())
    monkeypatch.setattr(splits, "nesting", lambda *a: n)
    with pytest.raises(RuntimeError, match="nests less"):
        train_shard((TRAIN, 0, 0))


def test_drops_stop_at_the_last_line(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(splits, "SHARD", 50)
    xs = [x for k in range(9) for x in generate(TRAIN, 50, 3 * 1_000_003 + k)]
    skip = {x.key for x in xs[::3]}
    drops: Counter[str] = Counter()
    rows = list(stream(TRAIN, 3, 120, Index([]), skip, drops, 1))
    want: Counter[str] = Counter()
    n = 0
    for x in xs:
        if n == 120:
            break
        if not hashed(x.key):
            want["validation key"] += 1
        elif x.key in skip:
            want["control key"] += 1
        else:
            n += 1
    assert len(rows) == 120
    assert drops == want


def test_label_routes(monkeypatch: pytest.MonkeyPatch):
    x = next(iter(generate(Params(), 1, 0)))
    for known, n, lines, rule, want in [
        (True, -1, 5, False, "unknown"),
        (True, -1, 5, True, "unknown"),
        (False, 2, 5, False, "unknown"),
        (True, 4, 5, False, "n4"),
        (True, 4, K_TRAIN + 1, False, "n4-long"),
    ]:
        monkeypatch.setattr(
            splits,
            "search",
            lambda *a, known=known, n=n, lines=lines: Labels(known, lines, n, ("x",)),
        )
        monkeypatch.setattr(splits, "needs_negelim", lambda *a: True)
        r = label(x, rule)
        assert r is not None
        assert r["bucket"] == want


def test_hist():
    assert splits.hist("L*", [10, 4, None, 4]) == [
        "| L* | 4 | 10 | unknown |",
        "|---|---|---|---|",
        "| count | 2 | 1 | 1 |",
        "",
    ]
    assert splits.hist("tokens", []) == []


def test_validation_drops_covers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def odd(key: str) -> bool:
        return hashlib.sha256(key.encode()).digest()[0] % 2 == 1

    monkeypatch.setattr(splits, "SHARD", 300)
    monkeypatch.setattr(Index, "covered", lambda self, x: odd(x.key))
    card = splits.build(
        tmp_path, samples=600, sizes=(50,), rule_size=10, val=30, ctrl=300, procs=1, rl_min=0
    )
    val = [json.loads(x) for x in (tmp_path / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(val) == 30
    assert not any(odd(r["key"]) for r in val)
    want = kept = 0
    for k in count():
        for x in generate(TRAIN, 300, 4 * 1_000_003 + k):
            if kept < 30 and hashed(x.key) == 0:
                want += odd(x.key)
                kept += not odd(x.key)
        if kept == 30:
            break
    assert want > 0
    assert f"| validation | covers a held-out theorem |\n|---|---|\n| proofs | {want} |" in card


def test_rule_validation_drops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def odd(key: str) -> bool:
        return hashlib.sha256(key.encode()).digest()[0] % 2 == 1

    made: list[Index] = []
    make = Index.__init__

    def track(self: Index, seqs: list[splits.Seq]) -> None:
        make(self, seqs)
        made.append(self)

    # only the rule split's index, the second built, covers
    monkeypatch.setattr(splits, "SHARD", 300)
    monkeypatch.setattr(Index, "__init__", track)
    monkeypatch.setattr(Index, "covered", lambda self, x: self is made[1] and odd(x.key))
    card = splits.build(
        tmp_path, samples=600, sizes=(50,), rule_size=10, val=30, ctrl=300, procs=1, rl_min=0
    )
    rows = {
        f: [json.loads(x) for x in (tmp_path / f).read_text(encoding="utf-8").splitlines()]
        for f in ("val.jsonl", "rule-val.jsonl")
    }
    val = rows["val.jsonl"]
    nege = [r for r in val if "NEGE" in r["text"]]
    cov = [r for r in val if "NEGE" not in r["text"] and odd(r["key"])]
    assert len(val) == 30
    assert nege
    assert cov
    assert rows["rule-val.jsonl"] == [r for r in val if r not in nege and r not in cov]
    head = "| rule validation | uses NEGE | covers a held-out theorem |\n|---|---|---|\n"
    assert f"{head}| proofs | {len(nege)} | {len(cov)} |" in card
