"""the leak retrieval misses no cover, the hash split is stable, a small build keeps its promises"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from nd_sandbox.bounds import ATOMS, BLOCK_SIZE, K_TRAIN
from nd_sandbox.data import splits
from nd_sandbox.data.splits import Index, hashed, pat, pats, seq, smd
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.logic.formulas import covers, depth, key
from nd_sandbox.logic.generator import Params, generate
from nd_sandbox.logic.search import nesting, search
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
    assert [hashed(k) for k in keys[:50]] == [hashed(k) for k in keys[:50]]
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
