"""the parser accepts exactly one prefix formula, the printer inverts it, depth and keys"""

import itertools
import random

import pytest

from nd_sandbox.bounds import ATOMS, MAX_DEPTH
from nd_sandbox.logic.formulas import depth, end, key, parse, parts, show
from nd_sandbox.logic.verifier import header


def test_round_trip(sample):
    for f in sample:
        assert parse(show(f)) == f
        assert show(parse(show(f))) == show(f)


@pytest.mark.parametrize("text", ["", "p q", "A p", "N", "t", "n p", "A p q r", "I p .", "B ; p q"])
def test_rejects(text):
    with pytest.raises(ValueError, match=r"^not one formula: "):
        parse(text)


def test_end():
    t = ["GOAL", "A", "p", "N", "q", "PREMS"]
    assert [end(t, 1), end(t, 2), end(t, 3), end(t, 4)] == [5, 3, 5, 5]
    assert [end(t, 0), end(t, 5), end(t, 6), end(["N"], 0)] == [-1, -1, -1, -1]


def test_parts():
    assert parts(parse("p")) == []
    assert parts(parse("N A p q")) == [parse("A p q")]
    assert parts(parse("I A p q N r")) == [parse("A p q"), parse("N r")]


def test_parts_rebuild(sample):
    for f in sample:
        assert f == (f[0], *[x for p in parts(f) for x in p])
        assert all(parse(show(p)) == p for p in parts(f))


def test_deep():
    f = parse("N " * 9999 + "p")
    assert len(f) == 10000
    assert parts(f) == [f[1:]]
    assert depth(f) == 9999


def test_depth(sample):
    assert [depth(parse(x)) for x in ("p", "N p", "A p N q", "I N N p q", "B A p q O r N s")] == [
        0,
        1,
        2,
        3,
        3,
    ]
    for f in sample:
        assert depth(f) <= MAX_DEPTH
        assert depth(f) == (1 + max(map(depth, parts(f))) if parts(f) else 0)


def test_key():
    s = parse
    assert key(s("q"), [s("q")]) == "GOAL p PREMS p ; START"
    assert key(s("A q p"), [s("q"), s("p")]) == "GOAL A p q PREMS p ; q ; START"
    assert key(s("I r s"), []) == "GOAL I p q PREMS START"
    assert key(s("A s r"), [s("I r s"), s("N r")]) == "GOAL A p q PREMS I q p ; N q ; START"
    assert key(s("A p q"), [s("p"), s("I p q")]) != key(s("A q p"), [s("p"), s("I p q")])
    assert key(s("p"), [s("p"), s("p")]) != key(s("p"), [s("p")])


def test_key_invariant(sample: list[tuple[str, ...]]):
    rng = random.Random(1)
    for g, p, q in zip(sample[::3], sample[1::3], sample[2::3], strict=False):
        k = key(g, [p, q])
        m: dict[str, str] = dict(zip(ATOMS, rng.sample(ATOMS, len(ATOMS)), strict=True))
        r = [tuple(m.get(t, t) for t in f) for f in (g, q, p)]
        assert key(r[0], r[1:]) == k
        h = header(k.split())
        assert h is not None
        assert key(h[0].goal, h[0].prems) == k
        assert k <= " ".join(
            ["GOAL", show(g), "PREMS", *(f"{x} ;" for x in sorted(map(show, (p, q)))), "START"]
        )
    assert len({key(g, []) for g in sample}) < len(set(sample))
    assert all(
        key(g, []) != key(h, []) for g, h in itertools.pairwise(sample) if depth(g) != depth(h)
    )
