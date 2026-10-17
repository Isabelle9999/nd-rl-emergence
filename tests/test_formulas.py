"""the parser accepts exactly one prefix formula and the printer inverts it"""

import pytest

from nd_sandbox.logic.formulas import end, parse, parts, show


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
