"""bit-mask truth tables agree with an independent row-by-row evaluator"""

import itertools

import pytest

from nd_sandbox.bounds import ATOMS
from nd_sandbox.logic.formulas import parse
from nd_sandbox.logic.truth import FULL, table, valid

ROWS = [{a: bool(r >> k & 1) for k, a in enumerate(ATOMS)} for r in range(1 << len(ATOMS))]


def ev(t, i, row):
    x = t[i]
    if x in row:
        return row[x], i + 1
    a, i = ev(t, i + 1, row)
    if x == "N":
        return not a, i
    b, i = ev(t, i, row)
    return {"A": a and b, "O": a or b, "I": not a or b, "B": a == b}[x], i


def ref(f, row):
    return ev(f, 0, row)[0]


def test_tables(sample):
    for f in sample:
        assert table(f) == sum(ref(f, row) << r for r, row in enumerate(ROWS))


def test_valid(sample):
    got = []
    for g, p in itertools.pairwise(sample):
        for prems in ([p], [p, ("I", *p, *g)]):
            want = all(ref(g, row) for row in ROWS if all(ref(x, row) for x in prems))
            assert valid(g, prems) == want
            got.append(want)
    assert 0 < sum(got) < len(got)


@pytest.mark.parametrize(
    ("goal", "prems", "want"),
    [
        ("O p N p", [], True),
        ("I I I p q p p", [], True),
        ("I p q", [], False),
        ("q", ["p", "I p q"], True),
        ("p", ["q", "I p q"], False),
        ("s", ["p", "N p"], True),
        ("B p q", ["I p q", "I q p"], True),
        ("s", ["O p q", "I p s", "I q r"], False),
    ],
)
def test_known(goal, prems, want):
    assert valid(parse(goal), [parse(p) for p in prems]) == want


def test_extremes():
    assert table(parse("O s N s")) == FULL
    assert table(parse("A r N r")) == 0
    assert [table((a,)) for a in ATOMS] == [0xAAAA, 0xCCCC, 0xF0F0, 0xFF00]
