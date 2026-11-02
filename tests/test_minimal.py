"""the minimal-logic decider against known sequents, the truth table, the fixpoint and the oracle"""

import itertools
from pathlib import Path

import pytest

from nd_sandbox.bounds import ATOMS
from nd_sandbox.logic.formulas import parse
from nd_sandbox.logic.minimal import F, needs_negelim, tree
from nd_sandbox.logic.search import nesting, search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import header

POS = sorted((Path(__file__).parent / "corpus" / "pos").glob("*.txt"))
KNOWN = [
    ("N N p", "p", False),
    ("p", "N N p", True),
    ("O p N p", "", True),
    ("N N O p N p", "", False),
    ("I I I p q p p", "", True),
    ("I p q", "N p", True),
    ("N q", "p, N p", False),
    ("p", "I I p q p, N p", True),
    ("I I p q I N q N p", "", False),
    ("I I N q N p I p q", "", True),
    ("N A p N p", "", False),
    ("q", "O p q, N p", True),
    ("A N p N q", "N O p q", False),
    ("N O p q", "A N p N q", False),
    ("O N p N q", "N A p q", True),
    ("B p p", "", False),
    ("p", "B p q, q", False),
    ("O I p q I q p", "", True),
    ("I A p q r", "I p I q r", False),
    ("I p I q r", "I A p q r", False),
    ("r", "O p q, I p r, I q r", False),
    ("I O p q r", "A I p r I q r", False),
    ("I p r", "I I p q r, q", False),
    ("O q p", "O p q", False),
]


@pytest.mark.parametrize(("goal", "prems", "want"), KNOWN)
def test_known(goal, prems, want):
    ps = [parse(x) for x in prems.split(",") if x]
    assert needs_negelim(parse(goal), ps) is want
    assert valid(parse(goal), ps)


def test_tree():
    assert F not in ATOMS
    assert tree(parse("B p N q")) == ("A", ("I", "p", ("I", "q", "f")), ("I", ("I", "q", "f"), "p"))
    assert tree(parse("O A p q r")) == ("O", ("A", "p", "q"), "r")


def test_sound(sample):
    for g, p in itertools.islice(itertools.pairwise(sample), 300):
        for prems in ([], [p], [p, ("I", *p, *g)]):
            if not needs_negelim(g, prems):
                assert valid(g, prems)


def test_fixpoint(sample):
    # two independent deciders for the system without negation elimination
    agree = 0
    for g, p in itertools.islice(itertools.pairwise(sample), 100):
        for prems in ([p], [p, ("I", *p, *g)]):
            if valid(g, prems):
                assert (nesting(g, prems, negelim=False) >= 0) is not needs_negelim(g, prems)
                agree += 1
    assert agree > 40


def test_corpus():
    for path in POS:
        text = path.read_text(encoding="utf-8")
        h = header(" ".join(x for x in text.splitlines() if x[:1] != "#").split())
        assert h is not None
        goal, prems = h[0].goal, h[0].prems
        if " NEGE " not in text:
            assert not needs_negelim(goal, prems), path.stem
        if search(goal, prems, max_lines=12, negelim=False).known:
            assert not needs_negelim(goal, prems), path.stem
    assert sum(" NEGE " in p.read_text(encoding="utf-8") for p in POS) >= 5
