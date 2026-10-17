"""the oracle's proofs are accepted and no longer than any hand-written one; labels and unknown"""

from pathlib import Path

import pytest

from nd_sandbox.logic.formulas import parse
from nd_sandbox.logic.search import UNKNOWN, search
from nd_sandbox.logic.verifier import State, check, header, step

POS = sorted((Path(__file__).parent / "corpus" / "pos").glob("*.txt"))
LABELS = {
    "goal-is-premise": (1, 0),
    "reit-same-level": (1, 0),
    "ore-reit-outer": (3, 0),
    "impi": (6, 1),
    "ore": (9, 1),
    "ore-derived-disjunction": (11, 1),
    "iffi": (8, 1),
    "excluded-middle": (6, 2),
    "nesting-three": (7, 3),
    "peirce": (9, 4),
}


def proof(path: Path) -> str:
    return " ".join(x for x in path.read_text(encoding="utf-8").splitlines() if x[:1] != "#")


def sequent(text: str):
    h = header(text.split())
    assert h is not None
    return h[0].goal, h[0].prems


def shape(text: str) -> tuple[int, int]:
    t = text.split()
    h = header(t)
    assert h is not None
    s, i, deep = h[0], h[1], 0
    while t[i] != "QED":
        e = t.index(".", i)
        r = step(s, t[i:e])
        assert isinstance(r, State)
        s, i, deep = r, e + 1, max(deep, len(r.stack))
    return len(s.lines), deep


@pytest.mark.parametrize("path", POS, ids=lambda p: p.stem)
def test_corpus(path):
    text = proof(path)
    goal, prems = sequent(text)
    got = search(goal, prems)
    assert got.known
    assert got.proofs == tuple(sorted(set(got.proofs)))
    for x in got.proofs:
        assert check(x).ok, x
        assert sequent(x) == (goal, prems)
        assert shape(x)[0] == got.lines
        assert shape(x)[1] >= got.nesting
    assert got.lines <= shape(text)[0]
    assert got.nesting <= shape(text)[1]
    if path.stem in LABELS:
        assert (got.lines, got.nesting) == LABELS[path.stem]


def test_all_minimal():
    # excluded middle: the inner subproof assumes p (then negation introduction) or not p
    got = search(parse("O p N p"), [])
    assert got.proofs == (
        "GOAL O p N p PREMS START 1 N O p N p ASSUME . 2 N p ASSUME . 3 O p N p ORI 2 . "
        "4 p NEGE 2 3 1 . 5 O p N p ORI 4 . 6 O p N p NEGE 1 5 1 . QED",
        "GOAL O p N p PREMS START 1 N O p N p ASSUME . 2 p ASSUME . 3 O p N p ORI 2 . "
        "4 N p NEGI 2 3 1 . 5 O p N p ORI 4 . 6 O p N p NEGE 1 5 1 . QED",
    )


def test_nesting_from_a_longer_proof():
    # the five-line proof needs a subproof; without one it takes six lines
    got = search(parse("O q s"), [parse("B O p r s"), parse("N p"), parse("p")])
    assert (got.known, got.lines, got.nesting) == (True, 5, 0)
    assert got.proofs == (
        "GOAL O q s PREMS B O p r s ; N p ; p ; START 1 B O p r s PREM . 2 N p PREM . "
        "3 p PREM . 4 N O q s ASSUME . 5 O q s NEGE 4 3 2 . QED",
    )


def test_unknown():
    assert search(parse("q"), [parse("p")], max_lines=6) == UNKNOWN
    assert search(parse("I I I p q p p"), [], budget=50) == UNKNOWN
    assert search(parse("p"), [parse("N N p")], max_lines=8, negelim=False) == UNKNOWN
    assert search(parse("p"), [parse("N N p")], max_lines=8).lines == 3
    assert search(parse("I p p"), [], max_lines=1) == UNKNOWN
    assert search(parse("I p p"), [], max_lines=2).lines == 2


@pytest.mark.parametrize(
    ("major", "rule"), [("I p q", "IMPE"), ("B p q", "IFFE"), ("B q p", "IFFE")]
)
def test_lemma_before_cases(major, rule):
    # q is derived once, before the two cases that both cite it
    got = search(parse("O A q r A q s"), [parse("p"), parse(major), parse("O r s")])
    assert (got.lines, got.nesting) == (12, 1)
    assert got.proofs == (
        f"GOAL O A q r A q s PREMS p ; {major} ; O r s ; START 1 p PREM . 2 {major} PREM . "
        f"3 O r s PREM . 4 q {rule} 2 1 . 5 r ASSUME . 6 A q r ANDI 4 5 . 7 O A q r A q s ORI 6 . "
        "8 CLOSE . 9 s ASSUME . 10 A q s ANDI 4 9 . 11 O A q r A q s ORI 10 . "
        "12 O A q r A q s ORE 3 5 9 . QED",
    )
