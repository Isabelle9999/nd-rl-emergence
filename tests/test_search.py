"""oracle proofs are accepted and never longer than hand-written ones; nesting over candidates"""

import hashlib
import itertools
import random
from pathlib import Path

import pytest

from nd_sandbox.logic.formulas import RENAME, Formula, parse, parts
from nd_sandbox.logic.fuzz import PARAMS
from nd_sandbox.logic.generator import sample as draw
from nd_sandbox.logic.minimal import needs_negelim
from nd_sandbox.logic.search import (
    BUDGET,
    Fix,
    Labels,
    Search,
    cands,
    nesting,
    search,
    witness,
)
from nd_sandbox.logic.truth import valid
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
    "iffi-nested": (8, 1),
    "nesting-three": (7, 2),
    "peirce": (9, 3),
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
    assert search(parse("q"), [parse("p")], max_lines=6) == Labels(False, 0, -1, (), False)
    assert search(parse("I I I p q p p"), [], budget=50) == Labels(False, 0, 3, (), True)
    assert search(parse("p"), [parse("N N p")], max_lines=8, negelim=False) == Labels(
        False, 0, -1, (), False
    )
    assert search(parse("p"), [parse("N N p")], max_lines=8).lines == 3
    assert search(parse("I p p"), [], max_lines=1)[:2] == (False, 0)
    assert search(parse("I p p"), [], max_lines=2).lines == 2
    assert nesting(parse("q"), [parse("p")]) == -1
    assert nesting(parse("p"), [parse("N N p")], negelim=False) == -1


def test_longer():
    # the same labels, and the proofs one line longer apart from them
    full = cuts = 0
    for path in POS:
        g, ps = sequent(proof(path))
        got = search(g, ps)
        more = search(g, ps, longer=True)
        assert more[:4] == got[:4]
        assert (got.longer, got.cut) == ((), False)
        assert more.longer == tuple(sorted(set(more.longer)))
        assert not set(more.longer) & set(more.proofs)
        for x in more.longer:
            assert check(x).ok, x
            assert sequent(x) == (g, ps)
            assert shape(x)[0] == got.lines + 1
        cuts += more.cut
        full += bool(more.longer)
    # ore-derived-disjunction alone, cut at the budget
    assert (full, cuts) == (1, 1)


# p and q, p -> q |- q: and elimination, or both conjuncts through implication elimination
AND = (parse("q"), [parse("A p q"), parse("I p q")])


def test_longer_text():
    got = search(*AND, longer=True)
    assert (got.lines, got.proofs) == (
        3,
        ("GOAL q PREMS A p q ; I p q ; START 1 A p q PREM . 2 I p q PREM . 3 q ANDE 1 . QED",),
    )
    assert got.longer == (
        "GOAL q PREMS A p q ; I p q ; START 1 A p q PREM . 2 I p q PREM . 3 p ANDE 1 . "
        "4 q IMPE 2 3 . QED",
    )
    assert check(got.longer[0]).ok
    assert shape(got.longer[0]) == (4, 0)
    # not listed unless asked
    assert search(*AND) == got._replace(longer=())
    # two, found in the other order
    head = "GOAL q PREMS A p q ; I r q ; I p q ; A r q ; START 1 A p q PREM . 2 I r q PREM . "
    two = search(parse("q"), [parse(x) for x in ("A p q", "I r q", "I p q", "A r q")], longer=True)
    assert two.longer == (
        f"{head}3 I p q PREM . 4 A r q PREM . 5 p ANDE 1 . 6 q IMPE 3 5 . QED",
        f"{head}3 I p q PREM . 4 A r q PREM . 5 r ANDE 4 . 6 q IMPE 2 5 . QED",
    )


def test_longer_budget():
    # the ticks l* takes: the run one line longer is cut at its first step
    g, ps = AND
    s = Search(g, ps, BUDGET, True)
    for size in range(len(ps), 4):
        s.run(size)
    t = s.ticks
    got = search(g, ps, budget=t, longer=True)
    assert (got.known, got.lines, got.budget, got.cut) == (True, 3, False, True)
    assert got.proofs == search(g, ps).proofs
    assert got.longer == ()
    assert search(g, ps, longer=True).cut is False
    assert search(g, ps, budget=t - 1)[:5] == (False, 0, 0, (), True)


def held(text: str) -> frozenset[Formula]:
    # the formulas of a proof's lines
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    while t[i] != "QED":
        e = t.index(".", i)
        r = step(s, t[i:e])
        assert isinstance(r, State)
        s, i = r, e + 1
    return frozenset(f for f, _ in s.lines if f)


def restricted(goal: Formula, prems, only: frozenset[Formula], size: int) -> list[str]:
    s = Search(goal, prems, BUDGET, True, only)
    for n in range(max(len(prems), 1), size + 1):
        s.run(n)
        if s.found:
            break
    return s.found


def test_only():
    # on the formulas of an oracle proof, that proof at the same length, every line one of them
    for path in POS:
        g, ps = sequent(proof(path))
        got = search(g, ps)
        for x in got.proofs:
            fs = held(x)
            ys = restricted(g, ps, fs, got.lines)
            assert x in ys, x
            assert all(held(y) <= fs for y in ys), x
    # and elimination alone, without p; a premise, the goal, an assumption or a lemma left out:
    # none
    assert restricted(*AND, held(search(*AND).proofs[0]), 4) == list(search(*AND).proofs)
    assert restricted(*AND, frozenset([parse("A p q"), parse("q")]), 6) == []
    assert restricted(*AND, frozenset([parse("A p q"), parse("I p q"), parse("p")]), 6) == []
    assert restricted(parse("I p p"), [], frozenset([parse("I p p")]), 6) == []
    assert restricted(parse("I p p"), [], frozenset([parse("I p p"), parse("p")]), 2) != []
    ps = [parse("p"), parse("I p q"), parse("O r s")]
    goal = parse("O A q r A q s")
    lab = search(goal, ps)
    fs = held(lab.proofs[0])
    assert restricted(goal, ps, fs, 12) == list(lab.proofs)
    assert restricted(goal, ps, fs - {parse("q")}, 13) == []
    # the default every formula, with the same labels
    assert Search(*AND, BUDGET, True).only is None


@pytest.mark.parametrize(
    "text",
    [
        "GOAL r PREMS N q ; q ; START 1 N q PREM . 2 q PREM . 3 N I q r ASSUME . "
        "4 I q r NEGE 3 2 1 . 5 r IMPE 4 2 . QED",
        "GOAL s PREMS q ; N q ; START 1 q PREM . 2 N q PREM . 3 N O s s ASSUME . "
        "4 O s s NEGE 3 1 2 . 5 s ASSUME . 6 CLOSE . 7 s ASSUME . 8 s ORE 4 5 7 . QED",
    ],
)
def test_only_lemmas(text):
    # generator proofs through a lemma no subformula of the sequent, the major of an elimination
    # or the disjunction of cases, reached by nege alone: with only, its formulas are candidates
    # and bound the search in place of reach, so the proof is found
    assert check(text).ok
    g, ps = sequent(text)
    fs = held(text)
    assert not fs <= set(cands(g, ps))
    ys = restricted(g, ps, fs, 16)
    assert text in ys
    assert all(check(y).ok and held(y) <= fs for y in ys)


def test_longer_past_max_lines():
    got = search(*AND, max_lines=3, longer=True)
    assert got.lines == 3
    assert got.longer == search(*AND, longer=True).longer != ()


@pytest.mark.parametrize(
    ("goal", "prems", "lines", "nest"),
    [
        ("I r I p p", "", 4, 1),
        ("q", "B p I p q", 9, 1),
        ("I p N q", "I q r, N r", 7, 1),
        ("O A r I p p A s I p p", "O r s", 13, 1),
        ("p", "N N p, N p", 4, 1),
        ("I N p p", "N N p", 5, 1),
        ("s", "A q p, N p, N s", 6, 1),
    ],
)
def test_review_cases(goal, prems, lines, nest):
    # nesting from proofs that derive a lemma before opening a subproof; negation in scope
    ps = [parse(x) for x in prems.split(",") if x]
    got = search(parse(goal), ps)
    assert (got.known, got.lines, got.nesting) == (True, lines, nest)
    assert all(check(x).ok for x in got.proofs)
    assert nesting(parse(goal), ps) == nest


@pytest.mark.parametrize(
    ("goal", "prems", "lines", "nest", "count"),
    [
        ("s", "I r A p s, r", 4, 0, 1),
        ("r", "I q N N r, A s q, p", 7, 1, 1),
        ("A I s s B r r", "r", 8, 1, 1),
        ("N A q s", "I A q s s, I s N q", 7, 1, 2),
        ("s", "N N A s q", 4, 1, 1),
        ("B B s I p s p", "O I B s p I r s p, s, p", 16, 1, 1),
        ("O A A q r r p", "A O O s s O q p N B s p, O A A q r r A q r", 9, 1, 1),
    ],
)
def test_pinned(goal, prems, lines, nest, count):
    # generated sequents where a surviving mutant of the search missed, lengthened or broke a proof
    got = search(parse(goal), [parse(x) for x in prems.split(",")])
    assert (got.known, got.lines, got.nesting, len(got.proofs)) == (True, lines, nest, count)
    assert all(check(x).ok for x in got.proofs)


def test_flat_proof():
    # the nesting-one proof of r -> (p -> p) proves p -> p first and reiterates it
    text = (
        "GOAL I r I p p PREMS START 1 p ASSUME . 2 I p p IMPI 1 . 3 r ASSUME . "
        "4 I p p REIT 2 . 5 I r I p p IMPI 3 . QED"
    )
    assert check(text).ok
    assert shape(text) == (5, 1)
    assert search(parse("I r I p p"), []).nesting == 1
    assert nesting(parse("I r I p p"), [], cap=0) == -1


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


def test_sound(sample):
    # a nesting label only for a valid sequent
    assert nesting(parse("B p q"), [parse("q")]) == -1
    assert nesting(parse("B p q"), [parse("I p q")]) == -1
    for g, p in itertools.islice(itertools.pairwise(sample), 300):
        for prems in ([], [p], [p, ("I", *p, *g)]):
            if nesting(g, prems, cap=1) >= 0:
                assert valid(g, prems)


def test_lemma_nests_less():
    # peirce with lemmas outside the candidates: nesting 2, below n* = 3
    text = (
        "GOAL I I I p q p p PREMS START 1 A p N p ASSUME . 2 p ANDE 1 . 3 N p ANDE 1 . "
        "4 N q ASSUME . 5 q NEGE 4 2 3 . 6 I A p N p q IMPI 1 . 7 N p ASSUME . 8 p ASSUME . "
        "9 A p N p ANDI 8 7 . 10 q IMPE 6 9 . 11 I p q IMPI 8 . 12 I N p I p q IMPI 7 . "
        "13 I I p q p ASSUME . 14 N p ASSUME . 15 I p q IMPE 12 14 . 16 p IMPE 13 15 . "
        "17 p NEGE 14 16 14 . 18 I I I p q p p IMPI 13 . QED"
    )
    assert check(text).ok
    assert shape(text) == (18, 2)
    assert nesting(parse("I I I p q p p"), []) == 3


def seqs(sample) -> list[tuple[Formula, tuple[Formula, ...]]]:
    # the corpus and the valid sequents of the shared sample
    pairs = itertools.islice(itertools.pairwise(sample), 150)
    return [sequent(proof(p)) for p in POS] + [(g, (p,)) for g, p in pairs if valid(g, [p])]


def test_witness(sample):
    # a proof at exactly n*, accepted by check, without nege when it is off
    for g, ps in seqs(sample):
        for negelim in (True, False):
            n = nesting(g, ps, negelim, cap=3)
            if n < 0:
                continue
            text = witness(g, ps, negelim)
            assert check(text).ok, text
            assert shape(text)[1] == n
            assert negelim or " NEGE " not in text
    assert " NEGE " in witness(parse("O p N p"), [])
    assert witness(parse("q"), [parse("p")]) == ""


def test_witness_text():
    # the same text under every hash seed
    text = "\n".join(witness(*sequent(proof(p)), e) for p in POS for e in (True, False))
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert digest == "6627f880bb2370010f76bcba525af385677dbc32bbf4af5391e90c78c0a67684"


def closed(fx: Fix, base: frozenset[Formula], n: int, seen: set[object]) -> bool:
    # every rule applied forward adds no candidate, at this level and below
    if (base, n) in seen:
        return True
    seen.add((base, n))
    s = fx.close(base, n)
    out = {("A", *a, *b) for a in s for b in s}
    out |= {f for f in fx.c if f[0] == "O" and set(parts(f)) & s.keys()}
    for m in s:
        y = parts(m)
        out |= set(y) if m[0] == "A" else set()
        out |= {y[1]} if m[0] == "I" and y[0] in s else set()
        out |= {y[1 - i] for i in (0, 1) if m[0] == "B" and y[i] in s}
    if n:
        k = {h: fx.close(frozenset(s) | {h}, n - 1) for h in fx.c}
        if not all(closed(fx, frozenset(s) | {h}, n - 1, seen) for h in fx.c):
            return False
        for h, t in k.items():
            out |= {("I", *h, *x) for x in t}
            out |= {("B", *h, *x) for x in t if h in k.get(x, {})}
            if any(("N", *x) in t for x in t):
                out |= {("N", *h)} | ({h[1:]} if fx.negelim and h[0] == "N" else set())
        for d in s:
            out |= k[parts(d)[0]].keys() & k[parts(d)[1]].keys() if d[0] == "O" else set()
    return base <= s.keys() and not (out & set(fx.c)) - s.keys()


def test_lower_bound(sample):
    # one level below n* the set is closed and lacks the goal: no candidate proof nests less
    for g, ps in seqs(sample):
        for negelim in (True, False):
            n = nesting(g, ps, negelim, cap=3)
            if n > 0:
                fx = Fix(g, ps, negelim)
                assert g not in fx.close(frozenset(ps), n - 1)
                assert closed(fx, frozenset(ps), n - 1, set())


def ren(f: Formula) -> Formula:
    return tuple(RENAME[-1].get(t, t) for t in f)


def test_relabel(sample):
    # renamed atoms and reordered premises keep the labels; a premise more never raises n*
    rng, nested = random.Random(3), 0
    for i in range(120):
        x = draw(rng, PARAMS[i % 2])
        if x is None:
            continue
        g, ps, e = x.goal, list(x.prems), sample[i]
        n = nesting(g, ps, cap=2)
        nested += n > 0
        assert nesting(ren(g), [ren(y) for y in ps], cap=2) == n
        assert nesting(g, ps[::-1], cap=2) == n
        assert 0 <= nesting(g, [*ps, e], cap=2) <= n
        tag = needs_negelim(g, ps)
        assert needs_negelim(ren(g), [ren(y) for y in ps]) == tag
        assert needs_negelim(g, ps[::-1]) == tag
    assert nested > 20
    for path in POS:
        if path.stem != "ore-derived-disjunction":
            g, ps = sequent(proof(path))
            got = search(g, ps)
            moved = search(ren(g), [ren(x) for x in ps])
            assert (moved.lines, moved.nesting, len(moved.proofs)) == (
                got.lines,
                got.nesting,
                len(got.proofs),
            )
