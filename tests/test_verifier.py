"""the checker accepts the positive corpus and rejects the negative one with its reason and line"""

import random
import re
from pathlib import Path

import pytest

from nd_sandbox.logic.formulas import ARITY
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, Result, check, finish, header, step

CORPUS = Path(__file__).parent / "corpus"
POS = sorted(CORPUS.glob("pos/*.txt"))
NEG = sorted(CORPUS.glob("neg/*.txt"))
DOCS = Path(__file__).parent.parent / "docs" / "format.md"
VOCAB = [*ARITY, *REFS, "CLOSE", ".", ";", "GOAL", "PREMS", "START", "QED", *map(str, range(1, 13))]


def proof(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(x for x in lines if not x.startswith("#"))


def expect(path: Path) -> Result:
    m = re.match(r"# (\w+) (\d+): ", path.read_text(encoding="utf-8"))
    assert m is not None, path
    return Result(False, int(m[2]), m[1])


@pytest.mark.parametrize("path", POS, ids=lambda p: p.stem)
def test_pos(path):
    text = proof(path)
    assert check(text) == Result(True, 0, "")
    h = header(text.split())
    assert h is not None
    assert valid(h[0].goal, h[0].prems)


@pytest.mark.parametrize("path", NEG, ids=lambda p: p.stem)
def test_neg(path):
    assert check(proof(path)) == expect(path)


def test_corpus_size():
    reasons = {expect(p).reason for p in NEG}
    assert reasons == {"parse", "scope", "rule", "discharge", "open", "goal", "premise"}
    assert len(POS) >= 30
    assert len(NEG) >= 30


def test_fold():
    for path in POS:
        t = proof(path).split()
        h = header(t)
        assert h is not None
        s, i = h
        while t[i] != "QED":
            e = t.index(".", i)
            r = step(s, t[i:e])
            assert not isinstance(r, str)
            assert step(s, t[i:e]) == r
            s, i = r, e + 1
        assert finish(s) == ""


def test_docs():
    blocks = re.findall(r"```\n(GOAL [^`<]*)```", DOCS.read_text(encoding="utf-8"))
    corpus = {" ".join(proof(p).split()) for p in POS}
    assert len(blocks) == 12
    for b in blocks:
        assert check(b) == Result(True, 0, "")
        assert " ".join(b.split()) in corpus


def test_mutants():
    for path in POS:
        t = proof(path).split()
        for i in range(len(t)):
            for x in [*VOCAB, None]:
                m = [*t[:i], *([] if x is None else [x]), *t[i + 1 :]]
                if m != t and check(" ".join(m)).ok:
                    h = header(m)
                    assert h is not None
                    assert valid(h[0].goal, h[0].prems), " ".join(m)


def test_pure():
    texts = [proof(p) for p in [*POS, *NEG]]
    first = [check(x) for x in texts]
    order = list(range(len(texts)))
    random.Random(0).shuffle(order)
    again = {i: check(texts[i]) for i in order}
    assert [again[i] for i in range(len(texts))] == first
