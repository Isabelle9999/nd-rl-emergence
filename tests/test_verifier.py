"""the checker accepts the positive corpus and rejects the negative one with its reason and line"""

import re
from pathlib import Path

import pytest

from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import Result, check, finish, header, step

CORPUS = Path(__file__).parent / "corpus"
POS = sorted(CORPUS.glob("pos/*.txt"))
NEG = sorted(CORPUS.glob("neg/*.txt"))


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
