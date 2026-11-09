"""every token of the format has one id, the round trip is exact, anything else is refused"""

from pathlib import Path

import pytest

from nd_sandbox.data.tokenizer import LINES, PAD, VOCAB, decode, encode
from nd_sandbox.logic.generator import Params, generate

POS = sorted((Path(__file__).parent / "corpus" / "pos").glob("*.txt"))


def proof(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(x for x in lines if not x.startswith("#"))


def test_vocab():
    assert len(VOCAB) == len(set(VOCAB)) == 64
    assert VOCAB[0] == PAD
    assert VOCAB[-1] == str(LINES)


def test_round_trip():
    texts = [proof(p) for p in POS]
    texts += [
        x.text for x in generate(Params(max_nesting=3, max_lines=16, n_distractors=1), 300, 5)
    ]
    for t in texts:
        ids = encode(t)
        assert len(ids) == len(t.split())
        assert all(0 < i < len(VOCAB) for i in ids)
        assert decode(ids) == " ".join(t.split())


@pytest.mark.parametrize("bad", ["GOAL t", f"{LINES + 1} p PREM .", "0", "p,q", PAD.upper()])
def test_refused(bad: str):
    with pytest.raises(ValueError, match="outside the vocabulary"):
        encode(bad)
