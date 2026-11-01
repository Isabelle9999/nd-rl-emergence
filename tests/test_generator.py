"""generated proofs are accepted, valid, within their parameters, and fixed by the seed"""

import hashlib
import random
from pathlib import Path

import pytest

from nd_sandbox.logic import generator
from nd_sandbox.logic.formulas import depth, key
from nd_sandbox.logic.generator import WEIGHTS, Params, card, generate, sample
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check, header


def rules(text: str) -> set[str]:
    return {t for t in text.split() if t in REFS}


@pytest.mark.parametrize(
    "p",
    [
        Params(),
        Params(max_nesting=0),
        Params(max_nesting=3, max_lines=16),
        Params(n_atoms=2, max_depth=2, n_premises=1, n_distractors=1),
        Params(n_distractors=2),
        Params(weights={**dict.fromkeys(WEIGHTS, 0.0), "prem": 1.0, "ANDI": 1.0, "IMPE": 1.0}),
    ],
    ids=["default", "flat", "deep", "small", "distractors", "two-rules"],
)
def test_params(p):
    out = generate(p, 200, 1)
    for x in out:
        assert check(x.text).ok, x.text
        assert valid(x.goal, x.prems)
        h = header(x.text.split())
        assert h is not None
        assert (h[0].goal, h[0].prems) == (x.goal, x.prems)
        assert x.key == key(x.goal, x.prems)
        assert x.lines == x.text.count(" . ") <= p.max_lines
        assert x.nesting <= p.max_nesting
        assert len(set(x.prems)) == len(x.prems) <= p.n_premises + p.n_distractors
        assert all(depth(f) <= p.max_depth for f in [x.goal, *x.prems])
        assert {t for t in x.text.split() if t.islower()} <= set("pqrs"[: p.n_atoms])
        assert rules(x.text) <= {r for r in REFS if p.weights.get(r)} | {"PREM", "ASSUME", "REIT"}
    assert max(x.nesting for x in out) == (p.max_nesting if p.weights["IMPI"] else 0)
    assert len({x.key for x in out}) > 30


def test_rule_frequencies():
    out = generate(Params(max_nesting=2, max_lines=16), 500, 2)
    used = set().union(*(rules(x.text) for x in out))
    assert used == set(REFS)
    assert any(x.prems and len(x.prems) < 3 for x in out)
    assert all(x.lines >= 2 for x in out)


def test_distractors():
    plain = generate(Params(), 100, 3)
    more = generate(Params(n_distractors=2), 100, 3)
    assert sum(len(x.prems) for x in more) >= sum(len(x.prems) for x in plain) + 150


def test_seeded():
    a = [x.text for x in generate(Params(), 50, 4)]
    assert a == [x.text for x in generate(Params(), 50, 4)]
    assert a != [x.text for x in generate(Params(), 50, 5)]
    a += [x.text for x in generate(Params(max_nesting=2, max_lines=16, n_distractors=1), 200, 6)]
    digest = hashlib.sha256("\n".join(a).encode()).hexdigest()
    assert digest == "af7db0b5894fad3d6f3e70b4d83df6f34b29da73a47fd1c02938d8e8f4c225df"


def test_sample_rejects():
    rng = random.Random(0)
    got = [sample(rng, Params(max_lines=2)) for _ in range(200)]
    assert None in got
    assert all(x is None or x.lines <= 2 for x in got)
    with pytest.raises(ValueError, match=r"^0 of 1 proofs in 1000 attempts"):
        generate(Params(max_lines=1), 1, 0)


def test_rejected_output_halts(monkeypatch):
    monkeypatch.setattr(generator, "check", lambda text: check(text + " junk"))
    with pytest.raises(RuntimeError, match=r"^generator proof rejected \(parse "):
        generate(Params(), 1, 0)


def test_card():
    docs = (Path(__file__).parent.parent / "docs" / "data.md").read_text(encoding="utf-8")
    assert card(Params(), 1000, 0) in docs
    assert card(Params(max_nesting=3, max_lines=16, n_distractors=1), 1000, 0) in docs
    rows = card(Params(), 50, 1).splitlines()
    assert rows[0].startswith("| lines | ")
    assert rows[-1].startswith("| lines | ")
    assert sum(map(int, rows[2].split("|")[2:-1])) == 50


def test_invalid_sequent_halts(monkeypatch):
    monkeypatch.setattr(generator, "valid", lambda goal, prems: False)
    with pytest.raises(RuntimeError, match=r"^accepted proof of an invalid sequent: GOAL "):
        generate(Params(), 1, 0)


def test_fallback():
    # no rule can be drawn at the root: the goal becomes its own premise
    x = sample(random.Random(0), Params(weights={"hyp": 1.0}))
    assert x is not None
    assert (x.lines, x.nesting, x.prems) == (1, 0, (x.goal,))
    assert check(x.text).ok
