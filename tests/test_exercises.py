"""exercise statements parse as written, stay in bounds, and get their first covering line"""

import hashlib
import json
from pathlib import Path

import pytest

from nd_sandbox.data import exercises
from nd_sandbox.data.exercises import OR, card, label, marks, parse, rows
from nd_sandbox.data.splits import seq
from nd_sandbox.logic.formulas import covers, key
from nd_sandbox.logic.generator import Params, generate
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import derived


def pre(s: str) -> tuple[str, ...]:
    return tuple(s.split())


def test_parse():
    g, ps, letters = parse("P ∧ Q → R ⊢ P → (Q → R)")
    assert (g, ps, letters) == (pre("I P I Q R"), (pre("I A P Q R"),), ["P", "Q", "R"])
    assert parse(f"⊢ ¬¬(P1 {OR} ¬P1)")[0] == ("N", "N", "O", "P1", "N", "P1")
    assert parse(f"(P {OR} Q) {OR} (R {OR} S), ¬(P ∧ Q) ⊢ P")[1] == (
        pre("O O P Q O R S"),
        pre("N A P Q"),
    )
    for bad in (
        f"P ∧ Q {OR} R ⊢ P",
        "P → Q → R ⊢ P",
        "(P ⊢ P",
        "P ⊢ P)",
        "p ⊢ P",
        "A ⊢ A",
        "P, , Q ⊢ P",
    ):
        with pytest.raises(ValueError, match="⊢"):
            parse(bad)


def test_rows():
    rs = rows()
    assert len(rs) == 98
    assert len({r["item"] for r in rs}) == len(rs)
    out = {r["item"]: r["bounds"] for r in rs if "bounds" in r}
    assert out == {
        "4.2.5": "5 letters",
        "4.3.bonus": "5 letters",
        "4.6.7": "depth 4",
        "4.6.26": "5 letters",
    }
    ins = [r for r in rs if "bounds" not in r]
    assert all(valid(*seq(r)) for r in ins)
    r = next(r for r in rs if r["item"] == "4.1.4")
    assert (r["goal"], r["prems"]) == ("N A A p q r", ["N p"])


def test_label():
    rs = rows()
    for r in [rs[0], rs[5], next(r for r in rs if "bounds" in r)]:
        x = label(r)
        if "bounds" in r:
            assert x == r
            continue
        lab = search(*seq(r))
        assert (x["lines"], x["nesting"]) == (lab.lines, lab.nesting)
    with pytest.raises(RuntimeError, match="not valid"):
        label({"item": "x", "goal": "q", "prems": ["p"]})


def test_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 4.6.1 is 4.6.bonus.2 again
    by = {r["item"]: r for r in rows()}
    rs = [label(by[i]) for i in ("4.6.bonus.2", "4.6.1", "4.1.5", "4.2.2")] + [
        next(r for r in rows() if "bounds" in r)
    ]
    lines = [x.text for x in generate(Params(), 30, 7)]
    g, ps = seq(rs[0])
    p = search(g, ps).proofs[0]
    lines[19] = p
    ren = {"p": "q", "q": "r", "r": "s", "s": "p"}
    lines[6] = " ".join(ren.get(x, x) for x in p.split())
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({"text": t}) + "\n" for t in lines), encoding="utf-8")
    monkeypatch.setattr(exercises, "SHARD", 4)
    marks(rs, train)
    for r in rs[:-1]:
        naive = next(
            (
                n
                for n, t in enumerate(lines, 1)
                for a in range(1, t.split().count(".") + 1)
                for d in derived(t, a)
                if covers(*d, *seq(r))
            ),
            None,
        )
        assert r["covered"] == naive
    assert rs[0]["covered"] is not None
    assert rs[0]["covered"] <= 7
    assert "covered" not in rs[-1]
    text = card(rs, sizes=(5, 30))
    digest = hashlib.sha256(exercises.FILE.read_bytes()).hexdigest()
    assert " ".join(text.split("\n\n")[0].splitlines()).startswith(
        f"`data/halbach/exercises.jsonl`, SHA-256 `{digest}`: 5 statements; 4 within the"
        f" bounds, 3 distinct theorems; {sum(r['lines'] is None for r in rs[:-1])} exercises"
    )
    assert f"| {rs[-1]['item']} | pack | out of bounds: {rs[-1]['bounds']} | | | |" in text
    want = [sum(0 < (r["covered"] or 0) <= s for r in rs[:-1]) for s in (5, 30)]
    assert text.splitlines()[-2] == f"| exercises covered | {want[0]} | {want[1]} |"
    assert rs[0]["covered"] == rs[1]["covered"]
    ks = [key(*seq(r)) for r in rs[:-1]]
    got = [
        len({k for k, r in zip(ks, rs, strict=False) if 0 < (r["covered"] or 0) <= s})
        for s in (5, 30)
    ]
    assert got[1] == want[1] - 1
    assert text.splitlines()[-1] == f"| theorems covered | {got[0]} | {got[1]} |"


def test_card_width():
    # the first paragraph wrapped at 80, the tables as they are
    by = {r["item"]: r for r in rows()}
    rs = [label(by[i]) for i in ("4.2.1", "4.2.2")] + [by["4.2.5"]]
    for r in rs[:-1]:
        r["covered"] = None
    text = card(rs, sizes=(5, 30))
    assert all(len(x) <= 80 for x in text.splitlines() if not x.startswith("|"))
    digest = hashlib.sha256(exercises.FILE.read_bytes()).hexdigest()
    unknown = sum(r["lines"] is None for r in rs[:-1])
    para = text.split("\n\n")[0].splitlines()
    assert len(para) > 1
    assert " ".join(para) == (
        f"`data/halbach/exercises.jsonl`, SHA-256 `{digest}`: 3 statements; 2 within the"
        f" bounds, 2 distinct theorems; {unknown} exercises with L\\* `unknown`."
    )
