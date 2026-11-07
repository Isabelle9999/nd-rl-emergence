"""the exact solver agrees with check on candidate proofs and never beats the oracle by error"""

from pathlib import Path

import clingo
import pytest

from nd_sandbox.eval import audit
from nd_sandbox.eval.audit import PROGRAM, card, exact, facts, solve, text
from nd_sandbox.logic.generator import Params, generate
from nd_sandbox.logic.search import search
from nd_sandbox.logic.verifier import check, header, split

POS = sorted((Path(__file__).parent / "corpus" / "pos").glob("*.txt"))


def sequents():
    for p in POS:
        text = " ".join(x for x in p.read_text(encoding="utf-8").splitlines() if x[:1] != "#")
        h = header(text.split())
        assert h is not None
        yield h[0].goal, h[0].prems
    for x in generate(Params(), 40, 3):
        yield x.goal, x.prems


def pinned(text: str) -> str:
    # the proof's lines as facts
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    _, cs = facts(s.goal, s.prems)
    out, k = [], 0
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        k += 1
        x = split(t[i:e], k)
        assert x is not None
        f, rule, refs = x
        if rule != "PREM":
            out.append(f"r({k},{rule.lower()}).")
            out += [f"ref({k},{j},{r})." for j, r in enumerate(refs)]
            if f:
                out.append(f"f({k},{cs.index(f)}).")
        i = e + 1
    return "\n" + "\n".join(out) + "\n"


def test_oracle_proofs_are_models():
    n = 0
    for g, ps in sequents():
        lab = search(g, ps)
        for p in lab.proofs[:3]:
            assert solve(g, ps, lab.lines, 10**6, pinned(p))[0], p
            n += 1
    assert n > 60


def test_found_proofs_check():
    n = 0
    for g, ps in sequents():
        lab = search(g, ps)
        if lab.lines > 7:
            continue
        found, proof, _ = solve(g, ps, lab.lines, 10**6)
        assert found
        assert check(proof).ok
        assert proof.count(" . ") == lab.lines
        assert exact(g, ps, lab.lines + 2) == lab.lines
        assert solve(g, ps, lab.lines - 1, 10**6)[0] is False
        n += 1
    assert n > 50


def test_every_model_checks():
    # all models, small sequents
    for g, ps, top in (
        (("p",), [("O", "p", "p")], 7),
        (("O", "q", "p"), [("O", "p", "q")], 7),
        (("B", "q", "p"), [("B", "p", "q")], 7),
        (("p",), [("A", "p", "q")], 6),
    ):
        n = 0
        for k in range(1, top + 1):
            fs, cs = facts(g, ps)
            ctl = clingo.Control([f"-c k={k}", f"-c m={len(ps)}", "-Wnone", "0"])
            ctl.add("base", [], PROGRAM + fs)
            ctl.ground([("base", [])])
            with ctl.solve(yield_=True) as h:
                for m in h:
                    proof = text(g, ps, cs, m, k)
                    assert check(proof).ok, proof
                    n += 1
        assert n > 0


def test_limit():
    g, ps = ("I", "N", "q", "p"), (("I", "I", "p", "q", "q"),)
    assert search(g, ps).lines == 11
    assert exact(g, ps, 11, 100) is None
    assert solve(g, ps, 10, 100)[0] is None
    # a budget spent exactly still settles
    g, ps = ("I", "p", "I", "q", "p"), ()
    assert search(g, ps).lines == 5
    used = [solve(g, ps, k, 10**6)[2] for k in range(1, 5)]
    assert exact(g, ps, 5, sum(used)) == 5
    assert exact(g, ps, 5, sum(used) - used[-1] // 2) is None
    # a spent budget settles nothing
    g, ps = ("p",), (("A", "p", "q"),)
    assert solve(g, ps, 1, 1)[::2] == (False, 1)
    assert exact(g, ps, 2, 1) == 2
    assert exact(g, ps, 2, 0) is None


def test_audit_and_card(monkeypatch: pytest.MonkeyPatch):
    rows = [
        {"key": x.key, "goal": " ".join(x.goal), "prems": [" ".join(q) for q in x.prems]}
        for x in generate(Params(), 12, 5)
    ]
    for r, x in zip(rows, generate(Params(), 12, 5), strict=True):
        r["lines"] = search(x.goal, x.prems).lines
    monkeypatch.setattr(audit, "BUCKETS", ("n2", "rule"))
    res = audit.audit({"n2": rows, "rule": rows[:3]}, n=5, seed=1)
    assert [len(v) for v in res.values()] == [5, 3]
    assert res == audit.audit({"n2": rows, "rule": rows[:3]}, n=5, seed=1)
    assert all(r["exact"] == r["lines"] for v in res.values() for r in v)
    assert card(res).splitlines()[2] == "| n2 | 5 | 5 | 0 | 0 | 0 |"
    rs = [{"lines": 11, "exact": 11}, {"lines": 11, "exact": 9}, {"lines": 13, "exact": None}]
    assert card({"n3": rs}).splitlines()[2] == "| n3 | 3 | 1 | 1 | 1 | 2 |"
    rows[0]["lines"] += 1
    with pytest.raises(RuntimeError, match="no longer gives"):
        audit.audit({"n2": rows[:1]}, n=1)
