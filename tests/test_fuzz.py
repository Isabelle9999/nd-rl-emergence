"""the fuzz command passes on the logic core and fails when checker, generator or oracle break"""

import random

from nd_sandbox.logic import fuzz
from nd_sandbox.logic.search import Labels
from nd_sandbox.logic.verifier import Result, check

TEXT = "GOAL r PREMS p ; I p r ; START 1 p PREM . 2 I p r PREM . 3 r IMPE 2 1 . QED"


def test_passes(capsys):
    assert fuzz.main(["--n", "400", "--oracle", "60", "--seed", "1"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "generator  400 of 400 proofs, 0 rejected"
    assert out[1] == "mutants    736 tried, 15 accepted, 0 accepted and invalid"
    assert out[2] == "oracle     60 sequents, 60 labelled, 0 over budget (100.00%)"
    assert out[3] == "oracle     0 proofs rejected, 0 missed, 0 longer, 0 deeper"
    assert out[4:] == ["FUZZ PASS"]


def test_mutants():
    rng = random.Random(0)
    other = fuzz.rows("GOAL q PREMS START 1 q ASSUME . 2 I q q IMPI 1 . QED")[0]
    seen: set[str] = set()
    for _ in range(300):
        one, two = fuzz.mutants(TEXT, other, rng)
        assert one != TEXT
        assert len(one.split()) in (len(TEXT.split()), len(TEXT.split()) - 1)
        seen.add(two)
    assert "GOAL r PREMS p ; I p r ; START 1 p PREM . 2 I p r PREM . QED" in seen
    assert "GOAL r PREMS p ; I p r ; START 1 p PREM . 2 r IMPE 2 1 . QED" in seen
    assert (
        "GOAL r PREMS p ; I p r ; START 1 p PREM . 2 p PREM . 3 I p r PREM . 4 r IMPE 2 1 . QED"
        in seen
    )
    assert "GOAL r PREMS p ; I p r ; START 1 I p r PREM . 2 p PREM . 3 r IMPE 2 1 . QED" in seen
    assert "GOAL q PREMS START 1 p PREM . 2 I p r PREM . 3 r IMPE 2 1 . QED" in seen
    assert "GOAL r PREMS p ; I p r ; START 1 p PREM . 2 I p r PREM . 3 r IMPE 3 1 . QED" in seen
    assert TEXT in seen
    assert check(TEXT).ok


def test_broken_checker(monkeypatch, capsys):
    # a checker that no longer compares the header with the lines
    def lax(text: str) -> Result:
        r = check(text)
        return Result(True, 0, "") if r.reason in ("goal", "premise") else r

    monkeypatch.setattr(fuzz, "check", lax)
    assert fuzz.main(["--n", "1000", "--oracle", "0"]) == 1
    out = capsys.readouterr().out
    assert "\naccepted and invalid: GOAL " in "\n" + out
    assert "\nmutants    1863 tried, 517 accepted, 4 accepted and invalid\n" in out
    assert "\noracle     0 sequents, 0 labelled, 0 over budget (100.00%)\n" in out
    assert out.endswith("FUZZ FAIL\n")


def test_broken_generator(monkeypatch, capsys):
    real = fuzz.sample

    def bad(rng, p):
        x = real(rng, p)
        return x and x._replace(text=x.text.replace(" QED", " . QED"))

    monkeypatch.setattr(fuzz, "sample", bad)
    assert fuzz.main(["--n", "20", "--oracle", "0"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("rejected generator proof: GOAL ")
    assert "generator  20 of 20 proofs, 20 rejected\n" in out


def test_broken_oracle(monkeypatch, capsys):
    for got, line in (
        (Labels(True, 99, 0, ("junk",)), "5 proofs rejected, 0 missed, 5 longer, 0 deeper"),
        (Labels(True, 1, 0, ("junk",)), "5 proofs rejected, 0 missed, 0 longer, 0 deeper"),
        (Labels(True, 1, 9, ()), "0 proofs rejected, 0 missed, 0 longer, 5 deeper"),
        (Labels(True, 1, -1, ()), "0 proofs rejected, 0 missed, 0 longer, 5 deeper"),
        (Labels(False, 0, 0, ()), "0 proofs rejected, 5 missed, 0 longer, 0 deeper"),
    ):
        monkeypatch.setattr(fuzz, "search", lambda g, p, got=got: got)
        assert fuzz.main(["--n", "10", "--oracle", "5"]) == 1
        assert f"oracle     {line}\n" in capsys.readouterr().out


def test_generator_exhausted(monkeypatch, capsys):
    monkeypatch.setattr(fuzz, "sample", lambda rng, p: None)
    assert fuzz.main(["--n", "3", "--oracle", "0"]) == 1
    assert capsys.readouterr().out.startswith("generator  0 of 3 proofs, 0 rejected\n")


def test_coverage(monkeypatch, capsys):
    calls = []

    def some(g, p):
        calls.append(g)
        return Labels(False, 0, 0, (), True) if len(calls) % 10 == 0 else Labels(True, 1, 0, ())

    monkeypatch.setattr(fuzz, "search", some)
    assert fuzz.main(["--n", "30", "--oracle", "20"]) == 1
    out = capsys.readouterr().out
    assert "oracle     20 sequents, 18 labelled, 2 over budget (90.00%)\n" in out
    assert len(calls) == 20
    monkeypatch.setattr(fuzz, "COVER", 0.9)
    assert fuzz.main(["--n", "30", "--oracle", "20"]) == 0
