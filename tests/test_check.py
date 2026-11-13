"""check.py's mutation gate: a listed survivor caught once is run again alone"""

from pathlib import Path

import pytest

import check

M = "nd_sandbox.logic.search.x_f__mutmut_1"
G = "nd_sandbox.logic.search.x_g__mutmut_1"


def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, again: str) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    state: dict[str, str] = {}

    def sh(*cmd: str, **_: object) -> tuple[int, str]:
        args = cmd[2:] if cmd[:2] == (check.PY, "-m") else cmd
        calls.append(args)
        if args[:2] == ("git", "merge-base"):
            return 1, ""
        if args[:2] == ("mutmut", "run"):
            state.update(dict.fromkeys(args[2:], again) or {M: "killed", G: "killed"})
        if args[:2] == ("mutmut", "results"):
            return 0, "".join(f"    {m}: {s}\n" for m, s in state.items())
        return 0, ""

    survivors = tmp_path / "survivors.txt"
    survivors.write_text(f"# kept\n{M} equivalent: no test can tell\n", encoding="utf-8")
    monkeypatch.setattr(check, "sh", sh)
    monkeypatch.setattr(check, "SURVIVORS", survivors)
    monkeypatch.setattr(check, "MUT_MIN", 0)
    monkeypatch.setattr(check.platform, "system", lambda: "Linux")
    return calls


def test_flip_survives_rerun(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake(tmp_path, monkeypatch, "survived")
    status, out = check.mutation()
    assert status == "PASS"
    assert (
        out
        == f"50.00 (1 caught, 1 survived, 0 other)\nflaky: {M} was caught once and survived alone"
    )
    assert [c for c in calls if c[:2] == ("mutmut", "run")] == [
        ("mutmut", "run"),
        ("mutmut", "run", M),
    ]


def test_flip_caught_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake(tmp_path, monkeypatch, "killed")
    status, out = check.mutation()
    assert status == "FAIL"
    assert f"in {check.SURVIVORS} but caught: {M}" in out
    assert "flaky" not in out
    assert ("mutmut", "run", M) in calls
