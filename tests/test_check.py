"""check.py's mutation gate: a listed survivor caught once is run again alone"""

import tomllib
from pathlib import Path

import pytest

import check

M = "nd_sandbox.logic.search.x_f__mutmut_1"
G = "nd_sandbox.logic.search.x_g__mutmut_1"


def fake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    again: str,
    diff: str | None = None,
    new: str = "",
    head: str = "h\n",
    fail: str = "",
) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    state: dict[str, str] = {}

    def sh(*cmd: str, **_: object) -> tuple[int, str]:
        args = cmd[2:] if cmd[:2] == (check.PY, "-m") else cmd
        calls.append(args)
        if args[:2] == ("git", fail):
            return 128, "fatal: bad object\n"
        if args[:2] == ("git", "merge-base"):
            assert args == ("git", "merge-base", "origin/main", "HEAD"), args
            return (1, "") if diff is None else (0, "b\n")
        if args[:2] == ("git", "rev-parse"):
            return 0, head
        if args[:2] == ("git", "diff"):
            assert args == ("git", "diff", "--name-only", "--no-renames", "b"), args
            return 0, diff or ""
        if args[:2] == ("git", "ls-files"):
            return 0, new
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


def test_skip_unread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake(tmp_path, monkeypatch, "killed", ".github/workflows/ci.yml\nREADME.md\n")
    assert check.mutation()[0] == "SKIP"
    assert not [c for c in calls if c[:1] == ("mutmut",)]


@pytest.mark.parametrize(
    "f",
    [
        "nd_sandbox/x",
        "docs/x",
        "configs/x",
        "data/halbach/x",
        "tests/x",
        "pyproject.toml",
        "requirements-dev.txt",
        ".python-version",
        "check.py",
    ],
)
def test_run_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, f: str) -> None:
    calls = fake(tmp_path, monkeypatch, "killed", f + "\n")
    check.mutation()
    assert ("mutmut", "run") in calls


def test_run_on_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake(tmp_path, monkeypatch, "killed", "", head="b\n")
    check.mutation()
    assert ("mutmut", "run") in calls


def test_run_new(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake(tmp_path, monkeypatch, "killed", "README.md\n", new="tests/x.py\n")
    check.mutation()
    assert ("mutmut", "run") in calls


def test_run_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake(tmp_path, monkeypatch, "killed", "attic/test_truth.py\ntests/test_truth.py\n")
    check.mutation()
    assert ("mutmut", "run") in calls


@pytest.mark.parametrize("fail", ["diff", "ls-files"])
def test_run_git_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: str) -> None:
    calls = fake(tmp_path, monkeypatch, "killed", "README.md\n", fail=fail)
    check.mutation()
    assert ("mutmut", "run") in calls


def test_reads_pinned() -> None:
    assert set(check.MUT_READS) == {
        "nd_sandbox/",
        "docs/",
        "configs/",
        "data/halbach/",
        "tests/",
        "pyproject.toml",
        "requirements-dev.txt",
        ".python-version",
        "check.py",
    }


X = "x" * 81


def policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, md: str) -> check.Result:
    (tmp_path / "a.md").write_text(md, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def sh(*cmd: str, **_: object) -> tuple[int, str]:
        if "--cached" in cmd:
            return 0, "a.md\0"
        return (1, "") if "rev-parse" in cmd else (0, "")

    monkeypatch.setattr(check, "sh", sh)
    return check.policy()


@pytest.mark.parametrize(
    ("md", "line"),
    [(f"## T\n\n{X}\n", 3), (f"```\n{X}\n```\n{X}\n", 4), (f"text\n{X}\n| a |\n", 2)],
)
def test_md_long(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, md: str, line: int) -> None:
    assert policy(tmp_path, monkeypatch, md) == (
        "FAIL",
        f"markdown lines over 80 characters:\na.md:{line}: 81",
    )


@pytest.mark.parametrize(
    "md",
    [
        f"```\n{X}\n```\n",
        f"```text\n{X}\n```\n",
        f"| {X} |\n",
        f"see http://a.org {X}\n",
        f"see https://a.org {X}\n",
        "x" * 80 + "\n",
    ],
)
def test_md_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, md: str) -> None:
    assert policy(tmp_path, monkeypatch, md) == ("PASS", "")


def test_fence_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # inline code opens no fence; a fenced block still exempts its lines
    fail = "markdown lines over 80 characters:\na.md:"
    for md, want in (
        (f"```x``` opens nothing\n{X}\n", ("FAIL", f"{fail}2: 81")),
        (f"```a`b\n{X}\n", ("FAIL", f"{fail}2: 81")),
        (f"```text\n{X}\n```\n{X}\n", ("FAIL", f"{fail}4: 81")),
        (f"````\n{X}\n```\n{X}\n````\n", ("PASS", "")),
        (f"```\n{X}\n``` x\n{X}\n```\n", ("PASS", "")),
    ):
        assert policy(tmp_path, monkeypatch, md) == want, md


def test_reads_cover_mutmut() -> None:
    toml = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    cfg = tomllib.loads(toml)["tool"]["mutmut"]
    for p in [*cfg["source_paths"], *cfg["also_copy"], *cfg["pytest_add_cli_args_test_selection"]]:
        assert any(r.rstrip("/") == p or p.startswith(r) for r in check.MUT_READS), p
