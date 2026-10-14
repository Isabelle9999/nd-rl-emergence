"""the one check command: every gate, one line each, verdict last"""

import platform
import re
import subprocess
import sys
from pathlib import Path

COV_MIN = 85
MUT_MIN = 80
LOGIC = Path("nd_sandbox/logic")
SUBJECT = re.compile(r"^[a-z][a-z0-9-]*: [a-z0-9].{0,70}$")


def sh(*cmd: str, stdin: str | None = None) -> tuple[int, str]:
    p = subprocess.run(
        cmd, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return p.returncode, p.stdout + p.stderr


def gate(name: str, *cmd: str) -> bool:
    rc, out = sh(*cmd)
    print(f"{'PASS' if rc == 0 else 'FAIL'} {name}")
    if rc != 0:
        print(out)
    return rc == 0


def logic_sources() -> list[Path]:
    return [p for p in LOGIC.rglob("*.py") if p.name != "__init__.py"]


def mutation() -> bool:
    if not logic_sources():
        print("PASS mutation (no source under nd_sandbox/logic yet)")
        return True
    if platform.system() == "Windows":
        print("SKIP mutation (mutmut runs on Linux only; the Ubuntu CI job enforces it)")
        return True
    rc, out = sh(sys.executable, "-m", "mutmut", "run")
    if rc != 0:
        print("FAIL mutation (mutmut run)")
        print(out)
        return False
    _, res = sh(sys.executable, "-m", "mutmut", "results", "--all", "true")
    status = [line.rsplit(":", 1)[1].strip() for line in res.splitlines() if ":" in line]
    caught = sum(s in ("killed", "timeout") for s in status)
    missed = sum(s == "survived" for s in status)
    other = len(status) - caught - missed
    score = 100.0 * caught / (caught + missed) if caught + missed else 0.0
    ok = score >= MUT_MIN
    tag = "PASS" if ok else "FAIL"
    print(f"{tag} mutation {score:.2f} ({caught} caught, {missed} survived, {other} other)")
    if not ok:
        print(res)
    return ok


def policy() -> bool:
    ok = True
    _, tracked = sh("git", "ls-files", "private")
    if tracked.strip():
        print("FAIL policy: files under private/ are tracked")
        ok = False
    rc, _ = sh("git", "grep", "-nwE", "TODO|FIXME", "--", ".", ":!check.py", ":!CLAUDE.md")
    if rc == 0:
        print("FAIL policy: TODO or FIXME in tracked files")
        ok = False
    _, empty = sh("git", "hash-object", "-t", "tree", "--stdin", stdin="")
    rc, out = sh("git", "diff", "--check", empty.strip())
    if rc != 0:
        print("FAIL policy: whitespace errors")
        print(out)
        ok = False
    rc, _ = sh("git", "rev-parse", "--verify", "-q", "origin/main")
    if rc == 0:
        _, subjects = sh("git", "log", "--no-merges", "--format=%s", "origin/main..HEAD")
        bad = [s for s in subjects.splitlines() if not SUBJECT.match(s)]
        if bad:
            print("FAIL policy: commit subjects not 'area: what changed': " + "; ".join(bad))
            ok = False
    if ok:
        print("PASS policy")
    return ok


def main() -> int:
    py = sys.executable
    results = [
        gate("ruff check", py, "-m", "ruff", "check", "."),
        gate("ruff format", py, "-m", "ruff", "format", "--check", "."),
        gate("pyright", py, "-m", "pyright"),
        gate("compileall", py, "-W", "error", "-m", "compileall", "-q", "nd_sandbox", "tests"),
        gate("import", py, "-W", "error", "-c", "import nd_sandbox"),
        gate(
            "pytest",
            py,
            "-m",
            "pytest",
            "-q",
            "-W",
            "error",
            "--cov",
            "--cov-report=term-missing",
            f"--cov-fail-under={COV_MIN}",
            "tests",
        ),
        mutation(),
        policy(),
    ]
    failed = results.count(False)
    print(f"CHECK {'FAIL' if failed else 'PASS'} ({len(results) - failed}/{len(results)} gates)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
