"""the one check command: named gates, a status line each, the summary last"""

import io
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

MUT_MIN = 80
LOGIC = Path("nd_sandbox/logic")
SURVIVORS = Path("tests/survivors.txt")
# what a mutation run reads
MUT_READS = (
    "nd_sandbox/",
    "docs/",
    "configs/",
    "data/halbach/",
    "tests/",
    "pyproject.toml",
    "requirements-dev.txt",
    ".python-version",
    "check.py",
)
SUBJECT = re.compile(r"^[a-z][a-z0-9-]*: [a-z0-9].{0,70}$")
TODO = re.compile(r"\b(TODO|FIXME)\b")
PLAN_ID = re.compile(r"\bm\d{1,2}\b|plan_nd_rl", re.IGNORECASE)
URL = re.compile(r"https?://")
# a commonmark opening fence: its backticks, an info string without one
FENCE = re.compile(r"(`{3,})[^`]*")
PY = sys.executable
BIN = Path(sysconfig.get_path("scripts"))
ENV = dict(os.environ, PYTHONUTF8="1")

Result = tuple[str, str]


def sh(*cmd: str, stdin: str | None = None, env: dict[str, str] = ENV) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            input=stdin,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        return 127, f"{cmd[0]}: {e}"
    return p.returncode, p.stdout + p.stderr


def run(*cmds: tuple[str, ...], env: dict[str, str] = ENV) -> Result:
    for c in cmds:
        rc, out = sh(*c, env=env)
        if rc:
            return "FAIL", f"$ {' '.join(c)}\n{out}"
    return "PASS", ""


def lint() -> Result:
    return run((PY, "-m", "ruff", "check", "."), (PY, "-m", "ruff", "format", "--check", "."))


def types() -> Result:
    return run((PY, "-m", "pyright"))


def tests() -> Result:
    return run((PY, "-X", "dev", "-m", "pytest", "-q", "--cov=nd_sandbox", "tests"))


def results() -> list[list[str]]:
    _, res = sh(PY, "-m", "mutmut", "results", "--all", "true")
    return [[x.strip() for x in line.rsplit(":", 1)] for line in res.splitlines() if ":" in line]


def mutation() -> Result:
    if not [p for p in LOGIC.rglob("*.py") if p.name != "__init__.py"]:
        return "SKIP", "no source under nd_sandbox/logic yet"
    # a branch, against where it left origin/main
    rc, base = sh("git", "merge-base", "origin/main", "HEAD")
    _, head = sh("git", "rev-parse", "HEAD")
    if rc == 0 and base != head:
        rc1, out = sh("git", "diff", "--name-only", "--no-renames", base.strip())
        rc2, new = sh("git", "ls-files", "--others", "--exclude-standard")
        read = [f for f in (out + new).splitlines() if f.startswith(MUT_READS)]
        if rc1 == rc2 == 0 and not read:
            return "SKIP", "no file it reads changed since this branch left origin/main"
    if platform.system() == "Windows":
        return "SKIP", "mutmut runs on Linux only; the local check on Linux enforces it"
    rc, out = sh(PY, "-m", "mutmut", "run")
    if rc:
        return "FAIL", out
    rows = results()
    # a listed survivor caught once is run again alone; caught again, it is caught
    lines = SURVIVORS.read_text(encoding="utf-8").splitlines()
    listed = {x.partition(" ")[0] for x in lines if x[:1] not in "#"}
    flips = sorted(m for m, s in rows if m in listed and s not in {"survived", "no tests"})
    flaky: list[str] = []
    if flips:
        rc, out = sh(PY, "-m", "mutmut", "run", *flips)
        if rc:
            return "FAIL", out
        again = dict(results())
        flaky = [m for m in flips if again.get(m) == "survived"]
        rows = [[m, "survived" if m in flaky else s] for m, s in rows]
    status = [s for _, s in rows]
    hit = {"killed", "timeout", "segfault", "caught by type check"}
    miss = {"survived", "no tests"}
    caught = sum(s in hit for s in status)
    missed = sum(s in miss for s in status)
    other = len(status) - caught - missed
    score = 100.0 * caught / (caught + missed) if caught + missed else 0.0
    note = f"{score:.2f} ({caught} caught, {missed} survived, {other} other)"
    note += "".join(f"\nflaky: {m} was caught once and survived alone" for m in flaky)
    # each kept survivor with its reason
    kept = {m: why.strip() for m, _, why in (x.partition(" ") for x in lines if x[:1] not in "#")}
    alive = {m for m, s in rows if s in miss}
    names = [x.partition(" ")[0] for x in lines if x[:1] not in "#"]
    bad = [f"score below {MUT_MIN}"] * (score < MUT_MIN)
    bad += [f"not finished: {m} ({st})" for m, st in rows if st not in hit | miss]
    bad += [
        f"listed twice in {SURVIVORS}: {m}"
        for m in sorted({m for m in names if names.count(m) > 1})
    ]
    bad += [f"survived, not in {SURVIVORS}: {m}" for m in sorted(alive - kept.keys())]
    bad += [f"in {SURVIVORS} but caught: {m}" for m in sorted(kept.keys() - alive)]
    bad += [f"no reason in {SURVIVORS}: {m}" for m, why in sorted(kept.items()) if not why]
    return ("FAIL", "\n".join([note, *bad])) if bad else ("PASS", note)


def build() -> Result:
    with tempfile.TemporaryDirectory() as d:
        status, out = run(
            (PY, "-W", "error", "-m", "compileall", "-q", "nd_sandbox", "tests"),
            (PY, "-W", "error", "-c", "import nd_sandbox"),
            (PY, "-m", "build", "--no-isolation", "--outdir", d, "."),
            env=dict(ENV, PYTHONWARNINGS="error"),
        )
        if status == "FAIL":
            return status, out
        status, out = run((PY, "-m", "twine", "check", "--strict", *map(str, Path(d).iterdir())))
        if status == "FAIL":
            return status, out
        whl = next(Path(d).glob("*.whl"))
        stray = [n for n in zipfile.ZipFile(whl).namelist() if not n.startswith("nd_sandbox")]
        return (
            ("FAIL", f"files outside the package in the wheel: {stray}") if stray else ("PASS", "")
        )


def audit() -> Result:
    lock = ("--require-hashes", "--disable-pip", "-r", "requirements-dev.txt")
    return run((PY, "-m", "pip_audit", "--progress-spinner", "off", *lock))


def workflows() -> Result:
    flows = sorted(str(p) for p in Path(".github/workflows").glob("*.yml"))
    schema = (PY, "-m", "check_jsonschema", "--builtin-schema")
    return run(
        (*schema, "vendor.github-workflows", *flows),
        (*schema, "vendor.dependabot", ".github/dependabot.yml"),
        (str(BIN / "zizmor"), "--offline", "--persona", "auditor", ".github"),
    )


def text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except (UnicodeDecodeError, FileNotFoundError):
        return ""


def policy() -> Result:
    bad = []
    _, out = sh("git", "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    files = [f for f in out.split("\0") if f]
    if any(f.startswith("private/") for f in files):
        bad.append("files under private/ are tracked or not ignored")
    for pattern, what, skip in (
        (TODO, "TODO or FIXME", ("check.py",)),
        (PLAN_ID, "planning identifier", ("check.py",)),
    ):
        hits = [
            f"{f}:{i}: {line.strip()}"
            for f in files
            if f not in skip
            for i, line in enumerate(text(f).splitlines(), 1)
            if pattern.search(line)
        ]
        if hits:
            bad.append(f"{what} in files:\n" + "\n".join(hits))
    _, empty = sh("git", "hash-object", "-t", "tree", "--stdin", stdin="")
    rc, out = sh("git", "diff", "--check", empty.strip())
    _, new = sh("git", "ls-files", "-z", "--others", "--exclude-standard")
    out += "".join(
        sh("git", "diff", "--no-index", "--check", "/dev/null", f)[1] for f in new.split("\0") if f
    )
    if rc or out:
        bad.append(f"whitespace errors:\n{out}")
    long = []
    for f in (f for f in files if f.endswith(".md")):
        # the open fence's backticks, 0 outside one
        fence = 0
        for i, line in enumerate(text(f).splitlines(), 1):
            if not fence:
                m = FENCE.fullmatch(line)
                fence = len(m[1]) if m else 0
            elif set(line) == {"`"} and len(line) >= fence:
                fence = 0
            if len(line) > 80 and not fence and line[:1] != "|" and not URL.search(line):
                long.append(f"{f}:{i}: {len(line)}")
    if long:
        bad.append("markdown lines over 80 characters:\n" + "\n".join(long))
    rc, _ = sh("git", "rev-parse", "--verify", "-q", "origin/main")
    if rc == 0:
        _, subjects = sh("git", "log", "--no-merges", "--format=%s", "origin/main..HEAD")
        wrong = [s for s in subjects.splitlines() if not SUBJECT.match(s) or PLAN_ID.search(s)]
        if wrong:
            bad.append("commit subjects not 'area: what changed': " + "; ".join(wrong))
    rc, out = sh(PY, "-m", "codespell_lib", *files)
    if rc:
        bad.append(f"spelling:\n{out}")
    return ("FAIL", "\n".join(bad)) if bad else ("PASS", "")


GATES: dict[str, Callable[[], Result]] = {
    "lint": lint,
    "types": types,
    "tests": tests,
    "mutation": mutation,
    "build": build,
    "audit": audit,
    "workflows": workflows,
    "policy": policy,
}


def main(names: list[str]) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    unknown = [n for n in names if n not in GATES]
    if unknown:
        print(f"unknown gate {unknown}; gates are {' '.join(GATES)}")
        return 2
    names = names or list(GATES)
    failed = skipped = 0
    for n in names:
        status, detail = GATES[n]()
        failed += status == "FAIL"
        skipped += status == "SKIP"
        note = f" ({detail})" if status != "FAIL" and detail else ""
        print(f"{status} {n}{note}")
        if status == "FAIL":
            print(detail.rstrip())
    verdict = "FAIL" if failed else "PASS"
    print(f"CHECK {verdict} ({len(names) - failed}/{len(names)} gates, {skipped} skipped)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
