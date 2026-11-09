"""the memory cap on mutant runs: set in a mutant run, left alone otherwise"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LIMIT = (
    "import resource\nimport conftest\nr = resource.RLIMIT_AS\n"
    "a = resource.getrlimit(r)[0]\nconftest.pytest_configure()\n"
    "print(a, resource.getrlimit(r)[0], conftest.CAP)"
)


@pytest.mark.skipif(sys.platform == "win32", reason="mutation runs on linux only")
@pytest.mark.parametrize("mutant", ["x_header__mutmut_1", ""])
def test_cap(mutant: str) -> None:
    env = {**os.environ, "MUTANT_UNDER_TEST": mutant}
    r = subprocess.run(
        [sys.executable, "-c", LIMIT],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    before, after, cap = map(int, r.stdout.split())
    assert after == (cap if mutant else before)
