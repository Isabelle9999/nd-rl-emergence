"""the memory cap on mutant runs: allocating past it fails in a mutant run and succeeds otherwise"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

GROW = "import conftest\nconftest.pytest_configure()\nbytearray(conftest.CAP)"


@pytest.mark.skipif(sys.platform == "win32", reason="mutation runs on linux only")
@pytest.mark.parametrize(("mutant", "code"), [("x_header__mutmut_1", 1), ("", 0)])
def test_cap(mutant: str, code: int) -> None:
    env = {**os.environ, "MUTANT_UNDER_TEST": mutant}
    r = subprocess.run(
        [sys.executable, "-c", GROW],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == code, r.stderr
    assert ("MemoryError" in r.stderr) == bool(code)
