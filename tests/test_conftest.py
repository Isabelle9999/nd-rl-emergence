"""the memory cap on mutant runs: set in a mutant run, left alone otherwise"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LIMIT = (
    "import resource\nimport conftest\nr = resource.RLIMIT_DATA\nh = bytearray(1 << 29)\n"
    "a = resource.getrlimit(r)[0]\nwith open('/proc/self/status') as f:\n"
    "    v = [int(s.split()[1]) << 10 for s in f if s.startswith('VmData:')]\n"
    "conftest.pytest_configure()\n"
    "print(a, resource.getrlimit(r)[0], conftest.CAP, *v)"
)
LOADS = (
    "import conftest\nconftest.pytest_configure()\nimport torch\n"
    "a = torch.ones(1000, 1000)\nprint((a @ a)[0, 0].item())\n"
)
RUNAWAY = "try:\n    bytearray(3 << 30)\nexcept MemoryError:\n    print('capped')\n"
NOCAP = "import sys\nimport conftest\nconftest.pytest_configure()\nprint('resource' in sys.modules)"
COUNTS = (
    "import conftest\nheld = bytearray(5 << 29)\nconftest.pytest_configure()\n"
    "b = bytearray(100 << 20)\nprint('ok')\n" + RUNAWAY
)


@pytest.mark.parametrize("mutant", ["x_header__mutmut_1", ""])
def test_cap(mutant: str) -> None:
    # windows sets no cap
    capped = sys.platform != "win32"
    env = {**os.environ, "MUTANT_UNDER_TEST": mutant}
    r = subprocess.run(
        [sys.executable, "-c", LIMIT if capped else NOCAP],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    if capped:
        before, after, cap, held = map(int, r.stdout.split())
        if mutant:
            # 512 mib held, so a cap not counted from it is off by more
            assert held >= 1 << 29
            assert abs(after - cap - held) <= 64 << 20
        else:
            assert after == before
    else:
        assert r.stdout.split() == ["False"]


def test_cap_loads_torch() -> None:
    # windows sets no cap
    capped = sys.platform != "win32"
    env = {**os.environ, "MUTANT_UNDER_TEST": "x_header__mutmut_1"}
    r = subprocess.run(
        [sys.executable, "-c", LOADS + (RUNAWAY if capped else "")],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert r.stdout.split() == (["1000.0", "capped"] if capped else ["1000.0"])


def test_cap_counts_from_start() -> None:
    # windows sets no cap
    capped = sys.platform != "win32"
    env = {**os.environ, "MUTANT_UNDER_TEST": "x_header__mutmut_1"}
    r = subprocess.run(
        [sys.executable, "-c", COUNTS if capped else NOCAP],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert r.stdout.split() == (["ok", "capped"] if capped else ["False"])
