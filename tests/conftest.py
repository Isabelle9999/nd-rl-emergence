"""seeded random formulas within the frozen bounds, shared by the property tests;
a memory cap on mutant runs, counted from the data segment the process already holds"""

import os
import random
import sys

import pytest

from nd_sandbox.bounds import ATOMS, MAX_DEPTH

CAP = 2 << 30


def pytest_configure() -> None:
    # runaway mutants
    if sys.platform != "win32" and "__mutmut_" in os.environ.get("MUTANT_UNDER_TEST", ""):
        import resource

        # held by the fork parent
        with open("/proc/self/status") as f:
            held = next(int(s.split()[1]) for s in f if s.startswith("VmData:")) << 10
        resource.setrlimit(resource.RLIMIT_DATA, (held + CAP, held + CAP))


def rand(rng: random.Random, depth: int) -> tuple[str, ...]:
    if depth == 0 or rng.random() < 0.25:
        return (rng.choice(ATOMS),)
    op = rng.choice("NAOIB")
    if op == "N":
        return ("N", *rand(rng, depth - 1))
    return (op, *rand(rng, depth - 1), *rand(rng, depth - 1))


@pytest.fixture(scope="session")
def sample() -> list[tuple[str, ...]]:
    rng = random.Random(0)
    return [rand(rng, MAX_DEPTH) for _ in range(1000)]
