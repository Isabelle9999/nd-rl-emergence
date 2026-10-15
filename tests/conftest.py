"""seeded random formulas within the frozen bounds, shared by the property tests"""

import random

import pytest

from nd_sandbox.bounds import ATOMS, MAX_DEPTH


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
