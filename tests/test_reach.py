"""reach bounds: the closed form at zero accepted, the rule of three, monotone, exact at the tail"""

import math
from itertools import pairwise

import pytest

from nd_sandbox.eval import reach
from nd_sandbox.eval.contract import CONFIDENCE, RULE_OF_THREE
from nd_sandbox.eval.reach import bounded, upper


def tail(n: int, c: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(c + 1))


def test_zero_successes():
    for n in (1, 2, 10, 200, 1000, 10**4, 10**6):
        assert upper(n, 0) == pytest.approx(1 - (1 - CONFIDENCE) ** (1 / n), rel=1e-9)
        if n >= 1000:
            assert upper(n, 0) == pytest.approx(RULE_OF_THREE / n, rel=0.01)
            assert upper(n, 0) < RULE_OF_THREE / n


def test_upper_monotone():
    for n in (1, 5, 40, 200):
        us = [upper(n, c) for c in range(n + 1)]
        assert all(a < b for a, b in pairwise(us))
        assert us[-1] == 1.0
        for c, u in enumerate(us[:-1]):
            assert c / n < u < 1
            assert tail(n, c, u) == pytest.approx(1 - CONFIDENCE, abs=1e-9)
            assert upper(n + 1, c) < u
    assert upper(200, 3, 0.99) > upper(200, 3)
    for n, c in ((0, 0), (5, 6), (5, -1)):
        with pytest.raises(ValueError, match="accepted"):
            upper(n, c)


def test_bounded(monkeypatch: pytest.MonkeyPatch):
    b = 10**4
    assert bounded(b, 0, b)
    assert bounded(10 * b, 0, b)
    # fewer samples than calls, though the bound alone is below
    assert upper(b - 1, 0) < RULE_OF_THREE / b
    assert not bounded(b - 1, 0, b)
    assert upper(10**6, 0) < RULE_OF_THREE / 1001000
    assert not bounded(10**6, 0, 1001000)
    assert not bounded(b - 100, 0, b)
    assert not bounded(10**6, 0, 10**6 + 10**5)
    # an accepted proof, though the bound alone is below
    assert upper(10 * b, 3) < RULE_OF_THREE / b
    assert not bounded(10 * b, 3, b)
    assert not bounded(b, 1, b)
    # samples per call scale the samples needed
    monkeypatch.setattr(reach, "SAMPLES_PER_CALL", 2)
    assert not bounded(2 * b - 1, 0, b)
    assert bounded(2 * b, 0, b)
