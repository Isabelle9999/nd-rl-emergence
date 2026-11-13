"""reach bounds: the exact one-sided binomial upper bound on P, which the rule of three
approximates at zero accepted"""

import math

from nd_sandbox.eval.contract import CONFIDENCE, RULE_OF_THREE, SAMPLES_PER_CALL


def tail(n: int, c: int, p: float) -> float:
    # at most c accepted of n, 0 < p < 1
    a, b = math.log(p), math.log1p(-p)
    lc, s = 0.0, []
    for i in range(c + 1):
        s.append(math.exp(lc + i * a + (n - i) * b))
        lc += math.log((n - i) / (i + 1))
    return math.fsum(s)


def upper(n: int, c: int, confidence: float = CONFIDENCE) -> float:
    # the largest p whose tail at c is still above 1 - confidence, by bisection
    if n < 1 or not 0 <= c <= n:
        raise ValueError(f"{c} accepted of {n}")
    if c == n:
        return 1.0
    lo, hi = 0.0, 1.0
    mid = 0.5
    while lo < mid < hi:
        if tail(n, c, mid) > 1 - confidence:
            lo = mid
        else:
            hi = mid
        mid = (lo + hi) / 2
    return hi


def bounded(n: int, c: int, b: int) -> bool:
    # none accepted in samples_per_call per call of budget b, p below the rule of three for b
    return n >= SAMPLES_PER_CALL * b and c == 0 and upper(n, c) < RULE_OF_THREE / b
