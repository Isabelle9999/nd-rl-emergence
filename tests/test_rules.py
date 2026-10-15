"""each rule predicate accepts its pattern, rejects near misses, and is sound by truth table"""

import pytest

from nd_sandbox.logic import rules
from nd_sandbox.logic.formulas import parse
from nd_sandbox.logic.truth import valid

CASES = [
    "andi + A p q / p / q",
    "andi - A q p / p / q",
    "andi - O p q / p / q",
    "ande + p / A p q",
    "ande + q / A p q",
    "ande + A p q / A A p q r",
    "ande - r / A p q",
    "ande - p / O p q",
    "ande - p / A A p q r",
    "ande - p / p",
    "ori + O p q / p",
    "ori + O p q / q",
    "ori + O q p / p",
    "ori - A p q / p",
    "ori - O p q / r",
    "ori - O O p q r / p",
    "impe + q / I p q / p",
    "impe - q / I p q / q",
    "impe - p / I p q / q",
    "impe - q / I q p / p",
    "iffe + q / B p q / p",
    "iffe + p / B p q / q",
    "iffe - q / B p q / q",
    "iffe - r / B p q / p",
    "reit + p / p",
    "reit - p / q",
    "impi + I p q / p / q",
    "impi - I q p / p / q",
    "impi - O p q / p / q",
    "negi + N p / p / q / N q",
    "negi + N p / p / N q / q",
    "negi - N p / p / q / q",
    "negi - N q / p / r / N r",
    "negi - p / N p / q / N q",
    "nege + p / N p / q / N q",
    "nege + p / N p / N q / q",
    "nege - N p / p / q / N q",
    "nege - p / N p / q / r",
    "ore + r / O p q / p / r / q / r",
    "ore - r / O p q / q / r / p / r",
    "ore - r / O p q / p / r / q / s",
    "ore - r / O p q / p / s / q / r",
    "ore - s / O p q / p / r / q / r",
    "iffi + B p q / p / q / q / p",
    "iffi - B q p / p / q / q / p",
    "iffi - B p q / p / r / q / p",
    "iffi - B p q / p / q / q / r",
    "clash + N p / p",
    "clash + p / N p",
    "clash - p / p",
    "clash - N N p / p",
]


@pytest.mark.parametrize("case", CASES)
def test_cases(case):
    name, sign, rest = case.split(" ", 2)
    assert getattr(rules, name)(*[parse(x) for x in rest.split(" / ")]) is (sign == "+")


def imp(a, b):
    return ("I", *a, *b)


SEM = {
    "andi": lambda c, a, b: (c, [a, b]),
    "ande": lambda c, a: (c, [a]),
    "ori": lambda c, a: (c, [a]),
    "impe": lambda c, a, b: (c, [a, b]),
    "iffe": lambda c, a, b: (c, [a, b]),
    "reit": lambda c, a: (c, [a]),
    "impi": lambda c, h, last: (c, [imp(h, last)]),
    "negi": lambda c, h, x, y: (c, [imp(h, x), imp(h, y)]),
    "nege": lambda c, h, x, y: (c, [imp(h, x), imp(h, y)]),
    "ore": lambda c, d, h1, l1, h2, l2: (c, [d, imp(h1, l1), imp(h2, l2)]),
    "iffi": lambda c, h1, l1, h2, l2: (c, [imp(h1, l1), imp(h2, l2)]),
}


def built(a, b, c):
    return {
        "andi": [(("A", *a, *b), a, b)],
        "ande": [(a, ("A", *a, *b)), (b, ("A", *a, *b))],
        "ori": [(("O", *a, *b), a), (("O", *a, *b), b)],
        "impe": [(b, imp(a, b), a)],
        "iffe": [(b, ("B", *a, *b), a), (a, ("B", *a, *b), b)],
        "reit": [(a, a)],
        "impi": [(imp(a, b), a, b)],
        "negi": [(("N", *a), a, b, ("N", *b)), (("N", *a), a, ("N", *b), b)],
        "nege": [(a, ("N", *a), b, ("N", *b)), (a, ("N", *a), ("N", *b), b)],
        "ore": [(c, ("O", *a, *b), a, c, b, c)],
        "iffi": [(("B", *a, *b), a, b, b, a)],
    }


def test_sound(sample):
    for a, b, c, d in zip(*[iter(sample)] * 4, strict=True):
        for name, insts in built(a, b, c).items():
            rule = getattr(rules, name)
            for t in insts:
                assert rule(*t), (name, t)
                assert valid(*SEM[name](*t)), (name, t)
                for i in range(len(t)):
                    m = (*t[:i], d, *t[i + 1 :])
                    if rule(*m):
                        assert valid(*SEM[name](*m)), (name, m)
