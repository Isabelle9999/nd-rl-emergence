"""one predicate per rule of docs/rules.md: the conclusion c, then the cited formulas"""

from nd_sandbox.logic.formulas import Formula, parts


def andi(c: Formula, a: Formula, b: Formula) -> bool:
    return c == ("A", *a, *b)


def ande(c: Formula, a: Formula) -> bool:
    return a[0] == "A" and c in parts(a)


def ori(c: Formula, a: Formula) -> bool:
    return c[0] == "O" and a in parts(c)


def impe(c: Formula, a: Formula, b: Formula) -> bool:
    return a == ("I", *b, *c)


def iffe(c: Formula, a: Formula, b: Formula) -> bool:
    return a in (("B", *b, *c), ("B", *c, *b))


def reit(c: Formula, a: Formula) -> bool:
    return c == a


def impi(c: Formula, h: Formula, last: Formula) -> bool:
    return c == ("I", *h, *last)


def negi(c: Formula, h: Formula, x: Formula, y: Formula) -> bool:
    return c == ("N", *h) and clash(x, y)


def nege(c: Formula, h: Formula, x: Formula, y: Formula) -> bool:
    return h == ("N", *c) and clash(x, y)


def ore(c: Formula, d: Formula, h1: Formula, last1: Formula, h2: Formula, last2: Formula) -> bool:
    return d == ("O", *h1, *h2) and c == last1 == last2


def iffi(c: Formula, h1: Formula, last1: Formula, h2: Formula, last2: Formula) -> bool:
    return c == ("B", *h1, *h2) and last1 == h2 and last2 == h1


def clash(x: Formula, y: Formula) -> bool:
    return x == ("N", *y) or y == ("N", *x)
