"""formulas as tuples of prefix tokens: parser, printer, parts, depth, keys, subsumption"""

from collections.abc import Sequence
from itertools import permutations

from nd_sandbox.bounds import ATOMS

Formula = tuple[str, ...]
ARITY = {**dict.fromkeys(ATOMS, 0), "N": 1, "A": 2, "O": 2, "I": 2, "B": 2}
RENAME: list[dict[str, str]] = [dict(zip(ATOMS, p, strict=True)) for p in permutations(ATOMS)]


def end(t: Sequence[str], i: int) -> int:
    # -1 if none
    need = 1
    while need:
        if i >= len(t) or t[i] not in ARITY:
            return -1
        need += ARITY[t[i]] - 1
        i += 1
    return i


def parse(text: str) -> Formula:
    t = text.split()
    if end(t, 0) != len(t):
        raise ValueError(f"not one formula: {text!r}")
    return tuple(t)


def show(f: Formula) -> str:
    return " ".join(f)


def parts(f: Formula) -> list[Formula]:
    if len(f) == 1:
        return []
    j = end(f, 1)
    return [f[1:j], f[j:]] if j < len(f) else [f[1:]]


def depth(f: Formula) -> int:
    st: list[int] = []
    for t in reversed(f):
        if ARITY[t] == 0:
            st.append(0)
        elif ARITY[t] == 1:
            st.append(st.pop() + 1)
        else:
            st.append(max(st.pop(), st.pop()) + 1)
    return st[0]


def key(goal: Formula, prems: Sequence[Formula]) -> str:
    out: list[str] = []
    for m in RENAME:
        g = show(tuple(m.get(t, t) for t in goal))
        ps = sorted(show(tuple(m.get(t, t) for t in p)) for p in prems)
        out.append(" ".join(["GOAL", g, "PREMS", *(f"{p} ;" for p in ps), "START"]))
    return min(out)


def match(p: Formula, f: Formula, s: dict[str, Formula]) -> dict[str, Formula] | None:
    # atoms of p as variables
    if len(p) == 1:
        if s.get(p[0], f) != f:
            return None
        return {**s, p[0]: f}
    if p[0] != f[0]:
        return None
    t: dict[str, Formula] | None = s
    for a, b in zip(parts(p), parts(f), strict=True):
        if t is None:
            return None
        t = match(a, b, t)
    return t


def covers(
    goal: Formula, prems: Sequence[Formula], tgoal: Formula, tprems: Sequence[Formula]
) -> bool:
    def go(i: int, s: dict[str, Formula]) -> bool:
        if i == len(prems):
            return True
        for q in dict.fromkeys(tprems):
            t = match(prems[i], q, s)
            if t is not None and go(i + 1, t):
                return True
        return False

    s = match(goal, tgoal, {})
    return s is not None and go(0, s)
