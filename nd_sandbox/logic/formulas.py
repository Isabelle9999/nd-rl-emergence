"""formulas as tuples of prefix tokens: parser, printer, immediate parts, depth, canonical keys"""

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
