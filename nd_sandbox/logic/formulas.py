"""formulas as tuples of prefix tokens: the parser, the printer, the immediate parts"""

from collections.abc import Sequence

from nd_sandbox.bounds import ATOMS

Formula = tuple[str, ...]
ARITY = {**dict.fromkeys(ATOMS, 0), "N": 1, "A": 2, "O": 2, "I": 2, "B": 2}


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
