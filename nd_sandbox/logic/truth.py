"""truth tables as bit masks over the frozen atoms: row r gives atom k the value of bit k of r"""

from collections.abc import Sequence

from nd_sandbox.bounds import ATOMS
from nd_sandbox.logic.formulas import Formula

ROWS = 1 << len(ATOMS)
FULL = (1 << ROWS) - 1
MASK = {a: sum(1 << r for r in range(ROWS) if r >> k & 1) for k, a in enumerate(ATOMS)}


def table(f: Formula) -> int:
    st: list[int] = []
    for t in reversed(f):
        if t in MASK:
            st.append(MASK[t])
        elif t == "N":
            st.append(FULL ^ st.pop())
        else:
            x, y = st.pop(), st.pop()
            st.append({"A": x & y, "O": x | y, "I": (FULL ^ x) | y, "B": FULL ^ x ^ y}[t])
    return st[0]


def valid(goal: Formula, prems: Sequence[Formula] = ()) -> bool:
    m = FULL
    for p in prems:
        m &= table(p)
    return (m & ~table(goal)) == 0
