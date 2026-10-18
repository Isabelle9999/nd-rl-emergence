"""provability without negation elimination: a contraction-free sequent prover for minimal logic"""

from collections.abc import Sequence

from nd_sandbox.logic.formulas import Formula, parts

# an atom, or (connective, *parts)
Tree = str | tuple["Tree", ...]
F = "f"


def tree(f: Formula) -> Tree:
    # not as an implication into a fresh atom, the biconditional as two implications
    x = [tree(y) for y in parts(f)]
    if not x:
        return f[0]
    if f[0] == "N":
        return ("I", x[0], F)
    if f[0] == "B":
        return ("A", ("I", x[0], x[1]), ("I", x[1], x[0]))
    return (f[0], *x)


Memo = dict[tuple[frozenset[Tree], Tree], bool]


def prove(gam: frozenset[Tree], g: Tree, memo: Memo) -> bool:
    # one memo per decision, so nothing outlives it
    if (gam, g) not in memo:
        memo[gam, g] = rules(gam, g, memo)
    return memo[gam, g]


def rules(gam: frozenset[Tree], g: Tree, memo: Memo) -> bool:
    if g in gam:
        return True
    for a in gam:
        if isinstance(a, str):
            continue
        rest = gam - {a}
        if a[0] == "A":
            return prove(rest | {a[1], a[2]}, g, memo)
        if a[0] == "O":
            return prove(rest | {a[1]}, g, memo) and prove(rest | {a[2]}, g, memo)
        b, c = a[1], a[2]
        if isinstance(b, str):
            if b in gam:
                return prove(rest | {c}, g, memo)
        elif b[0] == "A":
            return prove(rest | {("I", b[1], ("I", b[2], c))}, g, memo)
        elif b[0] == "O":
            return prove(rest | {("I", b[1], c), ("I", b[2], c)}, g, memo)
    if not isinstance(g, str):
        if g[0] == "A":
            return prove(gam, g[1], memo) and prove(gam, g[2], memo)
        if g[0] == "I":
            return prove(gam | {g[1]}, g[2], memo)
        if prove(gam, g[1], memo) or prove(gam, g[2], memo):
            return True
    for a in gam:
        if not isinstance(a, str) and not isinstance(a[1], str) and a[1][0] == "I":
            rest = gam - {a}
            d = a[1]
            if prove(rest | {("I", d[2], a[2])}, d, memo) and prove(rest | {a[2]}, g, memo):
                return True
    return False


def needs_negelim(goal: Formula, prems: Sequence[Formula]) -> bool:
    return not prove(frozenset(tree(p) for p in prems), tree(goal), {})
