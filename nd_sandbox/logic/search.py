"""the oracle: goal-directed iterative-deepening search for minimal proofs"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from nd_sandbox.logic.formulas import Formula, parts, show

MAX_LINES = 16
BUDGET = 400_000

# formula, open subproofs, rule, references
Line = tuple[Formula, tuple[int, ...], str, tuple[int, ...]]
Path = frozenset[tuple[Formula, int]]


class St(NamedTuple):
    lines: tuple[Line, ...]
    stack: tuple[int, ...]


class Labels(NamedTuple):
    known: bool
    lines: int
    nesting: int
    proofs: tuple[str, ...]


Then = Callable[[St, int], None]
Two = Callable[[St, int, int], None]
UNKNOWN = Labels(False, 0, 0, ())


class BudgetError(Exception):
    pass


class Search:
    def __init__(self, goal: Formula, prems: Sequence[Formula], budget: int, negelim: bool):
        self.goal, self.prems, self.budget, self.negelim = goal, tuple(prems), budget, negelim
        self.cands: list[Formula] = []
        todo = [goal, *prems]
        while todo:
            f = todo.pop(0)
            if f not in self.cands:
                self.cands.append(f)
                todo += parts(f)
        self.cands += [("N", *f) for f in self.cands if ("N", *f) not in self.cands]
        self.parts = {f: parts(f) for f in self.cands}
        # goal -> (major, rule, minor)
        self.elim: dict[Formula, list[tuple[Formula, str, Formula]]] = {}
        for m, x in self.parts.items():
            for i, y in enumerate(x):
                rule = {"A": "ANDE", "I": "IMPE" if i else "", "B": "IFFE"}.get(m[0], "")
                if rule:
                    self.elim.setdefault(y, []).append(
                        (m, rule, x[1 - i] if rule != "ANDE" else ())
                    )
        self.ors = [(m, x) for m, x in self.parts.items() if m[0] == "O"]
        self.ticks = self.size = self.nest = 0
        self.found: dict[str, int] = {}
        self.dead: set[tuple[object, ...]] = set()
        self.reached: dict[frozenset[Formula], list[Formula]] = {}

    def run(self, size: int, nest: int) -> None:
        self.size, self.nest = size, nest
        lines = tuple((f, (), "PREM", ()) for f in self.prems)
        self.solve(St(lines, ()), self.goal, True, True, frozenset(), self.done)

    def done(self, st: St, _: int) -> None:
        body = " ".join(
            " ".join([str(k), *([show(f)] if f else []), r, *map(str, refs), "."])
            for k, (f, _, r, refs) in enumerate(st.lines, 1)
        )
        head = " ".join(["GOAL", show(self.goal), "PREMS", *(f"{show(p)} ;" for p in self.prems)])
        self.found[f"{head} START {body} QED"] = max(len(x[1]) for x in st.lines)

    def avail(self, st: St, f: Formula) -> int:
        for i in range(len(st.lines), 0, -1):
            g, sc, _, _ = st.lines[i - 1]
            if g == f and st.stack[: len(sc)] == sc:
                return i
        return 0

    def seen(self, st: St) -> frozenset[Formula]:
        return frozenset(f for f, sc, _, _ in st.lines if f and st.stack[: len(sc)] == sc)

    def grow(self, fs: list[Formula]) -> list[Formula]:
        out: list[Formula] = []
        todo = list(fs)
        while todo:
            f = todo.pop()
            if f not in out:
                out.append(f)
                x = self.parts.get(f) or parts(f)
                todo += x if f[0] in "AB" else x[1:] if f[0] == "I" else []
        return out

    def reach(self, seen: frozenset[Formula]) -> list[Formula]:
        # what elimination reaches from the lines in scope, also through both cases of a disjunction
        if seen not in self.reached:
            out = self.grow(list(seen))
            more = True
            while more:
                more = False
                for f in out:
                    if f[0] == "O":
                        x = self.parts.get(f) or parts(f)
                        right = self.grow([*out, x[1]])
                        new = [g for g in self.grow([*out, x[0]]) if g in right and g not in out]
                        if new:
                            out, more = self.grow(out + new), True
                            break
            self.reached[seen] = sorted(out)
        return self.reached[seen]

    def room(self, st: St, extra: int) -> bool:
        return len(st.lines) + extra + len(st.stack) <= self.size

    def add(self, st: St, f: Formula, r: str, refs: Sequence[int], k: Then) -> None:
        if self.room(st, 1):
            k(St((*st.lines, (f, st.stack, r, tuple(refs))), st.stack), len(st.lines) + 1)

    def assume(self, st: St, f: Formula, k: Then) -> None:
        a = len(st.lines) + 1
        if len(st.stack) < self.nest and self.room(st, 2):
            k(St((*st.lines, (f, (*st.stack, a), "ASSUME", ())), (*st.stack, a)), a)

    def close(self, st: St, f: Formula, r: str, refs: Sequence[int], k: Then) -> None:
        if len(st.lines) < self.size:
            out = st.stack[:-1]
            k(St((*st.lines, (f, out, r, tuple(refs))), out), len(st.lines) + 1)

    def solve(self, st: St, g: Formula, full: bool, last: bool, path: Path, k: Then) -> None:
        self.ticks += 1
        if self.ticks > self.budget:
            raise BudgetError
        i = self.avail(st, g)
        if i:
            if last and i != len(st.lines):
                self.add(st, g, "REIT", [i], k)
            else:
                k(st, i)
            return
        here = (g, len(st.stack))
        if here in path or not self.room(st, 1):
            return
        seen = self.seen(st)
        memo = (seen, len(st.stack), st.lines[-1][0] if st.lines else (), g, full, last)
        memo += (self.size - len(st.lines), self.nest, path)
        if memo in self.dead:
            return
        hit: list[bool] = []

        def then(s: St, i: int) -> None:
            hit.append(True)
            k(s, i)

        self.expand(st, seen, g, full, path | {here}, then)
        if not hit:
            self.dead.add(memo)

    def expand(
        self, st: St, seen: frozenset[Formula], g: Formula, full: bool, p: Path, k: Then
    ) -> None:
        r = self.reach(seen)
        n = ("N", *g)
        ante = [self.parts.get(f, parts(f))[0] for f in r if f[0] == "I"]
        near = g in r or n in r or ("N", *n) in r or n in ante
        if not full and not near and not any(f[0] == "O" for f in r):
            return
        x = self.parts.get(g) or parts(g)
        if full and g[0] == "A":
            self.solve(
                st,
                x[0],
                True,
                False,
                p,
                lambda s1, i: self.solve(
                    s1, x[1], True, False, p, lambda s2, j: self.add(s2, g, "ANDI", [i, j], k)
                ),
            )
        if full and g[0] == "O":
            for y in x:
                self.solve(st, y, True, False, p, lambda s1, i: self.add(s1, g, "ORI", [i], k))
        if full and g[0] == "I":
            self.assume(
                st,
                x[0],
                lambda s1, a: self.solve(
                    s1, x[1], True, True, p, lambda s2, _: self.close(s2, g, "IMPI", [a], k)
                ),
            )
        if full and g[0] == "N":
            self.assume(
                st,
                x[0],
                lambda s1, a: self.bot(
                    s1, p, lambda s2, i, j: self.close(s2, g, "NEGI", [a, i, j], k)
                ),
            )
        if full and g[0] == "B":
            self.cases(st, x, x[::-1], True, p, lambda s, a, b: self.close(s, g, "IFFI", [a, b], k))
        for m, rule, minor in self.elim.get(g, []):
            if rule == "ANDE":
                self.solve(st, m, False, False, p, lambda s1, i: self.add(s1, g, "ANDE", [i], k))
            else:
                self.solve(
                    st,
                    m,
                    False,
                    False,
                    p,
                    lambda s1, i, minor=minor, rule=rule: self.solve(
                        s1, minor, True, False, p, lambda s2, j: self.add(s2, g, rule, [i, j], k)
                    ),
                )
        for m, y in self.ors:
            # a disjunction reached by elimination, or by negation elimination from a line
            neg = (("N", *m) in r and ("N", *m) not in seen) or ("N", "N", *m) in r
            if (m in r or neg) and y[0] not in seen and y[1] not in seen:
                self.solve(
                    st,
                    m,
                    False,
                    False,
                    p,
                    lambda s1, d, y=y: self.cases(
                        s1,
                        y,
                        [g, g],
                        full,
                        p,
                        lambda s, a, b: self.close(s, g, "ORE", [d, a, b], k),
                    ),
                )
        if self.negelim and n not in seen and (full or near):
            self.assume(
                st,
                n,
                lambda s1, a: self.bot(
                    s1, p, lambda s2, i, j: self.close(s2, g, "NEGE", [a, i, j], k)
                ),
            )

    def lemmas(self, st: St, start: int, k: Callable[[St], None]) -> None:
        # elimination lines written before two cases open, so both cases can cite them
        k(st)
        for i, (h, sc, _, _) in enumerate(st.lines, 1):
            if not h or st.stack[: len(sc)] != sc or h[0] not in "AIB":
                continue
            x = self.parts.get(h) or parts(h)
            steps = [(x[0], "ANDE", [i]), (x[1], "ANDE", [i])] if h[0] == "A" else []
            for a, b in [x] if h[0] == "I" else [x, x[::-1]] if h[0] == "B" else []:
                if self.avail(st, a):
                    steps.append((b, "IMPE" if h[0] == "I" else "IFFE", [i, self.avail(st, a)]))
            for f, rule, refs in steps:
                j = self.cands.index(f) if f in self.cands else -1
                if j >= start and not self.avail(st, f) and self.room(st, 3):
                    line = (f, st.stack, rule, tuple(refs))
                    self.lemmas(St((*st.lines, line), st.stack), j + 1, k)

    def cases(
        self, st: St, hyps: Sequence[Formula], goals: Sequence[Formula], full: bool, p: Path, k: Two
    ) -> None:
        def second(s1: St, a: int) -> None:
            if self.room(s1, 1):
                c = St((*s1.lines, ((), s1.stack, "CLOSE", ())), s1.stack[:-1])
                self.assume(
                    c,
                    hyps[1],
                    lambda s2, b: self.solve(
                        s2, goals[1], full, True, p, lambda s3, _: k(s3, a, b)
                    ),
                )

        self.lemmas(
            st,
            0,
            lambda s0: self.assume(
                s0,
                hyps[0],
                lambda s1, a: self.solve(s1, goals[0], full, True, p, lambda s2, _: second(s2, a)),
            ),
        )

    def bot(self, st: St, path: Path, k: Two) -> None:
        here = ((), len(st.stack))
        if here in path:
            return
        p = path | {here}
        r = self.reach(self.seen(st))
        for m in r:
            if m[0] == "N":
                self.solve(
                    st,
                    m,
                    False,
                    False,
                    p,
                    lambda s1, j, y=m[1:]: self.solve(
                        s1, y, True, False, p, lambda s2, i: k(s2, i, j)
                    ),
                )


def search(
    goal: Formula,
    prems: Sequence[Formula],
    max_lines: int = MAX_LINES,
    budget: int = BUDGET,
    negelim: bool = True,
) -> Labels:
    s = Search(goal, prems, budget, negelim)
    try:
        for size in range(max(len(prems), 1), max_lines + 1):
            s.run(size, max_lines)
            if s.found:
                break
        else:
            return UNKNOWN
        best = dict(s.found)
        nesting = min(best.values())
        for n in range(nesting):
            s.found = {}
            for more in range(size + 1, max_lines + 1):
                s.run(more, n)
                if s.found:
                    break
            if s.found:
                nesting = n
                break
    except BudgetError:
        return UNKNOWN
    return Labels(True, size, nesting, tuple(sorted(best)))
