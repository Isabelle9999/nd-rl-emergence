"""skeleton-first proof sampling: a rule tree, formulas by unification, then fitch lines"""

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

from nd_sandbox.bounds import ATOMS, K_TRAIN, MAX_DEPTH, N_TRAIN
from nd_sandbox.logic.formulas import Formula, depth, key, show
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check

# a variable is an int, an atom a str, a compound (connective, *parts)
Term = int | str | tuple["Term", ...]
WEIGHTS = {
    "prem": 3.0,
    "hyp": 3.0,
    "ANDI": 1.0,
    "ANDE": 1.0,
    "ORI": 1.0,
    "IMPE": 1.0,
    "IFFE": 0.5,
    "IMPI": 1.0,
    "NEGI": 0.5,
    "NEGE": 0.5,
    "ORE": 0.5,
    "IFFI": 0.5,
}
SCOPE = ("IMPI", "NEGI", "NEGE", "ORE", "IFFI")


@dataclass(frozen=True)
class Params:
    n_atoms: int = len(ATOMS)
    max_depth: int = MAX_DEPTH
    max_lines: int = K_TRAIN
    max_nesting: int = N_TRAIN
    n_premises: int = 3
    n_distractors: int = 0
    weights: dict[str, float] = field(default_factory=lambda: dict(WEIGHTS))


class Proof(NamedTuple):
    text: str
    goal: Formula
    prems: tuple[Formula, ...]
    lines: int
    nesting: int
    key: str


@dataclass
class Node:
    rule: str
    c: Term
    kids: list["Node"] = field(default_factory=list["Node"])
    # assumption, hypothesis id, nodes inside
    subs: list[tuple[Term, int, list["Node"]]] = field(
        default_factory=list[tuple[Term, int, list["Node"]]]
    )
    ref: int = 0


class Sampler:
    def __init__(self, rng: random.Random, p: Params) -> None:
        self.rng, self.p = rng, p
        self.bind: dict[int, Term] = {}
        self.trail: list[int] = []
        self.hyps: dict[int, Term] = {}
        self.fresh = 0
        self.nodes = 0

    def var(self) -> int:
        self.fresh += 1
        return self.fresh

    def walk(self, t: Term) -> Term:
        while isinstance(t, int) and t in self.bind:
            t = self.bind[t]
        return t

    def occurs(self, v: int, t: Term) -> bool:
        t = self.walk(t)
        if isinstance(t, tuple):
            return any(self.occurs(v, x) for x in t[1:])
        return t == v

    def unify(self, a: Term, b: Term) -> bool:
        a, b = self.walk(a), self.walk(b)
        if a == b:
            return True
        if isinstance(a, int) or isinstance(b, int):
            v, t = (a, b) if isinstance(a, int) else (b, a)
            assert isinstance(v, int)
            if self.occurs(v, t):
                return False
            self.bind[v] = t
            self.trail.append(v)
            return True
        if isinstance(a, str) or isinstance(b, str) or a[0] != b[0]:
            return False
        return all(self.unify(x, y) for x, y in zip(a[1:], b[1:], strict=True))

    def undo(self, mark: int) -> None:
        while len(self.trail) > mark:
            del self.bind[self.trail.pop()]

    def node(self, c: Term, scope: list[int], nest: int, root: bool = False) -> Node:
        self.nodes += 1
        w = dict(self.p.weights)
        if root:
            w["prem"] = w["hyp"] = 0.0
        if not scope:
            w["hyp"] = 0.0
        if nest >= self.p.max_nesting:
            for r in SCOPE:
                w[r] = 0.0
        if self.nodes > self.p.max_lines:
            w = {"prem": 1.0, "hyp": w["hyp"]}
        while any(w.values()):
            r = self.rng.choices(list(w), list(w.values()))[0]
            w[r] = 0.0
            mark = len(self.trail)
            n = self.try_rule(r, c, scope, nest)
            if n is not None:
                return n
            self.undo(mark)
        return Node("prem", c)

    def try_rule(self, r: str, c: Term, scope: list[int], nest: int) -> Node | None:
        x, y = self.var(), self.var()
        if r == "prem":
            return Node("prem", c)
        if r == "hyp":
            for h in self.rng.sample(scope, len(scope)):
                mark = len(self.trail)
                if self.unify(c, self.hyps[h]):
                    return Node("hyp", c, ref=h)
                self.undo(mark)
            return None
        side = self.rng.random() < 0.5
        if r == "ANDE":
            return Node(r, c, [self.node(("A", c, y) if side else ("A", y, c), scope, nest)])
        if r == "IMPE":
            return Node(r, c, [self.node(("I", x, c), scope, nest), self.node(x, scope, nest)])
        if r == "IFFE":
            major = ("B", x, c) if side else ("B", c, x)
            return Node(r, c, [self.node(major, scope, nest), self.node(x, scope, nest)])
        if r == "NEGE":
            return self.scope(r, c, [(("N", c), [y, ("N", y)])], [], scope, nest)
        if r == "ORE":
            return self.scope(r, c, [(x, [c]), (y, [c])], [("O", x, y)], scope, nest)
        shape = {"ANDI": "A", "ORI": "O", "IMPI": "I", "NEGI": "N", "IFFI": "B"}[r]
        if not self.unify(c, (shape, x) if shape == "N" else (shape, x, y)):
            return None
        if r == "ANDI":
            return Node(r, c, [self.node(x, scope, nest), self.node(y, scope, nest)])
        if r == "ORI":
            return Node(r, c, [self.node(x if side else y, scope, nest)])
        if r == "IMPI":
            return self.scope(r, c, [(x, [y])], [], scope, nest)
        if r == "NEGI":
            z = self.var()
            return self.scope(r, c, [(x, [z, ("N", z)])], [], scope, nest)
        return self.scope(r, c, [(x, [y]), (y, [x])], [], scope, nest)

    def scope(
        self,
        r: str,
        c: Term,
        subs: list[tuple[Term, list[Term]]],
        outer: list[Term],
        scope: list[int],
        nest: int,
    ) -> Node:
        n = Node(r, c, [self.node(t, scope, nest) for t in outer])
        for h, inside in subs:
            hid = self.var()
            self.hyps[hid] = h
            n.subs.append((h, hid, [self.node(t, [*scope, hid], nest + 1) for t in inside]))
        return n

    def formula(self, t: Term) -> Formula:
        t = self.walk(t)
        if isinstance(t, int):
            self.bind[t] = self.rng.choice(ATOMS[: self.p.n_atoms])
            return self.formula(t)
        if isinstance(t, str):
            return (t,)
        return (str(t[0]), *[x for s in t[1:] for x in self.formula(s)])


def rand(rng: random.Random, n_atoms: int, d: int) -> Formula:
    if d == 0 or rng.random() < 0.25:
        return (rng.choice(ATOMS[:n_atoms]),)
    op = rng.choice("NAOIB")
    if op == "N":
        return ("N", *rand(rng, n_atoms, d - 1))
    return (op, *rand(rng, n_atoms, d - 1), *rand(rng, n_atoms, d - 1))


def leaves(n: Node, s: Sampler, out: list[Formula]) -> None:
    if n.rule == "prem" and s.formula(n.c) not in out:
        out.append(s.formula(n.c))
    for k in [*n.kids, *[k for sub in n.subs for k in sub[2]]]:
        leaves(k, s, out)


def sample(rng: random.Random, p: Params) -> Proof | None:
    s = Sampler(rng, p)
    root = s.node(s.var(), [], 0, root=True)
    goal = s.formula(root.c)
    prems: list[Formula] = []
    leaves(root, s, prems)
    if len(prems) > p.n_premises:
        return None
    target = len(prems) + p.n_distractors
    while len(prems) < target:
        f = rand(rng, p.n_atoms, p.max_depth)
        if f not in prems:
            prems.append(f)
    rng.shuffle(prems)
    if any(depth(f) > p.max_depth for f in [goal, *prems]):
        return None
    lines: list[str] = [f"{show(f)} PREM" for f in prems]
    hl: dict[int, int] = {}
    deep = [0]

    def emit(text: str) -> int:
        lines.append(text)
        return len(lines)

    def lin(n: Node, nest: int) -> int:
        if n.rule == "prem":
            return prems.index(s.formula(n.c)) + 1
        if n.rule == "hyp":
            return hl[n.ref]
        refs = [lin(k, nest) for k in n.kids]
        for i, (h, hid, inside) in enumerate(n.subs):
            if i:
                emit("CLOSE")
            a = hl[hid] = emit(f"{show(s.formula(h))} ASSUME")
            deep[0] = max(deep[0], nest + 1)
            got = [lin(k, nest + 1) for k in inside]
            if n.rule in ("IMPI", "ORE", "IFFI") and got[0] != len(lines):
                emit(f"{show(s.formula(inside[0].c))} REIT {got[0]}")
            refs += [a, *got] if n.rule in ("NEGI", "NEGE") else [a]
        return emit(" ".join([show(s.formula(n.c)), n.rule, *map(str, refs)]))

    last = lin(root, 0)
    assert last == len(lines)
    if len(lines) > p.max_lines:
        return None
    body = " ".join(f"{i} {t} ." for i, t in enumerate(lines, 1))
    head = " ".join(["GOAL", show(goal), "PREMS", *(f"{show(f)} ;" for f in prems), "START"])
    return Proof(f"{head} {body} QED", goal, tuple(prems), len(lines), deep[0], key(goal, prems))


def generate(p: Params, n: int, seed: int) -> list[Proof]:
    rng = random.Random(seed)
    out: list[Proof] = []
    for _ in range(1000 * n):
        if len(out) == n:
            break
        x = sample(rng, p)
        if x is None:
            continue
        r = check(x.text)
        if not r.ok:
            raise RuntimeError(f"generator proof rejected ({r.reason} {r.line}): {x.text}")
        if not valid(x.goal, x.prems):
            raise RuntimeError(f"accepted proof of an invalid sequent: {x.text}")
        out.append(x)
    if len(out) < n:
        raise ValueError(f"{len(out)} of {n} proofs in {1000 * n} attempts: {p}")
    return out


def card(p: Params, n: int, seed: int) -> str:
    # histograms of n generated proofs, as markdown tables
    out = generate(p, n, seed)
    rules = Counter(t for x in out for t in x.text.split() if t in REFS or t == "CLOSE")
    rows: list[str] = []
    for name, c in (
        ("lines", Counter(x.lines for x in out)),
        ("nesting", Counter(x.nesting for x in out)),
        ("premises", Counter(len(x.prems) for x in out)),
    ):
        rows += table(name, "proofs", {str(k): c[k] for k in sorted(c)})
    return "\n".join(rows + table("rule", "lines", {r: rules[r] for r in [*REFS, "CLOSE"]}))


def table(name: str, what: str, c: dict[str, int]) -> list[str]:
    return [
        "| " + " | ".join([name, *c]) + " |",
        "|---" * (len(c) + 1) + "|",
        "| " + " | ".join([what, *map(str, c.values())]) + " |",
        "",
    ]
