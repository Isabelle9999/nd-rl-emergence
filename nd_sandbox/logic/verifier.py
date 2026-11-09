"""the checker: one transition per line, folded over a proof by check"""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

from nd_sandbox.logic import rules
from nd_sandbox.logic.formulas import Formula, end

CHECK_VERSION = 2
REFS = {
    "PREM": 0,
    "ASSUME": 0,
    "REIT": 1,
    "ANDI": 2,
    "ANDE": 1,
    "ORI": 1,
    "IMPE": 2,
    "IFFE": 2,
    "IMPI": 1,
    "NEGI": 3,
    "NEGE": 3,
    "ORE": 3,
    "IFFI": 2,
}
LOCAL: dict[str, Callable[..., bool]] = {
    "REIT": rules.reit,
    "ANDI": rules.andi,
    "ANDE": rules.ande,
    "ORI": rules.ori,
    "IMPE": rules.impe,
    "IFFE": rules.iffe,
}
NUM = re.compile(r"[1-9][0-9]{0,8}")


class Result(NamedTuple):
    ok: bool
    line: int
    reason: str


@dataclass(frozen=True)
class State:
    goal: Formula
    prems: tuple[Formula, ...]
    # formula, open subproofs
    lines: tuple[tuple[Formula, tuple[int, ...]], ...] = ()
    # innermost last
    stack: tuple[int, ...] = ()


def header(t: list[str]) -> tuple[State, int] | None:
    j = end(t, 1)
    if t[:1] != ["GOAL"] or j < 0 or t[j : j + 1] != ["PREMS"]:
        return None
    goal, i = tuple(t[1:j]), j + 1
    prems: list[Formula] = []
    while t[i : i + 1] != ["START"]:
        j = end(t, i)
        if j < 0 or t[j : j + 1] != [";"]:
            return None
        prems.append(tuple(t[i:j]))
        i = j + 1
    return State(goal, tuple(prems)), i + 1


def split(line: list[str], k: int) -> tuple[Formula, str, list[int]] | None:
    if line == [str(k), "CLOSE"]:
        return (), "CLOSE", []
    j = end(line, 1)
    if line[:1] != [str(k)] or j < 0 or j == len(line):
        return None
    rule, refs = line[j], line[j + 1 :]
    if REFS.get(rule) != len(refs) or not all(NUM.fullmatch(r) for r in refs):
        return None
    return tuple(line[1:j]), rule, [int(r) for r in refs]


def seen(s: State, i: int, stack: tuple[int, ...]) -> bool:
    return i <= len(s.lines) and s.lines[i - 1][1] == stack[: len(s.lines[i - 1][1])]


def second(s: State, b: int) -> bool:
    # right after a close
    return b > 1 and not s.lines[b - 2][0]


def step(s: State, line: list[str]) -> State | str:
    k = len(s.lines) + 1
    p = split(line, k)
    if p is None:
        return "parse"
    f, rule, refs = p
    n = len(s.prems)
    if (rule == "PREM") != (k <= n) or (k <= n and f != s.prems[k - 1]):
        return "premise"
    if s.lines and not s.lines[-1][0] and rule != "ASSUME":
        return "discharge"
    stack = s.stack
    if rule == "ASSUME":
        return replace(s, lines=(*s.lines, (f, (*stack, k))), stack=(*stack, k))
    if rule == "CLOSE":
        if not stack:
            return "open"
        if second(s, stack[-1]):
            return "discharge"
        return replace(s, lines=(*s.lines, ((), stack)), stack=stack[:-1])
    if rule == "PREM" or rule in LOCAL:
        if not all(seen(s, i, stack) for i in refs):
            return "scope"
        if rule in LOCAL and not LOCAL[rule](f, *[s.lines[i - 1][0] for i in refs]):
            return "rule"
        return replace(s, lines=(*s.lines, (f, stack)))
    two = rule in ("ORE", "IFFI")
    b = refs[-1] if two else refs[0]
    if not stack or stack[-1] != b or second(s, b) != two:
        return "discharge"
    if two and s.lines[b - 2][1][-1] != refs[-2]:
        return "discharge"
    out = stack[:-1]
    inner = refs[1:] if rule in ("NEGI", "NEGE") else []
    outer = refs[:1] if rule == "ORE" else []
    if not all(seen(s, i, stack) for i in inner) or not all(seen(s, i, out) for i in outer):
        return "scope"
    c = [s.lines[i - 1][0] for i in refs]
    last = s.lines[-1][0]
    if rule == "IMPI":
        ok = rules.impi(f, c[0], last)
    elif rule == "NEGI":
        ok = rules.negi(f, *c)
    elif rule == "NEGE":
        ok = rules.nege(f, *c)
    elif rule == "ORE":
        ok = rules.ore(f, c[0], c[1], s.lines[b - 3][0], c[2], last)
    else:
        ok = rules.iffi(f, c[0], s.lines[b - 3][0], c[1], last)
    if not ok:
        return "rule"
    return replace(s, lines=(*s.lines, (f, out)), stack=out)


def finish(s: State) -> str:
    if len(s.lines) < len(s.prems):
        return "premise"
    if not s.lines[-1][0]:
        return "discharge"
    if s.stack:
        return "open"
    if s.lines[-1][0] != s.goal:
        return "goal"
    return ""


def check(text: str) -> Result:
    t = text.split()
    h = header(t)
    if h is None:
        return Result(False, 0, "parse")
    s, i = h
    while True:
        k = len(s.lines) + 1
        if s.lines and t[i:] == ["QED"]:
            r = finish(s)
            return Result(not r, k if r else 0, r)
        try:
            e = t.index(".", i)
        except ValueError:
            return Result(False, k, "parse")
        r = step(s, t[i:e])
        if isinstance(r, str):
            return Result(False, k, r)
        s, i = r, e + 1


def derived(text: str, start: int = 1) -> list[tuple[Formula, tuple[Formula, ...]]]:
    # an accepted proof only; lines before start are hypotheses
    t = text.split()
    h = header(t)
    assert h is not None
    s, i = h
    deps: list[frozenset[int]] = []
    out: list[tuple[Formula, tuple[Formula, ...]]] = []
    low = 0
    while t[i:] != ["QED"]:
        e = t.index(".", i)
        p = split(t[i:e], len(s.lines) + 1)
        assert p is not None
        f, rule, refs = p
        k = len(s.lines) + 1
        if k == start:
            # a second case starts inside its own subproof
            low = len(s.stack) + (k > 1 and not s.lines[-1][0])
        d = [deps[r - 1] for r in refs]
        x: frozenset[int]
        if rule in ("PREM", "ASSUME") or (k < start and f):
            x = frozenset([k])
        elif rule == "CLOSE":
            x = frozenset[int]()
        elif rule in LOCAL:
            x = frozenset[int]().union(*d)
        elif rule == "IMPI":
            x = deps[-1] - {refs[0]}
        elif rule in ("NEGI", "NEGE"):
            x = (d[1] | d[2]) - {refs[0]}
        elif rule == "ORE":
            x = d[0] | (deps[refs[2] - 3] - {refs[1]}) | (deps[-1] - {refs[2]})
        else:
            x = (deps[refs[1] - 3] - {refs[0]}) | (deps[-1] - {refs[1]})
        r = step(s, t[i:e])
        assert not isinstance(r, str)
        s, i = r, e + 1
        if len(s.stack) < low:
            break
        deps.append(x)
        if f and k >= start:
            out.append((f, tuple(s.lines[j - 1][0] for j in sorted(x))))
    return out
