"""the l* audit: the shortest candidate proofs by answer set programming, against the oracle"""

import argparse
import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import clingo

from nd_sandbox.data.splits import run, seq
from nd_sandbox.logic.formulas import Formula, parts, show
from nd_sandbox.logic.search import cands, search
from nd_sandbox.logic.verifier import check

LIMIT = 1_200_000
N = 30
SEED = 0
BUCKETS = ("n2", "n3", "n2-long", "n3-long", "long", "rule")

# lines 1..m are the premises; a free line has one rule, a formula unless it is a close,
# and one reference per slot of its rule
PROGRAM = """
free(L) :- L = m+1..k.
rule(assume;close;reit;andi;ande;ori;impe;iffe;impi;negi;nege;ore;iffi).
slots(reit,1;andi,2;ande,1;ori,1;impe,2;iffe,2;impi,1;negi,3;nege,3;ore,3;iffi,2).
slot(R,0..N-1) :- slots(R,N).
scope(impi;negi;nege;ore;iffi).

1 { r(L,R) : rule(R) } 1 :- free(L).
1 { f(L,F) : cand(F) } 1 :- free(L), not r(L,close).
f(L,F) :- prem(L,F).
1 { ref(L,S,J) : J = 1..L-1 } 1 :- r(L,R), slot(R,S).

% open assumptions after each line
open(L,L) :- r(L,assume).
open(L,A) :- open(L-1,A), free(L), not pop(L,A).
pop(L,A) :- r(L,R), scope(R), inner(L-1,A).
pop(L,A) :- r(L,close), inner(L-1,A).
above(L,A) :- open(L,A), open(L,B), B > A.
inner(L,A) :- open(L,A), not above(L,A).
some(L) :- open(L,_).
second(A) :- r(A,assume), r(A-1,close).
closer(C,A) :- r(C,close), inner(C-1,A).

% in scope before line L, or after the subproof line L ends
line(J) :- J = 1..k, not r(J,close).
badin(L,J) :- free(L), J < L, open(J,A), not open(L-1,A).
vin(L,J) :- free(L), line(J), J < L, not badin(L,J).
badout(L,J) :- free(L), J < L, open(J,A), not open(L,A).
vout(L,J) :- free(L), line(J), J < L, not badout(L,J).

cf(L,S,F) :- ref(L,S,J), f(J,F).
local(reit;andi;ande;ori;impe;iffe).
:- r(L,R), local(R), ref(L,S,J), not vin(L,J).

% subproofs and their cases
:- r(L,close), not some(L-1).  % implied; prunes
:- r(L,close), inner(L-1,A), second(A).
:- r(L,close), not r(L+1,assume).
:- r(k,close).  % implied; prunes
one(impi;negi;nege).
tworule(ore;iffi).
contra(negi;nege).
dis(L,0) :- r(L,R), one(R).
dis(L,2) :- r(L,ore).
dis(L,1) :- r(L,iffi).
:- dis(L,S), ref(L,S,B), not inner(L-1,B).
two(L) :- r(L,R), tworule(R).
:- dis(L,S), ref(L,S,B), two(L), not second(B).  % implied; prunes
:- dis(L,S), ref(L,S,B), not two(L), second(B).
:- r(L,ore), ref(L,2,B), ref(L,1,A), not closer(B-1,A).
:- r(L,iffi), ref(L,1,B), ref(L,0,A), not closer(B-1,A).
:- r(L,R), contra(R), ref(L,S,J), S > 0, not vin(L,J).
:- r(L,ore), ref(L,0,J), not vout(L,J).

% formulas
:- r(L,reit), cf(L,0,F), not f(L,F).
:- r(L,andi), cf(L,0,A), cf(L,1,B), f(L,C), not and(C,A,B).
:- r(L,ande), cf(L,0,X), f(L,C), not and(X,C,_), not and(X,_,C).
:- r(L,ori), cf(L,0,A), f(L,C), not or(C,A,_), not or(C,_,A).
:- r(L,impe), cf(L,0,M), cf(L,1,A), f(L,C), not imp(M,A,C).
:- r(L,iffe), cf(L,0,M), cf(L,1,A), f(L,C), not iff(M,A,C), not iff(M,C,A).
:- r(L,impi), cf(L,0,H), f(L-1,Y), f(L,C), not imp(C,H,Y).
:- r(L,impi), not f(L-1,_).  % implied; prunes
clash(X,Y) :- neg(X,Y), cand(Y).
clash(X,Y) :- neg(Y,X), cand(X).
:- r(L,R), contra(R), cf(L,1,X), cf(L,2,Y), not clash(X,Y).
:- r(L,negi), cf(L,0,H), f(L,C), not neg(C,H).
:- r(L,nege), cf(L,0,H), f(L,C), not neg(H,C).
:- r(L,ore), cf(L,0,D), cf(L,1,X), cf(L,2,Y), not or(D,X,Y).
:- r(L,ore), ref(L,2,B), f(L,C), not f(B-2,C).
:- r(L,ore), f(L,C), not f(L-1,C).
:- r(L,iffi), cf(L,0,X), cf(L,1,Y), f(L,C), not iff(C,X,Y).
:- r(L,iffi), ref(L,1,B), cf(L,1,Y), not f(B-2,Y).
:- r(L,iffi), cf(L,0,X), not f(L-1,X).

% the goal on the last line, every subproof closed
:- not f(k,G), goal(G).
:- some(k).
#show r/2.
#show f/2.
#show ref/3.
"""

NAMES = {"A": "and", "O": "or", "I": "imp", "B": "iff"}


def facts(goal: Formula, prems: Sequence[Formula]) -> tuple[str, list[Formula]]:
    # the oracle's candidates, numbered
    cs = cands(goal, prems)
    ix = {f: cs.index(f) for f in cs}
    out = [f"cand({i})." for i in ix.values()]
    for f, i in ix.items():
        p = parts(f)
        if f[0] == "N":
            out.append(f"neg({i},{ix[p[0]]}).")
        elif f[0] in NAMES and all(x in ix for x in p):
            out.append(f"{NAMES[f[0]]}({i},{ix[p[0]]},{ix[p[1]]}).")
    out += [f"prem({j},{ix[p]})." for j, p in enumerate(prems, 1)]
    out.append(f"goal({ix[goal]}).")
    return "\n".join(out), cs


def text(
    goal: Formula, prems: Sequence[Formula], cs: list[Formula], m: clingo.Model, k: int
) -> str:
    rule: dict[int, str] = {}
    form: dict[int, Formula] = {}
    refs: dict[int, dict[int, int]] = {}
    for s in m.symbols(shown=True):
        a = s.arguments
        if s.name == "r":
            rule[a[0].number] = a[1].name.upper()
        elif s.name == "f":
            form[a[0].number] = cs[a[1].number]
        else:
            refs.setdefault(a[0].number, {})[a[1].number] = a[2].number
    body = []
    for n in range(1, k + 1):
        f = [show(form[n])] if n in form else []
        rs = [str(refs[n][s]) for s in sorted(refs.get(n, {}))]
        body.append(" ".join([str(n), *f, rule.get(n, "PREM"), *rs, "."]))
    head = " ".join(["GOAL", show(goal), "PREMS", *(f"{show(p)} ;" for p in prems), "START"])
    return f"{head} {' '.join(body)} QED"


def solve(
    goal: Formula, prems: Sequence[Formula], k: int, limit: int, extra: str = ""
) -> tuple[bool | None, str, int]:
    # a candidate proof of exactly k lines: found, none, or None when the limit stops it
    fs, cs = facts(goal, prems)
    ctl = clingo.Control(
        [f"-c k={k}", f"-c m={len(prems)}", f"--solve-limit={max(limit, 1)}", "-Wnone"]
    )
    ctl.add("base", [], PROGRAM + fs + extra)
    ctl.ground([("base", [])])
    out = ""
    with ctl.solve(yield_=True) as h:
        for m in h:
            out = text(goal, prems, cs, m, k)
            break
        res = h.get()
    used = int(ctl.statistics["solving"]["solvers"]["conflicts"])
    return (True if out else None if res.unknown else False), out, used


def exact(goal: Formula, prems: Sequence[Formula], top: int, limit: int = LIMIT) -> int | None:
    # the fewest lines below top, or top; None when the limit runs out first
    left = limit
    for k in range(max(len(prems), 1), top):
        found, proof, used = solve(goal, prems, k, left)
        if found:
            if not check(proof).ok:
                raise RuntimeError(f"the solver's proof is rejected: {proof}")
            return k
        left -= used
        if found is None or left <= 0:
            return None
    return top


def one(r: dict[str, Any]) -> dict[str, Any]:
    g, ps = seq(r)
    lab = search(g, ps)
    if not lab.known or lab.lines != r["lines"]:
        raise RuntimeError(f"the oracle no longer gives this label: {r['key']}")
    return {"key": r["key"], "lines": lab.lines, "exact": exact(g, ps, lab.lines)}


def audit(
    rows: dict[str, list[dict[str, Any]]], n: int = N, seed: int = SEED, procs: int = 1
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for name in BUCKETS:
        rs = rows.get(name, [])
        pick = random.Random(f"{seed} {name}").sample(rs, min(n, len(rs)))
        out[name] = list(run(one, pick, procs))
    return out


def card(res: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "| bucket | audited | L* exact | shorter proof | unsettled | largest gap |",
        "|---|---|---|---|---|---|",
    ]
    for name, rs in res.items():
        done = [r for r in rs if r["exact"] is not None]
        gaps = [r["lines"] - r["exact"] for r in done]
        lines.append(
            f"| {name} | {len(rs)} | {gaps.count(0)} | {sum(g > 0 for g in gaps)} |"
            f" {len(rs) - len(done)} | {max(gaps, default=0)} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    rows = {
        p.stem: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        for p in a.data.glob("*.jsonl")
        if p.stem in BUCKETS
    }
    print(card(audit(rows, procs=a.procs)), end="")
