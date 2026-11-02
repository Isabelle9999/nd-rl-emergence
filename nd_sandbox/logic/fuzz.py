"""the fuzz command: generated proofs, mutants of them and the oracle, against check and truth"""

import argparse
import random
import sys
from collections.abc import Sequence

from nd_sandbox.logic.formulas import ARITY
from nd_sandbox.logic.generator import Params, sample
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, check, header

# training distribution, then the ladder's
PARAMS = (Params(), Params(max_nesting=3, max_lines=16, n_distractors=1))
VOCAB = [*ARITY, *REFS, "CLOSE", ".", ";", "GOAL", "PREMS", "START", "QED", *map(str, range(1, 17))]
COVER = 0.95


def rows(text: str) -> tuple[list[str], list[list[str]]]:
    t = text.split()
    s = t.index("START") + 1
    return t[:s], [x.split() for x in " ".join(t[s:-1]).split(" .")][:-1]


def joined(head: list[str], ls: list[list[str]]) -> str:
    return " ".join([*head, *[" ".join([*x, "."]) for x in ls], "QED"])


def renum(ls: list[list[str]]) -> list[list[str]]:
    return [[str(i), *x[1:]] for i, x in enumerate(ls, 1)]


def mutants(text: str, other: list[str], rng: random.Random) -> list[str]:
    # one token replaced or deleted; one proof-level change
    t = text.split()
    i = rng.randrange(len(t))
    x = rng.choice([*(y for y in VOCAB if y != t[i]), ""])
    one = " ".join([*t[:i], *([x] if x else []), *t[i + 1 :]])
    head, ls = rows(text)
    i, kind = rng.randrange(len(ls)), rng.randrange(6)
    if kind == 0:
        m = ls[:i]
    elif kind == 1:
        m = renum(ls[:i] + ls[i + 1 :])
    elif kind == 2:
        m = renum(ls[: i + 1] + ls[i:])
    elif kind == 3:
        m = renum([*ls[:i], *ls[i + 1 : i + 2], ls[i], *ls[i + 2 :]])
    elif kind == 4:
        head, m = other, ls
    else:
        m = [list(x) for x in ls]
        r = next(j for j, y in enumerate(m[i]) if y in REFS or y == "CLOSE")
        if r + 1 < len(m[i]):
            m[i][rng.randrange(r + 1, len(m[i]))] = str(rng.randint(1, i + 1))
    return [one, joined(head, m)]


def main(argv: Sequence[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="python -m nd_sandbox.logic.fuzz")
    a.add_argument("--n", type=int, default=100_000, help="generated proofs")
    a.add_argument("--oracle", type=int, default=10_000, help="of them, sequents the oracle labels")
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args(argv)
    n, top, rng = int(args.n), min(int(args.oracle), int(args.n)), random.Random(int(args.seed))
    made = rejected = tried = accepted = invalid = 0
    known = unknown = bad = longer = deeper = missed = 0
    other = rows("GOAL p PREMS p ; START 1 p PREM . QED")[0]
    for _ in range(1000 * n):
        if made == n:
            break
        x = sample(rng, PARAMS[made % len(PARAMS)])
        if x is None:
            continue
        made += 1
        if not check(x.text).ok or not valid(x.goal, x.prems):
            rejected += 1
            print(f"rejected generator proof: {x.text}")
            continue
        for m in mutants(x.text, other, rng):
            if m == x.text:
                continue
            tried += 1
            h = header(m.split())
            if check(m).ok and h is not None:
                accepted += 1
                if not valid(h[0].goal, h[0].prems):
                    invalid += 1
                    print(f"accepted and invalid: {m}")
        other = rows(x.text)[0]
        if made <= top:
            got = search(x.goal, x.prems)
            known += got.known
            unknown += got.budget
            missed += not got.known and not got.budget
            bad += sum(not check(p).ok for p in got.proofs)
            longer += got.known and got.lines > x.lines
            deeper += not 0 <= got.nesting <= x.nesting
    cover = known / top if top else 1.0
    print(f"generator  {made} of {n} proofs, {rejected} rejected")
    print(f"mutants    {tried} tried, {accepted} accepted, {invalid} accepted and invalid")
    print(
        f"oracle     {top} sequents, {known} labelled, {unknown} over budget ({100 * cover:.2f}%)"
    )
    print(f"oracle     {bad} proofs rejected, {missed} missed, {longer} longer, {deeper} deeper")
    ok = made == n and not (rejected or invalid or bad or longer or deeper or missed)
    ok = ok and cover >= COVER
    print(f"FUZZ {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
