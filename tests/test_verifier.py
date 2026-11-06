"""the checker accepts the positive corpus and rejects the negative one with its reason and line"""

import random
import re
from pathlib import Path

import pytest

from nd_sandbox.bounds import ATOMS
from nd_sandbox.logic.formulas import ARITY
from nd_sandbox.logic.generator import Params, generate
from nd_sandbox.logic.search import search
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import REFS, Result, check, derived, finish, header, step

CORPUS = Path(__file__).parent / "corpus"
POS = sorted(CORPUS.glob("pos/*.txt"))
NEG = sorted(CORPUS.glob("neg/*.txt"))
DOCS = Path(__file__).parent.parent / "docs" / "format.md"
VOCAB = [*ARITY, *REFS, "CLOSE", ".", ";", "GOAL", "PREMS", "START", "QED", *map(str, range(1, 13))]


def proof(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(x for x in lines if not x.startswith("#"))


def expect(path: Path) -> Result:
    m = re.match(r"# (\w+) (\d+): ", path.read_text(encoding="utf-8"))
    assert m is not None, path
    return Result(False, int(m[2]), m[1])


@pytest.mark.parametrize("path", POS, ids=lambda p: p.stem)
def test_pos(path):
    text = proof(path)
    assert check(text) == Result(True, 0, "")
    h = header(text.split())
    assert h is not None
    assert valid(h[0].goal, h[0].prems)


@pytest.mark.parametrize("path", NEG, ids=lambda p: p.stem)
def test_neg(path):
    assert check(proof(path)) == expect(path)


def test_corpus_size():
    reasons = {expect(p).reason for p in NEG}
    assert reasons == {"parse", "scope", "rule", "discharge", "open", "goal", "premise"}
    assert len(POS) >= 30
    assert len(NEG) >= 30


def test_fold():
    for path in POS:
        t = proof(path).split()
        h = header(t)
        assert h is not None
        s, i = h
        while t[i] != "QED":
            e = t.index(".", i)
            r = step(s, t[i:e])
            assert not isinstance(r, str)
            assert step(s, t[i:e]) == r
            s, i = r, e + 1
        assert finish(s) == ""


def test_docs():
    blocks = re.findall(r"```\n(GOAL [^`<]*)```", DOCS.read_text(encoding="utf-8"))
    corpus = {" ".join(proof(p).split()) for p in POS}
    assert len(blocks) == 12
    for b in blocks:
        assert check(b) == Result(True, 0, "")
        assert " ".join(b.split()) in corpus


def test_mutants():
    for path in POS:
        t = proof(path).split()
        for i in range(len(t)):
            for x in [*VOCAB, None]:
                m = [*t[:i], *([] if x is None else [x]), *t[i + 1 :]]
                if m == t:
                    continue
                r = check(" ".join(m))
                assert r == ref(" ".join(m)), " ".join(m)
                if r.ok:
                    h = header(m)
                    assert h is not None
                    assert valid(h[0].goal, h[0].prems), " ".join(m)


def test_pure():
    texts = [proof(p) for p in [*POS, *NEG]]
    first = [check(x) for x in texts]
    order = list(range(len(texts)))
    random.Random(0).shuffle(order)
    again = {i: check(texts[i]) for i in order}
    assert [again[i] for i in range(len(texts))] == first


# reference checker
SYMS = {**dict.fromkeys(ATOMS, 0), "N": 1, "A": 2, "O": 2, "I": 2, "B": 2}
COUNT = {
    "PREM": 0,
    "ASSUME": 0,
    "REIT": 1,
    "ANDE": 1,
    "ORI": 1,
    "IMPI": 1,
    "ANDI": 2,
    "IMPE": 2,
    "IFFE": 2,
    "IFFI": 2,
    "NEGI": 3,
    "NEGE": 3,
    "ORE": 3,
}
SCOPED = ("IMPI", "NEGI", "NEGE", "ORE", "IFFI")


def tree(t, i):
    # tree and next index, or none
    if i >= len(t) or t[i] not in SYMS:
        return None
    kids, j = [], i + 1
    for _ in range(SYMS[t[i]]):
        r = tree(t, j)
        if r is None:
            return None
        kids.append(r[0])
        j = r[1]
    return (t[i], *kids), j


def fits(rule, c, a, b=None):
    return {
        "REIT": c == a,
        "ANDI": c == ("A", a, b),
        "ANDE": a[0] == "A" and c in a[1:],
        "ORI": c[0] == "O" and a in c[1:],
        "IMPE": a == ("I", b, c),
        "IFFE": a in (("B", b, c), ("B", c, b)),
    }[rule]


def ref(text):
    t = text.split()
    r = tree(t, 1) if t[:1] == ["GOAL"] else None
    if r is None or t[r[1] : r[1] + 1] != ["PREMS"]:
        return Result(False, 0, "parse")
    goal, i, prems = r[0], r[1] + 1, []
    while t[i : i + 1] != ["START"]:
        r = tree(t, i)
        if r is None or t[r[1] : r[1] + 1] != [";"]:
            return Result(False, 0, "parse")
        prems.append(r[0])
        i = r[1] + 1
    i += 1
    # formula and level
    lines = []
    # parent, open, first case, hypothesis
    subs = {}
    cur = pend = 0

    def ok(j, k):
        return (
            0 < j < k
            and lines[j - 1][0] is not None
            and (lines[j - 1][1] == 0 or subs[lines[j - 1][1]][1])
        )

    def last(b):
        return [f for f, lv in lines if lv == b and f is not None][-1]

    while True:
        k = len(lines) + 1
        if lines and t[i:] == ["QED"]:
            for bad, why in (
                (k <= len(prems), "premise"),
                (lines[-1][0] is None, "discharge"),
                (cur > 0, "open"),
                (lines[-1][0] != goal, "goal"),
            ):
                if bad:
                    return Result(False, k, why)
            return Result(True, 0, "")
        if "." not in t[i:]:
            return Result(False, k, "parse")
        e = t.index(".", i)
        x, i = t[i:e], e + 1
        f, rule, refs = None, "CLOSE", []
        if x != [str(k), "CLOSE"]:
            r = tree(x, 1) if x[:1] == [str(k)] else None
            if r is None or r[1] == len(x) or x[r[1]] not in COUNT:
                return Result(False, k, "parse")
            f, rule, nums = r[0], x[r[1]], x[r[1] + 1 :]
            if len(nums) != COUNT[rule] or not all(
                re.fullmatch(r"[1-9][0-9]{0,8}", n) for n in nums
            ):
                return Result(False, k, "parse")
            refs = [int(n) for n in nums]
        if (rule == "PREM" and (k > len(prems) or f != prems[k - 1])) or (
            rule != "PREM" and k <= len(prems)
        ):
            return Result(False, k, "premise")
        if pend and rule != "ASSUME":
            return Result(False, k, "discharge")
        if rule == "CLOSE":
            if not cur:
                return Result(False, k, "open")
            if subs[cur][2]:
                return Result(False, k, "discharge")
            subs[cur][1] = False
            lines.append((None, cur))
            pend, cur = cur, subs[cur][0]
        elif rule == "ASSUME":
            subs[k] = [cur, True, pend, f]
            lines.append((f, k))
            cur, pend = k, 0
        elif rule not in SCOPED:
            if not all(ok(j, k) for j in refs):
                return Result(False, k, "scope")
            if rule != "PREM" and not fits(rule, f, *[lines[j - 1][0] for j in refs]):
                return Result(False, k, "rule")
            lines.append((f, cur))
        else:
            two = rule in ("ORE", "IFFI")
            b = refs[-1] if two else refs[0]
            if b != cur or bool(subs[b][2]) != two or (two and subs[b][2] != refs[-2]):
                return Result(False, k, "discharge")
            if rule in ("NEGI", "NEGE") and not (ok(refs[1], k) and ok(refs[2], k)):
                return Result(False, k, "scope")
            subs[b][1] = False
            if rule == "ORE" and not ok(refs[0], k):
                return Result(False, k, "scope")
            h, z = subs[b][3], last(b)
            if rule == "IMPI":
                good = f == ("I", h, z)
            elif rule in ("NEGI", "NEGE"):
                u, w = lines[refs[1] - 1][0], lines[refs[2] - 1][0]
                good = u == ("N", w) or w == ("N", u)
                good = good and (f == ("N", h) if rule == "NEGI" else h == ("N", f))
            elif rule == "ORE":
                a = refs[1]
                good = lines[refs[0] - 1][0] == ("O", subs[a][3], h) and f == last(a) == z
            else:
                a = refs[0]
                good = f == ("B", subs[a][3], h) and last(a) == h and z == subs[a][3]
            if not good:
                return Result(False, k, "rule")
            cur = subs[b][0]
            lines.append((f, cur))


def rows(text):
    t = text.split()
    s = t.index("START") + 1
    return t[:s], [x.split() for x in " ".join(t[s:-1]).split(" .")][:-1]


def joined(head, ls):
    return " ".join([*head, *[" ".join([*x, "."]) for x in ls], "QED"])


def renum(ls):
    return [[str(i), *x[1:]] for i, x in enumerate(ls, 1)]


def test_reference():
    texts = [proof(p) for p in [*POS, *NEG]]
    heads = [rows(proof(p))[0] for p in POS]
    for p in POS:
        head, ls = rows(proof(p))
        texts += [joined(head, ls[:m]) for m in range(len(ls))]
        texts += [joined(h, ls) for h in heads]
        for i in range(len(ls)):
            texts.append(joined(head, renum(ls[:i] + ls[i + 1 :])))
            texts.append(joined(head, renum(ls[: i + 1] + ls[i:])))
            texts.append(joined(head, renum([*ls[:i], *ls[i + 1 : i + 2], ls[i], *ls[i + 2 :]])))
    for x in texts:
        r = check(x)
        assert r == ref(x), x
        if r.ok:
            h = header(x.split())
            assert h is not None
            assert valid(h[0].goal, h[0].prems), x


def test_derived():
    def d(name: str, start: int = 1) -> list[tuple[str, list[str]]]:
        out = derived(proof(CORPUS / name), start)
        return [(" ".join(f), [" ".join(p) for p in ps]) for f, ps in out]

    assert d("pos/ore.txt") == [
        ("O p q", ["O p q"]),
        ("I p r", ["I p r"]),
        ("I q r", ["I q r"]),
        ("p", ["p"]),
        ("r", ["I p r", "p"]),
        ("q", ["q"]),
        ("r", ["I q r", "q"]),
        ("r", ["O p q", "I p r", "I q r"]),
    ]
    assert d("pos/iffi.txt")[-1] == ("B p q", ["I p q", "I q p"])
    assert d("pos/iffi.txt")[3] == ("q", ["I p q", "p"])
    assert d("pos/contraposition.txt")[-2:] == [("N p", ["I p q", "N q"]), ("I N q N p", ["I p q"])]
    assert d("pos/unused-premise.txt") == [("q", ["q"]), ("p", ["p"])]
    assert d("pos/impi.txt", 3) == d("pos/impi.txt")[2:]
    assert d("pos/impi.txt", 5) == [("r", ["I q r", "q"])]
    assert d("pos/ore.txt", 5) == [("r", ["I p r", "p"])]
    assert d("pos/ore.txt", 7) == [("q", ["q"]), ("r", ["I q r", "q"])]
    assert d("pos/iffi.txt", 6) == [("q", ["q"]), ("p", ["I q p", "q"])]
    assert d("pos/contraposition.txt", 3) == [
        ("p", ["p"]),
        ("q", ["I p q", "p"]),
        ("N p", ["I p q", "N q"]),
    ]
    assert d("pos/contraposition.txt", 4) == [("q", ["I p q", "p"])]
    assert d("pos/impi.txt", 7) == []


def test_derived_sound():
    texts = [proof(p) for p in POS]
    texts += [
        x.text for x in generate(Params(max_nesting=3, max_lines=16, n_distractors=1), 500, 3)
    ]
    for text in texts:
        t = text.split()
        h = header(t)
        assert h is not None
        state, i = h
        while t[i:] != ["QED"]:
            e = t.index(".", i)
            r = step(state, t[i:e])
            assert not isinstance(r, str)
            state, i = r, e + 1
        out = derived(text)
        assert out[-1][0] == state.goal
        assert set(out[-1][1]) <= set(state.prems)
        lines = [(f, stack) for f, stack in state.lines if f]
        assert len(out) == len(lines)
        for (g, ps), (f, stack) in zip(out, lines, strict=True):
            allowed = {*state.prems, *(state.lines[j - 1][0] for j in stack)}
            assert g == f
            assert valid(g, ps)
            assert set(ps) <= allowed
        for a in range(2, len(state.lines) + 1):
            seg = derived(text, a)
            assert len(seg) <= len([f for f, _ in state.lines[a - 1 :] if f])
            assert all(valid(g, ps) for g, ps in seg)


def test_derived_bound():
    # a segment proves its sequent in no more lines and no deeper
    for x in generate(Params(max_nesting=3, max_lines=16, n_distractors=1), 60, 6):
        for a in range(1, x.lines + 1):
            for g, ps in derived(x.text, a):
                lab = search(g, ps)
                assert lab.known
                assert lab.lines <= x.lines
                assert lab.nesting <= x.nesting
