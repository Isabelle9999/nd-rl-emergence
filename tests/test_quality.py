"""proof quality on hand-computed values: the tree edit distance against a plain recursion, the
nearest training skeleton against brute force, the row and arm statistics, the command on the
augmentation fixture"""

import json
import random
import re
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from test_augment import IMPI, UNSOUND, home, proof, read, row, sha

from nd_sandbox.data import augment
from nd_sandbox.data.augment import FILES, Tree, draw, tree
from nd_sandbox.data.splits import seq
from nd_sandbox.eval import quality
from nd_sandbox.eval.quality import arm, measure, nearest, ted, training
from nd_sandbox.logic.search import Labels, search
from nd_sandbox.logic.verifier import Result
from nd_sandbox.model import sft

# docs/format.md conditional elimination, with an unused reiteration, with a cited one
PLAIN = "GOAL q PREMS p ; I p q ; START 1 p PREM . 2 I p q PREM . 3 q IMPE 2 1 . QED"
EXTRA = "GOAL q PREMS p ; I p q ; START 1 p PREM . 2 I p q PREM . 3 p REIT 1 . 4 q IMPE 2 1 . QED"
CITED = EXTRA.replace("4 q IMPE 2 1", "4 q IMPE 2 3")
ANDI = "GOAL A q p PREMS p ; q ; START 1 p PREM . 2 q PREM . 3 A q p ANDI 2 1 . QED"
LABELS = ("a", "b", "c")


def rand(rng: random.Random, n: int) -> Tree:
    # n nodes over three labels
    if n == 1:
        return rng.choice(LABELS)
    k = rng.randint(1, n - 1)
    cuts = [0, *sorted(rng.sample(range(1, n - 1), k - 1)), n - 1]
    return (rng.choice(LABELS), *(rand(rng, b - a) for a, b in pairwise(cuts)))


def plain(a: Tree, b: Tree) -> int:
    # forests as tuples of trees, split at their rightmost roots
    def kids(x: Tree) -> tuple[Tree, ...]:
        return () if isinstance(x, str) else x[1:]

    def lab(x: Tree) -> Tree:
        return x if isinstance(x, str) else x[0]

    def size(f: tuple[Tree, ...]) -> int:
        return sum(1 + size(kids(x)) for x in f)

    @cache
    def fd(f: tuple[Tree, ...], g: tuple[Tree, ...]) -> int:
        if not f or not g:
            return size(f) + size(g)
        x, y = f[-1], g[-1]
        return min(
            fd(f[:-1] + kids(x), g) + 1,
            fd(f, g[:-1] + kids(y)) + 1,
            fd(kids(x), kids(y)) + fd(f[:-1], g[:-1]) + (lab(x) != lab(y)),
        )

    return fd((a,), (b,))


def full(t: str) -> dict[str, Any]:
    return {**row(t), "text": t}


def lines(path: Path, texts: list[str]) -> None:
    path.write_bytes("".join(json.dumps(full(t)) + "\n" for t in texts).encode())


def test_ted():
    t = tree(IMPI)[0]
    assert ted(t, t) == 0
    assert ted(("ANDI", "PREM", "PREM"), ("IMPE", "PREM", "PREM")) == 1
    a, b = ("IMPE", "PREM", "PREM"), ("IMPE", "PREM", ("IMPE", "PREM", "PREM"))
    assert ted(a, b) == ted(b, a) == 2
    f = ("f", ("d", "a", ("c", "b")), "e")
    g = ("f", ("c", ("d", "a", "b")), "e")
    assert ted(f, g) == ted(g, f) == 2
    assert ted("a", f) == 5


def test_ted_matches_recursion():
    rng = random.Random(0)
    for _ in range(300):
        a, b = rand(rng, rng.randint(1, 7)), rand(rng, rng.randint(1, 7))
        assert ted(a, b) == ted(b, a) == plain(a, b)


def test_nearest():
    rng = random.Random(1)
    for _ in range(50):
        pool = {draw(u): u for u in (rand(rng, rng.randint(1, 7)) for _ in range(12))}
        t = rand(rng, rng.randint(1, 7))
        assert nearest(t, pool) == min(ted(t, u) for u in pool.values())
        assert nearest(next(iter(pool.values())), pool) == 0


def test_rows(monkeypatch: pytest.MonkeyPatch):
    want = {"lines": 4, "lstar": 3, "gap": 1, "redundant": 1}
    assert measure(full(EXTRA), {}) == want
    # both cases reiterate the premise; every line reached
    ore = proof("ore-reit-outer")
    assert measure(full(ore), {}) == {"lines": 8, "lstar": 3, "gap": 5, "redundant": 0}
    # a premise no line cites is not redundant
    assert measure(full(proof("unused-premise")), {})["redundant"] == 0
    r = row(IMPI)
    best = search(*seq(r)).proofs[0]
    assert measure({**r, "text": best}, {}) == {"lines": 6, "lstar": 6, "gap": 0, "redundant": 0}
    # one search per sequent
    memo: dict[Any, int | None] = {}
    measure(full(PLAIN), memo)
    assert memo == {seq(row(PLAIN)): 3}
    monkeypatch.setattr(quality, "search", lambda *a: Labels(False, 0, 0, ()))
    assert measure(full(EXTRA), memo)["gap"] == 1
    got = measure(full(EXTRA), {})
    assert got == {**want, "lstar": None, "gap": None}
    x = arm([full(EXTRA)], {draw(tree(PLAIN)[0]): tree(PLAIN)[0]}, {})
    assert (x["unknown"], x["mean gap"], x["gaps"]) == (1, None, {})
    # rejected, and accepted with an invalid sequent: the halt
    with pytest.raises(ValueError, match=r"rejected \(.*\): " + re.escape(UNSOUND)):
        measure(full(UNSOUND), {})
    monkeypatch.setattr(augment, "check", lambda t: Result(True, 0, ""))
    with pytest.raises(RuntimeError, match=re.escape("accepted and invalid: " + UNSOUND)):
        measure(full(UNSOUND), {})


def test_arm_stats(tmp_path: Path):
    lines(tmp_path / "train.jsonl", [PLAIN, ANDI])
    pool, d = training(tmp_path / "train.jsonl", 2)
    assert set(pool) == {"IMPE(PREM PREM)", "ANDI(PREM PREM)"}
    assert d == sha(tmp_path / "train.jsonl")
    assert training(tmp_path / "train.jsonl", 1)[1] != d
    for n in (0, 3):
        with pytest.raises(ValueError, match=f"rows, train_size {n}"):
            training(tmp_path / "train.jsonl", n)
    rows = [full(t) for t in (PLAIN, EXTRA, CITED, IMPI)]
    # distances 0, 0, 1 (a reiteration) and 4 (impi, assume and the inner impe and hyp deleted)
    assert arm(rows, pool, {}) == {
        "rows": 4,
        "theorems": 2,
        "mean gap": 0.5,
        "gap below 0": 0,
        "unknown": 0,
        "mean redundant": 0.25,
        "with redundant": 1,
        "skeletons": 3,
        "diversity": 0.75,
        "per theorem": 1.5,
        "mean distance": 1.25,
        "gaps": {"0": 2, "1": 2},
        "distances": {"0": 2, "1": 1, "4": 1},
    }
    # l* above the proof's own length
    memo: dict[Any, int | None] = {seq(rows[0]): 4}
    x = arm(rows[:1], pool, memo)
    assert (x["mean gap"], x["gap below 0"], x["gaps"]) == (-1.0, 1, {"-1": 1})
    empty = arm([], pool, {})
    assert (empty["rows"], empty["diversity"], empty["mean distance"]) == (0, None, None)


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(augment, "SHARD", 300)
    data, runs = home(tmp_path)
    card = augment.build(runs, data)
    lines(data / "train.jsonl", [PLAIN, ANDI, IMPI])
    md = tmp_path / "card.md"
    d = training(data / "train.jsonl", 2)[1]
    md.write_text(card + f"| train.jsonl | 2 | `{d}` |\n", "utf-8")
    monkeypatch.setattr(sft, "CARD", md)
    out = tmp_path / "out"
    args = [f"--data={data}", "--train_size=2", f"--out={out}"]
    q = quality.main(args)
    got = json.loads((out / "quality.json").read_bytes())
    assert got == q
    # by hand: contraposition twice, the second with a cited reiteration, one line over its l*
    # of 6; excluded middle, its deep form, negi-in-impi and ore-in-impi once each, at l*; every
    # line reached; the two excluded middles one skeleton. distances to impe or andi over two
    # premises: three nodes mapped, the rest deleted, one relabel per mapped node not matching;
    # 6 and 7 for contraposition (impe, prem and a hyp mapped), 9 each excluded middle, 6
    # negi-in-impi, 10 ore-in-impi
    assert got["arms"]["rl"] == {
        "rows": 6,
        "theorems": 5,
        "mean gap": 1 / 6,
        "gap below 0": 0,
        "unknown": 0,
        "mean redundant": 0.0,
        "with redundant": 0,
        "skeletons": 5,
        "diversity": 5 / 6,
        "per theorem": 1.2,
        "mean distance": 47 / 6,
        "gaps": {"0": 5, "1": 1},
        "distances": {"6": 2, "7": 1, "9": 2, "10": 1},
    }
    # by hand: the oracle's six at l*, every line reached; contraposition 6, negi-in-impi 6,
    # ore-in-impi 10, excluded middle 9, its deep form twice at 9 (an inner negation
    # introduction, the excluded middle's skeleton, and an inner elimination)
    assert got["arms"]["oracle"] == {
        "rows": 6,
        "theorems": 5,
        "mean gap": 0.0,
        "gap below 0": 0,
        "unknown": 0,
        "mean redundant": 0.0,
        "with redundant": 0,
        "skeletons": 5,
        "diversity": 5 / 6,
        "per theorem": 1.2,
        "mean distance": 49 / 6,
        "gaps": {"0": 6},
        "distances": {"6": 2, "9": 3, "10": 1},
    }
    # by hand: six generator proofs of six theorems, every line reached; impe over two premises
    # at l* 3, distance 0; ande of an impe at l* 4, 1; ori and ande of a premise at l* 2, 2 each
    # (a relabel, a premise inserted); an iffi whose second case conjoins the premises, one line
    # over its l* of 7, 5 (andi and its premises mapped); a negation elimination whose
    # contradiction comes by ande and impe, three over its l* of 4, 4 (impe and two premises)
    assert got["arms"]["gen"] == {
        "rows": 6,
        "theorems": 6,
        "mean gap": 2 / 3,
        "gap below 0": 0,
        "unknown": 0,
        "mean redundant": 0.0,
        "with redundant": 0,
        "skeletons": 6,
        "diversity": 1.0,
        "per theorem": 1.0,
        "mean distance": 7 / 3,
        "gaps": {"0": 4, "1": 1, "3": 1},
        "distances": {"0": 1, "1": 1, "2": 2, "4": 1, "5": 1},
    }
    assert got["inputs"] == {
        **{f: {"rows": len(read(data / f)), "sha256": sha(data / f)} for f in FILES.values()},
        "train.jsonl": {"rows": 2, "sha256": d},
    }
    assert got["training skeletons"] == 2
    n = got["arms"]["rl"]["rows"]
    assert all(x["rows"] == n for x in got["arms"].values())
    page = (out / "quality.md").read_text(encoding="utf-8")
    assert page.startswith("the first 2 rows of train.jsonl, 2 skeletons\n")
    assert f"| rl | {n} | " in page
    raw = {f: (out / f).read_bytes() for f in ("quality.md", "quality.json")}
    quality.main(args)
    assert {f: (out / f).read_bytes() for f in raw} == raw
    # an arm file listed with another digest, or the training prefix at another size
    bad = tmp_path / "bad"
    md.write_text(card.replace(sha(data / FILES["rl"]), "0" * 64), "utf-8")
    with pytest.raises(ValueError, match=r"h2-rl\.jsonl: \d+ rows, sha256 \w+, the card has 0+"):
        quality.main([f"--data={data}", "--train_size=2", f"--out={bad}"])
    md.write_text(card, "utf-8")
    with pytest.raises(RuntimeError, match=r"train\.jsonl: 2 rows, .* not in the card"):
        quality.main([f"--data={data}", "--train_size=2", f"--out={bad}"])
    assert not bad.exists()
