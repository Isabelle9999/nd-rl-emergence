"""rollouts on cpu: the prompt passk samples from, the stop at qed, the length limits, one generate
call per prompt length, seeds, log-probabilities against exact likelihood, entropies"""

import hashlib
import json
import os
import re
from itertools import count
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.nn import functional

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.splits import Index, seq
from nd_sandbox.data.tokenizer import IDS, PAD, decode, encode
from nd_sandbox.eval.likelihood import logprob
from nd_sandbox.eval.passk import sample
from nd_sandbox.logic.formulas import covers, key, show
from nd_sandbox.logic.verifier import header
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.rl import rollout as rl
from nd_sandbox.rl.rollout import logps, pack, prompt, rollout

CORPUS = Path(__file__).parent / "corpus"
CARD = Path(__file__).parent.parent / "docs" / "data.md"
# one sequent per fake row
FRESH = count(1)
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps]}


def tiny(block_size: int = BLOCK_SIZE) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=block_size)).eval()


def seeded(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_prompt_matches_passk():
    m = tiny(16)
    for name in ("pos/impe.txt", "pos/ande-left.txt", "pos/goal-is-premise.txt"):
        r = row(proof(name))
        assert proof(name).startswith(prompt(r) + " ")
        for text in sample(m, r, 0, 3):
            assert text.startswith(prompt(r) + " ")


def test_stop_at_qed():
    m = tiny()
    rows = [row(proof("pos/impe.txt")), row(proof("pos/ande-left.txt"))]
    b = rollout(m, rows, 32, 1.0, 64, seeded(0))
    n, t = b.ids.shape
    assert n == 64
    assert b.mask.shape == (n, t - 1)
    assert b.mask.dtype == torch.bool
    q = 0
    for i in range(n):
        s, e = int(b.start[i]), int(b.end[i])
        ids: list[int] = b.ids[i].tolist()
        assert ids[s] == IDS["START"]
        assert ids[: s + 1] == encode(prompt(rows[i // 32]))
        after = ids[s + 1 : e]
        if IDS["QED"] in after:
            # the first qed is the last token
            assert after.index(IDS["QED"]) == len(after) - 1
            q += 1
        assert set(ids[e:]) <= {IDS[PAD]}
        want = [s <= j <= e - 2 for j in range(t - 1)]
        assert b.mask[i].tolist() == want
        assert b.texts[i] == decode(ids[:e])
    # some cut at qed, some kept whole
    assert 0 < q < n
    assert t == int(b.end.max())


def test_length_limit():
    m = tiny(16)
    r = row(proof("pos/impe.txt"))
    assert len(encode(prompt(r))) == 10
    b = rollout(m, [r], 16, 1.0, 100, seeded(0))
    assert b.ids.size(1) <= 16
    whole = [i for i, x in enumerate(b.texts) if "QED" not in x.split()]
    assert whole
    # six free tokens, kept whole without qed
    for i in whole:
        assert int(b.end[i]) == 16
        assert len(b.texts[i].split()) == 16
    b = rollout(m, [r], 16, 1.0, 3, seeded(0))
    assert all(int(e) - int(s) - 1 <= 3 for s, e in zip(b.start, b.end, strict=True))
    assert int(b.mask.sum(1).max()) <= 3
    for i, x in enumerate(b.texts):
        if "QED" not in x.split():
            assert int(b.end[i]) == 13
    # a prompt of seventeen tokens
    big = {"key": "", "goal": "N p", "prems": ["p"] * 6}
    assert len(encode(prompt(big))) == 17
    with pytest.raises(ValueError, match="block size is 16"):
        rollout(m, [r, big], 2, 1.0, 3, seeded(0))


def test_groups_by_length(monkeypatch: pytest.MonkeyPatch):
    m = tiny()
    rows = [row(proof(f"pos/{x}.txt")) for x in ("impe", "ande-left", "andi")]
    assert [len(encode(prompt(r))) for r in rows] == [10, 8, 10]
    calls: list[tuple[int, ...]] = []
    gen = GPT.generate

    def counted(self: GPT, x: Tensor, *a: Any, **k: Any) -> Tensor:
        calls.append(tuple(x.shape))
        assert k["stop"] == IDS["QED"]
        return gen(self, x, *a, **k)

    monkeypatch.setattr(GPT, "generate", counted)
    b = rollout(m, rows, 3, 1.0, 8, seeded(0))
    assert calls == [(3, 8), (6, 10)]
    assert b.row.tolist() == [i // 3 for i in range(9)]
    for i, x in enumerate(b.texts):
        assert x.startswith(prompt(rows[i // 3]) + " ")
        assert int(b.start[i]) == len(encode(prompt(rows[i // 3]))) - 1


def test_seeded():
    m = tiny()
    rows = [row(proof("pos/impe.txt")), row(proof("pos/ande-left.txt"))]
    a = rollout(m, rows, 4, 1.0, 16, seeded(0)).texts
    assert a == rollout(m, rows, 4, 1.0, 16, seeded(0)).texts
    assert a != rollout(m, rows, 4, 1.0, 16, seeded(1)).texts


def test_logps_match_likelihood():
    m = tiny()
    for name in ("pos/impi.txt", "pos/de-morgan.txt"):
        text = proof(name)
        ids = encode(text)
        b = pack([ids], [ids.index(IDS["START"])], [0], "cpu")
        assert b.texts == [text]
        lp, ent = logps(m, b, 1.0)
        assert lp.dtype == ent.dtype == torch.float32
        assert lp.shape == ent.shape == b.mask.shape
        assert int(b.mask.sum()) == len(text.split("START")[1].split())
        assert float(lp.detach().double().sum()) == pytest.approx(logprob(m, text)[0], abs=1e-5)
        # grad through the one function
        assert lp.requires_grad
        with torch.no_grad():
            old, _ = logps(m, b, 1.0)
        assert not old.requires_grad
        assert torch.equal(old, lp.detach())


def test_entropy():
    m = tiny()
    rows = [row(proof("pos/impe.txt")), row(proof("pos/ande-left.txt"))]
    b = rollout(m, rows, 4, 0.7, 16, seeded(0))
    lp, ent = logps(m, b, 0.7)
    with torch.no_grad():
        logits = m(b.ids[:, :-1], b.ids[:, 1:].contiguous())[0]
    p = functional.softmax(logits / 0.7, dim=-1)
    h = -(p * p.log()).sum(-1)
    want = p.gather(-1, b.ids[:, 1:, None])[..., 0].log()
    assert torch.allclose(ent[b.mask], h[b.mask], atol=1e-5)
    assert torch.allclose(lp[b.mask], want[b.mask], atol=1e-5)
    assert bool((ent[~b.mask] == 0).all())
    assert bool((lp[~b.mask] == 0).all())
    # padding and the prompt off the mask
    assert bool((~b.mask).any(1).all())
    assert bool((ent[b.mask] > 0).all())


def test_buckets_match_card():
    card = CARD.read_text(encoding="utf-8")
    got = re.findall(r"^### (\S+)\n\n\d+ theorems, (\d+) in RL-test\.$", card, re.M)
    assert len(got) == 7
    assert tuple(k for k, m in got if int(m) > 0) == rl.BUCKETS


def fake(n: int, split: str, **kw: Any) -> list[dict[str, Any]]:
    # a fresh sequent per row, labelled with its key
    out: list[dict[str, Any]] = []
    for _ in range(n):
        g = " ".join([f"{'A' if b == '1' else 'O'} p" for b in bin(next(FRESH))[2:]] + ["p"])
        r = {"goal": g, "prems": [], "split": split, **kw}
        out.append({"key": key(*seq(r)), **r})
    return out


def test_heldout_keys(tmp_path: Path):
    want: dict[str, set[str]] = {}
    for name in rl.BUCKETS:
        rs = fake(3, "rl-train") + fake(2, "rl-test")
        want[name] = {r["key"] for r in rs[3:]}
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    # an rl-test sequent under a wrong label: its own key
    hide = fake(1, "rl-test")[0]
    with (tmp_path / "rule.jsonl").open("a") as f:
        f.write(json.dumps({**hide, "key": "wrong"}) + "\n")
    want["rule"].add(hide["key"])
    # not a bucket with a split, never read
    (tmp_path / "unknown.jsonl").write_text(json.dumps(fake(1, "rl-test")[0]) + "\n")
    got, sums, test = rl.heldout(tmp_path)
    assert test == want
    assert list(got) == list(sums) == list(test) == list(rl.BUCKETS)
    for name in rl.BUCKETS:
        raw = (tmp_path / f"{name}.jsonl").read_bytes()
        assert sums[name] == hashlib.sha256(raw).hexdigest()
        assert [r["key"] for r in got[name]] == [json.loads(x)["key"] for x in raw.splitlines()]
    (tmp_path / "n3-long.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="n3-long"):
        rl.heldout(tmp_path)


def test_mixture_ratio():
    front, base = fake(10, "rl-train", bucket="n2"), fake(40, "")
    m = rl.Mixture(front, base, 0.25, {"x"}, [], 0)
    fk = {r["key"] for r in front}
    seen: set[str] = set()
    draws: list[list[str]] = []
    for _ in range(1000):
        ks = [r["key"] for r in m.draw(16)]
        assert len(set(ks)) == 16
        assert set(ks[:4]) <= fk
        assert not set(ks[4:]) & fk
        seen |= set(ks[:4])
        draws.append(ks)
    assert seen == fk
    again = rl.Mixture(front, base, 0.25, set(), [], 0)
    assert [[r["key"] for r in again.draw(16)] for _ in range(1000)] == draws
    other = rl.Mixture(front, base, 0.25, set(), [], 1)
    assert [[r["key"] for r in other.draw(16)] for _ in range(1000)] != draws
    # one pool, the other may be empty
    assert all(r in base for r in rl.Mixture([], base, 0, set(), [], 0).draw(16))
    assert all(r in front for r in rl.Mixture(front, [], 1, set(), [], 0).draw(10))
    with pytest.raises(ValueError, match="11 rows from a pool of 10"):
        rl.Mixture(front, base, 1, set(), [], 0).draw(11)
    with pytest.raises(ValueError, match=re.escape("rho 1.5")):
        rl.Mixture(front, base, 1.5, set(), [], 0)


def test_mixture_trips_on_rl_test():
    front, base = fake(4, "rl-train"), fake(4, "")

    def trip(k: str) -> Any:
        msg = f"an rl-test theorem in an rl prompt: {k}"
        return pytest.raises(RuntimeError, match=re.escape(msg))

    for r in (base[2], front[1]):
        with trip(r["key"]):
            rl.Mixture(front, base, 0.5, {r["key"]}, [], 0)
    t = fake(1, "rl-test")[0]
    msg = f"a frontier row not in rl-train: {t['key']}"
    with pytest.raises(RuntimeError, match=re.escape(msg)):
        rl.Mixture([*front, t], base, 0.5, set(), [], 0)
    m = rl.Mixture(front, base, 0, {t["key"]}, [], 0)
    m.base.append(t)
    # all five base rows drawn
    with trip(t["key"]):
        m.draw(5)
    # the probe's rl-test sequent under another row's label: the sequent decides
    r = {"goal": "I N s A p s", "prems": ["q", "s", "B q s"]}
    k = key(*seq(r))
    hide = {**r, "key": base[0]["key"], "split": ""}
    with trip(k):
        rl.Mixture(front, [*base, hide], 0.5, {k}, [], 0)
    m = rl.Mixture(front, base, 0, {k}, [], 0)
    m.base.append(hide)
    with trip(k):
        m.draw(5)


def test_guard_covers():
    # the review's pair: the prompt's sequent covers the rl-test theorem under another key
    c = {"goal": "I A r q I p r", "prems": [], "split": "rl-train"}
    t = {"goal": "I A p s I I s p p", "prems": ["O q I I s p p"]}
    k = key(*seq(c))
    assert k != key(*seq(t))
    assert covers(*seq(c), *seq(t))
    cover = {"key": k, **c}
    front, base = fake(4, "rl-train"), fake(4, "")
    idx = [Index([]), Index([seq(t)])]
    msg = re.escape(f"an rl-test theorem in an rl prompt: {k}")
    # its key alone passes
    rl.Mixture([*front, cover], [*base, cover], 0.5, {key(*seq(t))}, [], 0)
    for f, b in (([*front, cover], base), (front, [*base, cover])):
        with pytest.raises(RuntimeError, match=msg):
            rl.Mixture(f, b, 0.5, set(), idx, 0)
    # appended after the start, all five base rows drawn
    m = rl.Mixture(front, base, 0, set(), idx, 0)
    m.base.append(cover)
    with pytest.raises(RuntimeError, match=msg):
        m.draw(5)
