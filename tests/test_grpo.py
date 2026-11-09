"""the policy-gradient step on cpu: group-mean advantages, the clip ranges, the constant
normalizer, the reference penalty, reward from check alone, the halt on an unsound acceptance,
one update against the advantages"""

import math
import os
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import Result, check, header
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.rl import grpo
from nd_sandbox.rl.grpo import advantages, loss, reward, update
from nd_sandbox.rl.rollout import Batch, logps, pack

CORPUS = Path(__file__).parent / "corpus"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
STEP = {
    "minibatches": 1,
    "clip_low": 0.2,
    "clip_high": 0.28,
    "kl": 0.0,
    "max_new": 32,
    "grad_clip": 1.0,
    "temperature": 1.0,
}


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps]}


def batch(texts: list[str], rows: list[int]) -> Batch:
    ids = [encode(x) for x in texts]
    return pack(ids, [x.index(IDS["START"]) for x in ids], rows, "cpu")


def tiny() -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=64)).eval()


def grad(lp: float, adv: float, low: float, high: float) -> float:
    # d loss / d lp of one token at ratio exp(lp)
    x = torch.tensor([[lp]], requires_grad=True)
    one = torch.ones(1, 1, dtype=torch.bool)
    loss(x, torch.zeros(1, 1), torch.tensor([adv]), one, low, high, 1.0).backward()
    assert x.grad is not None
    return float(x.grad[0, 0])


def test_advantages():
    rew = torch.tensor([1.0, 0, 0, 0, 1, 1, 1, 1])
    want = [0.75, -0.25, -0.25, -0.25, 0, 0, 0, 0]
    assert advantages(rew, 4).tolist() == want
    # one value per rollout, groups in order
    assert advantages(rew, 2).tolist() == [0.5, -0.5, 0, 0, 0, 0, 0, 0]


def test_advantages_std():
    g = torch.Generator().manual_seed(0)
    rew = torch.randint(0, 2, (12,), generator=g).float()
    got = advantages(rew, 4, std=True)
    for k in range(3):
        r = rew[4 * k : 4 * k + 4]
        want = (r - r.mean()) / (torch.std(r) + 1e-8)
        assert torch.allclose(got[4 * k : 4 * k + 4], want)
    # unbiased, as torch.std
    r = torch.tensor([1.0, 0, 0, 0])
    assert advantages(r, 4, std=True)[0] == pytest.approx(0.75 / math.sqrt(0.25), rel=1e-6)
    # an all-equal group: zero, not nan
    same = advantages(torch.tensor([1.0, 1, 1, 1, 0, 0, 0, 0]), 4, std=True)
    assert same.tolist() == [0.0] * 8


def test_clip_higher():
    # advantage above zero: the high range
    assert grad(math.log(1.25), 1.0, 0.2, 0.28) == pytest.approx(-1.25)
    assert grad(math.log(1.25), 1.0, 0.2, 0.2) == 0.0
    assert grad(math.log(1.3), 1.0, 0.2, 0.28) == 0.0
    # advantage below zero: the low range
    assert grad(math.log(0.7), -1.0, 0.2, 0.28) == 0.0
    assert grad(math.log(0.9), -1.0, 0.2, 0.28) == pytest.approx(0.9)
    assert grad(math.log(0.7), -1.0, 0.4, 0.28) == pytest.approx(0.7)


def test_constant_normalizer():
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, :3] = True
    mask[1, :6] = True
    z = torch.zeros(2, 8)
    adv = torch.tensor([2.0, 2.0])
    got = float(loss(z, z, adv, mask, 0.2, 0.28, 10.0))
    # per token -2 at ratio 1: 3/10 and 6/10 of it
    assert got == pytest.approx((-2 * 3 / 10 - 2 * 6 / 10) / 2)
    for i, n in ((0, 3), (1, 6)):
        s = slice(i, i + 1)
        assert float(loss(z[s], z[s], adv[s], mask[s], 0.2, 0.28, 10)) == pytest.approx(-2 * n / 10)
    # not the mean of per-rollout token means
    means = ((-2.0 * mask).sum(1) / mask.sum(1)).mean()
    assert got != pytest.approx(float(means))


def test_kl():
    g = torch.Generator().manual_seed(0)
    lp, old, ref = (-torch.rand(3, 5, generator=g) for _ in range(3))
    mask = torch.rand(3, 5, generator=g) > 0.3
    adv = torch.tensor([0.5, -0.25, 1.0])
    base = loss(lp, old, adv, mask, 0.2, 0.28, 7.0)
    assert torch.equal(base, loss(lp, old, adv, mask, 0.2, 0.28, 7.0, ref, 0.0))
    assert torch.equal(base, loss(lp, old, adv, mask, 0.2, 0.28, 7.0, torch.zeros(3, 5)))
    x = ref - lp
    k3 = ((x.exp() - 1 - x) * mask).sum(1) / 7.0
    got = loss(lp, old, adv, mask, 0.2, 0.28, 7.0, ref, 0.1)
    assert float(got - base) == pytest.approx(0.1 * float(k3.mean()), rel=1e-5)
    with pytest.raises(ValueError, match=re.escape("kl 0.1 without")):
        loss(lp, old, adv, mask, 0.2, 0.28, 7.0, None, 0.1)


def test_reward_uses_check():
    pos, neg, other = (proof(f"{x}.txt") for x in ("pos/impi", "neg/rule-impe-swapped", "pos/andi"))
    assert check(neg) == Result(False, 3, "rule")
    assert check(other).ok
    cut = pos.removesuffix(" QED")
    assert cut != pos
    rows = [row(pos), row(neg), row(other)]
    b = batch([pos, neg, other, cut], [0, 1, 0, 0])
    assert b.texts == [pos, neg, other, cut]
    rew = reward(b, rows)
    assert rew.dtype == torch.float32
    assert rew.tolist() == [1.0, 0.0, 0.0, 0.0]
    # its own row
    assert reward(batch([other], [2]), rows).tolist() == [1.0]


def test_soundness_guard(monkeypatch: pytest.MonkeyPatch):
    text = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
    assert not check(text).ok
    assert not valid(("q",), (("p",),))
    pos = proof("pos/impi.txt")
    monkeypatch.setattr(grpo, "check", lambda t: Result(True, 0, ""))
    # whatever the row
    rows = [row(pos), row(text)]
    for r in (0, 1):
        with pytest.raises(RuntimeError, match=re.escape(f"accepted and invalid: {text}")):
            reward(batch([pos, text], [0, r]), rows)


def summed(m: GPT, b: Batch) -> Tensor:
    with torch.no_grad():
        return logps(m, b, 1.0)[0].sum(1)


def test_step_follows_advantage():
    m = tiny()
    pos = proof("pos/impi.txt")
    head = pos.split("START")[0] + "START"
    b = batch([pos, head + " 1 p ASSUME . 2 CLOSE . QED"], [0, 0])
    before = summed(m, b)
    opt = m.configure_optimizers(0.0, 1e-2, (0.9, 0.99), "cpu")
    adv = torch.tensor([0.5, -0.5])
    out = update(m, opt, b, adv, STEP, torch.Generator().manual_seed(0))
    after = summed(m, b)
    assert after[0] > before[0]
    assert after[1] < before[1]
    # one minibatch: ratio 1, so minus the advantage per token, summed over 32
    n = b.mask.sum(1).tolist()
    assert out == pytest.approx((-0.5 * n[0] + 0.5 * n[1]) / 32 / 2)
    with pytest.raises(ValueError, match="2 rollouts in 3 minibatches"):
        update(m, opt, b, adv, {**STEP, "minibatches": 3}, torch.Generator())


def test_zero_advantage_no_update():
    m = tiny()
    pos = proof("pos/impi.txt")
    b = batch([pos] * 4, [0] * 4)
    opt = m.configure_optimizers(0.0, 1e-2, (0.9, 0.99), "cpu")
    keep = {k: v.clone() for k, v in m.state_dict().items()}
    zero = torch.zeros(4)
    update(m, opt, b, zero, {**STEP, "minibatches": 2}, torch.Generator().manual_seed(0))
    # a reference equal to the model adds no gradient either
    update(m, opt, b, zero, {**STEP, "kl": 0.1}, torch.Generator().manual_seed(0), tiny())
    for k, v in m.state_dict().items():
        assert torch.equal(v, keep[k]), k


def test_stats_by_bucket():
    pos, other = proof("pos/impi.txt"), proof("pos/andi.txt")
    cut = pos.removesuffix(" QED")
    rows = [{**row(pos), "bucket": "n2"}, row(other)]
    b = batch([pos, cut, other, other, cut], [0, 0, 1, 1, 0])
    rew = torch.tensor([1.0, 0, 1, 1, 0])
    got = grpo.stats(b, rew, torch.zeros(b.mask.shape), rows)
    # training rows carry no bucket
    assert got["reward"] == {"n2": pytest.approx(1 / 3), "train": 1.0}
    assert list(got["reward"]) == ["n2", "train"]
    n = [len(x.split("START")[1].split()) for x in b.texts]
    assert got["tokens"] == pytest.approx(sum(n) / 5)
    # six lines and three, twice; the cut ones not counted
    assert got["lines"] == pytest.approx(4.0)
    assert got["rollouts"] == 5
    none = grpo.stats(b, torch.zeros(5), torch.zeros(b.mask.shape), rows)
    assert none["lines"] is None
    assert none["reward"] == {"n2": 0.0, "train": 0.0}


def test_entropy_positions():
    pos, bare = proof("pos/impi.txt"), proof("pos/goal-is-premise.txt")
    b = batch([pos, bare], [0, 1])
    ent = torch.full(b.mask.shape, 100.0)
    rules: list[str] = []
    k = 0
    for j in range(b.mask.size(1)):
        t = int(b.ids[0, j + 1])
        if b.mask[0, j] and t in (IDS["IMPE"], IDS["IMPI"]):
            k += 1
            ent[0, j] = 2.0 * k
            rules.append("IMPE" if t == IDS["IMPE"] else "IMPI")
        elif b.mask[0, j] and t == IDS["ASSUME"]:
            ent[0, j] = 7.0
    assert rules == ["IMPE", "IMPE", "IMPI"]
    rows = [row(pos), row(bare)]
    got = grpo.stats(b, torch.ones(2), ent, rows)
    assert got["entropy"] == {"rule": pytest.approx(4.0), "ASSUME": pytest.approx(7.0)}
    # premises only: no rule and no assume position
    one = batch([bare], [0])
    got = grpo.stats(one, torch.ones(1), torch.full(one.mask.shape, 100.0), [row(bare)])
    assert got["entropy"] == {"rule": None, "ASSUME": None}


def test_first_success():
    pos, deep = proof("pos/impi.txt"), proof("pos/nesting-three.txt")
    cut = pos.removesuffix(" QED")
    rows = [{**row(pos), "bucket": "n2"}, row(deep)]
    b = batch([cut, pos, pos, deep], [0, 0, 0, 1])
    events: dict[str, dict[str, Any]] = {}
    grpo.first(events, b, torch.tensor([0.0, 1, 1, 0]), rows, 3, 100)
    k0, k1 = rows[0]["key"], rows[1]["key"]
    one = {"step": 3, "B": 100, "bucket": "n2", "rules": ["ASSUME", "IMPE", "IMPI", "PREM"]}
    assert events == {k0: {**one, "nesting": 1}}
    # a later success leaves it
    grpo.first(events, b, torch.tensor([0.0, 1, 1, 1]), rows, 5, 200)
    two = {"step": 5, "B": 200, "bucket": "train", "rules": ["ASSUME", "IMPI", "REIT"]}
    assert events == {k0: {**one, "nesting": 1}, k1: {**two, "nesting": 3}}
    assert list(events) == [k0, k1]


def test_nesting():
    for name, n in (("nesting-three", 3), ("impi", 1), ("andi", 0)):
        assert grpo.nesting(proof(f"pos/{name}.txt")) == n
