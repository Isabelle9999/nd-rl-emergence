"""pass@k: the estimator against the direct formula, check as the only judge, the halt on an
unsound acceptance, wrong headers, distinct keys"""

import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from nd_sandbox.data.tokenizer import IDS, PAD, decode
from nd_sandbox.eval import passk
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.eval.passk import estimate, rule_at, sample, score
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.verifier import Result, check, header
from nd_sandbox.model.gpt import GPT, GPTConfig

CORPUS = Path(__file__).parent / "corpus"


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(x for x in lines if not x.startswith("#"))


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps]}


def swap(text: str) -> str:
    # p and q renamed
    return " ".join({"p": "q", "q": "p"}.get(t, t) for t in text.split())


def test_estimate_exact():
    for n in range(1, 13):
        for c in range(n + 1):
            for k in range(1, n + 1):
                want = 1 - math.comb(n - c, k) / math.comb(n, k)
                assert estimate(n, c, k) == pytest.approx(want, abs=1e-12)
    big = estimate(10**6, 3, 64)
    assert 0 < big < 1
    assert big == pytest.approx(1 - (1 - 64 / 10**6) ** 3, rel=1e-4)


def test_estimate_edges():
    assert estimate(200, 0, 1) == estimate(200, 0, 64) == 0.0
    assert estimate(10, 8, 3) == estimate(10, 10, 1) == 1.0
    assert estimate(1, 1, 1) == 1.0
    assert estimate(200, 1, 1) == pytest.approx(1 / 200)
    for n, c, k in ((5, 0, 6), (5, 6, 1), (5, -1, 1), (5, 1, 0)):
        with pytest.raises(ValueError, match="pass@"):
            estimate(n, c, k)


def test_score_uses_check():
    pos, neg = proof("pos/impi.txt"), proof("neg/rule-impe-swapped.txt")
    a, b = row(pos), row(neg)
    r = check(neg)
    assert r == Result(False, 3, "rule")
    out = score([a, b], {a["key"]: [pos], b["key"]: [neg, neg]})
    assert out["items"] == out["theorems"] == 2
    assert out["theorem"][a["key"]] == {"n": 1, "c": 1, "p": 1.0, "pass@1": 1.0}
    assert out["theorem"][b["key"]] == {"n": 2, "c": 0, "p": 0.0, "pass@1": 0.0}
    assert out["failures"] == {"reason": {r.reason: 2}, "rule": {"IMPE": 2}}
    assert out["rule"]["IMPE"] == {"n": 3, "c": 1, "acc": 1 / 3}
    assert out["rule"]["ASSUME"] == {"n": 1, "c": 1, "acc": 1.0}
    assert "NEGE" not in out["rule"]


def test_rule_at():
    text = proof("pos/impi.txt")
    assert [rule_at(text, k) for k in range(8)] == [
        "none",
        "PREM",
        "PREM",
        "ASSUME",
        "IMPE",
        "IMPE",
        "IMPI",
        "none",
    ]
    bad = "GOAL p PREMS START 1 p ASSUME . 2 CLOSE . QED"
    assert check(bad) == Result(False, 3, "discharge")
    assert rule_at(bad, 2) == "CLOSE"
    assert rule_at(bad, 9) == "none"


def test_unsound_halts(monkeypatch: pytest.MonkeyPatch):
    text = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
    assert not check(text).ok
    monkeypatch.setattr(passk, "check", lambda t: Result(True, 0, ""))
    r = row(text)
    with pytest.raises(RuntimeError, match=re.escape(text)):
        score([r], {r["key"]: [proof("pos/impi.txt"), text]})


def test_wrong_header_rejected():
    pos, other = proof("pos/impi.txt"), proof("pos/andi.txt")
    renamed = swap(pos)
    assert check(other).ok
    assert check(renamed).ok
    a = row(pos)
    assert row(renamed)["key"] == a["key"]
    out = score([a], {a["key"]: [pos, other, renamed]})
    assert out["theorem"][a["key"]] == {"n": 3, "c": 1, "p": 1 / 3, "pass@1": pytest.approx(1 / 3)}
    assert out["failures"] == {"reason": {"header": 2}, "rule": {"none": 2}}


def test_distinct_keys():
    pos = proof("pos/impi.txt")
    renamed = swap(pos)
    a, b = row(pos), row(renamed)
    assert a["key"] == b["key"]
    assert a != b
    texts = [pos, renamed] * 4
    out = score([a, b, a], {a["key"]: texts})
    assert out["items"] == 3
    assert out["theorems"] == 1
    assert list(out["theorem"]) == [a["key"]]
    assert out["theorem"][a["key"]] == {"n": 8, "c": 8, "p": 1.0, "pass@1": 1.0, "pass@8": 1.0}
    assert out["rule"]["IMPI"] == {"n": 8, "c": 8, "acc": 1.0}
    assert out["failures"] == {"reason": {}, "rule": {}}


def test_sample():
    torch.manual_seed(0)
    # six free tokens after the prompt
    m = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=16)).eval()
    r = row(proof("pos/impe.txt"))
    head = f"GOAL {r['goal']} PREMS {' '.join(f'{p} ;' for p in r['prems'])} START"
    s = len(head.split())
    assert s == 10
    texts = sample(m, r, torch.Generator().manual_seed(0))
    assert texts == sample(m, r, torch.Generator().manual_seed(0))
    assert texts != sample(m, r, torch.Generator().manual_seed(1))
    assert len(sample(m, r, torch.Generator().manual_seed(0), 3)) == 3
    assert len(texts) == P_SAMPLES
    x = torch.tensor([[IDS[t] for t in head.split()]] * P_SAMPLES)
    g = torch.Generator().manual_seed(0)
    raw = m.generate(x, 16, temperature=P_TEMPERATURE, stop=IDS["QED"], generator=g).tolist()
    cut = 0
    for text, ids in zip(texts, raw, strict=True):
        assert text.startswith(head + " ")
        t = text.split()
        if "QED" in t[s:]:
            # the stop, then only padding dropped
            assert t.index("QED", s) == len(t) - 1
            assert set(ids[len(t) :]) <= {IDS[PAD]}
            cut += len(ids) > len(t)
        else:
            assert len(t) == 16
        assert text == decode(ids[: len(t)])
    assert 0 < cut < P_SAMPLES
    # every sample scored
    out = score([r], {r["key"]: texts})
    assert out["theorem"][r["key"]]["n"] == P_SAMPLES
