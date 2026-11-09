"""exact likelihood on cpu: the training loss, the per-line profile, the mass of a set"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nd_sandbox.data.tokenizer import encode
from nd_sandbox.eval.likelihood import logprob, mass
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.model.sft import batch

CORPUS = Path(__file__).parent / "corpus"


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def tiny() -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32)).eval()


def test_logprob_matches_loss():
    m = tiny()
    for name in ("pos/impi.txt", "pos/de-morgan.txt"):
        text = proof(name)
        ids = encode(text)
        rows = (np.array(ids, dtype=np.uint8), np.array([0, len(ids)], dtype=np.int64))
        x, y = batch(rows, torch.tensor([0]))
        n = int((y != -1).sum())
        assert n == len(text.split("START")[1].split())
        with torch.no_grad():
            _, loss, _ = m(x, y)
        assert loss is not None
        total, _ = logprob(m, text)
        assert total == pytest.approx(-float(loss) * n, rel=1e-5)
        assert total < 0
    with pytest.raises(ValueError, match="training mode"):
        logprob(m.train(), proof("pos/impi.txt"))


def test_profile_sums():
    m = tiny()
    text = proof("pos/impi.txt")
    total, prof = logprob(m, text)
    # six lines, then qed
    assert len(prof) == text.count(" . ") + 1 == 7
    assert all(v < 0 for v in prof)
    assert sum(prof) == pytest.approx(total, rel=1e-12)


def test_mass_two():
    m = tiny()
    a, b = proof("pos/impi.txt"), proof("pos/impe.txt")
    la, lb = logprob(m, a)[0], logprob(m, b)[0]
    assert mass(m, [a, b]) == pytest.approx(math.log(math.exp(la) + math.exp(lb)), rel=1e-12)
    assert mass(m, [a]) == pytest.approx(la, rel=1e-12)
    assert mass(m, [a, a]) == pytest.approx(la + math.log(2), rel=1e-12)
