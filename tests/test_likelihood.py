"""exact likelihood on cpu: the training loss, the per-line profile, the mass of a set, the run
file of checked proofs from a checkpoint"""

import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nd_sandbox.data.tokenizer import encode
from nd_sandbox.eval import likelihood
from nd_sandbox.eval.likelihood import logprob, main, mass
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.verifier import Result, header
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.model.sft import batch

CORPUS = Path(__file__).parent / "corpus"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def row(text: str, bucket: str, prf: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {
        "key": key(g, ps),
        "goal": show(g),
        "prems": [show(p) for p in ps],
        "bucket": bucket,
        "proof": prf,
    }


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


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = tiny()
    ck = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)
    a, e, n = proof("pos/impi.txt"), proof("pos/impe.txt"), proof("pos/andi.txt")
    # p and q renamed: the same key, its own sequent
    s = " ".join({"p": "q", "q": "p"}.get(t, t) for t in a.split())

    def go(name: str, rs: list[dict[str, Any]], *extra: str) -> dict[str, Any]:
        f = tmp_path / f"{name}.jsonl"
        f.write_text("".join(json.dumps(x) + "\n" for x in rs), encoding="utf-8")
        return main([str(ck), str(f), f"--out_dir={tmp_path / name}", "--device=cpu", *extra])

    # a row without a proof skipped, a repeated key scored once; bucket y's first key in the file
    # not its smallest hash
    ys = sorted(
        [row(n, "y", ""), row(e, "y", e)],
        key=lambda x: hashlib.sha256(x["key"].encode()).hexdigest(),
        reverse=True,
    )
    rs = [row(a, "x", a), row(s, "x", s), *ys]
    assert rs[0]["key"] == rs[1]["key"]
    run = go("all", rs)
    assert json.loads((tmp_path / "all" / "run.json").read_text(encoding="utf-8")) == run
    assert set(run["args"]) == {"ckpt", "rows", "out_dir", "seed", "take", "device"}
    assert run["data"]["rows"] == 4
    assert run["data"]["carded"] is False
    assert "seconds" not in run
    (la, pa), (le, pe) = logprob(m, a), logprob(m, e)
    want = {
        rs[0]["key"]: {"logprob": la, "profile": pa},
        row(e, "y", e)["key"]: {"logprob": le, "profile": pe},
    }
    assert run["result"] == want
    # the theorem of the smallest key hash in each bucket
    low = {rs[0]["key"], ys[-1]["key"]}
    assert go("take", rs, "--take=1")["result"] == {k: v for k, v in want.items() if k in low}
    with pytest.raises(ValueError, match=r"run\.json exists"):
        go("all", rs)
    bad = proof("neg/rule-impe-swapped.txt")
    with pytest.raises(ValueError, match="check rejects"):
        go("rejected", [row(a, "x", a), row(bad, "x", bad)])
    with pytest.raises(ValueError, match="another sequent"):
        go("other", [row(a, "x", n)])
    # an accepted invalid proof halts
    text = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
    monkeypatch.setattr(likelihood, "check", lambda t: Result(True, 0, ""))
    with pytest.raises(RuntimeError, match="accepted and invalid"):
        go("invalid", [row(text, "x", text)])
