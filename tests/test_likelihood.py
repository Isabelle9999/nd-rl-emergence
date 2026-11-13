"""exact likelihood on cpu: the training loss, the per-line profile, the mass of a set, the run
file of checked proofs from a checkpoint"""

import hashlib
import json
import math
import os
import re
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
from nd_sandbox.model import sft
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
    left = proof("pos/ande-left.txt")
    # p and q renamed: the same key, its own sequent
    s = " ".join({"p": "q", "q": "p"}.get(t, t) for t in a.split())
    md = tmp_path / "data.md"
    md.write_text("", encoding="utf-8")
    monkeypatch.setattr(sft, "CARD", md)

    def go(name: str, rs: list[dict[str, Any]], *extra: str) -> dict[str, Any]:
        f = tmp_path / f"{name}.jsonl"
        raw = "".join(json.dumps(x) + "\n" for x in rs).encode()
        f.write_bytes(raw)
        # carded
        with md.open("a", encoding="utf-8") as c:
            c.write(f"| {f.name} | {len(rs)} | `{hashlib.sha256(raw).hexdigest()}` |\n")
        return main([str(ck), str(f), f"--out_dir={tmp_path / name}", "--device=cpu", *extra])

    # a repeated key scored once; bucket y's smallest key hash between its others in the file
    lo, mid, hi = sorted(
        [row(x, "y", x) for x in (e, n, left)],
        key=lambda x: hashlib.sha256(x["key"].encode()).hexdigest(),
    )
    rs = [row(a, "x", a), row(s, "x", s), hi, lo, mid]
    assert rs[0]["key"] == rs[1]["key"]
    run = go("all", rs)
    assert json.loads((tmp_path / "all" / "run.json").read_text(encoding="utf-8")) == run
    # no seed: nothing is sampled
    assert set(run["args"]) == {"ckpt", "rows", "out_dir", "take", "split", "device"}
    assert "seed" not in run
    assert run["data"]["rows"] == 5
    assert "seconds" not in run
    la, pa = logprob(m, a)
    want = {rs[0]["key"]: {"logprob": la, "profile": pa}}
    for r in (hi, lo, mid):
        total, prof = logprob(m, r["proof"])
        want[r["key"]] = {"logprob": total, "profile": prof}
    assert run["result"] == want
    assert list(run["result"]) == [rs[0]["key"], hi["key"], lo["key"], mid["key"]]
    # the theorem of the smallest key hash in each bucket
    low = {rs[0]["key"], lo["key"]}
    assert go("take", rs, "--take=1")["result"] == {k: v for k, v in want.items() if k in low}
    with pytest.raises(ValueError, match=r"run\.json exists"):
        go("all", rs)
    # rows of one split only
    one = go(
        "split", [{**rs[0], "split": "rl-test"}, {**lo, "split": "rl-train"}], "--split=rl-test"
    )
    assert one["result"] == {rs[0]["key"]: want[rs[0]["key"]]}
    with pytest.raises(ValueError, match="no row of split 'rl-test'"):
        go("nosplit", rs, "--split=rl-test")
    assert not (tmp_path / "nosplit" / "run.json").exists()
    # a row to score without a proof
    with pytest.raises(ValueError, match=f"{re.escape(lo['key'])}: no proof"):
        go("noproof", [row(a, "x", a), {**lo, "proof": ""}])
    noproof = {k: v for k, v in lo.items() if k != "proof"}
    with pytest.raises(ValueError, match="no proof"):
        go("absent", [noproof])
    # not in the card
    f = tmp_path / "uncarded.jsonl"
    f.write_text(json.dumps(rs[0]) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"uncarded\.jsonl: 1 rows, sha256 [0-9a-f]{64}, not in"):
        main([str(ck), str(f), f"--out_dir={tmp_path / 'uncarded'}", "--device=cpu"])
    assert not (tmp_path / "uncarded" / "run.json").exists()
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
