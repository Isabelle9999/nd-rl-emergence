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

from nd_sandbox.data.splits import seq
from nd_sandbox.data.tokenizer import encode
from nd_sandbox.eval import likelihood, passk
from nd_sandbox.eval.likelihood import checked, logprob, main, mass
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.search import search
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
        "lines": search(g, ps).lines,
        "proof": prf,
    }


def tiny(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32)).eval()


def carded(tmp_path: Path, name: str, rs: list[dict[str, Any]]) -> Path:
    # a rows file, listed in the card
    f = tmp_path / f"{name}.jsonl"
    raw = "".join(json.dumps(x) + "\n" for x in rs).encode()
    f.write_bytes(raw)
    with (tmp_path / "data.md").open("a", encoding="utf-8") as c:
        c.write(f"| {f.name} | {len(rs)} | `{hashlib.sha256(raw).hexdigest()}` |\n")
    return f


def scores(run: dict[str, Any]) -> dict[str, Any]:
    # the logprob and profile of each key
    per = run["result"]["theorem"]
    return {k: {x: v[x] for x in ("logprob", "profile")} for k, v in per.items()}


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
        f = carded(tmp_path, name, rs)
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
    assert set(run["args"]) == {"ckpt", "rows", "out_dir", "take", "split", "device", "upper"}
    assert "seed" not in run
    assert run["data"]["rows"] == 5
    assert "seconds" not in run
    assert run["upper"] is None
    la, pa = logprob(m, a)
    want = {rs[0]["key"]: {"logprob": la, "profile": pa}}
    for r in (hi, lo, mid):
        total, prof = logprob(m, r["proof"])
        want[r["key"]] = {"logprob": total, "profile": prof}
    assert scores(run) == want
    assert list(run["result"]["theorem"]) == [rs[0]["key"], hi["key"], lo["key"], mid["key"]]
    assert {k: v for k, v in run["result"].items() if k != "theorem"} == {
        "cut": 0,
        "over": 0,
        "crossed": None,
    }
    # the theorem of the smallest key hash in each bucket
    low = {rs[0]["key"], lo["key"]}
    assert scores(go("take", rs, "--take=1")) == {k: v for k, v in want.items() if k in low}
    with pytest.raises(ValueError, match=r"run\.json exists"):
        go("all", rs)
    # rows of one split only
    one = go(
        "split", [{**rs[0], "split": "rl-test"}, {**lo, "split": "rl-train"}], "--split=rl-test"
    )
    assert scores(one) == {rs[0]["key"]: want[rs[0]["key"]]}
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


def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[GPT, Path, Path]:
    # a checkpoint and a carded file of three corpus theorems and one with a proof a line longer
    m = tiny()
    ck = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)
    monkeypatch.setattr(sft, "CARD", tmp_path / "data.md")
    rs = [row(proof(f"pos/{x}.txt"), "x", proof(f"pos/{x}.txt")) for x in ("impi", "impe", "andi")]
    two = "GOAL q PREMS A p q ; I p q ; START 1 A p q PREM . 2 I p q PREM . 3 q ANDE 1 . QED"
    return m, ck, carded(tmp_path, "rows", [*rs, row(two, "y", two)])


def test_lower(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m, ck, f = setup(tmp_path, monkeypatch)
    rs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]

    def go(name: str, rows: Path = f) -> dict[str, Any]:
        return main([str(ck), str(rows), f"--out_dir={tmp_path / name}", "--device=cpu"])

    def lower(ts: tuple[str, ...]) -> float:
        return sum(math.exp(logprob(m, t)[0]) for t in ts)

    run = go("all")
    texts: list[str] = []
    for r in rs:
        lab = search(*seq(r), longer=True)
        ts = lab.proofs + lab.longer
        texts += ts
        v = run["result"]["theorem"][r["key"]]
        assert v["lower"] == pytest.approx(lower(ts), rel=1e-9)
        assert v["mass"] == pytest.approx(math.log(lower(ts)), rel=1e-9)
        assert (v["lines"], v["shortest"], v["longer"]) == (
            r["lines"],
            len(lab.proofs),
            len(lab.longer),
        )
        assert (v["cut"], v["over"]) == (False, 0)
    assert [v["longer"] for v in run["result"]["theorem"].values()] == [0, 0, 0, 1]
    # the label must reproduce
    with pytest.raises(ValueError, match=r"the oracle gives L\* 3, the row 4"):
        go("off", carded(tmp_path, "off", [{**rs[1], "lines": 4}]))
    # past the block: left out
    cap = max(len(encode(t)) for t in texts) - 1
    with monkeypatch.context() as mp:
        mp.setattr(likelihood, "BLOCK_SIZE", cap)
        run = go("block")
    for r in rs:
        lab = search(*seq(r), longer=True)
        kept = tuple(t for t in lab.proofs + lab.longer if len(encode(t)) <= cap)
        v = run["result"]["theorem"][r["key"]]
        assert v["over"] == len(lab.proofs) + len(lab.longer) - len(kept)
        assert v["lower"] == pytest.approx(lower(kept), rel=1e-9)
        assert (v["mass"] is None) == (not kept)
    assert run["result"]["over"] == sum(len(encode(t)) > cap for t in texts) > 0
    # a cut search counted
    real = likelihood.search

    def cut(g: Any, ps: Any, longer: bool) -> Any:
        return real(g, ps, longer=longer)._replace(cut=True)

    monkeypatch.setattr(likelihood, "search", cut)
    run = go("cut")
    assert run["result"]["cut"] == len(rs)
    assert all(v["cut"] for v in run["result"]["theorem"].values())
    # every oracle proof checked
    bad = proof("neg/rule-impe-swapped.txt")

    def wrong(g: Any, ps: Any, longer: bool) -> Any:
        return real(g, ps, longer=longer)._replace(longer=(bad,))

    monkeypatch.setattr(likelihood, "search", wrong)
    with pytest.raises(ValueError, match="check rejects"):
        go("wrong")
    # an accepted invalid oracle proof halts, by the check every row proof takes
    text = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
    monkeypatch.setattr(likelihood, "check", lambda t: Result(True, 0, ""))
    with pytest.raises(RuntimeError, match="accepted and invalid"):
        checked("k", seq(row(text, "x", text)), text)


def test_upper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _, ck, f = setup(tmp_path, monkeypatch)
    rs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]

    def pk(name: str, c: Path = ck, rows: Path = f, *extra: str) -> Path:
        # a pass@k run file, as from a clean tree
        out = f"--out_dir={tmp_path / name}"
        passk.main([str(c), str(rows), out, "--n=4", "--chunk=4", "--device=cpu", *extra])
        p = tmp_path / name / "run.json"
        s = json.loads(p.read_text(encoding="utf-8"))
        p.write_text(json.dumps({**s, "clean": True}), encoding="utf-8")
        return p

    def go(name: str, up: Path) -> dict[str, Any]:
        args = [str(ck), str(f), f"--out_dir={tmp_path / name}", "--device=cpu"]
        return main([*args, f"--upper={up}"])

    p = pk("pk")
    u = json.loads(p.read_text(encoding="utf-8"))
    run = go("all", p)
    assert run["upper"] == {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    assert run["args"]["upper"] == str(p)
    for r in rs:
        v, w = run["result"]["theorem"][r["key"]], u["result"]["theorem"][r["key"]]
        assert (v["upper"], v["samples"], v["accepted"]) == (w["upper"], w["n"], w["c"])
        assert 0 < v["lower"] < v["upper"]
    assert run["result"]["crossed"] == 0
    # a theorem above its upper bound: counted
    k = rs[0]["key"]
    lo = tmp_path / "lo.json"
    th = {**u["result"]["theorem"], k: {**u["result"]["theorem"][k], "upper": 0.0}}
    lo.write_text(json.dumps({**u, "result": {**u["result"], "theorem": th}}), encoding="utf-8")
    assert go("crossed", lo)["result"]["crossed"] == 1

    def refused(name: str, up: Path, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            go(name, up)
        assert not (tmp_path / name / "run.json").exists()

    def copy(name: str, **kw: Any) -> Path:
        q = tmp_path / f"{name}.json"
        q.write_text(json.dumps({**u, **kw}), encoding="utf-8")
        return q

    other = tiny(1)
    ck2 = tmp_path / "other.pt"
    torch.save({"model": other.state_dict(), "model_args": asdict(other.config)}, ck2)
    refused("ckpt", pk("pk-ckpt", ck2), "its checkpoint sha256 is not this run's")
    refused("rows", pk("pk-rows", ck, carded(tmp_path, "few", rs[:1])), "its data sha256")
    refused("take", pk("pk-take", ck, f, "--take=1"), "its take is not this run's")
    refused("dirty", copy("dirty", clean=False), "clean is not true")
    refused("unfinished", copy("unfinished", result=None), "not a finished pass@k run")
    # a theorem the pass@k run did not score
    th = {x: v for x, v in u["result"]["theorem"].items() if x != k}
    missing = copy("missing", result={**u["result"], "theorem": th})
    refused("missing", missing, f"theorem {re.escape(k)} not in its result")
