"""line-boundary states and scope probes on cpu: the forward written out, check's depths by hand,
the probe on separable features, its control, the split by theorem, a model trained to track
depth, the run file"""

import hashlib
import inspect
import json
import os
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional

from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.eval import scope
from nd_sandbox.eval.scope import fit, labels, main, probe, score, shuffled, side, states
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.verifier import header
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig

CORPUS = Path(__file__).parent / "corpus"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
SWAP = {"p": "q", "q": "p"}
CYCLE = {"p": "q", "q": "r", "r": "s", "s": "p"}


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def renamed(text: str, m: dict[str, str]) -> str:
    return " ".join(m.get(t, t) for t in text.split())


def corpus() -> list[str]:
    return [proof(f"pos/{p.name}") for p in sorted((CORPUS / "pos").iterdir())]


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps], "proof": text}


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


def test_states_match_forward():
    m = tiny()
    for name in ("pos/impi.txt", "pos/de-morgan.txt"):
        ids = encode(proof(name))
        st = states(m, ids[:-1])
        assert st.shape == (m.config.n_layer + 1, len(ids) - 1, m.config.n_embd)
        x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
        with torch.no_grad():
            logits = m(x, y)[0][0]
            got = m.lm_head(m.ln_f(st[-1]))
            emb = m.wte(x[0]) + m.wpe(torch.arange(len(ids) - 1))
        torch.testing.assert_close(got, logits, atol=1e-5, rtol=0)
        assert torch.equal(st[0], emb)
    with pytest.raises(ValueError, match="block size is"):
        states(m, [0] * (m.config.block_size + 1))
    with pytest.raises(ValueError, match="training mode"):
        states(m.train(), encode(proof("pos/impi.txt")))


def test_labels():
    want = {
        "pos/ore.txt": [0, 0, 0, 1, 1, 0, 1, 1, 0],
        "pos/reit-nested.txt": [1, 2, 2, 1, 0],
        "pos/negi-in-impi.txt": [1, 2, 1, 0],
    }
    for name, ds in want.items():
        text = proof(name)
        ls = labels(text)
        assert [d for _, d in ls] == ds
        # each '.' in order, one per numbered line
        ids = encode(text)
        assert [p for p, _ in ls] == [i for i, t in enumerate(ids) if t == IDS["."]]
        assert len(ls) == text.count(" . ")


def separable(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    # three classes on one coordinate, far from 0, among noise of another scale
    y = torch.arange(n) % 3
    x = 50 * torch.randn(n, 20, generator=g)
    x[:, 0] = 1000 + 30 * y + torch.randn(n, generator=g)
    return x, y


def test_fit_separable():
    g = torch.Generator().manual_seed(0)
    xt, yt = separable(3000, g)
    xh, yh = separable(3000, g)
    p = fit(xt, yt, 3, 500, 0.01)
    assert float(score(p, xh, yh).float().mean()) == 1.0
    c = float(score(fit(xt, shuffled(yt, 0), 3, 500, 0.01), xh, yh).float().mean())
    majority = float((yh == torch.bincount(yt).argmax()).float().mean())
    assert abs(c - majority) <= 0.1
    q = fit(xt, yt, 3, 500, 0.01)
    assert torch.equal(p.weight, q.weight)
    assert torch.equal(p.bias, q.bias)


def test_control():
    y = torch.arange(40) % 4
    a = shuffled(y, 0)
    assert sorted(a.tolist()) == sorted(y.tolist())
    assert torch.equal(a, shuffled(y, 0))
    assert not torch.equal(a, shuffled(y, 1))


def test_split():
    texts = corpus()
    rs = [row(t) for t in texts] + [row(renamed(t, SWAP)) for t in texts]
    # a proof and its renaming: one theorem
    for t in texts:
        assert row(t)["key"] == row(renamed(t, SWAP))["key"]
    a = Namespace(seed=0, held=5, steps=5, lr=0.01)
    res = probe(tiny(), rs, a)
    keys = {n: {r["key"] for r in rs if side(r["key"], 5) == n} for n in ("train", "held")}
    assert not keys["train"] & keys["held"]
    assert res["theorems"] == {n: len(ks) for n, ks in keys.items()}
    lines = {n: sum(len(labels(r["proof"])) for r in rs if r["key"] in keys[n]) for n in keys}
    assert res["lines"] == lines
    assert {n: sum(v.values()) for n, v in res["depths"].items()} == lines
    with pytest.raises(ValueError, match="--held 1: no train theorem"):
        probe(tiny(), rs, Namespace(seed=0, held=1, steps=5, lr=0.01))
    # no hash is a multiple of a modulus past it
    with pytest.raises(ValueError, match="no held theorem"):
        probe(tiny(), rs, Namespace(seed=0, held=1 << 256, steps=5, lr=0.01))
    with pytest.raises(ValueError, match="below 1"):
        probe(tiny(), rs, Namespace(seed=0, held=0, steps=5, lr=0.01))


def test_trained_beats_control():
    texts = [x for t in corpus() for x in (t, renamed(t, SWAP), renamed(t, CYCLE))]
    m = tiny()
    data: list[tuple[list[int], list[int], torch.Tensor]] = []
    for t in texts:
        ls = labels(t)
        ds = torch.tensor([d for _, d in ls])
        data.append((encode(t)[: ls[-1][0] + 1], [p for p, _ in ls], ds))
    head = nn.Linear(m.config.n_embd, 1 + max(int(ds.max()) for *_, ds in data))
    opt = torch.optim.AdamW([*m.parameters(), *head.parameters()], lr=3e-3)
    # the forward with gradients
    fwd = inspect.unwrap(states)
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        loss = torch.zeros(())
        for i in torch.randint(len(data), (8,), generator=g).tolist():
            ids, pos, ds = data[i]
            loss = loss + functional.cross_entropy(head(fwd(m, ids)[-1, pos]), ds)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    res = probe(m, [row(t) for t in texts], Namespace(seed=0, held=5, steps=500, lr=0.01))
    last = res["layer"][-1]
    assert last["depth"]["held"] >= last["depth"]["control"] + 0.2
    assert last["open"]["held"] > last["open"]["control"]


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = tiny()
    ck = tmp_path / "ckpt.pt"
    state = {"model": m.state_dict(), "model_args": asdict(m.config)}
    torch.save({**state, "optimizer": {}, "iter_num": 0, "config": {}}, ck)
    # a kept rl policy
    pol = tmp_path / "ckpt-3.pt"
    torch.save(state, pol)
    monkeypatch.setattr(sft, "CARD", tmp_path / "data.md")
    texts = corpus()
    rs = [row(t) for t in texts] + [{**row(texts[0]), "proof": ""}]
    f = carded(tmp_path, "rows", rs)

    def go(name: str, c: Path = ck, rows: Path = f, *extra: str) -> dict[str, Any]:
        out = f"--out_dir={tmp_path / name}"
        return main([str(c), str(rows), out, "--device=cpu", "--steps=20", *extra])

    run = go("all")
    assert json.loads((tmp_path / "all" / "run.json").read_text(encoding="utf-8")) == run
    assert set(run["args"]) == {
        "ckpt",
        "rows",
        "out_dir",
        "take",
        "split",
        "device",
        "seed",
        "held",
        "steps",
        "lr",
    }
    assert isinstance(run["commit"], str)
    assert isinstance(run["clean"], bool)
    assert run["checkpoint"]["sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()
    assert run["data"]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    res = run["result"]["probe"]
    assert len(res["layer"]) == m.config.n_layer + 1
    for x in res["layer"]:
        assert set(x) == {"depth", "open"}
        for t in x.values():
            assert set(t) == {"held", "control", "majority", "class"}
            assert all(0 <= t[v] <= 1 for v in ("held", "control", "majority"))
        assert set(x["open"]["class"]) <= {"False", "True"}
    assert res["skipped"] == 1
    assert sum(res["lines"].values()) == sum(len(labels(t)) for t in texts)
    # the same seed, the same result; a kept policy as a checkpoint
    assert go("again")["result"] == run["result"]
    assert go("policy", pol)["result"] == run["result"]
    with pytest.raises(ValueError, match=r"run\.json exists"):
        go("all")
    # a rejected proof, last: refused before any forward
    bad = proof("neg/rule-impe-swapped.txt")

    def boom(*_: Any) -> Any:
        raise AssertionError("forward before every proof was checked")

    monkeypatch.setattr(scope, "states", boom)
    with pytest.raises(ValueError, match="check rejects"):
        go("rejected", ck, carded(tmp_path, "bad", [*rs, row(bad)]))
    saved = json.loads((tmp_path / "rejected" / "run.json").read_text(encoding="utf-8"))
    assert saved["result"] is None
