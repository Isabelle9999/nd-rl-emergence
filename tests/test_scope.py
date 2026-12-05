"""line-boundary states and scope probes on cpu: the forward written out, check's depths by hand,
the probe on separable features, its controls and per-class scores, the split by theorem, a model
trained to track depth against an untrained one, the run file"""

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

from nd_sandbox.data.splits import LADDER
from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.eval import likelihood, scope
from nd_sandbox.eval.scope import fit, labels, main, probe, score, shuffled, side, states
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.generator import generate
from nd_sandbox.logic.verifier import check, header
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


def untrained(xt: torch.Tensor, yt: torch.Tensor, xh: torch.Tensor, k: int) -> torch.Tensor:
    # a fresh init's fit on the true labels, its held-out predictions
    p = fit(xt, yt, k, 500, 0.01)
    with torch.no_grad():
        return p(xh).argmax(1)


def test_task():
    g = torch.Generator().manual_seed(0)
    xt, yt = separable(3000, g)
    xh, yh = separable(300, g)
    a = Namespace(seed=3, controls=4, steps=500, lr=0.01)
    # two fresh inits whose states are noise
    fresh = [
        (torch.randn(3000, 20, generator=g), torch.randn(300, 20, generator=g)) for _ in range(2)
    ]
    us = [untrained(u, yt, h, 3) for u, h in fresh]
    res = scope.task(xt, yt.tolist(), xh, yh.tolist(), [0, 1, 2], a, us)
    # the controls by hand: fits on permutations seeded 3 to 6, then the true labels on each
    # fresh init's states, per class the largest of each kept
    acc: list[float] = []
    per: dict[int, list[float]] = {0: [], 1: [], 2: []}
    un: dict[int, list[float]] = {0: [], 1: [], 2: []}
    fits = [(fit(xt, shuffled(yt, 3 + j), 3, 500, 0.01), xh, per) for j in range(4)]
    fits += [(fit(u, yt, 3, 500, 0.01), h, un) for u, h in fresh]
    for p, x, out in fits:
        if out is per:
            acc.append(float(score(p, xh, yh).float().mean()))
        with torch.no_grad():
            r = p(x).argmax(1)
        for v in out:
            i = yh == v
            out[v].append(float((r[i] == v).float().mean() + (r[~i] != v).float().mean()) / 2)
    assert res["held"] == 1.0
    # overall, the first control alone
    assert res["control"] == acc[0]
    # the training argmax is class 0, a third of the held lines; float32 means
    assert res["majority"] == pytest.approx(1 / 3, rel=1e-6)
    assert set(res["class"]) == {"0", "1", "2"}
    for v, c in res["class"].items():
        assert c["n"] == 100
        assert c["held"] == 1.0
        assert c["control"] == max(per[int(v)])
        assert c["control"] < 0.8
        assert c["untrained"] == max(un[int(v)])
        assert c["untrained"] < 0.8
    # states any init would give: above every shuffled control, not above the untrained one
    res = scope.task(xt, yt.tolist(), xh, yh.tolist(), [0, 1, 2], a, [untrained(xt, yt, xh, 3)])
    for c in res["class"].values():
        assert c["held"] > c["control"]
        assert c["held"] == c["untrained"]
    # class 2 absent from training: never predicted, so half; its lines read as class 1
    k = yt < 2
    us = [untrained(xt[k], yt[k], xh, 2)]
    res = scope.task(xt[k], yt[k].tolist(), xh, yh.tolist(), [0, 1], a, us)
    assert res["held"] == pytest.approx(2 / 3, rel=1e-6)
    assert res["majority"] == pytest.approx(1 / 3, rel=1e-6)
    want = {"0": 1.0, "1": 0.75, "2": 0.5}
    assert {v: c["held"] for v, c in res["class"].items()} == want
    assert res["class"]["2"]["control"] == res["class"]["2"]["untrained"] == 0.5
    # every held line of one class: no others to reject
    i = yh == 1
    us = [untrained(xt, yt, xh[i], 3)]
    res = scope.task(xt, yt.tolist(), xh[i], yh[i].tolist(), [0, 1, 2], a, us)
    assert res["class"] == {"1": {"n": 100, "held": None, "control": None, "untrained": None}}
    assert res["held"] == 1.0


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
    a = Namespace(seed=0, controls=19, held=5, steps=5, lr=0.01)
    res = probe(tiny(), rs, a)
    keys = {n: {r["key"] for r in rs if side(r["key"], 5) == n} for n in ("train", "held")}
    assert not keys["train"] & keys["held"]
    assert res["theorems"] == {n: len(ks) for n, ks in keys.items()}
    lines = {n: sum(len(labels(r["proof"])) for r in rs if r["key"] in keys[n]) for n in keys}
    assert res["lines"] == lines
    assert {n: sum(v.values()) for n, v in res["depths"].items()} == lines
    with pytest.raises(ValueError, match="--held 1: no train theorem"):
        probe(tiny(), rs, Namespace(seed=0, controls=19, held=1, steps=5, lr=0.01))
    # no hash is a multiple of a modulus past it
    with pytest.raises(ValueError, match="no held theorem"):
        probe(tiny(), rs, Namespace(seed=0, controls=19, held=1 << 256, steps=5, lr=0.01))
    with pytest.raises(ValueError, match="below 1"):
        probe(tiny(), rs, Namespace(seed=0, controls=19, held=0, steps=5, lr=0.01))
    with pytest.raises(ValueError, match="--controls 0 is below 1"):
        probe(tiny(), rs, Namespace(seed=0, controls=0, held=5, steps=5, lr=0.01))


def test_trained_beats_control():
    texts = [x for t in corpus() for x in (t, renamed(t, SWAP), renamed(t, CYCLE))]
    rs = [row(t) for t in texts]
    ks = {r["key"] for r in rs}
    # generated nested proofs of training theorems only, none of the corpus's
    gen = [
        x
        for x in generate(LADDER, 2000, 0)
        if x.nesting >= 2 and side(x.key, 5) == "train" and x.key not in ks
    ]
    assert len(gen) > 200
    assert all(check(x.text).ok for x in gen)
    m = tiny()
    data: list[tuple[list[int], list[int], torch.Tensor]] = []
    for t in (x.text for x in gen):
        ls = labels(t)
        ds = torch.tensor([d for _, d in ls])
        data.append((encode(t)[: ls[-1][0] + 1], [p for p, _ in ls], ds))
    head = nn.Linear(m.config.n_embd, 1 + max(int(ds.max()) for *_, ds in data))
    opt = torch.optim.AdamW([*m.parameters(), *head.parameters()], lr=3e-3)
    # the forward with gradients
    fwd = inspect.unwrap(states)
    g = torch.Generator().manual_seed(0)
    for _ in range(300):
        loss = torch.zeros(())
        for i in torch.randint(len(data), (8,), generator=g).tolist():
            ids, pos, ds = data[i]
            loss = loss + functional.cross_entropy(head(fwd(m, ids)[-1, pos]), ds)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    a = Namespace(seed=0, controls=19, held=5, steps=500, lr=0.01)
    res = probe(m, rs, a)
    last = res["layer"][-1]
    dp, op = last["depth"], last["open"]
    assert dp["held"] >= max(dp["control"], dp["majority"]) + 0.2
    assert op["held"] > max(op["control"], op["majority"])
    # depth 2 above every control, where no untrained model of three inits is; init 1 alone is
    # above every untrained control, so the two kinds together
    d2 = dp["class"]["2"]
    assert d2["n"] > 0
    assert d2["held"] > max(d2["control"], d2["untrained"])
    for s in range(3):
        d2 = probe(tiny(s), rs, a)["layer"][-1]["depth"]["class"]["2"]
        assert d2["held"] <= max(d2["control"], d2["untrained"])


def test_accepted(monkeypatch: pytest.MonkeyPatch):
    texts = corpus()
    rs = [row(t) for t in texts] + [{**row(texts[0]), "proof": ""}]
    assert scope.accepted(rs) == rs[:-1]
    # a goal or premises other than its proof's header
    r = row(proof("pos/impi.txt"))
    for bad in ({**r, "goal": "p"}, {**r, "prems": [*r["prems"], "p"]}):
        with pytest.raises(ValueError, match="states another sequent"):
            scope.accepted([*rs, bad])
    # an accepted invalid proof halts
    monkeypatch.setattr(likelihood, "valid", lambda *_: False)
    with pytest.raises(RuntimeError, match="accepted and invalid"):
        scope.accepted(rs)


def test_untrained():
    # per class the largest of the probes of fresh inits seeded from 1000, each scored as a
    # checkpoint would be
    rs = [row(t) for t in corpus()]
    a = Namespace(seed=0, controls=2, held=5, steps=5, lr=0.01)
    got = probe(tiny(7), rs, a)["layer"]
    each = [probe(tiny(1000 + j), rs, a)["layer"] for j in range(2)]
    for i, x in enumerate(got):
        for t in ("depth", "open"):
            for v, c in x[t]["class"].items():
                hs = [e[i][t]["class"][v]["held"] for e in each]
                assert c["untrained"] == (None if hs[0] is None else max(hs))
    # the same for any checkpoint of the shape
    again = probe(tiny(8), rs, a)["layer"]
    for x, y in zip(got, again, strict=True):
        for t in ("depth", "open"):
            assert [c["untrained"] for c in x[t]["class"].values()] == [
                c["untrained"] for c in y[t]["class"].values()
            ]


def test_untrained_seeded():
    # the fresh inits from --seed plus 1000: another seed, other networks
    rs = [row(t) for t in corpus()]
    got: list[list[Any]] = []

    def each(ls: list[Any], k: str) -> list[Any]:
        return [c[k] for y in ls for t in ("depth", "open") for c in y[t]["class"].values()]

    for s in (0, 1):
        a = Namespace(seed=s, controls=1, held=5, steps=5, lr=0.01)
        us = each(probe(tiny(), rs, a)["layer"], "untrained")
        assert us == each(probe(tiny(1000 + s), rs, a)["layer"], "held")
        got.append(us)
    assert got[0] != got[1]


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
        "controls",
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
        # open: a held line at depth 1 or more
        up = sum(c for d, c in res["depths"]["held"].items() if int(d) > 0)
        assert x["open"]["class"]["True"]["n"] == up > 0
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


def test_attention_matches_block():
    m = tiny()
    # peaked softmaxes, so a wrong scale shows
    with torch.no_grad():
        blocks: list[Any] = list(m.h)
        for b in blocks:
            b.attn.c_attn.weight.mul_(30)
    for name in ("pos/reit-nested.txt", "pos/ore.txt"):
        ids = encode(proof(name))
        t = len(ids)
        w = scope.weights(m, ids)
        assert w.shape == (m.config.n_layer, m.config.n_head, t, t)
        xs = states(m, ids)
        for i, b in enumerate(blocks):
            a, c = b.attn, b.attn.n_embd
            with torch.no_grad():
                x = b.ln_1(xs[i][None])
                v = a.c_attn(x).split(c, dim=2)[2].view(1, t, a.n_head, c // a.n_head)
                got = a.c_proj((w[i] @ v.transpose(1, 2)[0]).transpose(0, 1).reshape(t, c))
                want = a(x)[0]
            torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
        torch.testing.assert_close(w.sum(-1), torch.ones(w.shape[:-1]), atol=1e-6, rtol=0)
        assert torch.equal(w.triu(1), torch.zeros_like(w))
        assert float(w.max()) > 0.9


def test_attention_pairs():
    # token indices counted by hand on the texts of format.md
    want = {
        "pos/reit-nested.txt": [(25, 12, 15, 2), (34, 8, 11, 1)],
        "pos/ore.txt": [(60, 34, 37, 1), (61, 47, 50, 1)],
        "pos/iffi.txt": [(53, 26, 29, 1), (54, 39, 42, 1)],
        "pos/nege.txt": [(21, 14, 18, 1)],
    }
    for name, ps in want.items():
        t = proof(name).split()
        assert scope.pairs(proof(name)) == ps
        # the next token is the reference; the span is a line
        for q, a, b, _ in ps:
            assert t[a] == t[q + 1]
            assert t[b] == "."
    t = proof("pos/ore.txt").split()
    assert [t[q] for q, *_ in want["pos/ore.txt"]] == ["1", "4"]
    assert t[60:64] == ["1", "4", "7", "."]
    assert scope.pairs(proof("pos/impe.txt")) == []


def test_attention_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    m = tiny()
    ck = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)
    monkeypatch.setattr(sft, "CARD", tmp_path / "data.md")
    texts = corpus()
    f = carded(tmp_path, "rows", [row(t) for t in texts] + [{**row(texts[0]), "proof": ""}])

    def go(name: str) -> dict[str, Any]:
        return main([str(ck), str(f), f"--out_dir={tmp_path / name}", "--device=cpu", "--steps=5"])

    run = go("all")
    assert set(run["result"]) == {"probe", "attention"}
    res = run["result"]["attention"]
    ps = [p for t in texts for p in scope.pairs(t)]
    assert res["pairs"] == len(ps) > 0
    ds = sorted({d for *_, d in ps})
    assert list(res["depth"]) == [*map(str, ds), "all"]
    assert res["depth"]["all"]["pairs"] == len(ps)
    for d in ds:
        assert res["depth"][str(d)]["pairs"] == sum(x[3] == d for x in ps)
    for e in res["depth"].values():
        assert len(e["layer"]) == m.config.n_layer
        assert all(len(x) == m.config.n_head for x in e["layer"])
        assert all(0 < h["mass"] <= 1 + 1e-6 for x in e["layer"] for h in x)
    # every query on the first token of its span, the rest on token 0
    nl, nh = m.config.n_layer, m.config.n_head

    def onehot(model: GPT, ids: list[int]) -> torch.Tensor:
        t = next(x for x in texts if encode(x)[: len(ids)] == ids)
        w = torch.zeros(nl, nh, len(ids), len(ids))
        w[..., 0] = 1
        for q, a, _, _ in scope.pairs(t):
            if q < len(ids):
                w[:, :, q, 0] = 0
                w[:, :, q, a] = 1
        return w

    monkeypatch.setattr(scope, "weights", onehot)
    got = scope.attention(m, [row(t) for t in texts])
    for d, e in got["depth"].items():
        sel = [x for x in ps if d == "all" or x[3] == int(d)]
        u = sum((b - a + 1) / (q + 1) for q, a, b, _ in sel) / len(sel)
        assert [[h["mass"] for h in x] for x in e["layer"]] == [[1.0] * nh] * nl
        assert all(h["uniform"] == pytest.approx(u, rel=1e-12) for x in e["layer"] for h in x)
