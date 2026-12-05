"""the local learning coefficient on cpu: a regular and a singular model of known coefficient, the
sgld step by hand, the chains' seeds and refusals, the run file of a checkpoint, its minibatch
loss unbiased"""

import hashlib
import json
import math
import os
import re
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.eval import llc
from nd_sandbox.eval.likelihood import logprob
from nd_sandbox.eval.llc import chain, estimate, main
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.verifier import header
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig

CORPUS = Path(__file__).parent / "corpus"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
N = 10_000
NB = N / math.log(N)
# calibrated here: eps times the curvature of n beta L at w* is 0.1, so the euler step raises the
# estimate by about 2.5%; gamma well below that curvature; the minibatch is every row for 10%,
# since a drawn one adds n beta sd(loss) / sqrt(batch) a step, about 24 at 1000 rows
REGULAR = {"gamma": 1.0, "steps": 2500, "burn": 200, "chains": 4, "seed": 0}
SINGULAR = {"eps": 0.05 / NB, "gamma": 10.0, "steps": 6000, "burn": 200, "chains": 4, "seed": 0}


def mse(m: nn.Module, xy: tuple[Tensor, Tensor]) -> Tensor:
    return ((m(xy[0]).reshape(-1) - xy[1]) ** 2 / 2).mean()


def regular(d: int) -> tuple[nn.Linear, Tensor, Tensor]:
    # one-hot features, unit noise; each feature's mean of y is the exact minimizer
    g = torch.Generator().manual_seed(d)
    i = torch.arange(N) % d
    x = functional.one_hot(i, d).float()
    y = torch.randn(d, generator=g)[i] + torch.randn(N, generator=g)
    m = nn.Linear(d, 1, bias=False)
    with torch.no_grad():
        m.weight[0] = torch.stack([y[i == j].mean() for j in range(d)])
    return m, x, y


class Product(nn.Module):
    def __init__(self, v: float):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(v))
        self.b = nn.Parameter(torch.tensor(v))

    def forward(self, x: Tensor) -> Tensor:
        return self.a * self.b * x


def singular() -> tuple[nn.Module, Tensor, Tensor]:
    # a = b, their product the least-squares slope
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, generator=g)
    y = x + torch.randn(N, generator=g)
    return Product(math.sqrt(float((x * y).sum() / (x * x).sum()))), x, y


def full(m: nn.Module, x: Tensor, y: Tensor, h: dict[str, Any]) -> dict[str, Any]:
    with torch.no_grad():
        f = mse(m, (x, y)).item()
    return estimate(m, mse, lambda g: (x, y), f, N, h)


def test_regular():
    for d in (4, 16):
        m, x, y = regular(d)
        r = full(m, x, y, {**REGULAR, "eps": d / (10 * NB)})
        assert abs(r["llc"] - d / 2) <= 0.1 * d / 2
        assert r["se"] > 0
        assert r["se"] == statistics.stdev(r["chains"]) / 2
        assert r["llc"] == statistics.fmean(r["chains"])
        assert (r["n"], r["beta"], len(r["chains"])) == (N, 1 / math.log(N), 4)
        assert r["init_loss"] == mse(m, (x, y)).item()

        # a drawn minibatch of 500 rows: gradient noise widens the chains and raises the estimate,
        # 3 to 20% over seeds at 16 chains, so within 25%, not 10%
        def draw(g: torch.Generator, x: Tensor = x, y: Tensor = y) -> tuple[Tensor, Tensor]:
            ix = torch.randint(N, (500,), generator=g)
            return x[ix], y[ix]

        f = r["init_loss"]
        mb = estimate(m, mse, draw, f, N, {**REGULAR, "eps": d / (10 * NB), "chains": 16})
        assert abs(mb["llc"] - d / 2) <= 0.25 * d / 2
        assert abs(mb["llc"] - d / 2) <= 1.5
        assert mb["se"] > 0


def test_singular():
    m, x, y = singular()
    r = full(m, x, y, SINGULAR)
    # not half the parameter count
    assert abs(r["llc"] - 0.5) <= 0.05
    assert r["llc"] < 0.75
    assert r["se"] > 0


def test_chain():
    m, x, y = regular(4)
    w = m.weight.detach().clone()

    def draw(g: torch.Generator) -> tuple[Tensor, Tensor]:
        ix = torch.randint(N, (100,), generator=g)
        return x[ix], y[ix]

    h = {"eps": 1e-4, "gamma": 50.0, "steps": 3, "burn": 1, "chains": 2, "seed": 0}
    got = chain(m, mse, draw, N, h, 1)
    # the step by hand, the streams seeded as the chain's
    d = hashlib.sha256(b"0 1").digest()
    gd = torch.Generator().manual_seed(int.from_bytes(d[:8], "big"))
    gn = torch.Generator().manual_seed(int.from_bytes(d[8:16], "big"))
    v = w.clone().requires_grad_()
    want: list[float] = []
    for _ in range(3):
        xs, ys = draw(gd)
        lo = ((xs @ v[0] - ys) ** 2 / 2).mean()
        want.append(lo.item())
        (gr,) = torch.autograd.grad(lo, [v])
        with torch.no_grad():
            v -= 1e-4 / 2 * (NB * gr + 50.0 * (v - w))
            v += math.sqrt(1e-4) * torch.randn(v.shape, generator=gn)
    assert got == pytest.approx(want, rel=1e-6)
    assert torch.equal(m.weight, w)
    assert chain(m, mse, draw, N, h, 1) == got
    assert chain(m, mse, draw, N, {**h, "seed": 1}, 1) != got
    assert chain(m, mse, draw, N, h, 0) != got
    r = estimate(m, mse, draw, 0.5, N, {**h, "steps": 50})
    assert torch.equal(m.weight, w)
    # each chain by hand: n beta times its mean loss after the burn-in, above the loss at w*
    cs = [chain(m, mse, draw, N, {**h, "steps": 50}, k) for k in range(2)]
    want = [N / math.log(N) * (statistics.fmean(c[1:]) - 0.5) for c in cs]
    assert r["chains"] == pytest.approx(want, rel=1e-12)
    assert estimate(m, mse, draw, 0.5, N, {**h, "steps": 50}) == r
    assert estimate(m, mse, draw, 0.5, N, {**h, "steps": 50, "chains": 1})["se"] == 0.0
    with pytest.raises(ValueError, match="burn 3 leaves no step of 3"):
        estimate(m, mse, draw, 0.5, N, {**h, "burn": 3})
    with pytest.raises(ValueError, match="chains 0 is below 1"):
        estimate(m, mse, draw, 0.5, N, {**h, "chains": 0})
    with pytest.raises(ValueError, match=r"chain 0 step \d+: loss \S+ is not finite at eps 1\.0"):
        estimate(m, mse, draw, 0.5, N, {**h, "eps": 1.0, "steps": 500})
    assert torch.equal(m.weight, w)


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return " ".join("".join(x for x in lines if not x.startswith("#")).split())


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps], "text": text}


def carded(tmp_path: Path, name: str, rs: list[dict[str, Any]]) -> Path:
    # a rows file, listed in the card
    f = tmp_path / f"{name}.jsonl"
    raw = "".join(json.dumps(x) + "\n" for x in rs).encode()
    f.write_bytes(raw)
    with (tmp_path / "data.md").open("a", encoding="utf-8") as c:
        c.write(f"| {f.name} | {len(rs)} | `{hashlib.sha256(raw).hexdigest()}` |\n")
    return f


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32)).eval()
    ck = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)
    monkeypatch.setattr(sft, "CARD", tmp_path / "data.md")
    texts = [proof(f"pos/{p.name}") for p in sorted((CORPUS / "pos").iterdir())]
    f = carded(tmp_path, "rows", [row(t) for t in texts])
    flags = ["--eps=1e-6", "--gamma=100", "--steps=4", "--burn=2", "--chains=2", "--batch_size=3"]

    def go(name: str, *extra: str, rows: Path = f, fl: list[str] = flags) -> dict[str, Any]:
        out = f"--out_dir={tmp_path / name}"
        return main([str(ck), str(rows), out, "--device=cpu", *fl, *extra])

    run = go("all")
    assert json.loads((tmp_path / "all" / "run.json").read_text(encoding="utf-8")) == run
    assert set(run["args"]) == {
        "ckpt",
        "rows",
        "out_dir",
        "take",
        "split",
        "device",
        "eps",
        "gamma",
        "steps",
        "burn",
        "chains",
        "batch_size",
        "seed",
    }
    assert run["checkpoint"]["sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()
    assert run["data"]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    res = run["result"]["llc"]
    assert set(res) == {"llc", "se", "chains", "n", "beta", "init_loss"}
    n = sum(len(t.split("START")[1].split()) for t in texts)
    assert res["n"] == n
    assert res["beta"] == 1 / math.log(n)
    assert len(res["chains"]) == 2
    # the exact mean over every target
    assert res["init_loss"] == pytest.approx(-sum(logprob(m, t)[0] for t in texts) / n, rel=1e-5)
    assert go("again")["result"] == run["result"]
    assert go("seed", "--seed=1")["result"]["llc"]["chains"] != res["chains"]
    with pytest.raises(ValueError, match=r"run\.json exists"):
        go("all")
    for i in range(len(flags)):
        with pytest.raises(SystemExit):
            go("missing", fl=flags[:i] + flags[i + 1 :])
    # a row without text: refused before the run file
    bare = {k: v for k, v in row(texts[0]).items() if k != "text"}
    with pytest.raises(ValueError, match=f"{re.escape(bare['key'])}: no text"):
        go("bare", rows=carded(tmp_path, "bare", [row(texts[1]), bare]))
    assert not (tmp_path / "bare" / "run.json").exists()


def test_pack_guards():
    r = row(proof("pos/impi.txt"))
    assert llc.pack([r])[1] == len(r["text"].split("START")[1].split())
    # past the block, or no START: refused
    t = r["text"].split()
    long = {**r, "text": " ".join(t * (BLOCK_SIZE // len(t) + 1))}
    with pytest.raises(ValueError, match=f"{re.escape(r['key'])}: \\d+ tokens, block size is"):
        llc.pack([r, long])
    bare = {**r, "text": " ".join(x for x in t if x != "START")}
    with pytest.raises(ValueError, match=f"{re.escape(r['key'])}: no START"):
        llc.pack([r, bare])


def test_unbiased(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(0)
    m = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32)).eval()
    ck = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "model_args": asdict(m.config)}, ck)
    monkeypatch.setattr(sft, "CARD", tmp_path / "data.md")
    rs = [row(proof(f"pos/{p.name}")) for p in sorted((CORPUS / "pos").iterdir())]
    f = carded(tmp_path, "rows", rs)
    got: dict[str, Any] = {}
    real = llc.estimate

    def spy(model: nn.Module, lo: Any, draw: Any, full: float, n: int, h: Any) -> Any:
        got.update(model=model, loss=lo)
        return real(model, lo, draw, full, n, h)

    monkeypatch.setattr(llc, "estimate", spy)
    flags = ["--eps=1e-6", "--gamma=100", "--steps=2", "--burn=1", "--chains=1", "--batch_size=3"]
    res = main([str(ck), str(f), f"--out_dir={tmp_path / 'out'}", "--device=cpu", *flags])
    data, n = llc.pack(rs)
    assert res["result"]["llc"]["n"] == n
    # a draw of three copies of each row in turn: the mean over rows, the mean over draws
    with torch.no_grad():
        xys = [sft.batch(data, torch.tensor([i] * 3)) for i in range(len(rs))]
        lm = [got["loss"](got["model"], xy).item() for xy in xys]
        mean = [llc.loss(got["model"], xy).item() for xy in xys]
    init = res["result"]["llc"]["init_loss"]
    assert statistics.fmean(lm) == pytest.approx(init, abs=1e-6)
    # the token mean of a draw is biased on rows of unequal length
    assert abs(statistics.fmean(mean) - init) > 1e-3
