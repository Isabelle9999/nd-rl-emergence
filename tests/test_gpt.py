"""the gpt on cpu: shapes, tied weights, the masked loss, the cache, the block limit, stops,
the size configs"""

import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.nn import functional

from nd_sandbox.data.tokenizer import IDS, PAD, VOCAB
from nd_sandbox.model.gpt import GPT, Cache, GPTConfig

CONFIGS = Path(__file__).parent.parent / "configs"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""
KEYS = {
    "out_dir",
    "train_size",
    "seed",
    "n_layer",
    "n_head",
    "n_embd",
    # max_iters and lr_decay_iters from the epochs
    "patience",
    "max_epochs",
    "warmup_iters",
    "learning_rate",
    "min_lr",
    "batch_size",
    "gradient_accumulation_steps",
    "eval_interval",
    "eval_iters",
    "weight_decay",
    "beta1",
    "beta2",
    "grad_clip",
    "dtype",
}


def tiny(**kw: Any) -> GPT:
    return GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, **kw)).eval()


def prompt(b: int, t: int) -> torch.Tensor:
    return torch.randint(1, len(VOCAB), (b, t))


def ref(
    m: GPT, x: torch.Tensor, n: int, stop: int, g: torch.Generator, temp: float = 1.0
) -> torch.Tensor:
    # the whole batch every step, live rows sampled in row order
    out = torch.cat((x, torch.full((x.size(0), n), IDS[PAD])), 1)
    live = torch.ones(x.size(0), dtype=torch.bool)
    for j in range(x.size(1), x.size(1) + n):
        with torch.no_grad():
            logits = m(out[:, :j])[0][live, -1]
        t = torch.multinomial(functional.softmax(logits / temp, -1), 1, generator=g)[:, 0]
        out[live.nonzero()[:, 0], j] = t
        live[live.clone()] = t != stop
        if not live.any():
            return out[:, : j + 1]
    return out


def test_shapes():
    torch.manual_seed(0)
    m = tiny()
    x, y = prompt(3, 7), prompt(3, 7)
    c = Cache(m.config.block_size)
    logits, loss = m(x, y, c)
    assert logits.shape == (3, 7, len(VOCAB))
    assert loss is not None
    assert loss.shape == ()
    assert c.pos == 7
    assert len(c.kv) == 2
    assert all(k.shape == v.shape == (3, 2, m.config.block_size, 16) for k, v in c.kv)
    logits, loss = m(x)
    assert logits.shape == (3, 1, len(VOCAB))
    assert loss is None


def test_tied():
    torch.manual_seed(0)
    m = tiny()
    assert m.wte.weight is m.lm_head.weight
    assert m.get_num_params(non_embedding=False) - m.get_num_params() == m.wpe.weight.numel()


def test_loss_ignores_masked():
    torch.manual_seed(0)
    m = tiny()
    x, y = prompt(2, 9), prompt(2, 9)
    masked = y.clone()
    masked[:, :4] = -1
    logits, loss = m(x, masked)
    assert loss is not None
    logp = functional.log_softmax(logits[:, 4:], dim=-1)
    want = -logp.gather(-1, y[:, 4:, None]).mean()
    torch.testing.assert_close(loss, want)


def test_cache_matches():
    m = tiny()
    x = prompt(2, 5)
    torch.manual_seed(1)
    a = m.generate(x, 20, cache=True)
    torch.manual_seed(1)
    b = m.generate(x, 20, cache=False)
    assert a.shape == (2, 25)
    assert torch.equal(a, b)
    # cached logits at every step against the whole prefix
    with torch.no_grad():
        c = Cache(a.size(1))
        logits, _ = m(a[:, :5], cache=c)
        for n in range(5, a.size(1)):
            full = m(a[:, :n])[0][:, -1]
            torch.testing.assert_close(logits[:, -1], full, atol=1e-5, rtol=0)
            logits, _ = m(a[:, n : n + 1], cache=c)
        # several new tokens at once see the cache and their own prefix
        c = Cache(a.size(1))
        m(a[:, :5], cache=c)
        # targets for logits at every position
        chunk = m(a[:, 5:], torch.zeros(2, 20, dtype=torch.long), c)[0]
        full = m(a, torch.zeros_like(a))[0][:, 5:]
        torch.testing.assert_close(chunk, full, atol=1e-5, rtol=0)


def test_generator():
    torch.manual_seed(0)
    m = tiny()
    x = prompt(3, 4)

    def run(seed: int, cache: bool = True) -> torch.Tensor:
        return m.generate(x, 20, cache=cache, generator=torch.Generator().manual_seed(seed))

    state = torch.get_rng_state()
    a = run(0)
    # the global rng untouched
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(5)
    assert torch.equal(a, run(0))
    assert torch.equal(a, run(0, cache=False))
    assert not torch.equal(a, run(1))
    assert a.shape == (3, 24)


def test_block_limit():
    torch.manual_seed(0)
    m = tiny(block_size=16)
    for cache in (True, False):
        assert m.generate(prompt(2, 10), 100, cache=cache).shape == (2, 16)
    assert m.generate(prompt(2, 16), 5).shape == (2, 16)
    with pytest.raises(ValueError, match="block size is 16"):
        m.generate(prompt(2, 17), 1)
    c = Cache(16)
    m(prompt(1, 15), cache=c)
    with pytest.raises(ValueError, match="block size is 16"):
        m(prompt(1, 2), cache=c)


def test_stop():
    m = tiny()
    x = prompt(4, 3)
    torch.manual_seed(2)
    free = m.generate(x, 30, top_k=1)
    stop = int(free[0, 6])
    torch.manual_seed(2)
    out = m.generate(x, 30, top_k=1, stop=stop)
    # each row as the free run up to its first stop, padding after
    want = free.clone()
    ends = []
    for r in range(4):
        hits = (free[r, 3:] == stop).nonzero()
        if len(hits):
            j = 3 + int(hits[0])
            want[r, j + 1 :] = IDS[PAD]
            ends.append(j + 1)
    assert ends[0] <= 7
    n = max(ends) if len(ends) == 4 else free.size(1)
    assert torch.equal(out, want[:, :n])
    assert IDS[PAD] == 0


def test_temperature():
    torch.manual_seed(0)
    m = tiny()
    # logits spread wide enough for the temperature to matter
    with torch.no_grad():
        m.ln_f.weight.fill_(30.0)
    x = prompt(3, 4)

    def run(t: float) -> torch.Tensor:
        return m.generate(x, 20, temperature=t, generator=torch.Generator().manual_seed(0))

    # no stop token
    want = ref(m, x, 20, -1, torch.Generator().manual_seed(0), 2.0)
    assert torch.equal(run(2.0), want)
    assert not torch.equal(run(1.0), want)


def test_all_stopped():
    torch.manual_seed(0)
    m = tiny()
    # one prompt in every row, so every row emits the same first token
    x = prompt(1, 3).repeat(4, 1)
    stop = int(m.generate(x, 30, top_k=1)[0, 3])
    for cache in (True, False):
        out = m.generate(x, 30, top_k=1, stop=stop, cache=cache)
        assert torch.equal(out, torch.cat((x, torch.full((4, 1), stop)), 1))


def test_finished_rows_leave(monkeypatch: pytest.MonkeyPatch):
    torch.manual_seed(0)
    m = tiny()
    x = prompt(8, 3)
    kept: list[int] = []
    keep = Cache.keep

    def spy(c: Cache, rows: torch.Tensor) -> None:
        kept.append(len(rows))
        keep(c, rows)

    monkeypatch.setattr(Cache, "keep", spy)
    free = m.generate(x, 30, top_k=1)
    # a stop that two rows hit before the last step and one never does
    stop = None
    for tok in range(1, len(VOCAB)):
        hits = sorted(int((r[3:] == tok).nonzero()[0]) if tok in r[3:] else 99 for r in free)
        if hits[1] < 29 and hits[-1] == 99:
            stop = tok
            break
    assert stop is not None
    for cache in (True, False):
        kept.clear()
        out = m.generate(x, 30, top_k=1, stop=stop, cache=cache)
        # the cache compacted; without it the rows forwarded fall
        assert bool(kept) == cache
        assert out.size(1) == 33
        # each row as generated alone, padding after its stop
        for r in range(8):
            alone = m.generate(x[r : r + 1], 30, top_k=1, stop=stop, cache=cache)[0]
            assert torch.equal(out[r, : len(alone)], alone)
            assert (out[r, len(alone) :] == IDS[PAD]).all()
    # sampled: as the whole batch every step, the same twice, with the cache or without
    x = prompt(64, 3)

    def run(cache: bool, stop: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(3)
        return m.generate(x, 30, stop=stop, cache=cache, generator=g)

    # a stop that compacts twice, so rows map back through held
    stop = None
    for tok in range(1, len(VOCAB)):
        kept.clear()
        run(True, tok)
        if len(kept) >= 2:
            stop = tok
            break
    assert stop is not None
    a = run(True, stop)
    assert torch.equal(a, ref(m, x, 30, stop, torch.Generator().manual_seed(3)))
    assert torch.equal(a, run(True, stop))
    assert torch.equal(a, run(False, stop))
    for r in a[:, 3:]:
        if stop in r:
            assert (r[int((r == stop).nonzero()[0]) + 1 :] == IDS[PAD]).all()


def test_cache_in_place():
    torch.manual_seed(0)
    m = tiny(block_size=16)
    x = prompt(2, 16)
    c = Cache(16)
    with torch.no_grad():
        m(x[:, :4], cache=c)
        ptrs = [(k.data_ptr(), v.data_ptr()) for k, v in c.kv]
        for n in range(4, 16):
            m(x[:, n : n + 1], cache=c)
            assert [(k.data_ptr(), v.data_ptr()) for k, v in c.kv] == ptrs
        assert c.pos == 16
        # the same keys and values as one forward
        full = Cache(16)
        m(x, cache=full)
        for a, b in zip(c.kv, full.kv, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
        with pytest.raises(ValueError, match="block size is 16"):
            m(x[:, :1], cache=c)
        assert c.pos == 16
        # autocast's dtype kept
        c = Cache(16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            m(x[:, :4], cache=c)
        assert c.kv[0][0].dtype == torch.bfloat16


def test_optimizer():
    torch.manual_seed(0)
    m = tiny()
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.99), "cpu")
    decay, rest = opt.param_groups
    assert decay["weight_decay"] == 0.1
    assert rest["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() == 1 for p in rest["params"])
    assert len(decay["params"]) + len(rest["params"]) == len(list(m.parameters()))


def test_configs():
    sizes = {}
    for name in ("s", "m", "l"):
        c: dict[str, Any] = {}
        exec((CONFIGS / f"sft_{name}.py").read_text(encoding="utf-8"), c)
        assert {k for k in c if not k.startswith("__")} == KEYS
        assert c["out_dir"].startswith("runs/")
        torch.manual_seed(0)
        m = GPT(GPTConfig(n_layer=c["n_layer"], n_head=c["n_head"], n_embd=c["n_embd"]))
        kv = Cache(m.config.block_size)
        m(prompt(1, 2), cache=kv)
        assert len(m.h) == len(kv.kv) == c["n_layer"]
        assert kv.kv[0][0].shape[1] == c["n_head"]
        assert m.wte.weight.shape == (len(VOCAB), c["n_embd"])
        sizes[name] = m.get_num_params(non_embedding=False)
    assert sizes["s"] < sizes["m"] < sizes["l"] < 20_000_000


def test_fork_after_matmul():
    # a forked mutant run reuses this process
    x = torch.ones(512, 512)
    want = (x @ x).sum().item()
    assert torch.get_num_threads() == 1
    if sys.platform == "win32":
        return
    pid = os.fork()
    if pid == 0:
        signal.alarm(60)
        os._exit(int((x @ x).sum().item() != want))
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def test_fork_after_backward():
    # a forked mutant run trains after this process has
    def grad() -> float:
        w = torch.ones(4, requires_grad=True)
        (w * w).sum().backward()
        assert w.grad is not None
        return w.grad.sum().item()

    want = grad()
    assert torch.cuda.device_count() == 0
    if sys.platform == "win32":
        return
    pid = os.fork()
    if pid == 0:
        signal.alarm(60)
        try:
            os._exit(int(grad() != want))
        finally:
            os._exit(2)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
