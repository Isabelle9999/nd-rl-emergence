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
from nd_sandbox.model.gpt import GPT, GPTConfig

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


def test_shapes():
    torch.manual_seed(0)
    m = tiny()
    x, y = prompt(3, 7), prompt(3, 7)
    logits, loss, kv = m(x, y)
    assert logits.shape == (3, 7, len(VOCAB))
    assert loss is not None
    assert loss.shape == ()
    assert len(kv) == 2
    assert all(k.shape == v.shape == (3, 2, 7, 16) for k, v in kv)
    logits, loss, _ = m(x)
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
    logits, loss, _ = m(x, masked)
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
        logits, _, past = m(a[:, :5])
        for n in range(5, a.size(1)):
            full = m(a[:, :n])[0][:, -1]
            torch.testing.assert_close(logits[:, -1], full, atol=1e-5, rtol=0)
            logits, _, past = m(a[:, n : n + 1], past=past)
        # several new tokens at once see the cache and their own prefix
        _, _, past = m(a[:, :5])
        # targets for logits at every position
        chunk = m(a[:, 5:], torch.zeros(2, 20, dtype=torch.long), past)[0]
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
    _, _, past = m(prompt(1, 15))
    with pytest.raises(ValueError, match="block size is 16"):
        m(prompt(1, 2), past=past)


def test_stop():
    m = tiny()
    x = prompt(4, 3)
    torch.manual_seed(2)
    free = m.generate(x, 30)
    stop = int(free[0, 6])
    torch.manual_seed(2)
    out = m.generate(x, 30, stop=stop)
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
        _, _, kv = m(prompt(1, 2))
        assert len(m.h) == len(kv) == c["n_layer"]
        assert kv[0][0].shape[1] == c["n_head"]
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
