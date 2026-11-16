"""the gpt: learned positions, tied weights, no bias, no dropout; a kv cache in generate"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from nd_sandbox.bounds import BLOCK_SIZE
from nd_sandbox.data.tokenizer import IDS, PAD, VOCAB

Pair = tuple[Tensor, Tensor]


class Cache:
    # keys and values per layer for n positions, allocated once, filled in place
    def __init__(self, n: int):
        self.n = n
        self.pos = 0
        self.kv: list[Pair] = []

    def write(self, i: int, k: Tensor, v: Tensor) -> Pair:
        b, h, t, d = k.shape
        # layers written in order on the first forward
        if i == len(self.kv):
            self.kv.append((k.new_zeros(b, h, self.n, d), v.new_zeros(b, h, self.n, d)))
        ck, cv = self.kv[i]
        ck[:, :, self.pos : self.pos + t] = k
        cv[:, :, self.pos : self.pos + t] = v
        return ck[:, :, : self.pos + t], cv[:, :, : self.pos + t]

    def keep(self, rows: Tensor) -> None:
        self.kv = [(k.index_select(0, rows), v.index_select(0, rows)) for k, v in self.kv]


class LayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        return functional.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: "GPTConfig"):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x: Tensor, cache: Cache | None = None, i: int = 0) -> Tensor:
        b, t, c = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        q = q.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        v = v.view(b, t, self.n_head, c // self.n_head).transpose(1, 2)
        pos = 0
        if cache is not None:
            pos = cache.pos
            k, v = cache.write(i, k, v)
        p = self.dropout if self.training else 0.0
        if pos == 0:
            y = functional.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:
            # new queries see the cache and their own prefix
            s = k.size(2)
            mask = torch.ones(t, s, dtype=torch.bool, device=x.device).tril(s - t)
            y = functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config: "GPTConfig"):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config: "GPTConfig"):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, cache: Cache | None = None, i: int = 0) -> Tensor:
        x = x + self.attn(self.ln_1(x), cache, i)
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = BLOCK_SIZE
    vocab_size: int = len(VOCAB)
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # weight tying
        self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        # scaled residual projections
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def get_num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wpe.weight.numel()
        return n

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: Tensor, targets: Tensor | None = None, cache: Cache | None = None
    ) -> tuple[Tensor, Tensor | None]:
        t = idx.size(1)
        # positions continue after the cache
        start = cache.pos if cache is not None else 0
        if start + t > self.config.block_size:
            raise ValueError(
                f"cannot forward {start + t} positions, block size is {self.config.block_size}"
            )
        pos = torch.arange(start, start + t, dtype=torch.long, device=idx.device)
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)
        for i, block in enumerate(self.h):
            x = block(x, cache, i)
        if cache is not None:
            cache.pos += t
        x = self.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # last position only
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.AdamW:
        params = [p for p in self.parameters() if p.requires_grad]
        # matrices and embeddings decay, gains do not
        groups = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, fused=device_type == "cuda")

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        stop: int | None = None,
        cache: bool = True,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if idx.size(1) > self.config.block_size:
            raise ValueError(
                f"an input of {idx.size(1)} tokens, block size is {self.config.block_size}"
            )
        b, s = idx.shape
        steps = min(max_new_tokens, self.config.block_size - s)
        # stopped rows pad
        out = idx.new_full((b, s + steps), IDS[PAD])
        out[:, :s] = idx
        c = Cache(s + steps) if cache else None
        # rows forwarded, and the positions among them not yet stopped
        held = torch.arange(b, device=idx.device)
        live = held
        end = s
        for j in range(s, s + steps):
            # the newest token alone once the cache holds the prefix
            x = out[held, (c.pos if c is not None else 0) : j]
            logits = self(x, cache=c)[0][live, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1, generator=generator)[:, 0]
            out[held[live], j] = idx_next
            end = j + 1
            if stop is not None:
                live = live[idx_next != stop]
                if len(live) == 0:
                    break
                # finished rows leave once a quarter of the held ones have stopped
                if 4 * len(live) <= 3 * len(held):
                    held = held[live]
                    if c is not None:
                        c.keep(live)
                    live = torch.arange(len(held), device=idx.device)
        return out[:, :end]
