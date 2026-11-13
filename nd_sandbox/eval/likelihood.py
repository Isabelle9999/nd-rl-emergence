"""exact log-probabilities of given proofs by teacher forcing: the total, the per-line profile,
the mass of a set; a run file of the oracle's proofs, each checked, per scored checkpoint

python -m nd_sandbox.eval.likelihood <ckpt> <rows.jsonl> --out_dir=<dir> [--take= --split=]"""

from collections.abc import Sequence
from typing import Any

import torch
from torch.nn import functional

from nd_sandbox.data.splits import seq
from nd_sandbox.data.tokenizer import IDS, encode
from nd_sandbox.eval.passk import begin, parser
from nd_sandbox.logic.truth import valid
from nd_sandbox.logic.verifier import check, header
from nd_sandbox.model.gpt import GPT
from nd_sandbox.model.sft import save


@torch.no_grad()
def logprob(model: GPT, text: str) -> tuple[float, list[float]]:
    # the tokens after START, qed included; one entry per line, then qed
    if model.training:
        raise ValueError("the model is in training mode")
    ids = encode(text)
    s = ids.index(IDS["START"])
    dev = next(model.parameters()).device
    x = torch.tensor([ids[:-1]], device=dev)
    y = torch.tensor([ids[1:]], device=dev)
    logits = model(x, y)[0][0, s:]
    lp = functional.log_softmax(logits.double(), dim=-1).gather(-1, y[0, s:, None])[:, 0]
    prof: list[float] = []
    acc = 0.0
    for t, v in zip(ids[s + 1 :], lp.tolist(), strict=True):
        acc += v
        if t == IDS["."]:
            prof.append(acc)
            acc = 0.0
    prof.append(acc)
    return float(lp.sum()), prof


def mass(model: GPT, texts: Sequence[str]) -> float:
    # log of the summed probability
    lps = torch.tensor([logprob(model, t)[0] for t in texts], dtype=torch.float64)
    return float(torch.logsumexp(lps, dim=0))


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parser("python -m nd_sandbox.eval.likelihood").parse_args(argv)
    model, rows, run = begin(args)
    save(args.out_dir / "run.json", run)
    res: dict[str, Any] = {}
    for r in rows:
        text = r.get("proof", "")
        if not text:
            raise ValueError(f"{r['key']}: no proof")
        # every proof checked, each distinct key scored once
        if not check(text).ok:
            raise ValueError(f"{r['key']}: check rejects its proof: {text}")
        h = header(text.split())
        if h is None or (h[0].goal, h[0].prems) != seq(r):
            raise ValueError(f"{r['key']}: its proof states another sequent: {text}")
        if not valid(h[0].goal, h[0].prems):
            raise RuntimeError(f"accepted and invalid: {text}")
        if r["key"] not in res:
            total, prof = logprob(model, text)
            res[r["key"]] = {"logprob": total, "profile": prof}
    run["result"] = res
    save(args.out_dir / "run.json", run)
    return run


if __name__ == "__main__":
    main()
