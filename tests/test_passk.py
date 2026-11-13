"""pass@k: the estimator against the direct formula, check as the only judge, the halt on an
unsound acceptance, wrong headers, distinct keys, the summary, the run file from a checkpoint"""

import hashlib
import json
import math
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nd_sandbox.data.tokenizer import IDS, PAD, decode
from nd_sandbox.eval import passk
from nd_sandbox.eval.contract import P_SAMPLES, P_TEMPERATURE
from nd_sandbox.eval.passk import estimate, main, rule_at, sample, score
from nd_sandbox.eval.reach import upper
from nd_sandbox.logic.formulas import key, show
from nd_sandbox.logic.verifier import Result, check, header
from nd_sandbox.model import sft
from nd_sandbox.model.gpt import GPT, GPTConfig
from nd_sandbox.model.sft import configure, train

CORPUS = Path(__file__).parent / "corpus"
CONFIGS = Path(__file__).parent.parent / "configs"
# no openmp pool for a forked mutant run to inherit
torch.set_num_threads(1)
# no gpu, so no autograd device threads for a forked mutant run
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def proof(name: str) -> str:
    lines = (CORPUS / name).read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(x for x in lines if not x.startswith("#"))


def row(text: str) -> dict[str, Any]:
    h = header(text.split())
    assert h is not None
    g, ps = h[0].goal, h[0].prems
    return {"key": key(g, ps), "goal": show(g), "prems": [show(p) for p in ps]}


def swap(text: str) -> str:
    # p and q renamed
    return " ".join({"p": "q", "q": "p"}.get(t, t) for t in text.split())


def test_estimate_exact():
    for n in range(1, 13):
        for c in range(n + 1):
            for k in range(1, n + 1):
                want = 1 - math.comb(n - c, k) / math.comb(n, k)
                assert estimate(n, c, k) == pytest.approx(want, abs=1e-12)
    big = estimate(10**6, 3, 64)
    assert 0 < big < 1
    assert big == pytest.approx(1 - (1 - 64 / 10**6) ** 3, rel=1e-4)


def test_estimate_edges():
    assert estimate(200, 0, 1) == estimate(200, 0, 64) == 0.0
    assert estimate(10, 8, 3) == estimate(10, 10, 1) == 1.0
    assert estimate(1, 1, 1) == 1.0
    assert estimate(200, 1, 1) == pytest.approx(1 / 200)
    for n, c, k in ((5, 0, 6), (5, 6, 1), (5, -1, 1), (5, 1, 0)):
        with pytest.raises(ValueError, match="pass@"):
            estimate(n, c, k)


def test_score_uses_check():
    pos, neg = proof("pos/impi.txt"), proof("neg/rule-impe-swapped.txt")
    a, b = row(pos), row(neg)
    r = check(neg)
    assert r == Result(False, 3, "rule")
    out = score([a, b], {a["key"]: [pos], b["key"]: [neg, neg]})
    assert out["items"] == out["theorems"] == 2
    assert out["theorem"][a["key"]] == {"n": 1, "c": 1, "p": 1.0, "upper": 1.0, "pass@1": 1.0}
    assert out["theorem"][b["key"]] == {
        "n": 2,
        "c": 0,
        "p": 0.0,
        "upper": upper(2, 0),
        "pass@1": 0.0,
    }
    # no bucket field, one bucket; its largest bound
    assert out["bucket"] == {"": {"theorems": 2, "reached": 1, "upper": 1.0}}
    assert out["failures"] == {"reason": {r.reason: 2}, "rule": {"IMPE": 2}}
    assert out["rule"]["IMPE"] == {"n": 3, "c": 1, "acc": 1 / 3}
    assert out["rule"]["ASSUME"] == {"n": 1, "c": 1, "acc": 1.0}
    assert "NEGE" not in out["rule"]


def test_rule_at():
    text = proof("pos/impi.txt")
    assert [rule_at(text, k) for k in range(8)] == [
        "none",
        "PREM",
        "PREM",
        "ASSUME",
        "IMPE",
        "IMPE",
        "IMPI",
        "none",
    ]
    bad = "GOAL p PREMS START 1 p ASSUME . 2 CLOSE . QED"
    assert check(bad) == Result(False, 3, "discharge")
    assert rule_at(bad, 2) == "CLOSE"
    assert rule_at(bad, 9) == "none"


def test_unsound_halts(monkeypatch: pytest.MonkeyPatch):
    text = "GOAL q PREMS p ; START 1 p PREM . 2 q REIT 1 . QED"
    assert not check(text).ok
    monkeypatch.setattr(passk, "check", lambda t: Result(True, 0, ""))
    r = row(text)
    with pytest.raises(RuntimeError, match=re.escape(text)):
        score([r], {r["key"]: [proof("pos/impi.txt"), text]})


def test_wrong_header_rejected():
    pos, other = proof("pos/impi.txt"), proof("pos/andi.txt")
    renamed = swap(pos)
    assert check(other).ok
    assert check(renamed).ok
    a = row(pos)
    assert row(renamed)["key"] == a["key"]
    out = score([a], {a["key"]: [pos, other, renamed]})
    assert out["theorem"][a["key"]] == {
        "n": 3,
        "c": 1,
        "p": 1 / 3,
        "upper": upper(3, 1),
        "pass@1": pytest.approx(1 / 3),
    }
    assert out["failures"] == {"reason": {"header": 2}, "rule": {"none": 2}}


def test_distinct_keys():
    pos = proof("pos/impi.txt")
    renamed = swap(pos)
    a, b = row(pos), row(renamed)
    assert a["key"] == b["key"]
    assert a != b
    texts = [pos, renamed] * 4
    out = score([a, b, a], {a["key"]: texts})
    assert out["items"] == 3
    assert out["theorems"] == 1
    assert list(out["theorem"]) == [a["key"]]
    assert out["theorem"][a["key"]] == {
        "n": 8,
        "c": 8,
        "p": 1.0,
        "upper": 1.0,
        "pass@1": 1.0,
        "pass@8": 1.0,
    }
    assert out["rule"]["IMPI"] == {"n": 8, "c": 8, "acc": 1.0}
    assert out["failures"] == {"reason": {}, "rule": {}}


def test_sample():
    torch.manual_seed(0)
    # six free tokens after the prompt
    m = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=32, block_size=16)).eval()
    r = row(proof("pos/impe.txt"))
    head = f"GOAL {r['goal']} PREMS {' '.join(f'{p} ;' for p in r['prems'])} START"
    s = len(head.split())
    assert s == 10
    texts = sample(m, r, 0)
    assert texts == sample(m, r, 0)
    assert texts != sample(m, r, 1)
    assert len(sample(m, r, 0, 3)) == 3
    assert len(texts) == P_SAMPLES
    # chunks continue one stream
    parts = sample(m, r, 0, 7, 3)
    assert len(parts) == 7
    assert parts[:3] == sample(m, r, 0, 3)
    assert parts[3:6] != parts[:3]
    assert parts == sample(m, r, 0, 7, 3)
    x = torch.tensor([[IDS[t] for t in head.split()]] * P_SAMPLES)
    g = torch.Generator().manual_seed(0)
    raw = m.generate(x, 16, temperature=P_TEMPERATURE, stop=IDS["QED"], generator=g).tolist()
    cut = 0
    for text, ids in zip(texts, raw, strict=True):
        assert text.startswith(head + " ")
        t = text.split()
        if "QED" in t[s:]:
            # the stop, then only padding dropped
            assert t.index("QED", s) == len(t) - 1
            assert set(ids[len(t) :]) <= {IDS[PAD]}
            cut += len(ids) > len(t)
        else:
            assert len(t) == 16
        assert text == decode(ids[: len(t)])
    assert 0 < cut < P_SAMPLES
    # every sample scored
    out = score([r], {r["key"]: texts})
    assert out["theorem"][r["key"]]["n"] == P_SAMPLES


def test_pass_summary():
    pos, neg = proof("pos/impi.txt"), proof("neg/rule-impe-swapped.txt")
    a, b = row(pos), row(neg)
    # read once, counted as read
    out = score([a, b], {a["key"]: iter([pos, neg] * 4), b["key"]: iter([neg] * 8)})
    assert out["theorem"][a["key"]]["n"] == 8
    assert out["theorem"][a["key"]]["pass@8"] == 1.0
    assert out["pass"] == {"pass@1": pytest.approx(0.25), "pass@8": 0.5}
    # only the k every theorem reaches
    out = score([a, b], {a["key"]: [pos] * 8, b["key"]: [neg]})
    assert out["pass"] == {"pass@1": 0.5}
    assert score([a], {a["key"]: [pos] * 8})["pass"] == {"pass@1": 1.0, "pass@8": 1.0}
    assert score([], {})["pass"] == {}


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    names = ("impi", "andi", "impe", "ande-left")
    texts = [" ".join(proof(f"pos/{x}.txt").split()) for x in names]
    ka, kb, ke, kl = (row(t)["key"] for t in texts)
    assert len({ka, kb, ke, kl}) == 4
    # two buckets; bucket a's smallest key hash between its others in the file
    lo, mid, hi = sorted((ka, ke, kl), key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    t = {ka: texts[0], ke: texts[2], kl: texts[3]}
    # by key, as the splits assign them
    sp = {lo: "rl-train", kb: "rl-train", mid: "rl-test", hi: "rl-test"}
    rs = [
        {**row(x), "text": x, "bucket": b, "split": sp[row(x)["key"]]}
        for x, b in (
            (t[hi], "a"),
            (texts[1], "b"),
            (t[lo], "a"),
            (texts[1], "b"),
            (t[mid], "a"),
            (swap(texts[0]), "a"),
        )
    ]
    raw = "".join(json.dumps(x) + "\n" for x in rs).encode()
    for f in ("train.jsonl", "val.jsonl", "rows.jsonl"):
        (tmp_path / f).write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    four = hashlib.sha256(b"".join(raw.splitlines(keepends=True)[:4])).hexdigest()
    # every file carded
    md = tmp_path / "data.md"
    monkeypatch.setattr(sft, "CARD", md)
    card = f"| train.jsonl | 4 | `{four}` |\n| val.jsonl | 6 | `{digest}` |\n"
    md.write_text(card + f"| rows.jsonl | 6 | `{digest}` |\n", encoding="utf-8")
    ck = Path(
        train(
            configure(
                [
                    str(CONFIGS / "sft_s.py"),
                    "--n_layer=1",
                    "--n_head=2",
                    "--n_embd=32",
                    "--device=cpu",
                    "--batch_size=4",
                    "--eval_iters=1",
                    "--warmup_iters=0",
                    # trained enough to stop early
                    "--max_iters=30",
                    "--eval_interval=30",
                    "--learning_rate=0.01",
                    "--lr_decay_iters=30",
                    "--min_lr=0.001",
                    "--train_size=4",
                    f"--data_dir={tmp_path}",
                    f"--out_dir={tmp_path / 'sft'}",
                ]
            )
        )["checkpoint"]
    )
    rows = tmp_path / "rows.jsonl"
    args = [str(ck), str(rows), "--device=cpu", "--n=8", "--chunk=5", "--take=1"]
    a = main([*args, f"--out_dir={tmp_path / 'a'}"])
    b = main([*args, f"--out_dir={tmp_path / 'b'}"])
    c = main([*args, f"--out_dir={tmp_path / 'c'}", "--seed=1"])
    disk = (tmp_path / "a" / "run.json").read_bytes()
    assert json.loads(disk) == a
    assert set(a) == {
        "args",
        "commit",
        "clean",
        "checkpoint",
        "data",
        "seed",
        "device",
        "gpu",
        "deterministic",
        "dtype",
        "versions",
        "seconds",
        "result",
    }
    assert a["args"] == {
        "ckpt": str(ck),
        "rows": str(rows),
        "out_dir": str(tmp_path / "a"),
        "seed": 0,
        "take": 1,
        "split": "",
        "device": "cpu",
        "n": 8,
        "chunk": 5,
    }
    here = Path(__file__).parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True)
    assert a["commit"] == head.stdout.strip()
    st = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True)
    assert a["clean"] == (st.stdout.strip() == "")
    assert a["checkpoint"] == {
        "path": str(ck),
        "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
    }
    assert a["data"] == {"path": str(rows), "rows": 6, "sha256": digest}
    assert a["seed"] == 0
    assert c["seed"] == 1
    assert a["device"] == "cpu"
    # cuda fields null on cpu
    assert a["gpu"] is None
    assert a["deterministic"] is False
    assert a["dtype"] == "float32"
    assert a["versions"] == {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": None,
        "cudnn": None,
    }
    res = a["result"]
    # the rows of the smallest key hash in each bucket, in file order
    assert res["items"] == sum(r["key"] in (lo, kb) for r in rs)
    assert res["theorems"] == 2
    assert [v["n"] for v in res["theorem"].values()] == [8, 8]
    assert set(res["pass"]) == {"pass@1", "pass@8"}
    # one theorem per bucket, the bucket's values its theorem's
    per = res["theorem"]
    assert list(per) == [kb, lo]
    for v in per.values():
        assert v["upper"] == upper(v["n"], v["c"])
    assert res["bucket"] == {
        x: {"theorems": 1, "reached": int(per[k]["c"] > 0), "upper": per[k]["upper"]}
        for x, k in (("a", lo), ("b", kb))
    }
    # the sampling of each scored theorem timed
    assert set(a["seconds"]) == set(per)
    assert all(v > 0 for v in a["seconds"].values())
    # the seed decides the samples
    assert a["result"] == b["result"]
    assert a["result"] != c["result"]
    # every theorem at take 0
    d = main([*args[:-1], f"--out_dir={tmp_path / 'd'}"])["result"]
    assert d["items"] == 6
    assert list(d["theorem"]) == [hi, kb, lo, mid]
    assert d["theorem"][lo] == per[lo]
    assert d["bucket"]["a"] == {
        "theorems": 3,
        "reached": sum(d["theorem"][k]["c"] > 0 for k in (ka, ke, kl)),
        "upper": max(d["theorem"][k]["upper"] for k in (ka, ke, kl)),
    }
    # only the split's keys, taken by key hash among them
    s = main([*args, f"--out_dir={tmp_path / 's'}", "--split=rl-test"])
    assert s["args"]["split"] == "rl-test"
    assert s["data"]["rows"] == 6
    assert list(s["result"]["theorem"]) == [mid]
    assert s["result"]["items"] == sum(r["key"] == mid for r in rs)
    assert set(s["result"]["bucket"]) == {"a"}
    u = main([*args[:-1], f"--out_dir={tmp_path / 'u'}", "--split=rl-train"])["result"]
    assert list(u["theorem"]) == [kb, lo]
    assert u["items"] == sum(r["split"] == "rl-train" for r in rs)
    with pytest.raises(SystemExit):
        main([*args, f"--out_dir={tmp_path / 'v'}", "--split=test"])
    with pytest.raises(ValueError, match="negative"):
        main([*args[:-1], f"--out_dir={tmp_path / 'e'}", "--take=-1"])
    with pytest.raises(ValueError, match=r"run\.json exists"):
        main([*args, f"--out_dir={tmp_path / 'a'}"])
    assert (tmp_path / "a" / "run.json").read_bytes() == disk
    # listed with this row count, another digest
    md.write_text(card + f"| rows.jsonl | 6 | `{'0' * 64}` |\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"6 rows, sha256 [0-9a-f]{64}, the card has 0{64}"):
        main([*args, f"--out_dir={tmp_path / 'g'}"])
    assert not (tmp_path / "g" / "run.json").exists()
    # not listed
    md.write_text(card, encoding="utf-8")
    with pytest.raises(RuntimeError, match=re.escape(f"{rows}: 6 rows, sha256 {digest}, not in")):
        main([*args, f"--out_dir={tmp_path / 'h'}"])
    assert not (tmp_path / "h" / "run.json").exists()


def test_main_no_cuda_probe(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def boom() -> bool:
        raise RuntimeError("cuda probed")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    # the defaults, built without a probe
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "--device" in capsys.readouterr().out
