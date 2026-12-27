"""the h3 round driver: round t climbs rung t of the ladder, each seed k an independent chain: from
round 2, seed k fine-tunes the size m model at seed k on its own discoveries of every earlier round
(accumulate) or of the last one (replace), collected as s is, and beside it for the same steps on
training rows alone, or with none starts from the size m model as in round 1; from round 3 also on
a uniform sample of k0 of those rows, k0 its round 2 rows, none below k0; from round 2 also on its
k0 rows, round 2's or the sample, with each row's text an oracle proof of its theorem, a theorem's
rows cycling over its bucket file's proof and the oracle's of its other skeletons, the reference
arm; then runs rl at seed k; after every chain's rl, each start once as the
rung's baseline, at seed 0 on the rl-test theorems its chains solve, none for a start whose chains
solve none; then each chain's final policy samples the next rung; the discoveries written and
carded before the round trains, a round file per round naming each chain's runs and the runs it
read; rounds 1 and 2 shared

python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=1 --ft_peak=<peak>
python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=2 --collect=True
python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=2 --ft_peak=<peak> [--key=value ...]"""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from nd_sandbox.data import augment
from nd_sandbox.data.splits import Index, Row, seq
from nd_sandbox.model import sft
from nd_sandbox.model.sft import git, save
from nd_sandbox.rl import grpo

VARIANTS = ("accumulate", "replace")
# a chain's discoveries when it has none
NONE = {"path": None, "rows": 0, "sha256": None}
# rounds that read round 1 alone, one run for both variants
SHARED = 2
# round t on rung t, nesting first, then length, over the buckets with at least rl_test_min rl-test
# theorems; a fixed schedule, so every chain climbs the same rungs
RUNGS = (
    ("n2", "configs/rl_n2.py"),
    ("n2-long", "configs/rl_n2_long.py"),
    ("n3", "configs/rl_n3.py"),
)

# lowercase globals are the config
out_dir = "runs/h3"
variant = "accumulate"
t = 1
# write the round's discoveries and print their card, nothing else
collect = False
data_dir = "data"
init = "runs/sft-m/ckpt.pt"
sft_config = "configs/sft_m.py"
# every fine-tune's peak, the peak sweep's choice; 0.0 unset, refused
ft_peak = 0.0
baseline = "configs/baseline.py"
# samples per rl-test theorem on the next rung
p_next = 16_384
# system, no cuda probe on import
device = "cuda"

CONFIG = {
    k: v
    for k, v in globals().items()
    if k.islower() and not k.startswith("_") and isinstance(v, int | float | bool | str)
}


def known(variant: str, t: int) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}, not one of {', '.join(VARIANTS)}")
    if t < 1:
        raise ValueError(f"round {t}, rounds start at 1")


def where(root: Path, variant: str, t: int) -> Path:
    known(variant, t)
    return root / (f"round-{t}" if t <= SHARED else f"{variant}-{t}")


def earlier(variant: str, t: int) -> list[int]:
    # the rounds whose discoveries round t reads
    known(variant, t)
    if t == 1:
        return []
    return list(range(1, t)) if variant == "accumulate" else [t - 1]


def name(variant: str, t: int) -> str:
    known(variant, t)
    return f"h3-{t}.jsonl" if t <= SHARED else f"h3-{variant}-{t}.jsonl"


def seeded(variant: str, t: int, k: int) -> str:
    # seed k's discoveries
    return name(variant, t).removesuffix(".jsonl") + f"-{k}.jsonl"


def sampled(variant: str, t: int, k: int) -> str:
    # seed k's fixed-size sample of them
    return seeded(variant, t, k).removesuffix(".jsonl") + "-k0.jsonl"


def referred(variant: str, t: int, k: int) -> str:
    # seed k's k0 rows with their reference proofs: round 2's rows, from round 3 its sample
    f = seeded(variant, t, k) if t <= SHARED else sampled(variant, t, k)
    return f.removesuffix(".jsonl") + "-ref.jsonl"


def fixed(c: dict[str, Any], k: int, rows: list[Row]) -> tuple[int, list[Row]]:
    # from round 3, k0, seed k's discovery rows of round 2, and a uniform sample of k0 of rows by
    # its seed and the round, in their order; none below k0 or at k0 0
    n = state(where(Path(c["out_dir"]), c["variant"], 2))["chains"][k]["data"]["rows"]
    if not n or len(rows) < n:
        return n, []
    ix = sorted(random.Random(f"{k} {c['t']}").sample(range(len(rows)), n))
    return n, [rows[i] for i in ix]


def reference(c: dict[str, Any], k: int, rows: list[Row]) -> list[Row]:
    # each row's theorem with an oracle proof, the bucket of seed k's rl run of the round that
    # found it, in their order, each checked: a theorem's i-th row the i-th of the proof its bucket
    # file holds then the oracle's of its other skeletons, cycling, so a theorem's distinct texts
    # follow its rows'; refused without a bucket proof or with one the oracle does not find
    root, data, v = Path(c["out_dir"]), Path(c["data_dir"]), c["variant"]
    by: dict[int, dict[str, Row]] = {}
    ps: dict[tuple[int, str], list[Row]] = {}
    seen: Counter[str] = Counter()
    out: list[Row] = []
    for x in rows:
        s, key = x["round"], x["key"]
        if s not in by:
            p = Path(state(where(root, v, s))["chains"][k]["rl"])
            b = augment.run(p)["config"]["bucket"]
            by[s] = {y["key"]: y for y in augment.read(data / f"{b}.jsonl")}
        if (s, key) not in ps:
            y = by[s].get(key, {})
            if not y.get("proof"):
                raise ValueError(f"{key}: no proof in the bucket file of round {s}")
            augment.sound(y["proof"], seq(y))
            es = augment.oracle([y])
            if y["proof"] not in [e["text"] for e in es]:
                raise ValueError(f"{key}: the bucket file's proof is not the oracle's")
            es = [augment.entry(y, y["proof"]), *(e for e in es if e["text"] != y["proof"])]
            for e in es[1:]:
                augment.sound(e["text"], seq(y))
            ps[s, key] = es
        es = ps[s, key]
        out.append(es[seen[key] % len(es)])
        seen[key] += 1
    return out


def kept(f: Path, rows: list[Row], what: str) -> dict[str, Any] | None:
    # f as collected and carded with its distinct texts, none with no rows
    raw = augment.lines(rows)
    if not rows:
        if f.exists():
            raise ValueError(f"{f}: exists, the {what} has no rows")
        return None
    if not f.exists() or f.read_bytes() != raw:
        raise ValueError(f"{f}: not the {what}, run with --collect=True")
    digest = hashlib.sha256(raw).hexdigest()
    sft.carded(f, len(rows), digest, sft.card(sft.CARD))
    texts = len({x["text"] for x in rows})
    return {"path": str(f), "rows": len(rows), "sha256": digest, "texts": texts}


def state(d: Path) -> dict[str, Any]:
    return json.loads((d / "round.json").read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discoveries(c: dict[str, Any], k: int) -> tuple[list[Row], str]:
    # seed k's runs of every earlier round collected as s is, the leak rule against the main
    # experiment's held-out theorems outside its s, the earliest round kept per key and skeleton
    root, data, v, t = Path(c["out_dir"]), Path(c["data_dir"]), c["variant"], c["t"]
    runs: list[tuple[int, Path]] = []
    pools: dict[int, list[Row]] = {}
    counts: dict[int, dict[str, int]] = {}
    found: set[str] = set()
    for s in earlier(v, t):
        d = where(root, v, s)
        r = state(d)
        if r.get("finished") is not True:
            raise ValueError(f"{d}: round {s} unfinished")
        ch = r["chains"][k]
        p = Path(ch["rl"])
        # seed k's run alone
        got, pooled, zero = augment.collect([p], data, [k])
        h = augment.run(p)["init"]["sha256"]
        if h != ch["start"]["sha256"]:
            raise ValueError(
                f"{p}: init sha256 {h}, seed {k} of round {s} started from {ch['start']['sha256']}"
            )
        runs.append((s, p))
        by = {x["key"]: x for x in got}
        found |= set(by)
        pools[s] = [
            {
                **augment.entry(by[x["key"]], x["text"]),
                "round": s,
                "seed": x["seed"],
                "step": x["step"],
            }
            for x in sorted(pooled, key=lambda x: (x["key"], x["seed"], x["step"], x["text"]))
        ]
        counts[s] = {"s": len(got), "pooled": len(pooled), "zero": zero}
    held = [x for n in augment.MAIN for x in augment.read(data / f"{n}.jsonl")]
    avoid = Index([seq(x) for x in held if x["key"] not in found])
    rows: list[Row] = []
    seen: set[tuple[str, str]] = set()
    for s, pool in pools.items():
        drops: Counter[str] = Counter()
        # the leak rule before deduplication, so a clean proof of a leaking skeleton stays
        cleaned = augment.clean(pool, avoid, drops)
        kept = augment.dedupe(cleaned)
        n = 0
        for x in kept:
            if (x["key"], x["skeleton"]) not in seen:
                seen.add((x["key"], x["skeleton"]))
                rows.append(x)
                n += 1
        counts[s] |= {"leak": drops[augment.DROPS[2]], "clean": len(cleaned), "dedupe": len(kept)}
        counts[s]["kept"] = n
    for x in rows:
        augment.sound(x["text"], seq(x))
    f = seeded(v, t, k)
    card = [f"### h3 {Path(f).stem}", "", "| round | run | seed |", "|---|---|---|"]
    card += [f"| {s} | {p} | {k} |" for s, p in runs]
    head = (
        "theorems in S",
        "pooled proofs",
        augment.DROPS[2],
        "after the leak rule",
        "after deduplication",
        "solved at step 0, left out",
        "rows kept",
    )
    card += ["", "| round | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
    keys = ("s", "pooled", "leak", "clean", "dedupe", "zero", "kept")
    card += [f"| {s} | " + " | ".join(str(x[j]) for j in keys) + " |" for s, x in counts.items()]
    digest = hashlib.sha256(augment.lines(rows)).hexdigest()
    card += ["", "| file | lines | SHA-256 |", "|---|---|---|"]
    # no rows, no file
    card.append(f"| {f} | {len(rows)} | `{digest}` |" if rows else f"| {f} | 0 | not written |")
    return rows, "\n".join(card) + "\n"


def gather(c: dict[str, Any]) -> str:
    # every seed's discoveries file and their cards, none written on a refusal, none for a seed
    # with no rows; no round directory
    v, t = c["variant"], c["t"]
    known(v, t)
    if t == 1:
        raise ValueError("round 1 has no discoveries")
    if t > len(RUNGS):
        raise ValueError(f"round {t}, the ladder has {len(RUNGS)} rungs")
    got = [discoveries(c, k) for k in range(augment.SEEDS)]
    fs = [Path(c["data_dir"]) / seeded(v, t, k) for k in range(augment.SEEDS)]
    raws = [augment.lines(rows) for rows, _ in got]
    cards = [x for _, x in got]
    # from round 3 each seed's fixed-size sample too, and its k0 rows' reference, in its card's
    # file table
    for k, (rows, _) in enumerate(got):
        xs = rows
        parts: list[tuple[str, list[Row]]] = []
        if t >= 3:
            xs = fixed(c, k, rows)[1]
            parts.append((sampled(v, t, k), xs))
        parts.append((referred(v, t, k), reference(c, k, xs)))
        for f, ys in parts:
            fs.append(Path(c["data_dir"]) / f)
            raws.append(augment.lines(ys))
            h = hashlib.sha256(raws[-1]).hexdigest()
            # no rows, no file
            cells = f"| {len(ys)} | `{h}` |" if ys else "| 0 | not written |"
            cards[k] += f"| {f} {cells}\n"
    for f, raw in zip(fs, raws, strict=True):
        if f.exists() and not raw:
            raise ValueError(f"{f}: exists, the collection has no rows")
        if f.exists() and f.read_bytes() != raw:
            raise ValueError(f"{f}: exists with other bytes")
    for f, raw in zip(fs, raws, strict=True):
        if raw:
            f.write_bytes(raw)
    card = "\n".join(cards)
    print(card, end="")
    return card


def train(c: dict[str, Any]) -> dict[str, Any]:
    v, t, dev, dd = c["variant"], c["t"], c["device"], c["data_dir"]
    root = Path(c["out_dir"])
    d = where(root, v, t)
    # the sweep's peak given, in every round, as h3 reads one config per variant
    if c["ft_peak"] <= 0:
        raise ValueError(f"ft_peak {c['ft_peak']}: unset, give --ft_peak=<the peak sweep's choice>")
    # a clean tree before anything is read or run
    st = git("status", "--porcelain")
    if st:
        raise ValueError(f"{d.name}: not from a clean tree")
    if t > len(RUNGS):
        raise ValueError(f"round {t}, the ladder has {len(RUNGS)} rungs")
    # one round per directory, no resume
    if (d / "round.json").exists():
        raise ValueError(f"{d}: round.json exists")
    bucket, rl = RUNGS[t - 1]
    nxt = [n for _, n in RUNGS[t : t + 1]]
    init = {"path": c["init"], "sha256": sha(Path(c["init"]))}
    chains: list[dict[str, Any]] = [
        {
            "seed": k,
            "read": [],
            "data": None,
            "sft": None,
            "none": None,
            "k0": None,
            "fixed": None,
            "fixed_sft": None,
            "ref": None,
            "ref_sft": None,
            "start": None,
            "base": None,
            "rl": None,
            "next": [],
        }
        for k in range(augment.SEEDS)
    ]
    # round 1's init, each seed's discoveries as collected and carded, and no change since the last
    # round but the card, before anything is written
    changed: list[str] = []
    if t >= 2:
        first = state(where(root, v, 1))["init"]["sha256"]
        if init["sha256"] != first:
            raise ValueError(f"init sha256 {init['sha256']}, round 1's {first}")
        for k, x in enumerate(chains):
            rows = discoveries(c, k)[0]
            x["data"] = kept(Path(dd) / seeded(v, t, k), rows, "collection") or dict(NONE)
            xs = rows
            if t >= 3:
                # its fixed-size sample as collected and carded
                x["k0"], xs = fixed(c, k, rows)
                x["fixed"] = kept(Path(dd) / sampled(v, t, k), xs, "sample")
            # its k0 rows' reference as collected and carded
            x["ref"] = kept(Path(dd) / referred(v, t, k), reference(c, k, xs), "reference")
            for s in earlier(v, t):
                p = Path(state(where(root, v, s))["chains"][k]["rl"])
                h = {"run": sha(p / "run.json"), "proofs": sha(p / "proofs.jsonl")}
                x["read"].append({"round": s, "path": str(p), **h})
        # finished, as discoveries reads it
        prev = state(where(root, v, t - 1))
        changed = git("diff", "--name-only", prev["commit"], "HEAD").split()
        bad = [x for x in changed if x != "docs/data.md"]
        if bad:
            raise ValueError(f"changed since round {t - 1} at {prev['commit']}: {', '.join(bad)}")
    run: dict[str, Any] = {
        "t": t,
        "variant": "shared" if t <= SHARED else v,
        "config": c,
        "commit": git("rev-parse", "HEAD"),
        "clean": st == "",
        "changed": changed,
        "init": init,
        "chains": chains,
        "finished": False,
    }
    d.mkdir(parents=True, exist_ok=True)
    save(d / "round.json", run)
    # each chain's policy kept at its last eval
    pols: list[Path] = []
    for k, x in enumerate(chains):
        start = Path(c["init"])
        # a seed with no discoveries runs from the init, as in round 1
        if t >= 2 and x["data"]["rows"]:
            # h2's recipe at seed k: the init's optimizer, aug_share of every batch for aug_passes
            # passes, the learning rate re-warmed to ft_peak and decayed to 0
            o = d / f"sft-{k}"
            args = [c["sft_config"], f"--init={c['init']}", f"--seed={k}", f"--data_dir={dd}"]
            args += [f"--device={dev}", f"--ft_peak={c['ft_peak']}"]
            sft.train(sft.configure([*args, f"--aug_file={seeded(v, t, k)}", f"--out_dir={o}"]))
            x["sft"], start = str(o), o / "ckpt.pt"
            # its none arm: the same steps on training rows alone, forgetting's reference
            q = d / f"none-{k}"
            sft.train(sft.configure([*args, f"--none_rows={x['data']['rows']}", f"--out_dir={q}"]))
            x["none"] = str(q)
            # from round 3 the same on its fixed-size sample, collapse's measure
            if x["fixed"]:
                p, fa = d / f"fixed-sft-{k}", f"--aug_file={sampled(v, t, k)}"
                sft.train(sft.configure([*args, fa, f"--out_dir={p}"]))
                x["fixed_sft"] = str(p)
            # and on its k0 rows' reference, collapse's reference
            if x["ref"]:
                p, fa = d / f"ref-sft-{k}", f"--aug_file={referred(v, t, k)}"
                sft.train(sft.configure([*args, fa, f"--out_dir={p}"]))
                x["ref_sft"] = str(p)
        x["start"] = {"path": str(start), "sha256": sha(start)}
        save(d / "round.json", run)
        # the rung's config but for these keys, so b is the same in every chain
        o = d / f"rl-{k}"
        args = [rl, f"--init={start}", f"--seed={k}", f"--out_dir={o}"]
        rc = sft.configure([*args, f"--data_dir={dd}", f"--device={dev}"], grpo.CONFIG)
        grpo.train(rc)
        x["rl"] = str(o)
        pols.append(o / f"ckpt-{rc['max_steps']}.pt")
        save(d / "round.json", run)
    # after rl, each start sampled with no update on the rl-test theorems its chains solve, at
    # seed 0 and n each, as h1 reads one, so reach is per chain; one start sampled once, round 1's
    # and the init of the chains without discoveries, at the first such chain's name; none solved,
    # no baseline; before the probes, so two chains' equal last policies are not read as two
    # baselines of one checkpoint
    starts: dict[str, list[dict[str, Any]]] = {}
    for x in chains:
        starts.setdefault(x["start"]["sha256"], []).append(x)
    for xs in starts.values():
        k, p = xs[0]["seed"], xs[0]["start"]["path"]
        f = d / f"keys-{bucket}-{k}.json"
        kf = grpo.keys(d, bucket, p, f, [x["seed"] for x in xs])
        o = None
        if kf is not None:
            o = d / f"base-{bucket}-{k}"
            args = [rl, c["baseline"], f"--init={p}", "--seed=0", f"--eval_keys={f}"]
            args += [f"--p_samples={kf['n']}", f"--out_dir={o}", f"--data_dir={dd}"]
            grpo.train(sft.configure([*args, f"--device={dev}"], grpo.CONFIG))
        for x in xs:
            x["base"] = None if o is None else str(o)
        save(d / "round.json", run)
    # each chain's last policy sampled on the next rung with no update
    for (k, x), pol in zip(enumerate(chains), pols, strict=True):
        for n in nxt:
            args = [n, c["baseline"], f"--p_samples={c['p_next']}", f"--init={pol}"]
            pc = sft.configure(
                [*args, f"--seed={k}", f"--data_dir={dd}", f"--device={dev}"], grpo.CONFIG
            )
            # the composed config's bucket
            o = d / f"next-{pc['bucket']}-{k}"
            grpo.train(sft.configure([f"--out_dir={o}"], pc))
            x["next"].append(str(o))
            save(d / "round.json", run)
    run["finished"] = True
    save(d / "round.json", run)
    return run


def main(argv: list[str]) -> str | dict[str, Any]:
    c = sft.configure(argv, CONFIG)
    return gather(c) if c["collect"] else train(c)


if __name__ == "__main__":
    main(sys.argv[1:])
