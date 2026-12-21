## Results

### Supervised training and the boundary before RL

The run files below were written at commit c07b920. The training curve
samples each model 10³ times on each of the first 50 RL-test theorems of
`n2` and of `n3`, taken by the SHA-256 of their keys, for every model size,
training-set size and seed. `sft-m`, the checkpoint RL starts from, is
sampled 10⁴ times on `n2`, `n2-long`, `n3` and `n3-long`. Its pass@1 on the
validation file is at the contract's 200 samples and temperature 1.0.

Reached, largest upper and bounded seeds are at the budget given to the
command, 10³ (10⁴ for `sft-m`), not at the RL rungs' budget B of 1,048,576
samples per theorem (`configs/baseline.py`); reach at B is the H1
baseline's.

The training curve:

```
python -m nd_sandbox.eval.table runs/boundary/*-n1000/run.json --budget=1000
```

| size | training rows | rows | split | bucket | theorems | seeds | reached | largest upper | bounded seeds | pass@1 | val loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4x4x128 | 100000 | n2.jsonl | rl-test | n2 | 50 | 0 | 3 | 0.122 | not measured | 0.002 | 0.0484 |
| 4x4x128 | 100000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0484 |
| 4x4x128 | 500000 | n2.jsonl | rl-test | n2 | 50 | 0 | 1 | 0.00473 | not measured | 0.000 | 0.0317 |
| 4x4x128 | 500000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0317 |
| 4x4x128 | 2000000 | n2.jsonl | rl-test | n2 | 50 | 0 | 1 | 0.00913 | not measured | 0.000 | 0.0291 |
| 4x4x128 | 2000000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0291 |
| 4x4x128 | 10000000 | n2.jsonl | rl-test | n2 | 50 | 0 | 1 | 0.00473 | not measured | 0.000 | 0.0277 |
| 4x4x128 | 10000000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0277 |
| 6x6x384 | 100000 | n2.jsonl | rl-test | n2 | 50 | 0 / 1 / 2 | 0 / 1 / 0 | 0.00299 / 0.00473 / 0.00299 | 2/3 | 0.000 / 0.000 / 0.000 | 0.0442 / 0.0423 / 0.0432 |
| 6x6x384 | 100000 | n3.jsonl | rl-test | n3 | 50 | 0 / 1 / 2 | 0 / 0 / 0 | 0.00299 / 0.00299 / 0.00299 | 3/3 | 0.000 / 0.000 / 0.000 | 0.0442 / 0.0423 / 0.0432 |
| 6x6x384 | 500000 | n2.jsonl | rl-test | n2 | 50 | 0 / 1 / 2 | 0 / 0 / 0 | 0.00299 / 0.00299 / 0.00299 | 3/3 | 0.000 / 0.000 / 0.000 | 0.0294 / 0.0287 / 0.0287 |
| 6x6x384 | 500000 | n3.jsonl | rl-test | n3 | 50 | 0 / 1 / 2 | 0 / 0 / 0 | 0.00299 / 0.00299 / 0.00299 | 3/3 | 0.000 / 0.000 / 0.000 | 0.0294 / 0.0287 / 0.0287 |
| 6x6x384 | 2000000 | n2.jsonl | rl-test | n2 | 50 | 0 / 1 / 2 | 0 / 0 / 1 | 0.00299 / 0.00299 / 0.00913 | 2/3 | 0.000 / 0.000 / 0.000 | 0.0268 / 0.0261 / 0.0260 |
| 6x6x384 | 2000000 | n3.jsonl | rl-test | n3 | 50 | 0 / 1 / 2 | 0 / 0 / 0 | 0.00299 / 0.00299 / 0.00299 | 3/3 | 0.000 / 0.000 / 0.000 | 0.0268 / 0.0261 / 0.0260 |
| 6x6x384 | 10000000 | n2.jsonl | rl-test | n2 | 50 | 0 / 1 / 2 | 0 / 0 / 0 | 0.00299 / 0.00299 / 0.00299 | 3/3 | 0.000 / 0.000 / 0.000 | 0.0260 / 0.0256 / 0.0255 |
| 6x6x384 | 10000000 | n3.jsonl | rl-test | n3 | 50 | 0 / 1 / 2 | 0 / 0 / 0 | 0.00299 / 0.00299 / 0.00299 | 3/3 | 0.000 / 0.000 / 0.000 | 0.0260 / 0.0256 / 0.0255 |
| 8x8x448 | 100000 | n2.jsonl | rl-test | n2 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0438 |
| 8x8x448 | 100000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0438 |
| 8x8x448 | 500000 | n2.jsonl | rl-test | n2 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0292 |
| 8x8x448 | 500000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0292 |
| 8x8x448 | 2000000 | n2.jsonl | rl-test | n2 | 50 | 0 | 1 | 0.00628 | not measured | 0.000 | 0.0259 |
| 8x8x448 | 2000000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0259 |
| 8x8x448 | 10000000 | n2.jsonl | rl-test | n2 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0250 |
| 8x8x448 | 10000000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.00299 | not measured | 0.000 | 0.0250 |

`sft-m` on `n2`, `n2-long`, `n3` and `n3-long`:

```
python -m nd_sandbox.eval.table runs/boundary/sft-m-*-n10000/run.json --budget=10000
```

| size | training rows | rows | split | bucket | theorems | seeds | reached | largest upper | bounded seeds | pass@1 | val loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6x6x384 | 2000000 | n2-long.jsonl | rl-test | n2-long | 50 | 0 | 0 | 0.0003 | not measured | 0.000 | 0.0268 |
| 6x6x384 | 2000000 | n2.jsonl | rl-test | n2 | 50 | 0 | 0 | 0.0003 | not measured | 0.000 | 0.0268 |
| 6x6x384 | 2000000 | n3-long.jsonl | rl-test | n3-long | 43 | 0 | 0 | 0.0003 | not measured | 0.000 | 0.0268 |
| 6x6x384 | 2000000 | n3.jsonl | rl-test | n3 | 50 | 0 | 0 | 0.0003 | not measured | 0.000 | 0.0268 |

`sft-m` on the validation file:

```
python -m nd_sandbox.eval.table runs/boundary/sft-m-val/run.json --budget=200
```

| size | training rows | rows | split | bucket | theorems | seeds | reached | largest upper | bounded seeds | pass@1 | val loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6x6x384 | 2000000 | val.jsonl |  |  | 1435 | 0 | 1435 | 1 | not measured | 0.872 | 0.0268 |

At 10³ samples on the first 50 RL-test theorems, no checkpoint reached an
`n3` theorem and some reached 1 to 3 `n2` theorems; `sft-m` reached none
on `n2`, `n2-long`, `n3` or `n3-long` at 10⁴. Whether RL's successes on a
rung are beyond the supervised model is decided per theorem by the H1
baseline at N ≥ B.

The bar set before RL was a pass@1 of at least 95% on the validation file,
with no temperature fixed. At the contract's temperature 1.0 the model
falls below it, and it reaches every validation theorem within the
contract's samples.
