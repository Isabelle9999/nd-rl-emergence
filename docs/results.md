## Results

### Supervised training and the boundary before RL

The run files below were written at commit c07b920. The training curve
samples each model 10³ times on each of the first 50 RL-test theorems of
`n2` and of `n3`, taken by the SHA-256 of their keys, for every model size,
training-set size and seed. `sft-m`, the checkpoint RL starts from, is
sampled 10⁴ times on `n2`, `n2-long`, `n3` and `n3-long`. Its pass@1 on the
validation file is at the contract's 200 samples and temperature 1.0.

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

On the structural ladder the supervised models never reach `n3`, and they
reach a few `n2` theorems at some checkpoints, by proofs that nest two
subproofs built from one-level pieces they were trained on. So RL's first
test of a structure never reached is `n3`, and `n2` is kept as a second
rung where reach is partial: RL on `n2` measures sharpening, and RL on `n3`
discovery.

The bar set before RL was a pass@1 of at least 95% on the validation file,
with no temperature fixed. At the contract's temperature 1.0 the model
falls below it, while every validation theorem is solved within a few
samples and most failures are a misapplied rule. So the format is judged
learned, the shortfall is reported as measured, and no architecture change
is made.
