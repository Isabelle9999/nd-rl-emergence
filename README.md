## nd-rl-emergence

Can RL find proofs supervised training never could?

A transformer trained from scratch on propositional natural-deduction
proofs is optimized against an exact proof checker on theorems requiring
nested subproofs, a structure absent from its training data. The project
measures three things: whether RL reaches those theorems when
compute-matched sampling from the supervised model does not, whether the
proofs it discovers are as informative as textbook proofs when a fresh model
is trained on them, and whether feeding each round's discoveries into the
next round's training compounds or saturates.

Everything that decides a result is exact and reproducible: the checker is
the only authority on acceptance, an oracle search labels every theorem's
difficulty, every dataset is content-hashed, and every run records its
config, commit, seeds and data hashes.

## Status

Scaffold. The checker, the oracle and the generator are the next pieces;
there are no results yet.

## Layout

- `nd_sandbox/logic`: formulas, rules, the checker, truth tables, the
  oracle, the generator.
- `nd_sandbox/data`: tokenizer, leak-checked splits, dataset cards.
- `nd_sandbox/model`, `nd_sandbox/rl`, `nd_sandbox/eval`: the model, the
  policy-gradient loop, the measurements.
- `docs/`: the proof system (`rules.md`), the token format (`format.md`),
  the difficulty measures (`measures.md`).

## Build

```
pip install -e ".[dev]"
python check.py
```

`python check.py` runs lint, format, types, a warnings-as-errors build,
tests with a coverage minimum, mutation testing on the logic core, and the
repository policy; it is the merge criterion and CI runs it on Ubuntu and
Windows.

## License

Apache-2.0; see `LICENSE`. Notices for adapted material are in
`THIRD_PARTY_NOTICES.md`.
