## nd-rl-emergence

Can RL find proofs supervised training never could?

A transformer trained from scratch on propositional natural-deduction
proofs is optimized against an exact proof checker on theorems requiring
nested subproofs, a structure absent from its training data. The project
measures three things: whether RL reaches those theorems when
compute-matched sampling from the supervised model does not, whether the
proofs it discovers are as informative as textbook proofs when the trained
model is fine-tuned on them, and whether feeding each round's discoveries into the
next round's training compounds or saturates.

Everything that decides a result is exact and reproducible: the checker is
the only authority on acceptance, an oracle search labels every theorem's
difficulty, every dataset is content-hashed, and every run records its
config, commit, seeds and data hashes.

## Status

The logic core: formulas, truth tables, the rule predicates and the
checker, with positive and negative proof corpora; a proof generator; an
oracle that labels each theorem with the shortest proofs it finds and the
least nesting of proofs built from its subformulas and their negations; a
decider for whether a theorem needs negation elimination; and a fuzz
command that holds them to each other. Datasets are next; there are no
results yet.

## Layout

- `nd_sandbox/logic`: formulas, rules, the checker, truth tables, the
  oracle, the minimal-logic decider, the generator, the fuzz command.
- `nd_sandbox/data`: tokenizer, leak-checked splits, dataset cards.
- `nd_sandbox/model`, `nd_sandbox/rl`, `nd_sandbox/eval`: the model, the
  policy-gradient loop, the measurements.
- `docs/`: the proof system (`rules.md`), the token format (`format.md`),
  the difficulty measures (`measures.md`), the generator and dataset
  cards (`data.md`).

## Build

```
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps --no-build-isolation -e .
python check.py
```

`python check.py` runs every gate (lint, types, tests with branch coverage,
mutation testing on the logic core, a warnings-as-errors package build, a
dependency audit, workflow security checks, and the repository policy) and
is the merge criterion; CI runs each gate as its own job on Ubuntu, and the
tests on Windows too, except mutation, which runs on GitHub only when the
workflow is started by hand; the local CI runs every mutant before every
push.

## License

Apache-2.0; see `LICENSE`. Notices for adapted material are in
`THIRD_PARTY_NOTICES.md`.
