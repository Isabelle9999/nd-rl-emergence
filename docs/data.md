## The generator

`nd_sandbox/logic/generator.py` samples a proof in three stages.

1. A rule tree. Starting from a goal that is a variable, each node draws a
   rule by weight; the rule's shape is unified with the node's formula
   (a rule that cannot fit is set aside and another is drawn), and its
   premises become child nodes: an introduction's children get new
   variables, an elimination's children are built from the node's own
   formula (`ANDE` below c is a child c∧y or y∧c). A node may instead end
   the branch as a premise of the sequent, or as one of the open
   assumptions above it. Scope rules open a subproof for their children,
   and are not drawn once `max_nesting` subproofs are open; once the tree
   has `max_lines` nodes, only those two endings are drawn.
2. Formulas. Every variable still free becomes a random atom among the
   first `n_atoms`.
3. Lines. The tree is written in the token format: the premises first,
   then each node after its children; a subproof whose last line is not
   its conclusion gets a `REIT` line. Every line is used by a later one:
   cited, or, for the last line of a subproof, closed by its rule.

A sample is dropped when it uses more than `n_premises` premises. Then
`n_distractors` random premises within the bounds, which no line cites,
are added and the premises are shuffled; the sample is dropped when the
goal or a premise is deeper than `max_depth`, or when the proof, its
distractor lines counted, has more than `max_lines` lines. `generate` passes every proof
to `check` and to the truth table and stops with an error if either
rejects one; each proof carries its canonical key, its line count and its
nesting.

| Parameter | Default | Effect |
|---|---|---|
| `n_atoms` | 4 | atoms drawn for free variables and distractors |
| `max_depth` | 3 | deepest goal or premise kept |
| `max_lines` | 12 | longest proof kept |
| `max_nesting` | 1 | most subproofs open at once |
| `n_premises` | 3 | most premises a proof uses |
| `n_distractors` | 0 | random premises the proof does not use |
| `weights` | `WEIGHTS` | relative chance of each rule at a node, and of ending the branch at a premise (`prem`) or an open assumption (`hyp`) |

## Generated proofs

Histograms of 1000 proofs, seed 0. `tests/test_generator.py` regenerates
them and fails if they differ; to refresh them after a deliberate change,
run `python -c "from nd_sandbox.logic.generator import Params, card;
print(card(Params(), 1000, 0))"` and the same with the second parameter
set. The nesting is the generated proof's, not N\*.

Training parameters, `Params()`:

| lines | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| proofs | 206 | 138 | 221 | 88 | 103 | 74 | 63 | 47 | 19 | 23 | 18 |

| nesting | 0 | 1 |
|---|---|---|
| proofs | 286 | 714 |

| premises | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| proofs | 93 | 491 | 291 | 125 |

| rule | PREM | ASSUME | REIT | ANDI | ANDE | ORI | IMPE | IFFE | IMPI | NEGI | NEGE | ORE | IFFI | CLOSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lines | 1448 | 913 | 208 | 208 | 435 | 320 | 277 | 150 | 304 | 127 | 142 | 64 | 106 | 170 |

Ladder parameters, `Params(max_nesting=3, max_lines=16, n_distractors=1)`:

| lines | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| proofs | 231 | 134 | 174 | 83 | 83 | 53 | 72 | 53 | 35 | 31 | 19 | 8 | 12 | 12 |

| nesting | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| proofs | 361 | 473 | 132 | 34 |

| premises | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| proofs | 85 | 469 | 332 | 114 |

| rule | PREM | ASSUME | REIT | ANDI | ANDE | ORI | IMPE | IFFE | IMPI | NEGI | NEGE | ORE | IFFI | CLOSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lines | 2475 | 1095 | 285 | 198 | 446 | 311 | 262 | 101 | 377 | 145 | 137 | 97 | 121 | 218 |

## Splits

`nd_sandbox/data/splits.py` builds every dataset from seeds, in this order.

1. Held-out buckets. Proofs generated with `LADDER`, the training
   parameters with `max_nesting=3` and `max_lines=16` and nothing else
   changed, are labelled by `search`: `n2` and `n3` hold the theorems with
   N\* of 2 and 3 and L\* within `K_TRAIN`, `n2-long` and `n3-long` those
   beyond it, `long` those with N\* at most 1 and L\* beyond `K_TRAIN`.
   Proofs generated with `TRAIN` that use `NEGE` give `rule`: the theorems
   `needs_negelim` marks, with N\* at most 1 and L\* within `K_TRAIN`. A
   theorem the oracle does not label goes to `unknown`, outside every
   ladder. Each bucket is split into RL-train and RL-test by a seeded hash
   of the key.
2. Controls. Every theorem of `n2`, `n3` and `rule` gets at most one
   control: a theorem from the training distribution (`RULE` for `rule`)
   with the same L\*, premises, distinct atoms, goal depth, premise depth
   and length in tokens, never trained on. A theorem without one is counted
   in the card; the card gives the standardized mean difference of every
   size statistic and connective share between the theorems and their
   controls, and the build stops when a size statistic reaches `TOL`.
3. Validation. A key whose hash falls in one of a hundred classes belongs
   to validation; training never holds it.
4. Training. `train.jsonl` is one stream from `TRAIN`, and the scaling sizes
   are its prefixes; `rule-train.jsonl` is one stream from `RULE`, without
   `NEGE`. A stream drops a proof that covers a held-out theorem of its
   experiment, holds a validation or control key, and stops the build when
   a proof nests less than its sequent's N\*.

A proof covers a theorem when the sequent of one of its closed segments
does, as `docs/measures.md` defines both; this catches a renaming, a
substitution instance, a sub-derivation and an unused premise. The
held-out theorems are indexed by every pattern their goals and premises
are instances of, so each segment's sequent looks up only the theorems it
can cover.

## The exercise set

`data/halbach/exercises.jsonl` holds the propositional exercise
statements of the textbook whose system `rules.md` implements, as written,
one per line with its source and item; no solution is kept.
`nd_sandbox/data/exercises.py` parses each with the textbook's binding (¬
tightest, then ∧ and ∨, then → and ↔, no unbracketed chain at one level)
and names its sentence letters by atoms: P, Q, R and S become p, q, r and
s, and other letters take the free atoms in order of appearance. A
statement with more letters than `ATOMS` or a formula deeper than
`MAX_DEPTH` is out of the bounds; it is listed in the card and gets no
label. Every other statement is valid by truth table and is labelled by
the oracle; one with L\* `unknown` stays in the card and out of every
ladder. Some items are the same theorem, so the card counts both the
exercises and the distinct theorems. None is ever removed for being
covered: each gets the first line of `train.jsonl` whose proof covers it,
as the training stream defines cover, or none, so whether it is covered
follows for every training size, and results are reported both ways.
