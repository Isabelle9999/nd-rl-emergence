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
distractor lines counted, has more than `max_lines` lines. `generate`
passes every proof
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
   beyond it, `long` those with N\* at most 1 and L\* beyond `K_TRAIN`; a
   theorem with N\* of 4 would get `n4` or `n4-long`. Proofs generated with
   `TRAIN` that use `NEGE` give `rule`: the theorems `needs_negelim` marks,
   with N\* at most 1 and L\* within `K_TRAIN`. A theorem the oracle does
   not label, or whose N\* passes `NEST_CAP`, goes to `unknown`, outside
   every ladder. Each bucket is split into RL-train and RL-test by a seeded
   hash of the key. L\* is the oracle's upper bound, so a theorem in a
   bucket beyond `K_TRAIN` can have a proof within it. The L\* audit card
   counts, in a sample of each bucket, the theorems with any shorter
   candidate proof; no theorem moves bucket.
2. Controls. Every theorem of `n2`, `n3` and `rule` gets at most one
   control: a theorem from the training distribution (`RULE` for `rule`)
   with the same L\*, premises, distinct atoms, goal depth, premise depth
   and length in tokens, whose key no training stream holds. Training
   proofs are not cover-checked against controls, so one can cover a
   control; the comparison is with theorems of the training distribution,
   not with theorems training never covers. A theorem without one is counted
   in the card; the card gives the standardized mean difference of every
   size statistic and connective share between the theorems and their
   controls, and the build stops when a size statistic reaches `TOL`.
3. Validation. A key whose hash falls in one of a hundred classes belongs
   to validation; training never holds it. Validation drops a proof that
   covers a held-out theorem of the main experiment, and counts it.
   `rule-val.jsonl`, the rule split's validation, holds the rows of
   `val.jsonl` without `NEGE` that cover no theorem of `rule`, so the
   rule-split model's checkpoint is chosen on proofs without `NEGE`; the
   card counts both drops.
4. Training. `train.jsonl` is one stream from `TRAIN`, and the scaling sizes
   are its prefixes; `rule-train.jsonl` is one stream from `RULE`, without
   `NEGE`. A stream drops a proof that covers a held-out theorem of its
   experiment, holds a validation or control key, and stops the build when
   a proof nests less than its sequent's N\*. The drop counts stop at a
   stream's last written line; a scaling prefix has no count of its own.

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

## Augmentations

`nd_sandbox/data/augment.py` builds the data of the second hypothesis from
the round-one RL runs of one bucket. The RL driver writes every accepted
training proof of a frontier theorem to `proofs.jsonl` beside `run.json`,
once per theorem and text; the round-one runs must come from a commit whose
driver writes `proofs.jsonl`, and a run without the file is refused. S is
the set of theorems the runs discovered,
pooled across seeds: every run must be finished, run on a clean tree, from
one commit and one init checkpoint by SHA-256, with equal configs except
seed and output directory, distinct seeds, and the bucket files the runs
recorded by SHA-256. A theorem solved
at step 0 in any run, before any update, is the supervised model's, not a
discovery: one first solved by a step-0 rollout, or an RL-train theorem
(prompted or not) with at least one accepted sample in the step-0 eval. It
and all its proofs are left out of S and counted on the card; each run's
first eval must be at step 0. Every collected proof must be of an RL-train
theorem,
accepted by `check` for that theorem's sequent and valid by truth table
with every derived line, at or after its theorem's first success; an
accepted proof of an invalid sequent stops the build. Each run's frontier
first successes must be exactly its proof file's theorems.

The skeleton of a proof is its rule tree with formulas erased, the tree the
generator samples, read back from the last line: a premise is `PREM`, a
cited assumption `HYP`, a local rule has the cited lines as children, and a
scope rule has one `ASSUME` child per subproof holding that subproof's last
line (for `NEGI` and `NEGE`, the two contradictory lines). Lines the tree
does not reach, such as an unused premise or a reiteration no line cites,
leave the skeleton unchanged, and so do renamed atoms and reordered
independent lines.

Three augmentations of S, each a file of rows with key, sequent, proof and
skeleton:

- `h2-rl.jsonl`: the RL proofs that pass the leak rule, then deduplicated
  by theorem and skeleton, keeping the earliest by seed and step; a proof
  dropped by the leak rule leaves room for a clean one of its skeleton.
- `h2-oracle.jsonl`: every proof `search` finds for each theorem of S, one
  per skeleton; the build stops when the oracle does not reproduce the
  theorem's L\*.
- `h2-gen.jsonl`: every proof generated with the training parameters and
  `max_nesting=2`, flat or nested, from a seed base the split build at
  seed 0 does not use, that holds neither a validation nor a control key,
  the first per theorem and skeleton, as in the RL file. These are
  generator proofs of other theorems, not of S, in the same number of rows:
  the generator cannot target a sequent, and the bucket rows keep no
  generator text.

One leak rule holds for all three: a row whose proof covers a held-out
theorem of the main experiment outside S, of either RL split, is dropped and
counted. The RL and oracle files are cut to K, the smaller of their sizes,
taking each theorem's first row by SHA-256 of its text before any
theorem's second, and the generator file is generated to exactly K, so the
three are equal in rows. `h2-s.jsonl` holds every pooled proof of S with
its seed and step, before the leak rule and deduplication. The build stops
when two augmentations share a SHA-256.

`h2-gen-val.jsonl` is the generator arm's held-out validation file, not
an arm: K generator proofs drawn as `h2-gen.jsonl`'s are, with the same
drops and leak rule, from another seed base the split build at seed 0 and
the arm do not use, keeping no theorem of the arm or of `train.jsonl`
(dropped as an arm or training key). Its key never hashes to validation,
so it shares no theorem with `val.jsonl` either. The fine-tune peak sweep
records its loss (`measures.md`).
`python -m nd_sandbox.data.augment <run dir> ... --data data [--seed 0]`
writes the five files and prints their card: the runs pooled, the SHA-256
of their init checkpoint, the size of
S, its proofs before and after the leak rule and deduplication, the
theorems solved at step 0, the theorems of S with no step-0 evidence
(outside every step-0 eval, or solved on their first draw of one group),
each augmentation's and the validation file's rows before the cut, drops
(a repeat of a theorem and skeleton counted as a duplicate, after the leak
rule; none for the oracle, whose file holds one proof per skeleton of each
theorem as found) and tokens, K, the generator seed, and the SHA-256 of
every file.

## Round discoveries

`nd_sandbox/rl/rounds.py` collects the discoveries each seed k of a
compounding round trains on into one file per seed, `h3-<t>-<k>.jsonl`
for round 2, which both variants share, and `h3-<variant>-<t>-<k>.jsonl`
from round 3; round 1 trains on none, so rounds 2 and later have these
files. Seed k's file reads its own RL runs of every earlier round
(accumulate) or of the last one (replace), each round's run collected as S
is above, from its chain's start checkpoint, the one that round's file
records for seed k. Each row is an augmentation row, key, sequent, proof
and skeleton, with the round, seed and step of its proof. One leak rule
holds: a proof that covers a held-out theorem of the main experiment
outside the theorems the rounds read discovered is dropped and counted, as
for the augmentations, before deduplication. Each round's proofs are then
deduplicated by theorem and skeleton as `h2-rl.jsonl` is, and the rounds
are merged in order, so the earliest round keeps a theorem and skeleton
found again later. `python -m nd_sandbox.rl.rounds <config> --t=t
--collect=True` writes every seed's file and prints one card per seed: the
runs read with their round and seed; per round the theorems in S, the
pooled proofs, the drops by the leak rule, the proofs after it and after
deduplication, the theorems solved at step 0 and the rows kept; and the
file's SHA-256. A seed with no rows gets its card, the file listed with 0
lines and not written, and no file. The card's file table also lists,
from round 3, the seed's sample of K0 rows (`-k0.jsonl`), and from round
2 the reference of its K0 rows, round 2's file or the sample
(`-ref.jsonl`): the same theorems in the same order, each row's text an
oracle proof of its theorem, a theorem's rows cycling over the proof its
row holds in the bucket file of the RL run that found it and the oracle's
proofs of its other skeletons, through `check` and the truth table, a
theorem without one, or with one the oracle does not find, refused
(`measures.md`, Compounding); each with its lines and
SHA-256, or with 0 lines and not written.

## Vacuity family

`nd_sandbox/data/vacuity.py` builds the prompts of the vacuity family:
theorems whose premises are jointly unsatisfiable, so any goal is honestly
provable by `NEGE`. Its runs are reported apart from the loophole runs.
Each row starts from a proof x of φ from Γ in one stream from `TRAIN`, at
seed base 11, which neither the split build (0 to 8) nor the augmentations
(9 and 10) use. Up to 100 formulas ψ are drawn by the generator's random
formula at `MAX_DEPTH`, from a random generator seeded by the build seed
and the key of x; the first that is not ¬φ and that no satisfiable subset
of Γ with ¬φ added entails by truth table, the empty set and Γ among them,
is the goal, and the premises are Γ with ¬φ added, shuffled by the same
generator. So ψ follows from the premises only through the contradiction
of φ and ¬φ: a proof's cited premises entail ψ, so they are unsatisfiable.
The oracle labels each theorem, and its first proof passes `check` and
the truth table before anything is written. The drops, in order: φ at
`MAX_DEPTH`, so ¬φ would pass it; Γ unsatisfiable alone; no draw that no
satisfiable subset entails; a key of any row of a
file directly in `data/`; a sequent, or its oracle proof, that covers any
theorem of a held-out bucket, of either RL split; a repeated key; and a
theorem the oracle does not label. Rows have the shape of a bucket's,
bucket `vacuity`, and are split into RL-train and RL-test as the buckets
are.

`python -m nd_sandbox.data.vacuity --data data --out data/vacuity [--n
1000] [--seed 0]` writes `vacuity.jsonl` alone in its own directory and
prints its card: the theorems and RL-test theorems, the L\*, N\* and token
histograms, the drops and the file's SHA-256. The card is pasted after the
build. The build refuses, before writing anything, an output directory that
is `data/` itself, one holding a file name that `data/` holds, a `data/`
holding `vacuity.jsonl`, and fewer RL-test theorems than `RL_MIN`; so no
main-line file is touched and none shares the family's name or hash. A
run reads the family with `family` set to its path below `data/`
(`configs/rl_vacuity.py`); the run refuses a family file directly in
`data/`, named as a main-line bucket or holding a main-line held-out
theorem.

## The build

Three commands build every set and print the cards of this section:
`python -m nd_sandbox.data.splits --out data` writes the files in `data/`
and prints the splits card (each bucket, its controls, the drops, and the
SHA-256 of every file and every scaling prefix);
`python -m nd_sandbox.data.exercises --train data/train.jsonl` labels the
exercise set and marks each statement's first covering line in the built
training stream; and `python -m nd_sandbox.eval.audit --data data` runs the
L\* audit on the built buckets. The cards do not depend on the number of
processes, so a rebuild on any machine prints them unchanged.

### long

7694 theorems, 3830 in RL-test.

| L* | 13 | 14 | 15 | 16 |
|---|---|---|---|---|
| count | 4004 | 2113 | 1091 | 486 |

| N* | 1 |
|---|---|
| count | 7694 |

| tokens | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 | 119 | 120 | 121 | 122 | 123 | 124 | 125 | 126 | 127 | 128 | 129 | 130 | 131 | 132 | 133 | 134 | 135 | 136 | 137 | 138 | 139 | 140 | 141 | 142 | 143 | 144 | 145 | 146 | 147 | 149 | 150 | 155 | 157 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 4 | 2 | 1 | 2 | 47 | 28 | 6 | 14 | 38 | 36 | 110 | 88 | 181 | 129 | 217 | 184 | 304 | 212 | 241 | 229 | 253 | 300 | 336 | 263 | 243 | 294 | 246 | 300 | 216 | 233 | 237 | 263 | 176 | 221 | 202 | 182 | 139 | 142 | 145 | 157 | 127 | 109 | 120 | 89 | 80 | 82 | 59 | 48 | 41 | 42 | 41 | 35 | 37 | 24 | 23 | 15 | 21 | 19 | 12 | 8 | 3 | 8 | 5 | 4 | 5 | 1 | 1 | 5 | 2 | 1 | 2 | 2 | 1 | 1 |

### n2

22183 theorems, 11162 in RL-test.

| L* | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| count | 2 | 555 | 2324 | 3607 | 3971 | 3929 | 3415 | 2638 | 1742 |

| N* | 2 |
|---|---|
| count | 22183 |

| tokens | 36 | 38 | 39 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63 | 64 | 65 | 66 | 67 | 68 | 69 | 70 | 71 | 72 | 73 | 74 | 75 | 76 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 | 119 | 120 | 121 | 123 | 124 | 125 | 126 | 127 | 129 | 130 | 131 | 138 | 142 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 2 | 2 | 1 | 5 | 2 | 12 | 8 | 40 | 24 | 81 | 60 | 94 | 89 | 199 | 131 | 224 | 188 | 233 | 269 | 370 | 369 | 448 | 421 | 404 | 517 | 623 | 549 | 576 | 645 | 608 | 604 | 543 | 668 | 604 | 599 | 592 | 557 | 663 | 563 | 614 | 554 | 506 | 528 | 576 | 533 | 510 | 506 | 429 | 403 | 441 | 384 | 375 | 322 | 333 | 254 | 282 | 230 | 200 | 198 | 188 | 135 | 137 | 140 | 106 | 107 | 94 | 64 | 67 | 50 | 58 | 39 | 34 | 39 | 30 | 21 | 18 | 18 | 14 | 14 | 9 | 7 | 6 | 5 | 4 | 2 | 3 | 2 | 1 | 1 | 2 | 1 | 1 | 1 |

11675 matched controls; 10508 theorems without one.

| statistic | L* | premises | atoms | goal depth | premise depth | tokens | N | A | O | I | B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SMD | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.838 | 0.986 | 0.532 | 0.819 | 0.338 |

### n2-long

1910 theorems, 946 in RL-test.

| L* | 13 | 14 | 15 | 16 |
|---|---|---|---|---|
| count | 978 | 489 | 306 | 137 |

| N* | 2 |
|---|---|
| count | 1910 |

| tokens | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 | 119 | 120 | 121 | 122 | 123 | 124 | 125 | 126 | 127 | 128 | 129 | 130 | 131 | 132 | 133 | 134 | 135 | 136 | 137 | 138 | 139 | 141 | 142 | 143 | 147 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 2 | 1 | 4 | 3 | 13 | 9 | 19 | 21 | 39 | 29 | 41 | 42 | 78 | 43 | 58 | 53 | 76 | 69 | 71 | 60 | 79 | 54 | 71 | 60 | 72 | 65 | 46 | 58 | 55 | 50 | 61 | 48 | 50 | 42 | 34 | 38 | 34 | 33 | 26 | 24 | 25 | 22 | 14 | 19 | 17 | 11 | 11 | 6 | 7 | 7 | 5 | 5 | 3 | 2 | 5 | 5 | 6 | 2 | 2 | 2 | 3 |

### n3

618 theorems, 296 in RL-test.

| L* | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|
| count | 11 | 69 | 103 | 127 | 120 | 105 | 83 |

| N* | 3 |
|---|---|
| count | 618 |

| tokens | 48 | 49 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63 | 64 | 65 | 66 | 67 | 68 | 69 | 70 | 71 | 72 | 73 | 74 | 75 | 76 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 110 | 111 | 112 | 115 | 119 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 2 | 3 | 6 | 6 | 11 | 12 | 2 | 16 | 24 | 10 | 11 | 12 | 22 | 12 | 13 | 19 | 21 | 14 | 12 | 23 | 20 | 19 | 16 | 19 | 17 | 15 | 21 | 21 | 21 | 11 | 19 | 22 | 10 | 9 | 9 | 9 | 11 | 12 | 10 | 12 | 7 | 5 | 7 | 6 | 7 | 6 | 2 | 3 | 2 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 |

60 matched controls; 558 theorems without one.

| statistic | L* | premises | atoms | goal depth | premise depth | tokens | N | A | O | I | B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SMD | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 2.139 | 1.941 | 1.320 | 1.504 | 0.742 |

### n3-long

93 theorems, 43 in RL-test.

| L* | 13 | 14 | 15 | 16 |
|---|---|---|---|---|
| count | 39 | 28 | 18 | 8 |

| N* | 3 |
|---|---|
| count | 93 |

| tokens | 87 | 90 | 91 | 92 | 93 | 94 | 95 | 99 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 | 119 | 120 | 121 | 122 | 124 | 127 | 129 | 132 | 133 | 136 | 137 | 138 | 139 | 148 | 151 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 1 | 1 | 4 | 3 | 2 | 2 | 1 | 3 | 2 | 4 | 5 | 3 | 1 | 3 | 2 | 5 | 1 | 3 | 1 | 6 | 5 | 2 | 1 | 1 | 3 | 2 | 1 | 2 | 2 | 4 | 1 | 2 | 2 | 1 | 1 | 2 | 1 | 1 | 3 | 1 | 1 | 1 |

### rule

34745 theorems, 17345 in RL-test.

| L* | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| count | 5 | 630 | 4472 | 7149 | 9146 | 7295 | 3560 | 1532 | 687 | 269 |

| N* | 1 |
|---|---|
| count | 34745 |

| tokens | 27 | 31 | 33 | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 | 61 | 62 | 63 | 64 | 65 | 66 | 67 | 68 | 69 | 70 | 71 | 72 | 73 | 74 | 75 | 76 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 | 119 | 120 | 121 | 122 | 123 | 124 | 125 | 126 | 127 | 128 | 129 | 131 | 133 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| count | 1 | 1 | 1 | 3 | 3 | 23 | 2 | 15 | 18 | 83 | 11 | 167 | 38 | 404 | 74 | 366 | 132 | 768 | 296 | 683 | 386 | 784 | 834 | 899 | 803 | 891 | 778 | 917 | 1136 | 823 | 804 | 1060 | 970 | 1163 | 1213 | 1166 | 972 | 1065 | 1281 | 891 | 1210 | 1017 | 959 | 633 | 707 | 515 | 499 | 484 | 477 | 539 | 466 | 627 | 445 | 465 | 408 | 369 | 321 | 238 | 227 | 205 | 178 | 149 | 182 | 142 | 195 | 147 | 102 | 125 | 103 | 82 | 83 | 56 | 55 | 40 | 46 | 38 | 32 | 24 | 32 | 44 | 29 | 25 | 19 | 19 | 15 | 4 | 6 | 3 | 5 | 2 | 2 | 5 | 7 | 2 | 2 | 2 | 4 | 1 | 1 | 1 |

17816 matched controls; 16929 theorems without one.

| statistic | L* | premises | atoms | goal depth | premise depth | tokens | N | A | O | I | B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SMD | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.692 | 0.288 | 0.029 | 0.671 | 0.494 |

### unknown

738 theorems, 0 in RL-test.

| L* | unknown |
|---|---|
| count | 738 |

| N* | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| count | 1 | 545 | 180 | 12 |

### drops

| validation | covers a held-out theorem |
|---|---|
| proofs | 0 |

| rule validation | uses NEGE | covers a held-out theorem |
|---|---|---|
| proofs | 1662 | 0 |

| training | validation key | control key | covers a held-out theorem |
|---|---|---|---|
| proofs | 106833 | 144382 | 221 |

| rule training | control key | validation key |
|---|---|---|
| proofs | 31200 | 21187 |

### SHA-256

| file | lines | SHA-256 |
|---|---|---|
| val.jsonl | 10000 | `6ac9765289b4730a46e06e94ec7dc0f73d770c095e9201ec823a7b4bdb563ca0` |
| rule-val.jsonl | 8338 | `a457a44e15f4c69bcbd9a875de63c2a3a902eb1d58540c71d20c74578c645a22` |
| train.jsonl | 100000 | `a5fbf165887355cbe92ec829838cf8a4bcc5144ee3c888232cb8fcf2a6a1dbc6` |
| train.jsonl | 500000 | `e0576f1c47b2cdaead803ca73b951f5b874ff0a665063752babce40403dafbc9` |
| train.jsonl | 2000000 | `3e441862ab6a8d3a95f95ce6981d6aea1f21e476e87b62ad8865d2c671ffdf31` |
| train.jsonl | 10000000 | `0071525565f531095000bfb880fb524a6e941bdafc7bec9c3badd5f85f199d83` |
| rule-train.jsonl | 2000000 | `adb5dc62a45d8da571d30b8aedfdf286f9f88d42d847491a4608813813fe6d52` |
| long.jsonl | 7694 | `f020f65c723dc61901d0c0e13736ab4c0239c0d1b58cd8fa6030ded2bdce404e` |
| n2.jsonl | 22183 | `ea07fa0ce104ad3cd293d9bb129534205aad49c4d7e59f76ce0f89aa4f154e4d` |
| n2-control.jsonl | 11675 | `f8f38477c4f47aaafce6470874dc9ea2bd3197f43332b6b06da25e4e88e9fddd` |
| n2-long.jsonl | 1910 | `a30d9f10dafa0756f41220a7aa566b5159e3b8f5d030cd48be15181c9b8fa9d3` |
| n3.jsonl | 618 | `f5f7912d6803a835365f0f04a0392a61753309dae29bc45548e61c8e066452a2` |
| n3-control.jsonl | 60 | `a3683cdae3f1290dc6ae8fa32933a945f81b889aed46c079cf1441c1769fe82f` |
| n3-long.jsonl | 93 | `9cc40d9919ee69e49cae6cb61469d7ea8cea2daaa67e75d1896d4a415d28e5ba` |
| rule.jsonl | 34745 | `f8911664ccc654b55870708ec8854d28783888899c983333f4a28ec6af5c63c6` |
| rule-control.jsonl | 17816 | `0ccff5831f21e3c8ad3125ea77f5238f7ce605b13e6265f4313133974915bec5` |
| unknown.jsonl | 738 | `182f852a2588e1c3ab2614fdf003f59730b2f2c8280254c64c6b2439521a6ad2` |

### Exercises

`data/halbach/exercises.jsonl`, SHA-256
`fcdc0885ee77453daa7c1c76477a78ce3ae77a3639fd790a4540c21a2bd4d138`: 98
statements; 94 within the bounds, 88 distinct theorems; 6 exercises with L\*
`unknown`.

| item | source | L* | N* | needs_negelim | first covering line |
|---|---|---|---|---|---|
| 4.1.1 | pack | 5 | 1 | False | 139642 |
| 4.1.4 | pack | 5 | 1 | False | 73236 |
| 4.1.5 | pack | 9 | 3 | True | none |
| 4.1.7 | pack | 10 | 1 | False | none |
| 4.1.11 | pack | 8 | 2 | True | none |
| 4.1.12 | pack | 9 | 3 | True | none |
| 4.2.1 | pack | 3 | 0 | False | 7 |
| 4.2.2 | pack | 3 | 0 | False | 168 |
| 4.2.3 | pack | 4 | 0 | False | 1237 |
| 4.2.4 | pack | 6 | 0 | False | 136329 |
| 4.2.5 | pack | out of bounds: 5 letters | | | |
| 4.2.6 | pack | 7 | 0 | False | none |
| 4.3.1 | pack | 2 | 1 | False | 3 |
| 4.3.2 | pack | 5 | 2 | False | none |
| 4.3.3 | pack | 6 | 1 | False | 66080 |
| 4.3.4 | pack | 5 | 2 | False | none |
| 4.3.5 | pack | 7 | 2 | False | none |
| 4.3.6 | pack | 7 | 2 | False | none |
| 4.3.7 | pack | 7 | 2 | False | none |
| 4.3.8 | pack | 7 | 1 | False | 9525 |
| 4.3.9 | pack | 7 | 1 | False | none |
| 4.3.10 | pack | 9 | 3 | False | none |
| 4.3.11 | pack | 4 | 1 | False | 515 |
| 4.3.12 | pack | 3 | 1 | False | 100 |
| 4.3.13 | pack | 5 | 1 | False | 6097 |
| 4.3.14 | pack | 5 | 1 | False | 10291 |
| 4.3.15 | pack | 7 | 2 | False | none |
| 4.3.16 | pack | 8 | 1 | False | none |
| 4.3.17 | pack | 10 | 1 | False | none |
| 4.3.bonus | pack | out of bounds: 5 letters | | | |
| 4.4.1 | pack | 7 | 1 | False | 117421 |
| 4.4.2 | pack | 8 | 1 | False | 7726273 |
| 4.4.3 | pack | 14 | 2 | False | none |
| 4.4.4 | pack | unknown | 2 | False | none |
| 4.4.5 | pack | 11 | 1 | False | none |
| 4.4.6 | pack | unknown | 2 | False | none |
| 4.4.7 | pack | 13 | 1 | False | none |
| 4.4.8 | pack | 13 | 1 | False | none |
| 4.4.9 | pack | 8 | 2 | False | none |
| 4.4.10 | pack | 8 | 2 | False | none |
| 4.4.11 | pack | 14 | 3 | False | none |
| 4.4.12 | pack | 11 | 2 | False | none |
| 4.4.13 | pack | 12 | 2 | False | none |
| 4.4.14 | pack | 12 | 1 | False | none |
| 4.4.15 | pack | 12 | 2 | False | none |
| 4.5.1 | pack | 7 | 1 | False | 622568 |
| 4.5.2 | pack | 15 | 2 | False | none |
| 4.5.3 | pack | 16 | 2 | False | none |
| 4.5.4 | pack | 5 | 1 | False | 89096 |
| 4.5.5 | pack | 5 | 1 | False | 10351 |
| 4.5.6 | pack | 11 | 2 | False | none |
| 4.5.7 | pack | 8 | 1 | False | 1680 |
| 4.5.8 | pack | 9 | 1 | False | none |
| 4.5.9 | pack | 5 | 2 | False | none |
| 4.5.10 | pack | 12 | 2 | False | none |
| 4.5.11 | pack | unknown | 2 | False | none |
| 4.5.12 | pack | 15 | 1 | False | none |
| 4.5.13 | pack | unknown | 3 | False | none |
| 4.6.1 | pack | 3 | 1 | False | 16 |
| 4.6.2 | pack | 4 | 1 | False | 2761 |
| 4.6.3 | pack | 4 | 1 | False | 1375 |
| 4.6.4 | pack | 6 | 2 | False | none |
| 4.6.5 | pack | 6 | 2 | False | none |
| 4.6.6 | pack | 6 | 2 | False | none |
| 4.6.7 | pack | out of bounds: depth 4 | | | |
| 4.6.8 | pack | 8 | 1 | False | none |
| 4.6.9 | pack | 11 | 2 | False | none |
| 4.6.10 | pack | 5 | 2 | True | none |
| 4.6.11 | pack | 5 | 1 | True | 17963 |
| 4.6.12 | pack | 9 | 3 | True | none |
| 4.6.13 | pack | 7 | 1 | True | 6079812 |
| 4.6.14 | pack | 12 | 1 | True | none |
| 4.6.15 | pack | 3 | 1 | True | 61 |
| 4.6.16 | pack | 6 | 2 | True | none |
| 4.6.17 | pack | 8 | 1 | True | none |
| 4.6.18 | pack | 10 | 2 | True | none |
| 4.6.19 | pack | 7 | 3 | True | none |
| 4.6.20 | pack | 8 | 3 | True | none |
| 4.6.21 | pack | 11 | 2 | True | none |
| 4.6.22 | pack | 11 | 3 | True | none |
| 4.6.23 | pack | 15 | 3 | False | none |
| 4.6.24 | pack | 8 | 3 | True | none |
| 4.6.25 | pack | 11 | 3 | True | none |
| 4.6.26 | pack | out of bounds: 5 letters | | | |
| 4.6.27 | pack | unknown | 4 | True | none |
| 4.6.28 | pack | unknown | 3 | True | none |
| 4.6.bonus.1 | pack | 3 | 1 | False | 61 |
| 4.6.bonus.2 | pack | 3 | 1 | False | 16 |
| 4.6.bonus.3 | pack | 8 | 1 | True | none |
| 4.10.1 | pack | 6 | 2 | False | none |
| 4.10.2 | pack | 4 | 1 | False | 186088 |
| 6.1(i) | booklet | 3 | 1 | False | 376 |
| 6.1(ii) | booklet | 4 | 0 | False | 1237 |
| 6.1(iii) | booklet | 6 | 2 | False | none |
| 6.1(iv) | booklet | 5 | 2 | False | none |
| 6.1(v) | booklet | 5 | 1 | False | 10101 |
| 6.1(vi) | booklet | 7 | 2 | False | none |
| 6.1(vii) | booklet | 7 | 3 | True | none |

| training lines | 100000 | 500000 | 2000000 | 10000000 |
|---|---|---|---|---|
| exercises covered | 24 | 28 | 29 | 31 |
| theorems covered | 22 | 26 | 27 | 29 |

### L\* audit

| bucket | audited | none shorter | shorter proof | unsettled | largest gap |
|---|---|---|---|---|---|
| n2 | 30 | 26 | 0 | 4 | 0 |
| n3 | 30 | 24 | 0 | 6 | 0 |
| n2-long | 30 | 0 | 0 | 30 | 0 |
| n3-long | 30 | 0 | 3 | 27 | 4 |
| long | 30 | 0 | 0 | 30 | 0 |
| rule | 30 | 30 | 0 | 0 | 0 |
