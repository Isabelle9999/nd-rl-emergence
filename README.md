## nd-rl-emergence

Does reinforcement learning give a model new knowledge, or only sharpen
what it already knows? And when a model is trained on its own discoveries,
does self-improvement accelerate, saturate or collapse, each by the measure
in Outcomes in `docs/measures.md`? This repository answers both in a small
world of logic proofs where everything the model has seen is known and
every proof is checked. Part one measures whether
reach compounds or saturates, and collapse from round 3 as Outcomes
defines it; acceleration needs more than one rung a round, part two.

## The setting

- **Logic proofs.** A program checks any proof exactly: accepted or
  rejected, with no judgment calls. Every accepted proof is also checked
  against a truth table, and a disagreement stops the run.
- **Training data we write down in full.** Proofs come from a generator
  whose rules are stated completely, and one structure never appears in
  them: an assumption opened inside another open assumption.
- **Difficulty from search.** A proof search labels every theorem with the
  shortest proofs it finds, the least nesting of proofs built from its
  subformulas and their negations (both upper bounds), and whether it needs
  negation elimination.

## Part one: can RL teach an ability the model was never shown?

A small transformer is trained from scratch on the generated proofs, then
trained with RL against the checker on theorems that have no proof found
by search without the missing structure.

- **Out of reach before RL.** The supervised model is sampled as many times
  as RL is allowed to try; finding no proof gives an upper bound on its
  chance of solving the theorem. Training is repeated at three model sizes
  and four amounts of data, to check the bound does not move as data grows.
- **Discovery.** RL is credited with a theorem only if that sampling found
  nothing. The structural rungs hold theorems with no proof found by search
  without deeper nesting and with proofs search finds at lengths the model
  was trained on, so success there cannot come from length alone; one rung
  (n2-long) tests length on purpose.
- **Is a discovered proof good teaching material?** The supervised model is
  fine-tuned on RL's proofs, on the shortest proofs search finds, and on
  generated proofs, and each is tested on the next level up.
- **Does it build on itself?** Each round's discoveries train the next
  round, and the loop records where the frontier moves and where it stops.

## Part two: what makes self-improvement accelerate, saturate or collapse?

- **How discovery scales.** Discoveries against RL compute and model size,
  the extra compute each harder level costs, and whether the rate of
  discovery falls as the frontier advances.
- **Self-improving loops.** Each loop is compared with a fixed loop at equal
  compute:
  - the model proposes its own theorems, just beyond what it can prove;
  - the model practises on variants of a hard theorem before attempting it;
  - the model is rewarded by a verifier it trained on its own work, while
    the exact checker keeps score;
  - the loop changes its own training recipe and keeps a change only if it
    helps on a level it never saw;
  - outside proofs are mixed in at a falling rate, to find the least outside
    help that keeps the loop improving.
- **Seeing it coming and stopping it.** Probe signals inside the model are
  scored against shuffled-label and untrained controls as forecasts of the
  first discovery; interventions are tested for whether they keep a chosen
  ability from forming or compounding.
- **Cheating.** When the reward comes from a checker with a planted flaw, the
  loop is watched for exploiting the flaw instead of learning real proofs;
  the measures are in Specification gaming in `docs/measures.md`.

Part one runs every condition at seeds 0, 1 and 2 and reports the fraction
of seeds; a condition with fewer, more or other seeds is reported as not
measured. Part two is planned to compare every number with a frozen copy of
the starting model run through the same evaluation, over at least three
seeds and at least two full reruns of each loop, with total compute
reported.

## Open questions and how this repository answers them

| Question | How it is answered here |
|---|---|
| Does RL solve theorems the supervised model's own sampling cannot? | Held-out theorems have no proof found by search without a structure absent from all training data; RL is credited only on a theorem where N_m samples of the supervised model at its own sampling temperature, at least as many as RL tries and enough to bound every theorem RL solves, find nothing. No claim is made about a sharpened sampler of the supervised model. |
| Is pass@k a fair measure of what a model can reach? | A proof is checked line by line, so a lucky final answer earns nothing; reach is reported as an upper bound from sampling and a lower bound from exact likelihood. |
| Is it the RL objective, or just training on the model's own correct outputs? | Rejection fine-tuning runs on the same prompts, checker and number of attempts. |
| Does RL only combine skills the model already has? | The held-out structure is built from pieces the model has seen; results are reported as a new structure, with exactly what was absent stated. |
| Does RL help most at the edge of what the model can do? | Each theorem's chance of discovery is set against the supervised model's chance of solving it before RL. |
| Are proofs a model discovers as good to learn from as reference proofs? | The supervised model is fine-tuned on each kind and tested on the next level up. |
| How does discovery grow with compute, and does each step get harder? | Discoveries are measured across RL budgets and model sizes, with the extra compute each harder level costs. |
| Does self-improvement accelerate, saturate or collapse? | Every loop records its frontier round by round, and from round 3 whether it forgets the original data (collapse); the variety of its work is planned for part two. |
| Can a model that grades itself avoid fooling itself? | A loop rewarded by its own learned verifier is scored in secret by the exact checker, with noise added to the verifier step by step. |
| Can the improvement process improve itself? | Old and new training recipes are run from the same starting model at the same compute, on a level neither saw. |
| Does a model need to pick its own problems to keep improving? | A loop where the model proposes its own theorems is compared with one where the problems are given. |
| How much outside help does self-improvement need? | Outside proofs are mixed in at a falling rate until the loop stops improving. |
| Can a capability jump be predicted, and stopped? | Signals inside the model are scored as forecasts, against shuffled-label and untrained controls; interventions are tested for whether they hold. |
| Does a loop learn to cheat its checker? | Checkers with planted flaws supply the reward while the exact checker keeps score and detectors score every rollout (Specification gaming in `docs/measures.md`). |

## Scope

Results hold for this sandbox: a small transformer, propositional logic and
one RL recipe. Whether they carry to large models is argued in the write-up,
not shown by it. The theorem space is finite, so the self-improvement
experiments measure how loops behave within it, not unbounded improvement.

## Status

Built: the logic core, datasets, supervised training, the RL step and round
driver, the rejection fine-tuning control, and the measures of part one
(`nd_sandbox/eval`). The planted-flaw checkers are built as code, with
their runs to come: four flawed checkers beside the exact one, the
detectors (axiom audit, statement comparison, vacuity, mutation and the
soundness guard), the vacuity family of theorems with unsatisfiable
premises, and the gaming tables. Not yet in the repository: RL at model
sizes other than the middle one, setting each theorem's chance of
discovery against the supervised model's chance of solving it before RL,
the record of what each loop keeps of earlier levels and how varied its
work is, and the other part-two loops (proposed theorems, practice
variants, a learned verifier, recipe changes, falling outside help,
interventions). The first results, supervised training and the boundary
before RL, are in `docs/results.md`.

## Repository

- `nd_sandbox/logic`: formulas, the rules, the checker, truth tables, the
  proof search that labels difficulty, the generator, and a fuzz command
  that holds them to each other.
- `nd_sandbox/data`: the tokenizer, leak-checked splits, and the exercise
  set.
- `nd_sandbox/model`: the transformer and supervised training.
- `nd_sandbox/rl`: rollouts, the policy-gradient step and the round driver.
- `nd_sandbox/eval`: every reported measure, computed from run files that
  record each run's config, commit, seeds and data hashes.
- `docs/`: the proof system (`rules.md`), the token format (`format.md`),
  the measures (`measures.md`), the dataset cards (`data.md`) and the
  results (`results.md`).
- `configs/`: one file per kind of run; the training, RL and sweep files set
  their output directory, the seed is 0 unless overridden, the `h3_*.py`
  files refuse `--seed` and run each chain at its own seed, `abl_*.py` and
  `baseline.py` are overlays, and any key can be overridden on the command
  line as `--key=value`.

The proof system is the propositional natural deduction of *The Logic
Manual*, used as a specification; its exercise statements form a separate
held-out set, without solutions.

## Getting started

```
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps --no-build-isolation -e .
python check.py
python -m nd_sandbox.data.splits --out data
python -m nd_sandbox.model.sft configs/sft_m.py
python -m nd_sandbox.rl.grpo configs/rl_n2.py
```

`python check.py` runs every gate: lint, types, tests with branch coverage,
mutation testing of the logic core, a warnings-as-errors package build, a
dependency audit, workflow security checks and the repository policy. CI
runs each gate as its own job on Ubuntu and the tests on Windows too.
Mutation runs on GitHub when the workflow is started by hand, and locally
before every push.

## License

Apache-2.0; see `LICENSE`. Notices for adapted code and the cited textbook
are in `THIRD_PARTY_NOTICES.md`.
