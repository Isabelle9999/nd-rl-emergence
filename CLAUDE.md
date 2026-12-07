# CLAUDE.md

This file provides guidance to Claude Code when working with code in this
repository. Claude Code loads it at the start of every session; read it in
full before anything else. The task you are given is self-contained: there
are no planning documents in this repository to look for, and none to ask
for. If a precondition in your task does not hold, stop and report instead
of working around it.

## Project

**nd-rl-emergence.** Can RL find proofs supervised training never could? A
transformer trained from scratch on propositional natural-deduction proofs
is optimized against an exact proof checker on theorems whose proof
structure (nested subproofs) never appears in its training data. The
project measures whether that happens, whether the discovered proofs are as
informative as textbook proofs, and whether retraining on them compounds.

Three things are true by construction and every change must keep them so:
the checker is the only authority on whether a proof is accepted; the
oracle search is the only authority on a theorem's difficulty labels; the
generator is never trusted for validity, so everything it emits passes
through the checker. A fourth is measured, never assumed: every accepted
proof proves a sequent that a truth table confirms valid, and a violation
halts the run.

The engineering rule is the least amount of files and the least amount of
code that does the job completely. One toolchain: Python 3.11 (pinned in
`.python-version`), dependencies pinned to exact versions in
`pyproject.toml` and hash-locked with every transitive dependency in
`requirements-dev.txt`, added in the commit that first uses them. Prefer a
function to a framework, a file to a package, and deleting to adding. No
notebooks in the repository.

## behavior
do not guess silently. state assumptions before acting.
if anything is ambiguous, ask instead of choosing.
if a simpler solution exists, say so before implementing.
if the request seems wrong or overcomplicated, say so.
do not act certain when uncertain.
report what you read in full vs sampled, with line counts. never call a sampled file read.

## code style
minimum code to solve the problem. no extra features.
no abstractions for one-time use.
short names.
no decorative dividers. no emoji.
comments: plain lowercase, a word or two, no full sentences.
no all-caps in comments or output.
match existing style when editing existing code.

## scope and diffs
only change what the task requires.
touch as few files as possible. create only files actually needed.
broad rewrites vs. targeted fix work follow exactly to instructions.
do not refactor, reformat, or fix neighboring issues unless asked. mention them separately.
preserve existing structure unless changing it is required.

## reading code
read surrounding code before editing.
identify local conventions before introducing new patterns.
before defining anything new, search for an existing equivalent and show the raw search output.
name the existing artifact in this repo whose shape you are mirroring.
if nothing in the repo resembles your new definition, treat that as a design defect until proved otherwise.
precedence for design decisions: this repo first, then established libraries (PyTorch, nanoGPT), then papers. never lift a shape from a paper into this codebase without checking how this codebase already expresses it.
if context is missing, say so.

## Repository layout

```
CLAUDE.md  README.md  LICENSE  THIRD_PARTY_NOTICES.md
.gitignore  .gitattributes  .python-version  pyproject.toml  requirements-dev.txt  check.py
.github/workflows/ci.yml  .github/dependabot.yml
nd_sandbox/
  bounds.py        frozen bounds: atoms, formula depth, training line and nesting limits, block size
  logic/           formulas, rules, verifier (check), truth tables, oracle (search), minimal-logic decider, generator, canonical keys
  data/            tokenizer, leak-checked splits, the textbook exercise set (statements only)
  model/           gpt (mirrors nanoGPT model.py), sft (mirrors nanoGPT train.py)
  rl/              rollouts, the policy-gradient step
  eval/            pass@k, exact likelihood, ladder figures, probes
tests/             pytest suite; tests/corpus/pos and tests/corpus/neg hold proofs the checker must accept and reject
docs/              rules.md, format.md, measures.md, data.md: the proof system, the token format, the difficulty measures, the dataset cards
configs/           run configs as Python files, nanoGPT style (from the first training commit on)
data/              generated datasets, git-ignored except small fixtures and the exercise statements
runs/              run.json and checkpoints; git-ignored
private/           git-ignored; nothing in it is ever committed
```

Dependency direction: `logic → data → model → rl → eval`, with the frozen
bounds below them all. `nd_sandbox/logic` imports only `bounds` from the rest
of `nd_sandbox`, and a test parses every module there and rejects any other
import of the package, relative and dynamic imports included; `eval` may
import everything.

## Build / run / verify

```powershell
python -m pip install --require-hashes -r requirements-dev.txt   # once per environment: every tool, hash-locked
python -m pip install --no-deps --no-build-isolation -e .        # the package itself, editable
python check.py                  # every gate; the merge criterion
python check.py tests            # one or more gates by name while iterating
python -m nd_sandbox.logic.fuzz --n 100000   # generator, mutants and oracle against check and truth
```

The fuzz command is run whenever `check`, `rules.py`, `formulas.py`, the
generator or the oracle change; it ends `FUZZ PASS` or `FUZZ FAIL`.
`python check.py` is the one check command. Each gate prints a status line,
`PASS`, `FAIL` or `SKIP`, then its output if it fails; the last line is the
summary, and the exit code is non-zero when any gate fails. The gates:

- `lint`: `ruff check` and `ruff format --check`.
- `types`: `pyright`, strict on `nd_sandbox/logic`.
- `tests`: `pytest` in development mode with warnings as errors, strict
  configuration, and the branch-coverage minimum set in `pyproject.toml`.
- `mutation`: `mutmut` on `nd_sandbox/logic`. Every mutant that survives,
  or that no test runs, is listed in `tests/survivors.txt` with the reason
  it is kept; the gate fails on such a mutant not listed, a listed mutant
  now caught, after it is run again alone and caught again (one that
  survives alone counts as survived and is reported as flaky), a line
  without a reason or listed twice, a mutant the run left unfinished, or a
  score below the minimum. Skipped while `logic/` has no source files; on a
  branch where no file a mutation run reads (`nd_sandbox/`, `docs/`,
  `configs/`, `data/halbach/`, `tests/`, `pyproject.toml`,
  `requirements-dev.txt`, `.python-version`, `check.py`) differs from where
  the branch left `origin/main`, committed, uncommitted or new, since the
  result there stands; and on Windows, where mutmut does not run (the local
  check on Linux enforces it).
- `build`: `compileall` and an import with warnings as errors, then the
  sdist and wheel built with warnings as errors, `twine check --strict`, and
  a check that the wheel holds only the package.
- `audit`: `pip-audit` on `requirements-dev.txt`.
- `workflows`: the workflow and Dependabot files against their schemas, and
  `zizmor` at its strictest persona, `auditor`.
- `policy`: over tracked and new, not ignored files: nothing under
  `private/`, no TODO or FIXME, no planning identifiers, clean whitespace,
  and spelling; commit subjects `area: what changed`. A tool that is
  missing fails its gate instead of stopping the command.

CI runs every gate as its own job on Ubuntu, and `tests` on Windows too, on
every pull request, on every push to `main`, and weekly, except `mutation`.
The standard runners of a private repository have two cores, too few to
run every mutant within a job's limit, so on GitHub `mutation` runs only
when the workflow is started by hand, with a 360-minute limit; the local
check on Linux runs every mutant whenever a file a mutation run reads has
changed, and the local CI runs it before every push. Before a pull request
is merged, the owner brings `origin/main` into its branch when the pull
request page says it is out of date, and the local CI runs on the result,
so the merged tree is the one the local CI checked. A dependency change
edits `pyproject.toml` and regenerates the lock in the same commit, with
the command in the header of `requirements-dev.txt` and the uv version
that `required-version` in `pyproject.toml` pins.

## Architecture

Five layers, in dependency order:

- **Logic core.** Formulas in prefix notation; the twelve rules of the
  textbook's propositional natural-deduction system plus reiteration, as
  pure functions; `check` (scope stack, citations, goal); `truth` (truth
  tables, the independent soundness check); `search` (the oracle: the
  shortest proofs it finds and the least nesting over candidate
  formulas); `minimal` (a decider for the rule-necessity tag); the
  skeleton-first generator with named parameters; canonical keys; `fuzz`.
- **Data.** Leak-checked splits; a fixed-vocabulary tokenizer; dataset
  cards with SHA-256 digests.
- **Model.** The GPT mirror of nanoGPT and supervised training with a
  completion-only loss.
- **RL.** Batched rollouts; the group-relative policy-gradient step with a
  binary reward from `check`; a prompt mixture that asserts held-out test
  theorems never appear.
- **Evaluation.** pass@k, rule-of-three reach bounds, exact likelihood on
  enumerated proofs, ladder figures, probes.

Read the existing module in a layer before adding to it; new modules
mirror the closest existing one, and the first module of a layer mirrors
the file in nanoGPT or PyTorch named in the task.

## Rules during the build

- `check` is the only authority on acceptance; `search` the only authority
  on difficulty labels; the generator's output always passes through
  `check`. An accepted proof whose sequent fails the truth table halts the
  run and is never scored.
- `nd_sandbox/bounds.py`, the token format and `check` change only through
  a task that says so explicitly, and such a change bumps the checker
  version so that cached acceptance results are invalid.
- Held-out test theorems never appear in an RL prompt; the sampler asserts
  it.
- Every dataset file is content-hashed and carded in `docs/data.md`. Every
  run writes `run.json` with its config, commit, data hashes, seeds, device
  and library versions. Metrics come only from `nd_sandbox/eval`; no number
  is typed by hand into docs.
- Seeds are explicit everywhere. Results report the fraction of seeds,
  never a best seed.
- Tests are load-bearing: every module in `logic/` ships with a positive
  and a negative corpus or a property test, and the mutation score on
  `logic/` is part of the check. Fixtures and corpora are evidence: never
  edit them to make a test pass, never exclude a failing case. A surviving
  mutant is read before it is listed: it gets a test, or a line in
  `tests/survivors.txt` saying why no test can catch it.
- `data/halbach/` holds exercise statements only; no solution text is
  committed.
- `python check.py` green is the merge criterion. Before reporting, run the
  gates named in your task and iterate until they are green; paste their
  raw output.
- Nothing under `private/` is ever staged or committed.

## Repository text

This repository is public once released. Commit messages say specifically
what changed (`area: what changed`); PR descriptions are content only. No
TODO comments: an open question is reported in the session, not left in
code. No identifiers from any planning process in code, comments, commits,
PRs or docs. Public text names no companies, organizations, other projects,
papers or people; the exceptions are tools, dependencies and data the
repository runs or downloads, the specifications implemented (the proof
system is cited as such in `docs/rules.md`), theorem names, and license
notices, which live only in `THIRD_PARTY_NOTICES.md`. Borrowed designs are
described plainly, neither credited nor claimed. Adapted MIT, BSD or CC BY
material carries its notice there. Markdown headings use `## Title` with a
space and no closing hashes.

## Session protocol

- Read this file in full first. Work only inside this repository directory
  (or the worktree you were started in); no background shells, no
  sub-agents.
- Your task is one commit. Give the HOW with `file:line` references to what
  you read, say which files you read in full and which you sampled, use
  evidenced methods only (APIs named in the task or already in the tree);
  if a method is novel, say so and stop for confirmation.
- Build missing infrastructure rather than working around it. Re-read a
  source file before revising it. If an instruction is unclear or a
  precondition fails, stop and report instead of guessing.
- Never stage anything under `private/`.
- Finish every run with: the raw output of the gates named in the task, the
  verification commands from the task and their observed output, the open
  questions met, a commit message ready to paste (the subject line only,
  with no trailer), and a design note of at most ten lines (what this
  commit adds, the one decision worth knowing, which file to read first).
  The human commits, pushes, opens the PR and writes its description.
- Every open question is an opportunity for novelty. Any question the task
  leaves open and the sources do not settle (a choice between designs, a
  behaviour the specification does not fix, a simpler or stronger way to do
  what was asked) is reported under its own heading in the final message
  with the options and what each would change. It is never resolved
  silently, and it is never answered by picking the conventional option
  without saying so; the human decides and records it.
