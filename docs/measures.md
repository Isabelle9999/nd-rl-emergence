## Difficulty measures

Every sequent in a dataset carries the labels below, computed by the oracle
search (`nd_sandbox/logic/search`), which is the only authority on them.

- **L\***: the minimal number of numbered lines of a proof in the format of
  `format.md`, counting premise, assumption, `CLOSE` and rule lines.
- **N\***: the minimum, over all proofs within the oracle's line bound, of
  the largest number of subproofs open at once; it can come from a longer
  proof than the minimal ones. N\* = 0: local rules only. N\* = 1: at most one open
  subproof at a time (`IMPI`, `NEGI`, `NEGE`, and `ORE` or `IFFI` with
  their two cases in sequence). N\* = 2: a subproof inside a subproof.
- **R\***: rule-necessity tags. `needs_negelim`: the sequent is not provable
  without `NEGE`, decided by a prover for the system without that rule
  (`nd_sandbox/logic/minimal`), since the system without `NEGE` is minimal
  logic. The prover is a contraction-free sequent calculus for
  intuitionistic logic without its rule for falsum; ¬φ is read as φ → f
  for an atom f that no rule mentions, and φ ↔ ψ as (φ → ψ) ∧ (ψ → φ). It
  decides, so this tag is never `unknown`. `needs_scope`: N\* ≥ 1.

When the oracle exceeds its budget on a sequent the labels are `unknown`,
the sequent is excluded from every ladder, and the count of such sequents
is reported with the dataset.

## The oracle

`search` tries line counts k, k + 1, … up to `MAX_LINES` and returns every
proof of the first count that has one: these are the minimal proofs, and
their count is L\*. N\* is the smallest nesting of any proof within
`MAX_LINES` lines, searched with the nesting capped below that of the
minimal proofs. A sequent without a proof within `MAX_LINES` lines, or
whose search makes more than `BUDGET` goal expansions, is `unknown`.

The search is goal-directed, and minimal means minimal among the proofs it
builds. A goal already on a line in scope is cited, or reiterated when it
must be the last line of a subproof, and never derived again. Otherwise
the goal is introduced by its main connective; eliminated from a
conjunction, a conditional or a biconditional that elimination reaches from
the lines in scope (through both cases of a disjunction too); obtained by
`ORE` on such a disjunction; or proved by `NEGE`, assuming its negation. A
contradiction pairs a negation that elimination reaches with a proof of the
negated formula. Before the two cases of `ORE` or `IFFI` open, elimination
lines may be written at the enclosing level, so that both cases can cite
them. Every formula is a subformula of the sequent or the negation of one.

Three checks hold the oracle to the full system: every proof it returns is
accepted by `check`; no proof it returns is longer than a hand-written one
for the same sequent (`tests/corpus/pos`); and on generated sequents L\* is
never longer than the generator's own proof (the fuzz command).

## Canonical key

Two sequents are the same theorem when they differ only by a renaming of
atoms or by the order of premises. The canonical key of a sequent is its
header, `GOAL <goal> PREMS <premise> ; … START`, with the premises sorted
as strings, under the permutation of the atom names that makes this string
lexicographically smallest: with four atoms, a minimum over 24 candidates
(`nd_sandbox/logic/formulas.py`, `key`). The key is itself a header, and
its own key is itself. Repeated premises are kept, so p, p ⊢ p and p ⊢ p
have different keys. Commutative variants are distinct keys because their
proofs differ: p, p→q ⊢ p∧q and p, p→q ⊢ q∧p are different theorems,
while ⊢ p∧q and ⊢ q∧p are the same one, since renaming p and q turns one
into the other.

## Leakage rules

A held-out set is disjoint from the training set, from substitution
instances of training sequents (uniform replacement of atoms by formulas
within the frozen bounds), and from sub-derivations of training proofs (the
sequent proved by any contiguous closed segment of a training proof, with
the lines it cites as premises), all by canonical key. Two facts make the
structural split leak-free by construction and are checked by tests that
plant a leak and expect it to be caught:

- a proof of nesting at most 1 contains no sub-derivation of nesting 2;
- a substitution instance has a proof no longer than the original's
  (instantiate the original proof), and a sub-derivation has a proof no
  longer than the segment it comes from, so neither can have L\* above the
  training bound.
