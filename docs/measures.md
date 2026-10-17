## Difficulty measures

Every sequent in a dataset carries the labels below, computed by the oracle
search (`nd_sandbox/logic/search`), which is the only authority on them.

- **L\***: the minimal number of numbered lines of a proof in the format of
  `format.md`, counting premise, assumption, `CLOSE` and rule lines.
- **N\***: the minimum, over all proofs, of the largest number of subproofs
  open at once. N\* = 0: local rules only. N\* = 1: at most one open
  subproof at a time (`IMPI`, `NEGI`, `NEGE`, and `ORE` or `IFFI` with
  their two cases in sequence). N\* = 2: a subproof inside a subproof.
- **R\***: rule-necessity tags. `needs_negelim`: the sequent is not provable
  without `NEGE`, decided by a prover for the system without that rule
  (`nd_sandbox/logic/minimal`), since the system without `NEGE` is minimal
  logic. `needs_scope`: N\* ≥ 1.

When the oracle exceeds its budget on a sequent the labels are `unknown`,
the sequent is excluded from every ladder, and the count of such sequents
is reported with the dataset.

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
