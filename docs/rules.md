## The proof system

The specification implemented is the propositional fragment of the natural
deduction system of *The Logic Manual* (Halbach, Oxford University Press,
2010). The system has five connectives, no falsum symbol, and a classical
negation-elimination rule. Proofs there are trees with bracketed discharged
assumptions; this repository linearizes them (see `format.md`), which adds
a reiteration rule and explicit scope lines and changes nothing about which
sequents are provable.

Notation below: φ, ψ, χ are formulas; Γ ⊢ φ is a sequent; "subproof
assuming φ" is a block opened by an assumption line and closed by the rule
that discharges it.

## Formulas

- Atoms: `p`, `q`, `r`, `s` (the count is a frozen bound, `nd_sandbox/bounds.py`).
- Connectives: ¬ (prefix token `N`), ∧ (`A`), ∨ (`O`), → (`I`), ↔ (`B`).
- Every connective is written in prefix form, one token per symbol:
  ¬p is `N p`; p∧q is `A p q`; p→(q→p) is `I p I q p`.

## Local rules

A local rule is checked from the cited lines alone. Every cited line must be
in scope (see `format.md`).

| Rule | Token | Cites | Conclusion |
|---|---|---|---|
| ∧Intro | `ANDI i j` | φ at i, ψ at j | φ∧ψ |
| ∧Elim | `ANDE i` | φ∧ψ at i | φ, or ψ |
| ∨Intro | `ORI i` | φ at i | φ∨χ, or χ∨φ, for any formula χ |
| →Elim | `IMPE i j` | φ→ψ at i, φ at j | ψ |
| ↔Elim | `IFFE i j` | φ↔ψ at i, and φ at j (then ψ) or ψ at j (then φ) | ψ, or φ |
| Reiteration | `REIT i` | φ at i | φ |
| Premise | `PREM` | nothing | a formula listed after `PREMS` in the header |

∧Intro takes its conjuncts in the cited order: `ANDI i j` with φ at i and
ψ at j concludes φ∧ψ, never ψ∧φ.

## Scope rules

A scope rule discharges the assumption of a subproof. It is written at the
level of the enclosing scope, closes the innermost open subproof, and cites
subproofs by their assumption line.

| Rule | Token | Cites | Conclusion |
|---|---|---|---|
| →Intro | `IMPI a` | the open subproof assuming φ at a, whose last line is ψ | φ→ψ |
| ¬Intro | `NEGI a i j` | the open subproof assuming φ at a; lines i and j, accessible inside that subproof, holding ψ and ¬ψ | ¬φ |
| ¬Elim | `NEGE a i j` | the open subproof assuming ¬φ at a; lines i and j, accessible inside that subproof, holding ψ and ¬ψ | φ |
| ∨Elim | `ORE d a b` | φ∨ψ at d, in scope; a closed subproof assuming φ at a whose last line is χ; the open subproof assuming ψ at b whose last line is χ | χ |
| ↔Intro | `IFFI a b` | a closed subproof assuming φ at a whose last line is ψ; the open subproof assuming ψ at b whose last line is φ | φ↔ψ |

For ¬Intro and ¬Elim the contradiction lines i and j may be the assumption
line itself, any line of the subproof, or any line of an enclosing scope;
they may not come from a closed subproof. Either order of ψ and ¬ψ is
accepted. ¬Elim is the classical rule: without it the system is minimal
logic, and the difficulty tag `needs_negelim` in `measures.md` records
which sequents require it.

The two subproofs cited by ∨Elim and ↔Intro are both direct children of the
scope in which the rule line is written; the first was ended by a `CLOSE`
line, the second is the innermost open subproof and is closed by the rule
line.

## Structural lines

| Line | Token | Effect |
|---|---|---|
| Assumption | `ASSUME` | opens a subproof whose assumption is the line's formula |
| Close | `CLOSE` | ends the innermost open subproof without discharging it; its lines are no longer in scope, and it can only be cited by a later `ORE` or `IFFI` through its assumption line |

A proof is complete when its last line is at the outermost level, no
subproof is open, the last line's formula equals the goal, and every
`PREM` line is one of the declared premises.
