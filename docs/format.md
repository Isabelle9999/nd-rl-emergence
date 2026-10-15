## The token format

A proof is a sequence of tokens separated by single spaces. It has a header,
numbered lines, and a terminator.

```
GOAL <formula> PREMS [<formula> ;]* START <line>+ QED
<line> ::= <index> <formula> <RULE> <index>* .
         | <index> CLOSE .
```

- `<formula>` is in prefix form (`rules.md`): `N` ¬, `A` ∧, `O` ∨, `I` →,
  `B` ↔, atoms `p q r s`. A formula is one token per symbol, so `A p q` is
  p∧q and `I p I q p` is p→(q→p).
- `<index>` is a decimal number. Lines are numbered 1, 2, 3, … in order,
  with no gaps; references are absolute line numbers.
- `<RULE>` is one of `PREM ASSUME REIT ANDI ANDE ORI IMPE IFFE IMPI NEGI
  NEGE ORE IFFI`. The references that follow are the lines the rule cites,
  in the order `rules.md` gives.
- `.` ends every line. `CLOSE` lines have an index and no formula.
- The header lists the premises between `PREMS` and `START`, each followed
  by `;`. A sequent with no premises is written `PREMS START`.

## Scope

Each `ASSUME` line opens a subproof; each scope rule (`IMPI`, `NEGI`,
`NEGE`, `ORE`, `IFFI`) or `CLOSE` line ends the innermost open subproof.
The scope rule line itself belongs to the enclosing level. A line is *in
scope* at line k when it lies in the innermost open subproof at k or in any
subproof or level enclosing it. A line inside a subproof that has been
closed is not in scope; such a subproof can only be cited as a whole,
through its assumption line, by `ORE` or `IFFI`.

The nesting of a proof is the largest number of subproofs open at once.
`ORE` and `IFFI` use two subproofs one after the other, so a proof that
uses them can have nesting 1; nesting 2 needs a subproof inside a subproof.

## The checker rejects

Any of the following makes the proof invalid; the checker reports the first
offending line and one of these reasons.

- `parse`: a token outside the grammar, an ill-formed formula, a missing `.`
  or `QED`, a wrong line number.
- `scope`: a cited line not in scope (inside a closed subproof, or later
  than the citing line).
- `rule`: the cited lines do not license the line's formula under the named
  rule, including `ANDI` with conjuncts in the wrong order and `NEGE` used
  where `NEGI` applies.
- `discharge`: a scope rule whose cited subproof is not the innermost open
  one, cites a subproof that is not a direct child of the current scope,
  cites a subproof whose assumption or last line does not match the rule,
  or `ORE`/`IFFI` citing a subproof that was not ended by `CLOSE`.
- `open`: `QED` while a subproof is still open, or `CLOSE` with nothing open.
- `goal`: the last line is not the goal formula.
- `premise`: a `PREM` line whose formula was not declared after `PREMS`.

## Worked examples

Each example is hand-checked line by line and is part of the checker's
positive corpus (`tests/corpus/pos`). L is the number of numbered lines; N
the nesting.

Conjunction introduction and elimination, L = 3, N = 0:

```
GOAL A q p PREMS p ; q ; START 1 p PREM . 2 q PREM . 3 A q p ANDI 2 1 . QED
```

```
GOAL q PREMS A p q ; START 1 A p q PREM . 2 q ANDE 1 . QED
```

Conditional elimination, L = 3, N = 0:

```
GOAL q PREMS p ; I p q ; START 1 p PREM . 2 I p q PREM . 3 q IMPE 2 1 . QED
```

Conditional introduction, one subproof, L = 6, N = 1 (p→q, q→r ⊢ p→r):

```
GOAL I p r PREMS I p q ; I q r ; START
1 I p q PREM .
2 I q r PREM .
3 p ASSUME .
4 q IMPE 1 3 .
5 r IMPE 2 4 .
6 I p r IMPI 3 .
QED
```

Line 6 closes the subproof opened at 3, whose last line 5 is r, and is
written at the outer level.

Disjunction introduction, L = 2, N = 0:

```
GOAL O p q PREMS p ; START 1 p PREM . 2 O p q ORI 1 . QED
```

Disjunction elimination with `CLOSE`, L = 9, N = 1 (p∨q, p→r, q→r ⊢ r):

```
GOAL r PREMS O p q ; I p r ; I q r ; START
1 O p q PREM .
2 I p r PREM .
3 I q r PREM .
4 p ASSUME .
5 r IMPE 2 4 .
6 CLOSE .
7 q ASSUME .
8 r IMPE 3 7 .
9 r ORE 1 4 7 .
QED
```

Line 6 ends the first case; line 9 cites the disjunction (1), the closed
case (4, last line 5 holds r) and the open case (7, last line 8 holds r),
closes the open case and concludes r.

Negation introduction, L = 5, N = 1 (p→q, ¬q ⊢ ¬p):

```
GOAL N p PREMS I p q ; N q ; START
1 I p q PREM .
2 N q PREM .
3 p ASSUME .
4 q IMPE 1 3 .
5 N p NEGI 3 4 2 .
QED
```

Line 5 cites the subproof assuming p (3) and the contradiction q (4, inside
the subproof) and ¬q (2, in the enclosing level).

Negation elimination, L = 3, N = 1 (¬¬p ⊢ p):

```
GOAL p PREMS N N p ; START
1 N N p PREM .
2 N p ASSUME .
3 p NEGE 2 2 1 .
QED
```

Line 3 cites the subproof assuming ¬p (2) and the contradiction ¬p (2, the
assumption itself) and ¬¬p (1). This sequent is not provable without
`NEGE`.

Biconditional introduction with `CLOSE`, L = 8, N = 1 (p→q, q→p ⊢ p↔q):

```
GOAL B p q PREMS I p q ; I q p ; START
1 I p q PREM .
2 I q p PREM .
3 p ASSUME .
4 q IMPE 1 3 .
5 CLOSE .
6 q ASSUME .
7 p IMPE 2 6 .
8 B p q IFFI 3 6 .
QED
```

Biconditional elimination, L = 3, N = 0 (p↔q, q ⊢ p):

```
GOAL p PREMS B p q ; q ; START 1 B p q PREM . 2 q PREM . 3 p IFFE 1 2 . QED
```

Reiteration inside nested subproofs, L = 5, N = 2 (⊢ p→(q→p)):

```
GOAL I p I q p PREMS START
1 p ASSUME .
2 q ASSUME .
3 p REIT 1 .
4 I q p IMPI 2 .
5 I p I q p IMPI 1 .
QED
```

Line 3 brings p into the inner subproof so that line 4 can close it with
q→p as its last line; line 5 closes the outer subproof.

Negation introduction inside a conditional subproof, L = 4, N = 2
(⊢ p→¬¬p):

```
GOAL I p N N p PREMS START
1 p ASSUME .
2 N p ASSUME .
3 N N p NEGI 2 1 2 .
4 I p N N p IMPI 1 .
QED
```

Line 3 closes the inner subproof (assumption ¬p at 2) with the
contradiction p (1, enclosing) and ¬p (2, the assumption), concluding ¬¬p
at depth 1; line 4 closes the outer subproof.

## Line counting

L counts every numbered line: premises, assumptions, `CLOSE` lines and rule
lines. The oracle's minimal line count L* is computed in this format and
is never taken from the textbook, whose tree proofs count differently.
