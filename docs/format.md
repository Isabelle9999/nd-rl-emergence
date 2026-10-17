## The token format

A proof is a sequence of tokens separated by whitespace: the tokenizer
writes single spaces, and the examples below break lines for reading. It
has a header, numbered lines, and a terminator.

```
GOAL <formula> PREMS [<formula> ;]* START <line>+ QED
<line> ::= <index> <formula> <RULE> <index>{n} .
         | <index> CLOSE .
```

- `<formula>` is in prefix form (`rules.md`): `N` ¬, `A` ∧, `O` ∨, `I` →,
  `B` ↔, atoms `p q r s`. A formula is one token per symbol, so `A p q` is
  p∧q and `I p I q p` is p→(q→p).
- `<index>` is a decimal number of one to nine digits without leading
  zeros. Lines are numbered 1, 2, 3, … in order, with no gaps; references
  are absolute line numbers.
- `<RULE>` is one of `PREM ASSUME REIT ANDI ANDE ORI IMPE IFFE IMPI NEGI
  NEGE ORE IFFI`. The references that follow are the lines the rule cites,
  in the order `rules.md` gives, and their number n is fixed by the rule:
  none for `PREM` and `ASSUME`; one for `REIT`, `ANDE`, `ORI` and `IMPI`;
  two for `ANDI`, `IMPE`, `IFFE` and `IFFI`; three for `NEGI`, `NEGE` and
  `ORE`.
- `.` ends every line. `CLOSE` lines have an index and no formula.
- The header lists the premises between `PREMS` and `START`, each followed
  by `;`. A sequent with no premises is written `PREMS START`.
- The first k lines are the k premises of the header, in the header's
  order, each written `<i> <formula> PREM .`; `PREM` appears on no other
  line. Every proof of a sequent starts with the same k lines, and premise
  i is always line i.
- The checker bounds neither the depth of a formula nor the length of a
  proof. The frozen bounds apply to the sequents of a dataset; a proof of
  one of them may use deeper formulas, as the direct proof of excluded
  middle for p∧q does when it assumes ¬((p∧q)∨¬(p∧q)), of depth 4.

## Scope

Each `ASSUME` line opens a subproof; each scope rule (`IMPI`, `NEGI`,
`NEGE`, `ORE`, `IFFI`) or `CLOSE` line ends the innermost open subproof.
The scope rule line itself belongs to the enclosing level. A line before
line k is *in scope* at k when it lies in the innermost open subproof at k
or in any subproof or level enclosing it. A line inside a subproof that has been
closed is not in scope; such a subproof can only be cited as a whole,
through its assumption line, by `ORE` or `IFFI`.

`CLOSE` ends the first case of an `ORE` or `IFFI` and nothing else. The
line after a `CLOSE` is the `ASSUME` of the second case, and the second
case is closed by the `ORE` or `IFFI` that cites both cases. The two cases
therefore stand one right after the other, each is used exactly once, and
the first case assumes the left disjunct (`ORE`) or the left side of the
biconditional (`IFFI`).

The nesting of a proof is the largest number of subproofs open at once.
`ORE` and `IFFI` use two subproofs one after the other, so a proof that
uses them can have nesting 1; nesting 2 needs a subproof inside a subproof.

## The checker rejects

Any of the following makes the proof invalid; the checker reports the first
offending line and one of these reasons. The line is 0 for a fault in the
header, and one past the last line for a fault found at `QED` or at the end
of the input. When one line has several faults, the reason is the first
that applies in this order: `parse`, `premise`, `discharge` for a line after
`CLOSE` that is not `ASSUME`; then, on a `CLOSE` line, `open` before
`discharge`; on a local rule line, `scope` before `rule`; on a scope rule
line, `discharge`, `scope`, `rule`. At `QED` the order is `premise`,
`discharge`, `open`, `goal`.

- `parse`: a token outside the grammar, an ill-formed formula, a missing `.`
  or `QED`, a wrong line number, a wrong number of references.
- `scope`: a cited line not in scope (inside a closed subproof, a `CLOSE`
  line, the citing line itself, or a later line).
- `rule`: the cited lines do not license the line's formula under the named
  rule, including `ANDI` with conjuncts in the wrong order, `NEGE` used
  where `NEGI` applies, and a scope rule whose subproofs' assumptions or
  last lines do not fit its conclusion (`ORE` with the right disjunct's
  case first, `IFFI` concluding the biconditional the wrong way round).
- `discharge`: a scope rule whose cited subproof is not the innermost open
  one; `ORE` or `IFFI` whose cited first case is not the one ended by the
  `CLOSE` just before the second case; a `CLOSE` not followed by the
  `ASSUME` of a second case; a second case closed by anything but `ORE` or
  `IFFI`.
- `open`: `QED` while a subproof is still open, or `CLOSE` with nothing open.
- `goal`: the last line is not the goal formula.
- `premise`: the first k lines are not the k declared premises in the
  declared order, or a `PREM` line comes after them.

## Worked examples

Each example is hand-checked line by line and is part of the checker's
positive corpus (`tests/corpus/pos`). L is the number of numbered lines; N
the nesting.

Conjunction introduction, L = 3, N = 0, and elimination, L = 2, N = 0:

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
lines, so an unused premise still costs its line. The oracle's minimal line
count L* is computed in this format and is never taken from the textbook,
whose tree proofs count differently.
