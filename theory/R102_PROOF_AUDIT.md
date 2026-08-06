# R102 proof audit

**Input:** `r102_rd_selective_certificate.tex`  
**Final SHA-256:** `d8cf441aa276b038839dae8e2b3e5836fa818af5fae34699ba11a7a88ca890f5`  
**Verdict:** PASS  
**Review independence:** same-family  
**Acceptance status:** provisional

## Acceptance gate

- FATAL: 0 open
- CRITICAL: 0 open
- MAJOR: 0 open
- MINOR: 0 open
- Every result has explicit finite-dimensional hypotheses.
- Every theorem application discharges its hypotheses in the proof ledger.
- No asymptotic, stochastic, interchange, or hidden-constant claim occurs.
- Counterexample and degenerate-case passes were completed.

## Round 1

The first fresh review found no FATAL, CRITICAL, or MAJOR issue and three
MINOR specification defects.

### Fix R102-T1: typed real spaces and solve objects

- **Category:** UNCLEAR / typed-symbol bookkeeping
- **Strategy:** ADD_DERIVATION
- **Before:** the task space was not explicitly real and the solve-defect
  lemma did not type its norm/operator objects completely.
- **After:** the task space is finite-dimensional and real, `||.||_h` is
  defined, and `M:V_h -> V_h` is h-self-adjoint SPD.
- **Scope effect:** none; the operational task was already real.

### Fix R102-T2: dependent comparison directions

- **Category:** UNCLEAR / dimension tracking
- **Strategy:** ADD_DERIVATION
- **Before:** candidate differences were called a basis and the coefficient
  vector statement was ill-typed.
- **After:** they are a possibly dependent spanning family with explicit
  canonical coefficients; the Gram identity never requires an inverse.
- **Regression:** duplicate and dependent candidates now have a deterministic
  regression test, including strict abstention on a zero gap.

### Fix R102-T3: floating-point wording

- **Category:** SCOPE_OVERCLAIM
- **Strategy:** WEAKEN_CLAIM
- **Before:** a fixed multiple of machine epsilon was called conservative.
- **After:** it is called a heuristic engineering guard and is explicitly not
  a proved roundoff bound or outward-rounded certificate.

## Round 2

Blind re-review found two purely formal MINOR points before closure.

### Fix R102-T4: positivity of the selected face lower bound

- **Category:** HIDDEN_ASSUMPTION
- **Strategy:** STRENGTHEN_ASSUMPTION
- **Before:** `a_min` was called a lower bound while the displayed result ended
  in a strict positive inequality.
- **After:** the statement explicitly requires `a_min>0`, matching the positive
  harmonic-face hypothesis and implementation.

### Fix R102-T5: canonical zero coordinate

- **Category:** UNCLEAR / typed-symbol bookkeeping
- **Strategy:** ADD_DERIVATION
- **Before:** indicator notation could be read as multiplying an undefined
  `e_0` by zero.
- **After:** `e_0:=0` is defined and `c_ij=e_{i-1}-e_{j-1}` is unambiguous.

## Final blind review

The final reviewer re-read the complete post-fix source at the hash above and
reported zero issues at every severity.  It independently checked:

- cubic sharpness and global nonlinear enclosure;
- existence, uniqueness, SPD and analytic coercivity;
- weighted-adjoint pair identity and sign direction;
- strict and tolerant top-1 conditions, including equality and ties;
- duplicate/dependent comparison directions without a Gram inverse;
- the residual-inflated approximate inverse bound;
- exact-real versus float64/outward-rounding scope.

No counterexample was found in 5,000 randomized enclosure/pair/top-1 cases,
20,000 ill-conditioned solve-defect cases, duplicate/dependent Gram cases, or
variable-coefficient coercivity matrices.  These computational stress tests
support but do not replace the proofs.

## Proven, empirical, and open

**Proven in exact real arithmetic:** the global state enclosure, pair-gap
bound, strict/tolerant sufficient conditions, Gram identity, and solve-defect
inequality under the stated interior-space hypotheses.

**Empirical float audit:** the numerical values and coverage in the 24 named
cases.  The solve-defect term is analytic in exact arithmetic, but the complete
floating-point evaluation is not directed-rounded.

**Open:** a validated/outward-rounded implementation; SG modified-energy
tubes; PDEBench dataset/operator discrepancy enclosures; nonlinear nRMSE
certification.
