# R102 Reaction–Diffusion selective certificate audit

## Outcome

The static cubic reaction–diffusion route is operationally non-vacuous on the
frozen R102 subset.  In a truth-free phase, the operator-aligned enclosure
certified all 672 candidate pairs and all 24 strict and tolerant top-1
decisions.  After binding those outputs by hash, retrospective evaluation
found zero invalid pair or top-1 certificates and verified the underlying
state and pair-gap enclosures in every case.

This is a post-reveal mechanism audit of already frozen R081 assets.  It is not
a new prospective population and it is not an outward-rounded interval
certificate.  Its numerical status is
`REAL_ARITHMETIC_THEOREM_FLOAT_AUDIT`.

## Frozen scope

- PDE: static cubic reaction–diffusion only.
- Candidate populations: four R081 cells (`FNO/CNO × e1/e2`), eight frozen
  candidates per cell.
- Inputs: the first two manifest-ordered inputs in each of the three frozen
  OOD strata, selected without truth (six inputs total).
- Unit: 24 library–input cases and 672 unordered candidate pairs.
- Grid: 128 interior points per direction with homogeneous Dirichlet boundary.
- Task: identity full-field squared discrete (L^2); because every candidate,
  common state, and proxy has zero boundary, the published tensor-trapezoid
  loss equals the interior (h^2)-weighted loss.
- Proxy: arithmetic candidate mean followed by the existing one-shared
  linearized correction.

Protocol SHA-256:
`f701f81e39fc81837e7484659e9d558346cfc7ce89092fc02786c1ce9f5cb9a7`.

Pretruth manifest SHA-256:
`9d4d9ad3783af5a2f01378d1a3109308d0b5f447e9394bf03c9b077fe1bfcbc6`.

## Certificate object

All vectors and operators are restricted to the zero-boundary interior space
with inner product

\[
\langle v,z\rangle_h=h^2v^\mathsf{T}z.
\]

For the corrected proxy (s), the audit constructs

\[
M_s=K_h+\lambda I+\frac{3\gamma}{4}\operatorname{diag}(s^2)
\]

and evaluates

\[
R_s=\|A_h(s)\|_{M_s^{-1}}.
\]

Seven candidate-difference direction solves form the comparison Gram matrix.  For
each pair (i,j), the frozen gap-error bound is

\[
B_{ij}=2R_s\|y_i-y_j\|_{M_s^{-1}}.
\]

The pair is certified when its proxy margin exceeds (B_{ij}).  A selected
candidate is strict top-1 certified when its advantage over every competitor
exceeds the corresponding pair bound.  Tolerant top-1 uses the existing
(10^{-6}) truth-loss tolerance.

This certificate layer does not alter the one-solve construction of the
shared corrected proxy.  It does, however, require one residual inverse action
and (N-1) comparison-direction inverse actions with the common matrix (M_s).
Those actions can reuse one matrix/preconditioner, but the certificate layer
must not be described as having a library-size-independent right-hand-side
count or end-to-end cost.

Each inverse action includes the real-arithmetic solve-defect term

\[
\|b\|_{M^{-1}}
\le \|\widehat z\|_M
   +\frac{\|b-M\widehat z\|_h}{\sqrt{\mu}},
\]

where (mu) is an analytic coercivity lower bound.  A heuristic multiple of
machine epsilon is added as an engineering guard, but it is not a proved
roundoff bound and directed rounding is not used.

## Truth-free results

| Quantity | Result |
|---|---:|
| Cases | 24 |
| Candidate pairs | 672 |
| Certified pairs | 672/672 (100%) |
| Strict top-1 certified | 24/24 (100%) |
| Tolerant top-1 certified | 24/24 (100%) |
| Matrix contract failures | 0 |
| Largest bound/proxy-margin ratio | 0.09494 |
| Median bound/proxy-margin ratio | 0.000345 |
| Smallest decision slack | (1.41\times10^{-8}) |

All four cells and all three OOD strata separately had 100% pair and top-1
coverage.  The largest pair bound remained more than a factor of ten below
its decision margin.

## Retrospective validation

The reveal phase first verified every pretruth file and its aggregate hash.
For each of the six inputs it then computed a numerical approximation to the
same 128-interior-point discrete operator zero, with residual
(6.3\times10^{-14})–(2.3\times10^{-12}).  The exact same-grid zero is the
theorem's target; the truth-solver uncertainty was not propagated into these
retrospective float64 checks.  Projected fine-oracle truth was read separately
and never entered a bound.

| Validation | Result |
|---|---:|
| State energy enclosures containing error | 24/24 |
| Pair-gap drift enclosures containing drift | 672/672 |
| Invalid certified pair signs vs numerical same-grid zero | 0/672 |
| Invalid strict top-1 certificates vs numerical same-grid zero | 0/24 |
| Invalid tolerant top-1 certificates vs numerical same-grid zero | 0/24 |
| Certified pair disagreements vs projected fine truth | 0/672 |
| Selected top-1 disagreements vs projected fine truth | 0/24 |

The state bound is unusually tight: the bound-to-actual-energy-error ratio
ranges from 1.000018 to 1.000211, with median 1.000115.  Pair-gap bounds are
also informative rather than merely sign-safe: their bound-to-actual-drift
ratio has median 1.61 and minimum 1.034.

The projected fine-oracle field is not an exact zero of the 128-grid operator:
its operator defect is (6.28\times10^{-4})–(2.11\times10^{-3}), while its
state discrepancy from the same-grid zero is
(4.13\times10^{-6})–(9.97\times10^{-6}) in discrete (L^2).  Agreement
with that truth is therefore empirical compatibility, not part of the
certificate theorem.

## Adjudication

`OPERATIONAL_SELECTIVE_CERTIFICATE_SUPPORTED`

The best-case stopping standard is met: pair coverage is nonzero (indeed
complete), strict top-1 is certified in some cases (indeed all cases), and all
retrospective containment checks pass.  The scientific claim supported by
this audit is:

> For the named strongly monotone cubic reaction–diffusion discretization and
> frozen R102 subset, the shared corrected proxy yields an operator-aligned,
> reference-free selective certificate for pairwise and top-1 model
> decisions.

The audit does not support a certificate for arbitrary reaction–diffusion
discretizations, Sine–Gordon trajectories, PDEBench dataset truth, nonlinear
truth-dependent metrics, or arbitrary floating-point platforms.

The final result-to-claim gate therefore classifies the broad operational
claim as `partial` and freezes the following wording: the certificate is an
exact-real theorem for the named discretization; 672/672 pair and 24/24 top-1
coverage are retrospective float64 results on four libraries evaluated on the
same six inputs, not an outward-rounded or prospective guarantee.

## Artifact locations

- Repository evidence snapshot:
  `artifacts/r102-rd-certificate/20260806T073000Z_e5b1541/`
- Original truth-free run directory:
  `/home/misaka/OpPropRank-run-artifacts/r102_rd_certificate/pretruth_20260806T070017Z_043f68f`
- Hardened retrospective run directory:
  `/home/misaka/OpPropRank-run-artifacts/r102_rd_certificate/reveal_20260806T073000Z_e5b1541`
- Protocol: `configs/r102_rd_selective_certificate.json`
- Theory: `theory/r102_rd_selective_certificate.tex`
- Runner: `scripts/run_r102_rd_certificate.py`
