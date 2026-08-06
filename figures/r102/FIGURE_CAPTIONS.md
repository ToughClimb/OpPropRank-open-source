# R102 figure captions

All three figures summarize a descriptive census of 24 named frozen
library--input cases and 672 named frozen candidate pairs.  The units are
dependent within each library and input; no iid sampling interpretation or
sampling confidence interval is intended.  The exact-real theorem is evaluated
by a float64 post-reveal audit with solve-defect inflation and a heuristic
roundoff guard.  The figures do not constitute an outward-rounded
floating-point certificate.

## `state_containment.pdf`

Computed operator-aligned state bounds versus retrospective errors for the
same-grid discrete zero (left), and the largest reference-independent
pair-bound-to-margin ratio in each named case (right).  The same six inputs are
crossed with four libraries.  All 24 observed state errors lie below their
computed bounds, and all per-case pair ratios lie below one.

## `pair_margin.pdf`

Operator-aligned pair-gap bounds versus reference-independent proxy decision
margins.  Points below the diagonal satisfy the exact-real theorem's sufficient
condition; points on or above it abstain.  Each architecture contributes 336
named frozen pairs.  All 672 computed inequalities are satisfied; the largest
bound/margin ratio is 0.09494.

## `coverage.pdf`

Truth-free pairwise and strict top-1 certificate coverage in the four frozen
candidate cells.  Each cell contains 168 candidate pairs and six
library--input cases.  Pair and strict top-1 coverage are 100% in every cell.
