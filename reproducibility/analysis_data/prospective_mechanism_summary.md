# Prospective mechanism and metric-sensitivity analysis

## Raw derived tables

- `prospective_metric_sensitivity.csv`
- `prospective_margin_deciles.csv`
- `prospective_gap_alignment.csv`
- `prospective_normalized_regret.csv`
- `prospective_candidate_difficulty.csv`

## Key findings

1. Under the registered three-way rules, propagated physics correctly labels
   49,176/53,760
   (91.4732%) pairs.
   Applying the same 1e-6 tolerance to the diagnostic score changes this to
   53,517/53,760
   (99.5480%). Raw residual
   changes from 62.2340%
   to 62.2321%.
2. Across ten within-cell absolute truth-margin deciles, propagated sign accuracy
   never falls below 97.791%; raw residual never exceeds
   77.313%. This supports a margin-stratified statement that the
   advantage is not confined to the largest-margin comparisons.
3. Propagated sign accuracy is 99.2472% for
   the compressed-terminal Burgers task and 100.0000%
   for the identity-state reaction--diffusion task. The identity-task result shows
   that dynamics/stability-aware propagation is sufficient for the largest gain;
   these data do not isolate an additional causal benefit from task compression.
4. Mean span-normalized instance-wise regret is
   0.00024048 for propagated physics
   and 0.274746 for raw residual,
   reconstructed over all 1,920 input--library cases.
5. The hidden best--runner-up gap is at or below the prospective $10^{-6}$
   tolerance in 336/
   1,920 cases. Its span-normalized median is
   0.161608, with 10th--90th
   percentiles 0.0259951--
   0.477731.

## Interpretation and next step

The existing pair table supports dynamics-aware propagation, margin-stratified
robustness, and metric-transparency claims. It does not contain the full correction
trajectory needed for a task-free state-space ablation. Such an ablation must use
the archived prediction/correction arrays or a new small rerun; it must not be
inferred from the pair scores alone.
