# R102 validation record

## Targeted numerical tests

```text
PYTHONPATH=src:. /home/misaka/OpPropRank/.venv/bin/pytest \
  tests/test_rd_selective_certificate.py \
  tests/test_reaction_diffusion.py \
  tests/test_reaction_diffusion_data.py \
  tests/test_reaction_diffusion_training.py -q
```

Result: `55 passed in 13.25s`.

The eight certificate-specific tests include the zero-boundary contract,
operator matrix identity and symmetry, solve-defect containment, variable
coefficient coercivity, a deliberately inaccurate inverse approximation,
state/pair decision containment, dependent candidate directions, duplicate
candidates, strict abstention on a tie, tolerant tie handling, and reveal
binding authentication with mismatch rejection.

## Deterministic artifact recount

- 24 unique frozen library--input cases.
- 672 unique candidate pairs.
- Truth-free certified pairs: 672/672.
- Truth-free strict and tolerant top-1: 24/24 each.
- Reveal state containment: 24/24.
- Reveal pair-gap containment: 672/672.
- Invalid certified pairs versus the numerical same-grid zero: 0/672.
- Invalid strict top-1 certificates versus the numerical same-grid zero: 0/24.
- All five truth-free and all five reveal manifest records match file sizes and
  SHA-256 values.

## Repository-wide tests

```text
PYTHONPATH=src:. /home/misaka/OpPropRank/.venv/bin/pytest -q
```

Result: `415 passed, 1 skipped, 3 failed in 50.43s`.

All three failures are pre-existing archived-evidence availability checks
outside R102:

1. missing R064 `burgers_diagnostic_transitions.npz`;
2. archived R084 candidate directory does not match its formerly complete
   manifest file set;
3. missing R020 `pilot_ood_fno8_predictions.npz`.

No failing test imports or exercises the R102 implementation, configuration,
evidence, or theory.

## Document generation

No manuscript PDF was compiled or generated.  The only PDFs created are the
three requested vector audit figures, each bound to source tables and scripts
by `reveal/figures/figure_manifest.json`.
