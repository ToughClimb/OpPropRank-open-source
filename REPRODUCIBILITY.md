# Reproducibility guide

OpPropRank separates four reproducibility levels so that a missing external
asset cannot silently turn into a failing unit test or a weaker experiment.

## 1. Algebra and numerical components

The default test suite uses generated arrays and temporary directories only:

```bash
PYTHONPATH=src:. pytest -q
```

It covers comparison-space geometry, primal and adjoint decoders, complete
residual construction, PDE discretizations, numerical transfer operators,
model contracts, and the public PDEBench diagnostic.

## 2. Processed results and figures

The CSV inputs in `reproducibility/figure_data/` carry byte sizes and SHA-256
digests in `manifest.json`. They are sufficient to reproduce the data-driven
figures without rerunning a neural model or revealing a hidden reference:

```bash
cd reproducibility
python figures/gen_all_figures.py
```

## 3. Public PDEBench replay

The PDEBench runners require:

1. the upstream PDEBench repository at commit
   `4ff3e3a4aa1561721b5571fa3a048a0a463e0568`;
2. the three public two-dimensional diffusion--reaction U-Net checkpoints named
   in `configs/r097_pdebench_external_confirmatory.json`;
3. the official diffusion--reaction test file, from which the extraction script
   constructs the input-only and sealed terminal-truth slices.

Place these assets under `external/` following the relative paths in the public
configuration. The runner verifies source and checkpoint hashes before
inference. Pretruth and reveal remain separate commands; the pretruth command
rejects a truth path.

## 4. R102 operator-aligned certificate

The R102 exact-real theorem, deterministic numerical components, frozen
protocol, and audit evidence are included directly in this repository:

- theorem: `theory/r102_rd_selective_certificate.tex`;
- implementation and test: `src/opproprank/rd_selective_certificate.py` and
  `tests/test_rd_selective_certificate.py`;
- frozen protocol: `configs/r102_rd_selective_certificate.json`;
- hash-bound evidence: `reproducibility/r102_evidence/20260806T073000Z_e5b1541/`;
- compact figure inputs: `reproducibility/figure_data/R102_*.csv`.

Run the deterministic certificate tests with:

```bash
PYTHONPATH=src:. pytest tests/test_rd_selective_certificate.py -q
```

The evidence snapshot contains the pre-reference arrays and all derived
pre-reference/reveal tables.  The frozen protocol deliberately retains the
original source paths and hashes; a full replay requires reconstructing the
`data-v1.0.0` archive and mapping those paths to its R081 candidate assets.  The
reported numerical status is `REAL_ARITHMETIC_THEOREM_FLOAT_AUDIT`: the theorem
is exact in real arithmetic, while the execution uses solve-defect inflation
and a heuristic roundoff guard rather than outward-rounded linear algebra.

## 5. Full experiment replay

The Burgers, reaction--diffusion, and sine--Gordon studies depend on frozen model
libraries and raw run artifacts that are too large for Git.  The complete
archive is published in the
[`data-v1.0.0` release](https://github.com/ToughClimb/OpPropRank-open-source/releases/tag/data-v1.0.0)
as sub-2-GiB parts, together with release-asset and per-file SHA-256 manifests.
Reconstruct and verify it as described in `DATA_RELEASE.md`, then set:

```bash
export OPPROPRANK_ARTIFACT_ROOT=/path/to/opproprank-artifacts/tree
```

## Reference environment

- Python 3.12
- NumPy 2.x
- SciPy 1.14 or newer
- PyAMG 5.3
- PyTorch 2.10

GPU experiments were run with deterministic PyTorch algorithms enabled. CPU
tests do not require a GPU. Timing numbers are hardware dependent and are not
used as correctness gates.
