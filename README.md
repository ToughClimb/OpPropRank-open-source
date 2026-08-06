# OpPropRank

OpPropRank audits a finite, frozen library of scientific surrogate models when
deployment references are unavailable. Instead of ranking candidates by raw PDE
defect energy, it propagates one shared defect through the local physics and
scores only the task-space directions that can change a finite-library decision.

The accompanying study evaluates per-input routing and audit-once model
selection across Burgers, reaction--diffusion, sine--Gordon, and public PDEBench
model libraries. This repository contains the numerical implementation,
deterministic tests, portable smoke examples, and the processed data used by the
paper figures.  It also includes the exact-real operator-aligned
reaction--diffusion certificate, its retrospective float64 audit, and the
hash-bound pre-reference and reveal evidence.

## Install

Python 3.12 is the tested interpreter.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

PDEBench reproduction additionally needs HDF5 support:

```bash
python -m pip install -e '.[dev,pdebench]'
```

## Quick start

The smallest example demonstrates the finite-candidate comparison identity and
one shared primal correction:

```bash
python examples/quickstart.py
```

A self-contained Burgers selector smoke test exercises the full selector path
without downloading a dataset or checkpoint:

```bash
PYTHONPATH=src:. python scripts/run_burgers_selector_smoke.py \
  --config configs/burgers_selector_smoke.yaml \
  --output artifacts/burgers-selector-smoke.json
```

Run the portable test suite with:

```bash
PYTHONPATH=src:. pytest -q
```

## Reproduce the paper figures

The compact inputs under `reproducibility/figure_data/` are checksum traced and
contain no model checkpoints or hidden full-state references. Regenerate the
data-driven SVG and PDF panels with:

```bash
cd reproducibility
python figures/gen_all_figures.py
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the distinction between unit
tests, processed-result reproduction, public PDEBench replay, and full
end-to-end experiment replay.

## Repository layout

- `src/opproprank/`: solvers, model definitions, diagnostics, and selectors.
- `examples/`: minimal examples with generated inputs.
- `scripts/`: portable experiment and validation entry points.
- `configs/`: public smoke and PDEBench configuration templates.
- `tests/`: deterministic tests that do not require the private run archive.
- `reproducibility/`: processed figure data and deterministic renderers.
- `reproducibility/r102_evidence/`: frozen R102 pre-reference and retrospective
  certificate evidence, including manifests and source arrays.
- `third_party_licenses/`: notices for adapted code and redistributed data/model
  assets.

## Data and model assets

Large training sets, frozen candidate checkpoints, and raw truth-reveal
artifacts are intentionally not stored in Git.  The complete evidence archive,
including frozen model libraries, numerical references, raw decision records,
and the public PDEBench assets used in the study, is published as the
[`data-v1.0.0` GitHub release](https://github.com/ToughClimb/OpPropRank-open-source/releases/tag/data-v1.0.0).
Every archive part and archived file is covered by a SHA-256 manifest.  See
[`DATA_RELEASE.md`](DATA_RELEASE.md) for download, reconstruction, and integrity
verification instructions.  The later, compact R102 certificate archive is
tracked directly under `reproducibility/r102_evidence/`; it reuses the frozen
candidate libraries from `data-v1.0.0` and contains no new trained model.

## License

The project is released under the MIT License. The periodic CNO implementation
adapts upstream MIT-licensed code; its attribution is preserved in
`third_party_licenses/CNO-MIT.txt`.
