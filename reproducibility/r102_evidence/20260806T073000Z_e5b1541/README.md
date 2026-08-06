# R102 frozen evidence snapshot

This directory is the repository-local copy of the accepted R102 audit run.
It contains no source prediction or truth archive; those large inputs remain
external and are bound by the SHA-256 values in the frozen protocol.

- `pretruth/` contains the truth-free certificate outputs frozen before any
  same-grid or projected-fine truth was read.
- `reveal/` contains the later retrospective containment and decision checks.
- `pretruth/artifact_manifest.json` authenticates the files that crossed the
  reveal boundary.
- `reveal/artifact_manifest.json` authenticates the tabular reveal outputs.
  The three vector figures were generated afterwards from those authenticated
  tables and have the hashes below.

Figure SHA-256 values:

| File | SHA-256 |
|---|---|
| `reveal/figures/coverage.pdf` | `e8a2381ba47a1780dc1f6c94deb1a175595fbfa12c4fe1c6e61a9ed485e51ec6` |
| `reveal/figures/pair_margin.pdf` | `6a65559552aa77ac271c4eb6655e9bb88e83031f01d4b66896632f5a4ec33119` |
| `reveal/figures/state_containment.pdf` | `f861aba6e0ff8ab565502b83aa81ba7a26d1c1db73f0531ff4e27b028fac0e65` |

Numerical status: `REAL_ARITHMETIC_THEOREM_FLOAT_AUDIT`.  These files do not
claim directed rounding or a validated floating-point enclosure.

`reveal/figures/figure_manifest.json` binds each figure to its input table,
generation script, shared style, caption file, command, and Matplotlib version.
The reveal itself was executed from clean commit `e5b1541d894d96da1b66bd5a95d06288bd01f009`
and authenticated the frozen pretruth through
`configs/r102_rd_pretruth_binding.json`.
