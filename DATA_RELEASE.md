# Full evidence archive

The `data-v1.0.0` release publishes the complete OpPropRank experiment evidence
tree used through 5 August 2026.  It combines the frozen 2 August archive with a
checksum-selected overlay containing the later Rayleigh--Bénard diagnostic
pilot and public PDEBench study.  Together these layers contain 4,223 artifact files,
including candidate checkpoints, generated training and evaluation arrays,
numerical references, pretruth freezes, reveal records, resolved configurations,
logs, and paper evidence tables.

The archive is stored as release assets rather than Git objects so that cloning
the code repository remains lightweight.  The two primary archive layers total
51,805,376,360 compressed bytes (about 48.2 GiB):

- `opproprank-full-evidence-v1.0.0.tar.zst.part-*`: 26 ordered parts of the base
  archive;
- `opproprank-postarchive-overlay-v1.0.0.tar.gz`: later files to extract over the
  base tree;
- `RELEASE_ASSETS_SHA256SUMS.txt`: checksums for every downloadable asset;
- `REMOTE_TREE_SHA256SUMS.txt`: checksums for all 3,795 files in the base tree;
- `LOCAL_OVERLAY_MANIFEST.csv`: sizes and checksums for the 428 overlay files;
- `LOCAL_OVERLAY_SHA256SUMS.txt`: `sha256sum`-compatible checksums for the
  overlay tree.

## Download and reconstruct

Download all assets from the
[`data-v1.0.0` release](https://github.com/ToughClimb/OpPropRank-open-source/releases/tag/data-v1.0.0),
then verify the downloaded files:

```bash
sha256sum -c RELEASE_ASSETS_SHA256SUMS.txt
```

Concatenate the numbered base parts in lexical order, extract them, and then
apply the later overlay:

```bash
mkdir opproprank-artifacts
cat opproprank-full-evidence-v1.0.0.tar.zst.part-* \
  | zstd -d \
  | tar -xf - -C opproprank-artifacts
tar -xzf opproprank-postarchive-overlay-v1.0.0.tar.gz \
  -C opproprank-artifacts
```

The resulting artifact root is `opproprank-artifacts/tree`.  Verify every base
file against the internal manifest:

```bash
cd opproprank-artifacts/tree
sha256sum -c ../metadata/OpPropRank-run-artifacts.SHA256SUMS
sha256sum -c /path/to/LOCAL_OVERLAY_SHA256SUMS.txt
export OPPROPRANK_ARTIFACT_ROOT="$PWD"
```

The overlay manifest is relative to the same `tree` directory.  Public PDEBench
source and model assets retain their upstream provenance records and license in
`r097_pdebench_external/`.

## Third-party attribution

The redistributed PDEBench simulation slices derive from the
[PDEBench Datasets](https://doi.org/10.18419/DARUS-2986), and the three U-Net
checkpoints derive from the
[PDEBench Pretrained Models](https://doi.org/10.18419/DARUS-2987).  Both DaRUS
records are licensed under CC BY 4.0.  The included PDEBench source snapshot is
MIT licensed and retains its upstream `LICENSE.txt`.
