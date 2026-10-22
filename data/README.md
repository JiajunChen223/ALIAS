# Data preparation

Acquire datasets from their original providers and follow their access terms.
Dataset images, sensor responses and training coordinates are supplied
separately. This repository distributes code and configuration metadata.

## Arrays and normalization

Images use HWC layout and fixed source normalization to float32 in [0, 1].
Select the source divisor from the actual source encoding. Do not fit a new
minimum or maximum per crop. Conversion never clips values silently.

```bash
python -m preprocessing.convert source.mat datasets/cave/source.npy --key image --layout HWC --divisor 65535
```

The divisor above is an example for a matching 16-bit source encoding, not a
prescribed normalization for every dataset. MAT v7.3/HDF5 files need an HDF5
reader before using these conversion utilities.

## Training manifest

`example_manifest.json` illustrates the schema and is not a dataset partition.
Paths are relative to the manifest directory, and every record must declare
`split: "train"`. Use one record per training scene or spatial training region.

- Simulated datasets: each NPZ contains `target` (float32 HWC) and optionally
  `mask` (boolean HW). `response.npy` contains the fixed row-normalized MC
  spectral-response matrix.
- Observed LN01: each NPZ contains `hsi`, `msi`, and optionally `mask` and
  `msi_mask`. The MSI spatial grid has three times the HSI dimensions. The
  observed HSI crop supplies the reference for reduced-resolution training.
- Each `origins.npy` is a nonempty array of distinct legal integer `(row,
  column)` crop origins. Origins must stay inside the declared training domain.

Training samples scenes uniformly, then coordinates uniformly within the
selected scene, applies one of eight rotations/reflections, and constructs
the paired observations. Crops must be fully valid; invalid support is rejected.
Source records and coordinates determine the actual partition and are not
replaced by the illustrative example.

## Dataset settings

The four simulated datasets use ×4 circular blur and point sampling; CAVE also
has ×2/×8 configurations. LN01 uses ×3 reduced-resolution observations.
Configuration files retain the explicit sampling phase and Gaussian PSF rule.
LN01 reconstructs 166 channels; its four scalar quality measures use the 149
fixed supported bands listed in the configuration. A reduced-resolution
reference is not a native high-resolution ground truth.

For scalar metric use, select the declared bands before calling
`metrics.scene_scores(reference, reconstruction, scale=...)`. PSNR averages
band-wise dB values. Dataset summaries average complete-scene scores equally.
