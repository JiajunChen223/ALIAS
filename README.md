# ALIAS

**ALIAS: Learning to Resolve Aliasing through Analytical Reconstruction for
Hyperspectral and Multispectral Image Fusion**

PyTorch implementation of ALIAS. An observation-conditioned quadratic image
prior enters one differentiable, phase-aware analytical reconstruction. The
response Gram eigenbasis retains every hyperspectral direction, and the spatial
Fourier solver preserves the coupling within complete alias groups.

## Installation

Use Python 3.10 or later and install a PyTorch build appropriate for your device.
From this directory:

```bash
python -m pip install -e .
# Development and numerical checks:
python -m pip install -e ".[dev]"
python -m pytest -q
```

The runtime dependencies are PyTorch, NumPy and SciPy. No external model
repositories, custom CUDA extensions or network downloads are required by the
code. CPU execution is supported; use a suitable CUDA installation for large
images and training.

## Model API

```python
import torch
from alias import Geometry, build_model

# response: [MSI channels, HSI channels], finite, nonnegative and row-normalized.
response = torch.rand(3, 31)
response /= response.sum(dim=1, keepdim=True)
geometry = Geometry(scale=4, kernel_size=8, sigma=2.0, phase=(2, 2))
bands = list(range(response.shape[1]))
model = build_model(response, geometry, bands)
lr_hsi = torch.rand(1, 31, 8, 8)
hr_msi = torch.rand(1, 3, 32, 32)

# lr_hsi: [batch, HSI channels, height / scale, width / scale]
# hr_msi: [batch, MSI channels, height, width]
model.eval()
with torch.inference_mode():
    reconstructed = model(lr_hsi, hr_msi)["prediction"]
```

The model receives observations and fixed sensor operators. Reference images
are used by the supervised loss and evaluator. Prediction is performed on the
complete input grid, with no spectral truncation or output clipping inside the
model. Image dimensions must match the configured sampling ratio and fit the
blur kernel. Observation tensors and the model must share a device and dtype.

The default center predictor has width 48 and three residual blocks. The
precision predictor has dimensions 9–32–32–1 and a positive floor of 0.001.
There is one analytical image solve. The CAVE model has 16,081 trainable
parameters; the LN01 model has 42,376.

## Data format

Dataset images, sensor-response arrays and pretrained weights are supplied
separately by the user. They are not bundled here. Keep normalization fixed
across the source image and both observations; the loader does not perform
per-patch or per-image min–max normalization.

All NumPy files are loaded with `allow_pickle=False`. Manifest paths are
relative to the manifest directory. The files in `examples/` describe the
format; their scene names are illustrative, not published dataset partitions.

### Training manifests

A training manifest explicitly declares `split: "train"`, a response `.npy`
and a list of training records. Each record contains:

| Field | Meaning |
|---|---|
| `scene_id` | Raw-scene identity used for uniform scene sampling |
| `split` | Must be `"train"` |
| `path` | Source `.npz` described below |
| `origins` | Integer `N × 2` `.npy` of legal crop origins `(row, column)` |

Declare origins only within the intended training regions. Use nonoverlapping
source tiles if a scene is split across records; each legal raw-scene origin
should occur once. Spatial filtering is applied inside each selected crop.
Reference pixels are never padded. Masks, when present, are boolean arrays.

- **CAVE, Harvard, Chikusei and Pavia Center:** source NPZ has a normalized
  float32 HWC `target` and optional HW `mask`. A valid reference crop is selected,
  transformed by one of eight rotations/reflections, then degraded with the
  fixed spatial PSF and spectral response.
- **Observed LN01:** source NPZ has float32 HWC `hsi` and `msi`, with optional
  `mask` on the hyperspectral grid and `msi_mask` on the multispectral grid.
  The native multispectral grid has three times the hyperspectral dimensions.
  Origins are expressed on the native HSI grid. Paired crops receive the same
  rotation/reflection and are then degraded once to form the reduced-resolution
  training pair. The observed HSI crop is the reduced-resolution reference.

Configurations in `configs/` describe the five datasets and the additional
CAVE ×2/×8 settings. Training defaults are 10,000 successful Adam updates,
constant learning rate 0.001, seed zero, effective batch size one and gradient
clipping at norm 10. The simulated-data crop size is 128; LN01 uses 192 on the
native HSI crop grid. LN01 retains 166 reconstructed channels and uses its
149 fixed supported bands in reference and HSI loss terms and evaluation.

The NPZ adapter makes source arrays and legal coordinates explicit. Matching
the paper's experiments additionally requires the original source encodings,
normalization, splits, crop-coordinate lists and sensor-response arrays. The
example manifests do not establish numerical reproduction of those runs.

## Training

```bash
python -m alias.train --config configs/cave.json --manifest data/train.json \
    --output runs/cave --device cuda
```

For LN01, use `configs/ln01.json` and an observed-pair manifest. Every dataset
and spatial ratio uses a separately trained model. Training reads only records
marked as training data. It does not select checkpoints from validation or test
scores. The raw output is supervised with reference L1 plus the two squared
observation-fidelity penalties, weighted by 0.1 each.

The output directory contains `last.pt`, the configuration and a compact
training summary. `last.pt` contains the model, optimizer, sampling state,
source-content hashes and runtime RNG state. To resume:

```bash
python -m alias.train --config configs/cave.json --manifest data/train.json \
    --output runs/cave --device cuda --resume runs/cave/last.pt
```

Configuration and source-content identities are checked on resume. Checkpoints
are loaded using PyTorch's restricted `weights_only=True` loader. The supplied
CLI uses the portable checkpoint container written by this package. When using
an existing model `state_dict`, construct the matching model with `build_model`
and load it with `strict=True` through the Python API.

## Complete-image reconstruction

Prepare an NPZ with HWC `lr_hsi` and `hr_msi` arrays in the training normalization:

```bash
python -m alias.predict --checkpoint runs/cave/last.pt \
    --input data/observations.npz --output outputs/prediction.npy --device cuda
```

The saved array is the raw, complete-grid HWC reconstruction. Inference does
not require a target. For explicit CPU use, replace `--device cuda` with
`--device cpu`. The default inference device is CUDA; no implicit fallback is
used.

## Evaluation

```bash
python -m alias.evaluate --config configs/cave.json \
    --manifest data/evaluation.json --output outputs/scores.json
```

The evaluation manifest lists complete-scene `.npy` references, predictions
and optional fixed region masks. The scorer clips predictions to [0, 1] and
reports mean band-wise PSNR, Wang SSIM, SAM in degrees and ERGAS. Dataset
summaries average complete-scene metric scores. A spatially separated test
region within one remote-sensing image contributes one scene score.

LN01 evaluation is reduced-resolution reference evaluation. The scorer selects
the 149 configured bands from the 166-channel output; its reference is not
native-resolution HR-HSI ground truth.

## Ablations and sensitivity

The model configuration accepts these `variant` values:

| Variant | Center | Analytical reconstruction |
|---|---|---|
| `full` | Learned | Complete alias coupling |
| `no_cnn` | Interpolated | Complete alias coupling |
| `diagonal_alias` | Learned | Diagonal alias approximation |
| `no_cnn_diagonal` | Interpolated | Diagonal alias approximation |
| `direct_cnn` | Learned | Direct center output |

Each ablation is trained independently. For full-model sensitivity, add
`precision_floor` and `center_blocks` under `model` in a copied configuration.
Supported floors are 0.0001, 0.0003, 0.001, 0.003 and 0.01; supported depths are
1, 2, 3 and 4. Depth changes the prior network; analytical reconstruction still
uses one solve.

## Numerical checks

The tests use generated CPU arrays and temporary files. They cover spatial
adjoints, sampling phase, agreement with an independent dense image-domain
solve, parameter counts, differentiability, sensitivity settings, sampler
resume, checkpoint loading and the train/predict/evaluate interfaces. These
checks do not substitute for dataset experiments or GPU benchmarking.

## Baseline support

The repository also provides data preprocessing, fusion metrics and baseline
training adapters. Baseline settings are in `configs/baselines/`. Obtain upstream
baseline code separately under its original license.

## License

MIT. See [LICENSE](LICENSE).
