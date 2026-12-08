# ALIAS

**ALIAS: Learning to Resolve Aliasing through Analytical Reconstruction for Hyperspectral and Multispectral Image Fusion**

ALIAS learns an observation-conditioned quadratic prior and solves the sensor-constrained reconstruction analytically in the Fourier domain. Its PyTorch implementation retains all spectral directions and resolves the complete sampling-induced alias groups.

| Directory | Contents |
|---|---|
| `alias/` | Model, sensor operators, training, inference, evaluation and ablations |
| `configs/` | ALIAS configurations for five datasets and CAVE ×2/×8, plus baseline settings |
| `examples/` | Example training and evaluation manifests |
| `preprocessing/`, `metrics/`, `training/`, `baselines/` | Preprocessing, metrics and external-method adapters |
| `tests/` | Synthetic numerical and entry-point checks |

Use Python 3.10+ and install a PyTorch build for your device. Install the project from this directory.

```bash
python -m pip install -e .
alias-train --config configs/cave.json --manifest data/train.json --output runs/cave --device cuda
alias-predict --checkpoint runs/cave/last.pt --input data/observations.npz --output outputs/prediction.npy --device cuda
alias-evaluate --config configs/cave.json --manifest data/evaluation.json --output outputs/scores.json
```

Use `--device cpu` for CPU training or inference. The Python API exposes `alias.Geometry` and `alias.build_model`. The resulting model accepts batched BCHW low-resolution HSI and high-resolution MSI and returns the reconstruction under `prediction`.

Training paths are relative to the manifest. Set `split` to `train` in the manifest and each record. Supply the sensor response as a row-normalized MSI-by-HSI NumPy array. Each record provides a scene ID, a source NPZ and a NumPy array of legal crop origins `(row, column)`. For simulated datasets, the NPZ contains a normalized float32 HWC `target` and an optional boolean HW `mask`. For LN01, supply native HWC `hsi` and `msi`, with optional `mask` and `msi_mask`. LN01 uses a threefold native grid ratio and evaluates the 149 configured bands under reduced resolution. Inference takes HWC `lr_hsi` and `hr_msi` in an NPZ. Evaluation takes NumPy references and predictions with optional region masks. Keep normalization fixed across scenes and observations.

ALIAS trains with 10,000 successful Adam updates, a learning rate of 0.001, seed zero and batch size one. It uses separate models for each dataset and scale. External-method optimizers and objectives are method-specific. Source data, sensor-response arrays, original split and crop manifests, and pretrained weights are supplied separately by the user.

Run the synthetic checks with `python -m pip install -e ".[dev]"` followed by `python -m pytest -q`.

Released under the [MIT License](LICENSE). Obtain upstream baseline code separately under its original license.
