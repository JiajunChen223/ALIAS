# Baseline training support

The registry in `sources.json` covers the twelve external comparators. Nine
learning methods have training recipes in `configs/baselines/`. CNMF, HySure
and R-FUSE are traditional methods and do not use the neural training budget.

Upstream architectures and their dependencies are obtained separately from
their authors. This repository provides training-loss bindings and shared
training utilities; it does not bundle third-party network source trees.

## Native factory interface

A factory is an importable Python function with this interface:

```python
def build(*, config, source_dir, device):
    # Construct the selected native training components from source_dir.
    return {"native": native_module, "criterion": optional_native_criterion}
```

`native_module` is a PyTorch module. The command verifies the source checkout
and declared file hashes before calling the factory. Upstream architectures
may require additional packages beyond this repository's base requirements.

The adapter contracts are:

| Method | Native training interface |
|---|---|
| CSSNet | `native(lr, ms)` returns image, HSI features and MSI features; supply the upstream SSIM loss |
| PSRT | `native(lr, ms)` returns a reference-sized training image |
| LE-Mamba | `native(lr, ms)` returns a training image; supply upstream HybridL1SSIM |
| DDIF | Native residual diffusion loss through `training_loss(lr, ms, target)` |
| SMGU-Net | `native(lr, ms)` returns a reference-sized training image |
| MCIFNet | `native(lr, ms)` returns a reference-sized training image |
| EMR-Diff | Native residual and three decoder losses through `training_loss(lr, ms, target)` |
| BHSR-Net | `native(lr, ms)` returns the stage image list and auxiliary image |
| SSFNR | Native coefficient loss through `training_loss(lr, ms, target)` |

`adapters/objectives.py` supplies training-only DDIF, EMR-Diff and SSFNR
bindings when the corresponding native components and preparation callbacks
are available. No generic L1 fallback replaces these method-specific losses.

PSRT's native image binding uses bicubic enlargement with `align_corners=False`
before calling its multispectral-first network. LE-Mamba uses bicubic
enlargement, its native conditioned network, and the residual image addition.
These input bindings belong in their native factory modules.

## Declared adaptations

- All learning methods use 10,000 successful updates, seed 0, effective batch
  size one, constant learning rates and the final checkpoint.
- BHSR-Net uses its staged L1/Sobel loss with the project gradient-weight
  switch at 2,000 successful updates: 0.01 before the switch and 0.05 after it.
  This switch is expressed in updates, rather than converted author epochs.
- SSFNR uses the declared coefficient unit scale of 255, including the
  coefficient targets. The input and output image normalization stays fixed.
- Native loss, optimizer, gradient clipping and EMA choices remain
  method-specific. A shared update count does not establish convergence of
  every architecture.

These are training interfaces, not a claim of author-environment numerical
parity. Factories must preserve the corresponding native architecture and
training objective. The included tests check the interfaces and objectives on
small synthetic tensors; they do not rerun the published training experiments.

## Command

For PSRT, a native factory is included. Obtain its declared upstream checkout
and install its additional `einops` and `timm` dependencies before running:

```bash
python -m training.train_baseline --method psrt --recipe configs/baselines/psrt.json --dataset-config configs/datasets/cave.json --manifest datasets/cave/train.json --source-dir upstream/PSRT --factory baselines.adapters.psrt:build --output runs/cave_psrt --device cuda
```

The remaining native architectures require a factory module following the
interface above. The command does not install upstream networks automatically.
