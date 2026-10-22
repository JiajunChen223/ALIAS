# ALIAS

**ALIAS: Learning to Resolve Aliasing through Analytical Reconstruction for Hyperspectral and Multispectral Image Fusion**

This repository provides experimental configurations, data preparation
utilities, fusion metrics, and baseline training support for the ALIAS
manuscript.

**The core ALIAS implementation will be released immediately upon acceptance
of the paper.**

## Contents

- Configurations for CAVE, Harvard, Chikusei, Pavia Center, and reduced-resolution LN01.
- Fixed normalization, training crop preparation, and observation generation.
- MPSNR, Wang SSIM, SAM, and ERGAS implementations.
- Twelve baseline source references, nine learning-method training recipes,
  and native training-loss adapters.

## Experimental settings

Learning-based methods use **10,000 successful optimizer updates**, **seed 0**,
and an **effective batch size of one**. Each method retains its declared loss,
optimizer, gradient clipping and EMA settings. The final checkpoint is used
for comparison.

The main experiments use ×4 fusion on the four simulated datasets and ×3
reduced-resolution fusion on LN01. Additional CAVE experiments cover ×2 and ×8.

| Directory | Contents |
|---|---|
| `configs/` | Common, dataset and baseline settings |
| `preprocessing/` | Conversion, fixed normalization, crops and paired observations |
| `metrics/` | Four scalar fusion metrics |
| `training/` | Seed control, successful-update accounting, EMA and training utilities |
| `baselines/` | Source versions, native component contracts and loss adapters |
| `data/` | Data format instructions and an illustrative training manifest |

## Getting started

Use Python 3.10 or later and install a suitable PyTorch build for your system.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

See [data preparation](data/README.md) for array formats and fixed normalization.
See [baseline training support](baselines/README.md) for native component
requirements, declared adaptations and the training command.

## License

Original code is released under the MIT License. Third-party components remain
subject to their respective licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
