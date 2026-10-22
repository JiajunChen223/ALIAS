# ALIAS

**ALIAS: Learning to Resolve Aliasing through Analytical Reconstruction for Hyperspectral and Multispectral Image Fusion**

Experimental configurations and supporting code for ALIAS.
The core ALIAS implementation will be released immediately upon paper acceptance.

| Directory | Purpose |
|---|---|
| `configs/` | Dataset and baseline training settings |
| `preprocessing/` | Data conversion, normalization and observation generation |
| `metrics/` | MPSNR, SSIM, SAM and ERGAS |
| `training/` | Training loop, random seeds, EMA and checkpoints |
| `baselines/` | Upstream sources and training adapters |
| `data/` | Example training manifest |
| `tests/` | Utility checks |

Training uses 10,000 successful optimizer updates, seed 0, effective batch size
one, and the final checkpoint. Optimizers and losses are method-specific.

```bash
python -m pip install -r requirements.txt
```

MIT License. Obtain upstream baseline code separately under its original license.
