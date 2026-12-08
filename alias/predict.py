"""Reconstruct a complete image from observed LR-HSI and HR-MSI arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .runtime import create_model, image_tensor, load_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--input", required=True, help="NPZ with float HWC lr_hsi and hr_msi"
    )
    parser.add_argument(
        "--output", required=True, help="Output raw HWC .npy reconstruction"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.suffix != ".npy":
        raise ValueError("Prediction output must have the .npy extension")
    if output.exists():
        raise FileExistsError(output)
    checkpoint = load_checkpoint(args.checkpoint, "cpu")
    model = create_model(
        checkpoint["config"], checkpoint["response"].numpy(), args.device
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    with np.load(args.input, allow_pickle=False) as arrays:
        y = image_tensor(arrays["lr_hsi"], args.device)
        m = image_tensor(arrays["hr_msi"], args.device)
    with torch.inference_mode():
        prediction = model(y, m)["prediction"][0].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite model output")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, prediction, allow_pickle=False)


if __name__ == "__main__":
    main()
