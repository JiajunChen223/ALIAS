"""Evaluate fixed reference scenes and average complete-scene metric scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .metrics import COLUMNS, scene_scores
from .runtime import read_json, resolve_data_path, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--manifest",
        required=True,
        help="JSON with scene_id, reference, prediction and optional region_mask",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    config = read_json(args.config)
    manifest = read_json(args.manifest)
    root = Path(args.manifest).resolve().parent
    rows = []
    seen = set()
    for record in manifest["records"]:
        identifier = record["scene_id"]
        if identifier in seen:
            raise ValueError("Duplicate evaluation scene identity")
        seen.add(identifier)
        reference = np.load(
            resolve_data_path(root, record["reference"]), allow_pickle=False
        )
        prediction = np.load(
            resolve_data_path(root, record["prediction"]), allow_pickle=False
        )
        if reference.shape != prediction.shape or reference.ndim != 3:
            raise ValueError(
                "Prediction and reference must share the complete HWC grid"
            )
        if reference.shape[-1] != config["hsi_channels"]:
            raise ValueError("Reference channel count differs from the configuration")
        mask = (
            np.load(resolve_data_path(root, record["region_mask"]), allow_pickle=False)
            if record.get("region_mask")
            else None
        )
        bands = config["bands"]
        scores = scene_scores(
            reference[..., bands],
            prediction[..., bands],
            scale=config["geometry"]["scale"],
            region_mask=mask,
        )
        rows.append({"scene_id": identifier, **scores})
    if not rows:
        raise ValueError("Evaluation requires a nonempty scene collection")
    macro = {key: float(np.mean([r["metrics"][key] for r in rows])) for key in COLUMNS}
    write_json(
        args.output,
        {
            "aggregation": "complete_scene_macro",
            "macro": macro,
            "scene_count": len(rows),
            "per_scene": rows,
        },
    )


if __name__ == "__main__":
    main()
