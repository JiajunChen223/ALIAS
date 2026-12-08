"""Configuration, portable checkpoints and reproducible runtime settings."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from .model import build_model
from .operators import Geometry


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def seed_runtime(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def create_model(config, response, device="cpu"):
    response = torch.as_tensor(np.array(response, copy=True), dtype=torch.float32)
    expected = (config["msi_channels"], config["hsi_channels"])
    if tuple(response.shape) != expected:
        raise ValueError(
            f"Response shape must be {expected}, received {tuple(response.shape)}"
        )
    spec = dict(config["geometry"])
    spec["phase"] = tuple(spec["phase"])
    geometry = Geometry(**spec)
    options = config.get("model", {})
    variant = options.get("variant", "full")
    floor = options.get("precision_floor", 0.001)
    blocks = options.get("center_blocks", 3)
    if (floor, blocks) == (0.001, 3):
        model = build_model(response, geometry, config["bands"], variant)
    else:
        if variant != "full":
            raise ValueError("Sensitivity settings apply to the full model only")
        from .sensitivity import model_factory

        model = model_factory(
            response,
            geometry,
            config["bands"],
            {"precision_floor": floor, "center_blocks": blocks},
        )
    return model.to(device)


def resolve_data_path(root, relative):
    path = Path(relative)
    if path.is_absolute():
        raise ValueError("Manifest paths must be relative to their manifest")
    resolved = (Path(root) / path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError("Data path escapes the manifest directory")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def image_tensor(value, device="cpu"):
    array = np.asarray(value)
    if array.ndim != 3 or np.iscomplexobj(array) or not np.isfinite(array).all():
        raise ValueError("Finite real HWC image required")
    return (
        torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
        .permute(2, 0, 1)[None]
        .to(device)
    )


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name("." + path.name + ".tmp")
    torch.save(payload, staged)
    staged.replace(path)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "alias.checkpoint.v1":
        raise ValueError("Expected an ALIAS checkpoint created by this package")
    return payload
