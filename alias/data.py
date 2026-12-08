"""Explicit training manifests, scene-balanced crop sampling and D4 augmentation."""

from __future__ import annotations

from collections import OrderedDict
import copy
from pathlib import Path

import numpy as np

from .degradation import make_pair, observed_rr_pair
from .operators import Geometry
from .runtime import file_hash, read_json, resolve_data_path


def _mask(array, shape):
    if array is None:
        return np.ones(shape, dtype=bool)
    if array.dtype != np.bool_ or array.shape != shape:
        raise ValueError("Masks must be boolean arrays on the original image grid")
    return array


def _augment(array, code):
    if code >= 4:
        array = array[:, ::-1]
    return np.ascontiguousarray(np.rot90(array, code % 4, axes=(0, 1)))


class TrainingSampler:
    """Sample a raw scene uniformly, then one of its declared legal origins."""

    def __init__(self, manifest_path, config):
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.manifest = read_json(self.manifest_path)
        self.config = config
        if self.manifest.get("split") != "train":
            raise ValueError("Training requires a manifest with split='train'")
        self.records = self.manifest["records"]
        if not self.records or any(r.get("split") != "train" for r in self.records):
            raise ValueError("Every training record must explicitly have split='train'")
        self.response_path = resolve_data_path(self.root, self.manifest["response"])
        self.response = np.load(self.response_path, allow_pickle=False)
        if self.response.dtype != np.float32:
            raise ValueError("Supply the fixed normalized response as float32")
        self.groups = {}
        self.origins = []
        self.paths = []
        source_hashes = {self.manifest["response"]: file_hash(self.response_path)}
        for i, record in enumerate(self.records):
            self.paths.append(resolve_data_path(self.root, record["path"]))
            origin_path = resolve_data_path(self.root, record["origins"])
            origins = np.load(origin_path, allow_pickle=False)
            if (
                origins.ndim != 2
                or origins.shape[1] != 2
                or len(origins) == 0
                or not np.issubdtype(origins.dtype, np.integer)
                or np.any(origins < 0)
            ):
                raise ValueError(
                    "Legal training origins must be a nonempty nonnegative integer Nx2 array"
                )
            if np.unique(origins, axis=0).shape != origins.shape:
                raise ValueError("Duplicate training origins are not allowed")
            self.origins.append(origins)
            self.groups.setdefault(record["scene_id"], []).extend(
                (i, j) for j in range(len(origins))
            )
            source_hashes[record["path"]] = file_hash(self.paths[-1])
            source_hashes[record["origins"]] = file_hash(origin_path)
        self.scenes = sorted(self.groups)
        self.geometry = Geometry(
            **{**config["geometry"], "phase": tuple(config["geometry"]["phase"])}
        )
        self.crop = config["training"]["crop_size"]
        if (
            not isinstance(self.crop, int)
            or self.crop < self.geometry.kernel_size
            or self.crop % self.geometry.scale
        ):
            raise ValueError("Training crop must fit the PSF and sampling lattice")
        self.mode = config["data_mode"]
        if self.mode not in {"simulated", "observed_rr"}:
            raise ValueError("Unknown training data mode")
        self.rng = np.random.default_rng(config["training"]["seed"])
        self.cache = OrderedDict()
        self.draws = 0
        self.identity = {
            "manifest": file_hash(self.manifest_path),
            "files": source_hashes,
        }

    def _load(self, index):
        if index not in self.cache:
            with np.load(self.paths[index], allow_pickle=False) as arrays:
                self.cache[index] = {k: arrays[k] for k in arrays.files}
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def next_batch(self):
        scene = self.scenes[int(self.rng.integers(len(self.scenes)))]
        group = self.groups[scene]
        index, origin_index = group[int(self.rng.integers(len(group)))]
        arrays = self._load(index)
        y, x = map(int, self.origins[index][origin_index])
        n = self.crop
        code = int(self.rng.integers(8))
        key = "target" if self.mode == "simulated" else "hsi"
        full = arrays[key]
        if full.ndim != 3 or full.dtype != np.float32 or not np.isfinite(full).all():
            raise ValueError("Source images must be finite float32 HWC arrays")
        if full.shape[2] != self.config["hsi_channels"]:
            raise ValueError(
                "Source hyperspectral channel count differs from the configuration"
            )
        if self.mode == "simulated" and (full.min() < 0 or full.max() > 1):
            raise ValueError(
                "Apply fixed source normalization before creating the manifest"
            )
        crop = full[y : y + n, x : x + n].copy()
        mask = _mask(arrays.get("mask"), full.shape[:2])[y : y + n, x : x + n].copy()
        if crop.shape[:2] != (n, n) or not mask.all():
            raise ValueError("Origin must select a complete valid crop without padding")
        crop, mask = _augment(crop, code), _augment(mask, code)
        if self.mode == "simulated":
            pair = make_pair(crop, self.response, self.geometry)
            s = self.geometry.scale
            pair.update(
                region_mask=mask, lr_region_mask=np.ones((n // s, n // s), dtype=bool)
            )
        else:
            s = self.geometry.scale
            full_msi = arrays["msi"]
            if full_msi.shape != (
                s * full.shape[0],
                s * full.shape[1],
                self.config["msi_channels"],
            ):
                raise ValueError(
                    "Observed multispectral source grid or channels differ"
                )
            if full_msi.dtype != np.float32 or not np.isfinite(full_msi).all():
                raise ValueError("Observed multispectral source must be finite float32")
            msi = full_msi[s * y : s * (y + n), s * x : s * (x + n)].copy()
            ms_mask = _mask(arrays.get("msi_mask"), full_msi.shape[:2])[
                s * y : s * (y + n), s * x : s * (x + n)
            ].copy()
            if not ms_mask.all():
                raise ValueError(
                    "Observed crop must have complete valid multispectral support"
                )
            pair = observed_rr_pair(
                crop, _augment(msi, code), mask, _augment(ms_mask, code), self.geometry
            )
        self.draws += 1
        return {k: v[None] for k, v in pair.items()}

    def state_dict(self):
        return {
            "identity": self.identity,
            "draws": self.draws,
            "rng": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, value):
        if value["identity"] != self.identity:
            raise ValueError(
                "Training manifest or source bytes changed since the checkpoint"
            )
        self.rng.bit_generator.state = value["rng"]
        self.draws = value["draws"]
