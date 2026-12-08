"""Reference L1 supervision and the two observation-fidelity penalties."""

from __future__ import annotations
import torch
from torch import Tensor


def masked_mean(value: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return value.mean()
    if mask.dtype != torch.bool:
        raise TypeError("fixed boolean masks required")
    if mask.ndim == 3:
        mask = mask[:, None]
    if mask.shape[0] != value.shape[0] or mask.shape[-2:] != value.shape[-2:]:
        raise ValueError("mask grid/batch differs from observation")
    expanded = mask.expand_as(value)
    count = expanded.sum()
    if not bool(count):
        raise ValueError("empty legal support is not a zero loss")
    return value.masked_select(expanded).mean()


def objective(model, result: dict, batch: dict, bands: list[int], *, track="RR"):
    if track != "RR":
        raise ValueError(
            "This objective requires supervised reference or reduced-resolution training"
        )
    pred = result["prediction"]
    if (
        not bands
        or len(set(bands)) != len(bands)
        or min(bands) < 0
        or max(bands) >= pred.shape[1]
    ):
        raise ValueError("fixed nonempty native spectral support required")
    target = batch.get("target")
    if track == "RR" and (target is None or target.shape != pred.shape):
        raise ValueError("RR training requires the original reference grid")
    hr, lr = batch.get("region_mask"), batch.get("lr_region_mask")
    terms = {}
    if target is not None:
        terms["reference_L1"] = masked_mean(
            (pred[:, bands] - target[:, bands]).abs(), hr
        )
    terms["HS_fidelity"] = 0.1 * masked_mean(
        (model.obs.A(pred)[:, bands] - batch["lr_hsi"][:, bands]).square(), lr
    )
    modeled_msi = result.get("modeled_msi", model.obs.R(pred))
    terms["MS_fidelity"] = 0.1 * masked_mean(
        (modeled_msi - batch["hr_msi"]).square(), hr
    )
    total = torch.stack(list(terms.values())).sum()
    return total, terms
