"""Differentiable circular blur, phase-aware sampling and spectral response.

Arrays are BCHW. The PSF construction matches Gaussian outer product,
psf2otf shift -floor(k/2), circular convolution, and phase-aware decimation.
No spectral smoothing, observation normalization, or output clipping occurs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Geometry:
    scale: int
    kernel_size: int
    sigma: float
    phase: tuple[int, int]

    def __post_init__(self):
        if type(self.scale) is not int or self.scale < 1:
            raise ValueError("positive integer scale required")
        if type(self.kernel_size) is not int or self.kernel_size < 1:
            raise ValueError("positive integer kernel size required")
        if not math.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("positive finite sigma required")
        if len(self.phase) != 2 or any(
            type(p) is not int or not 0 <= p < self.scale for p in self.phase
        ):
            raise ValueError("phase must lie on the decimation lattice")


class Observation(nn.Module):
    def __init__(self, response: Tensor, geometry: Geometry):
        super().__init__()
        r = torch.as_tensor(response).detach().clone()
        if r.dtype not in (torch.float32, torch.float64):
            r = r.float()
        if r.ndim != 2 or min(r.shape) < 1 or not torch.isfinite(r).all():
            raise ValueError("finite M by C response required")
        if (r < 0).any() or not torch.allclose(
            r.sum(1),
            torch.ones(r.shape[0], dtype=r.dtype, device=r.device),
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("response must be nonnegative and row-normalized")
        self.register_buffer("response", r)
        self.geometry = geometry
        self.hsi_channels, self.msi_channels = r.shape[1], r.shape[0]

    def validate(self, y: Tensor, m: Tensor):
        if y.ndim != 4 or m.ndim != 4 or y.shape[0] != m.shape[0]:
            raise ValueError("paired BCHW observations required")
        if y.shape[1] != self.hsi_channels or m.shape[1] != self.msi_channels:
            raise ValueError("native channel identity mismatch")
        s = self.geometry.scale
        if tuple(m.shape[-2:]) != tuple(s * q for q in y.shape[-2:]):
            raise ValueError("MSI grid must be the actual scale times the HSI grid")
        if y.dtype not in (torch.float32, torch.float64) or m.dtype != y.dtype:
            raise TypeError(
                "matched float32/float64 observations required; AMP not enabled"
            )
        if (
            y.device != m.device
            or self.response.device != y.device
            or self.response.dtype != y.dtype
        ):
            raise ValueError(
                "move model and both observations to the same device/dtype"
            )
        if not torch.isfinite(y).all() or not torch.isfinite(m).all():
            raise ValueError("nonfinite observations")
        if min(m.shape[-2:]) < self.geometry.kernel_size:
            raise ValueError("image support is smaller than the PSF")

    def otf(self, shape: tuple[int, int], like: Tensor) -> Tensor:
        h, w = shape
        k = self.geometry.kernel_size
        if min(h, w) < k:
            raise ValueError("PSF exceeds image; implicit resizing forbidden")
        a = torch.arange(k, device=like.device, dtype=like.dtype) - (k - 1) / 2
        a = torch.exp(-a.square() / (2 * self.geometry.sigma**2))
        if k % 2 == 0:
            # Match the even-kernel construction, whose two middle
            # taps are exactly one before normalization (not half-pixel taps).
            middle = k // 2
            a = a.clone()
            a[middle - 1 : middle + 1] = 1.0
        a = a / a.sum()
        kernel = F.pad(a[:, None] * a[None, :], (0, w - k, 0, h - k))
        kernel = torch.roll(kernel, shifts=(-(k // 2), -(k // 2)), dims=(-2, -1))
        return torch.fft.fft2(kernel)

    def blur(self, x: Tensor, *, adjoint: bool = False) -> Tensor:
        h = self.otf(tuple(x.shape[-2:]), x)
        if adjoint:
            h = h.conj()
        return torch.fft.ifft2(torch.fft.fft2(x) * h).real

    def A(self, x: Tensor) -> Tensor:
        s = self.geometry.scale
        if x.shape[-2] % s or x.shape[-1] % s:
            raise ValueError("unaligned support; no automatic crop/padding")
        p, q = self.geometry.phase
        return self.blur(x)[..., p::s, q::s]

    def AT(self, y: Tensor, shape: tuple[int, int]) -> Tensor:
        s = self.geometry.scale
        if shape != (s * y.shape[-2], s * y.shape[-1]):
            raise ValueError("adjoint grid identity mismatch")
        x = y.new_zeros(*y.shape[:-2], *shape)
        p, q = self.geometry.phase
        x[..., p::s, q::s] = y
        return self.blur(x, adjoint=True)

    def R(self, x: Tensor) -> Tensor:
        return torch.einsum("mc,bchw->bmhw", self.response, x)

    def RT(self, m: Tensor) -> Tensor:
        return torch.einsum("mc,bmhw->bchw", self.response, m)

    def initial(self, y: Tensor, m: Tensor) -> Tensor:
        self.validate(y, m)
        return F.interpolate(y, size=m.shape[-2:], mode="bilinear", align_corners=False)

    def gradient(self, x: Tensor, y: Tensor, m: Tensor) -> Tensor:
        return self.AT(self.A(x) - y, tuple(x.shape[-2:])) + self.RT(self.R(x) - m)


def alias_pack(x: Tensor, scale: int) -> Tensor:
    b, c, h, w = x.shape
    if h % scale or w % scale:
        raise ValueError("unaligned Fourier support")
    return (
        x.reshape(b, c, scale, h // scale, scale, w // scale)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(b, c, h // scale, w // scale, scale**2)
    )


def alias_unpack(x: Tensor, scale: int) -> Tensor:
    b, c, h, w, q = x.shape
    if q != scale**2:
        raise ValueError("wrong alias-group size")
    return (
        x.reshape(b, c, h, w, scale, scale)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(b, c, scale * h, scale * w)
    )
