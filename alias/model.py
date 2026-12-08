"""ALIAS: learned quadratic priors and one phase-aware analytical reconstruction."""

from __future__ import annotations


import math
from typing import Any
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .operators import Observation, Geometry, alias_pack, alias_unpack

FEATURES = 9


class _ModelBase(nn.Module):
    method_id = "ALIAS"

    def __init__(self, response: Tensor, geometry: Geometry):
        super().__init__()
        self.obs = Observation(response, geometry)
        self.c, self.m = (self.obs.hsi_channels, self.obs.msi_channels)

    def result(self, prediction: Tensor, **diagnostics) -> dict[str, Any]:
        return {"prediction": prediction, "method_id": self.method_id, **diagnostics}


class _SpectralBase(_ModelBase):
    method_id = "ALIAS"

    def __init__(self, response, geometry, width=16):
        super().__init__(response, geometry)
        # Preserve the original initialization sequence for checkpoint parity.
        self.precision_head = nn.Sequential(
            nn.Linear(3, width), nn.SiLU(), nn.Linear(width, 1)
        )
        values, vectors = torch.linalg.eigh(
            self.obs.response.double().T @ self.obs.response.double()
        )
        self.register_buffer(
            "spectral_values", values.clamp_min(0).to(self.obs.response)
        )
        self.register_buffer("spectral_vectors", vectors.to(self.obs.response))

    def rotate(self, x):
        return torch.einsum("ci,bchw->bihw", self.spectral_vectors, x)

    def unrotate(self, z):
        return torch.einsum("ci,bihw->bchw", self.spectral_vectors, z)


def hermitian_even(x):
    """Tie real frequency weights across conjugate frequencies."""
    h, w = x.shape[-2:]
    iy = -torch.arange(h, device=x.device) % h
    ix = -torch.arange(w, device=x.device) % w
    return 0.5 * (x + x.index_select(-2, iy).index_select(-1, ix))


def pointwise_chunk(head, features, chunk=65536):
    shape = features.shape[:-1]
    flat = features.reshape(-1, features.shape[-1])
    return (
        torch.cat([head(p) for p in flat.split(chunk)], 0)
        .reshape(*shape, -1)
        .squeeze(-1)
    )


class _AnalyticalBase(_SpectralBase):
    def __init__(self, response, geometry, **kwargs):
        super().__init__(response, geometry, width=16)
        del self.precision_head

    def make_context(self, y, m):
        u = self.obs.initial(y, m)
        xhat = torch.fft.fft2(self.rotate(u), norm="ortho")
        mhat = torch.fft.fft2(self.rotate(self.obs.RT(m)), norm="ortho")
        yhat = torch.fft.fft2(self.rotate(y), norm="ortho")
        h, w = m.shape[-2:]
        otf = self.obs.otf((h, w), y)
        s = self.obs.geometry.scale
        lam = self.spectral_values[None, :, None, None].expand_as(xhat.real)
        ky = torch.fft.fftfreq(h, device=y.device, dtype=y.dtype)[:, None]
        kx = torch.fft.fftfreq(w, device=y.device, dtype=y.dtype)[None, :]
        p, q = self.obs.geometry.phase
        d = otf * torch.exp(2j * math.pi * (p * ky + q * kx)) / s
        hs_res = torch.fft.fft2(
            self.rotate(self.obs.AT(self.obs.A(u) - y, (h, w))), norm="ortho"
        )
        ms_res = torch.fft.fft2(
            self.rotate(self.obs.RT(self.obs.R(u) - m)), norm="ortho"
        )
        rad = (ky.square() + kx.square()).sqrt()[None, None].expand_as(lam)
        features = torch.stack(
            (
                torch.log1p(xhat.abs()),
                otf.abs()[None, None].expand_as(lam),
                torch.log1p(lam),
                torch.log1p(hs_res.abs()),
                torch.log1p(ms_res.abs()),
                rad,
                d.real[None, None].expand_as(lam),
                d.imag.abs()[None, None].expand_as(lam),
                torch.full_like(lam, math.log1p(s)),
            ),
            -1,
        )
        return dict(
            u=u,
            y=y,
            m=m,
            xhat=xhat,
            mhat=mhat,
            yhat=yhat,
            otf=otf,
            lam=lam,
            features=features,
            hs_res=hs_res,
            ms_res=ms_res,
            scale=s,
        )

    def predict_precision(self, ctx):
        raise NotImplementedError

    def prior_spectrum(self, ctx):
        return ctx["xhat"]

    def fidelity_weights(self, ctx):
        one = ctx["xhat"].real.new_ones(ctx["xhat"].shape[0], 1, 1, 1)
        return (one, one)

    def effective_otf(self, ctx):
        return ctx["otf"]

    def solve(self, ctx, rho, prior, hs_weight, ms_weight, otf):
        s = ctx["scale"]
        h, w = ctx["m"].shape[-2:]
        ky = torch.fft.fftfreq(h, device=rho.device, dtype=rho.dtype)[:, None]
        kx = torch.fft.fftfreq(w, device=rho.device, dtype=rho.dtype)[None, :]
        p, q = self.obs.geometry.phase
        d = otf * torch.exp(2j * math.pi * (p * ky + q * kx)) / s
        if d.ndim == 2:
            d = d[None, None]
        elif d.ndim == 3:
            d = d[:, None]
        dp = alias_pack(d, s)
        a = alias_pack(ms_weight * ctx["lam"] + rho, s)
        b = alias_pack(ms_weight * ctx["mhat"] + rho * prior, s)
        base = b / a
        residual = ctx["yhat"] - (dp * base).sum(-1)
        denom = 1 + hs_weight * (dp.abs().square() / a).sum(-1)
        z = base + hs_weight.unsqueeze(-1) * dp.conj() / a * (
            residual / denom
        ).unsqueeze(-1)
        image = torch.fft.ifft2(alias_unpack(z, s), norm="ortho")
        return (self.unrotate(image.real), image.imag.abs().amax())


def precision_head(width=24):
    return nn.Sequential(
        nn.Linear(FEATURES, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, 1),
    )


class PriorResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv2d(
            width, width, 3, padding=1, padding_mode="circular", groups=width
        )
        self.pointwise = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x + self.pointwise(F.silu(self.depthwise(x)))


class ALIAS(_AnalyticalBase):
    method_id = "ALIAS"

    def __init__(
        self, response, geometry, prior_width=48, precision_width=32, hs_support=None
    ):
        super().__init__(response, geometry)
        if hs_support is None:
            raise ValueError(
                "hs_support must explicitly identify the supported hyperspectral bands"
            )
        support = torch.as_tensor(hs_support)
        if support.dtype == torch.bool:
            if support.shape != (self.c,) or not support.any():
                raise ValueError(
                    "hs_support boolean vector must have length C and nonempty support"
                )
        elif support.dtype in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            if support.ndim != 1 or support.numel() == 0:
                raise ValueError(
                    "hs_support must contain nonempty explicit band indices"
                )
            if (
                (support < 0).any()
                or (support >= self.c).any()
                or support.unique().numel() != support.numel()
            ):
                raise ValueError("band indices must be unique integers in [0,C)")
            indices = support.long()
            support = torch.zeros(self.c, dtype=torch.bool, device=indices.device)
            support[indices] = True
        else:
            raise ValueError(
                "hs_support requires a boolean vector or explicit integer band indices"
            )
        self.register_buffer(
            "hs_support", support.detach().clone().to(self.obs.response.device)
        )
        if prior_width < 1 or precision_width < 1:
            raise ValueError("positive network widths required")
        self.stages = 1
        self.precision_head = precision_head(precision_width)
        self.prior_head = nn.Sequential(
            nn.Conv2d(3 * self.c + self.m, prior_width, 1),
            nn.SiLU(),
            *[PriorResidualBlock(prior_width) for _ in range(3)],
            nn.Conv2d(prior_width, self.c, 1),
        )
        self.prior_scale_logit = nn.Parameter(torch.tensor(-2.0))

    def predict_precision(self, ctx):
        return pointwise_chunk(self.precision_head, ctx["features"])

    def prior_image(self, ctx):
        shape = tuple(ctx["m"].shape[-2:])
        hs = self.obs.AT(self.obs.A(ctx["u"]) - ctx["y"], shape)
        ms = self.obs.RT(self.obs.R(ctx["u"]) - ctx["m"])
        proposal = self.prior_head(torch.cat((ctx["u"], ctx["m"], hs, ms), 1))
        return ctx["u"] + 0.2 * self.prior_scale_logit.sigmoid() * proposal

    def prior_spectrum(self, ctx):
        return torch.fft.fft2(self.rotate(self.prior_image(ctx)), norm="ortho")

    def forward(self, y, m):
        """Fuse paired BCHW observations. Neither targets nor clipping enter the model."""
        ctx = self.make_context(y, m)
        cache = self.prepare(ctx)
        rho, prior = cache["rho"], cache["prior"]
        one = ctx["u"].new_ones(1, 1, 1, 1)
        prediction, imaginary = self.solve(ctx, rho, prior, one, one, ctx["otf"])
        return self.result(
            prediction,
            precision=rho,
            imaginary_residual=imaginary,
            stages=1,
            variant_version=self.method_id,
        )

    def prepare(self, ctx):
        return dict(
            rho=hermitian_even(0.001 + F.softplus(self.predict_precision(ctx))),
            prior=self.prior_spectrum(ctx),
        )


def build_model(response, geometry, hs_support, variant="full"):
    from .ablations import REGISTRY

    cls = ALIAS if variant == "full" else REGISTRY[variant]
    devices = [response.device.index or 0] if response.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        if devices:
            torch.cuda.manual_seed_all(0)
        model = cls(response, geometry, hs_support=hs_support)
        torch.manual_seed(0)
        if devices:
            torch.cuda.manual_seed_all(0)
        ref = ALIAS(response, geometry, hs_support=hs_support).state_dict()
        state = model.state_dict()
        with torch.no_grad():
            for name, value in ref.items():
                if name in state and value.shape == state[name].shape:
                    state[name].copy_(value)
        model.load_state_dict(state, strict=True)
    return model
