import math
import torch
from .model import ALIAS
from .operators import alias_pack, alias_unpack


class NoCNN(ALIAS):
    method_id = "ALIAS_C01_MAIN_A02"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.prior_head, self.prior_scale_logit

    def prior_image(self, ctx):
        return ctx["u"]


class DiagonalAlias(ALIAS):
    method_id = "ALIAS_C01_MAIN_A07"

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
        z = (b + hs_weight.unsqueeze(-1) * dp.conj() * ctx["yhat"].unsqueeze(-1)) / (
            a + hs_weight.unsqueeze(-1) * dp.abs().square()
        )
        image = torch.fft.ifft2(alias_unpack(z, s), norm="ortho")
        return (self.unrotate(image.real), image.imag.abs().amax())


class DirectCNN(ALIAS):
    method_id = "ALIAS_C01_MAIN_A08"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.precision_head
        self.stages = 0

    def forward(self, y, m):
        ctx = dict(u=self.obs.initial(y, m), y=y, m=m)
        return self.result(
            self.prior_image(ctx),
            stages=0,
            variant_version=self.method_id,
            prediction_semantics="direct same CNN prior center; physical residual inputs retained",
        )


class NoCNNDiagonal(NoCNN):
    """Joint control: interpolation center and the same diagonal HS approximation."""

    method_id = "ALIAS_C01_MAIN_M3"
    solve = DiagonalAlias.solve


REGISTRY = {
    "no_cnn": NoCNN,
    "diagonal_alias": DiagonalAlias,
    "direct_cnn": DirectCNN,
    "no_cnn_diagonal": NoCNNDiagonal,
}
