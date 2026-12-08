"""Parameter-only variants used by the CAVE sensitivity experiments."""

import copy


def model_factory(response, geometry, support, unit):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from .model import ALIAS as Full, build_model
    from .model import PriorResidualBlock
    from .model import hermitian_even

    class SensitivityFull(Full):
        # Preserve original class identity in the forward result and all physics.
        def prepare(self, ctx):
            if self.precision_floor == 0.001:
                return super().prepare(ctx)
            return dict(
                rho=hermitian_even(
                    self.precision_floor + F.softplus(self.predict_precision(ctx))
                ),
                prior=self.prior_spectrum(ctx),
            )

    devices = [response.device.index or 0] if response.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        # Use the exact canonical initializer, including its shared-weight pass.
        canonical = build_model(response, geometry, support)
        torch.manual_seed(0)
        model = SensitivityFull(response, geometry, hs_support=support)
        model.load_state_dict(canonical.state_dict(), strict=True)
        model.precision_floor = float(unit["precision_floor"])
        n = unit["center_blocks"]
        if type(n) is not int or n not in (1, 2, 3, 4):
            raise ValueError("invalid residual block count")
        if model.precision_floor not in (0.0001, 0.0003, 0.001, 0.003, 0.01):
            raise ValueError("invalid precision floor")
        # Map by meaning: input projection, common prefix blocks, output
        # projection. Never copy the output projection by its varying index.
        if n != 3:
            modules = [
                copy.deepcopy(canonical.prior_head[0]),
                copy.deepcopy(canonical.prior_head[1]),
            ]
            modules += [
                copy.deepcopy(canonical.prior_head[2 + i]) for i in range(min(n, 3))
            ]
            if n == 4:
                torch.manual_seed(104729)
                modules.append(PriorResidualBlock(48))
            modules.append(copy.deepcopy(canonical.prior_head[-1]))
            model.prior_head = nn.Sequential(*modules)
        state = model.state_dict()
        original = canonical.state_dict()
        mapping = {k: k for k in state if not k.startswith("prior_head.")}
        for key in state:
            if key.startswith("prior_head."):
                parts = key.split(".")
                index = int(parts[1])
                if index == n + 2:
                    parts[1] = "5"
                elif index == 5 and n == 4:
                    continue  # additional fourth block has independent RNG
                mapping[key] = ".".join(parts)
        for key, old in mapping.items():
            if not torch.equal(state[key], original[old]):
                raise AssertionError("canonical initialization differs: " + key)
        model.initialization_mapping = mapping
    return model
