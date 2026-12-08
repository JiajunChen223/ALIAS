import numpy as np
import pytest
import torch

from alias import Geometry, Observation, build_model
from alias.degradation import spatial_degrade
from alias.losses import objective
from alias.metrics import scene_scores
from alias.model import hermitian_even
from alias.operators import alias_pack, alias_unpack


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


def response(c=3, m=2, dtype=torch.float64):
    value = torch.arange(1, m * c + 1, dtype=dtype).reshape(m, c)
    return value / value.sum(1, keepdim=True)


@pytest.mark.parametrize("scale,phase", [(2, (0, 1)), (2, (1, 0)), (3, (1, 1))])
def test_spatial_adjoint_and_numpy_agreement(scale, phase):
    geometry = Geometry(scale, 3, 1.0, phase)
    op = Observation(response(), geometry)
    torch.manual_seed(5)
    image = torch.rand(1, 3, 12, 12, dtype=torch.float64)
    low = torch.rand_like(op.A(image))
    left = (op.A(image) * low).sum()
    right = (image * op.AT(low, (12, 12))).sum()
    torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)
    actual = spatial_degrade(image[0].permute(1, 2, 0).numpy(), geometry)
    expected = op.A(image)[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_parameter_count_and_pack_roundtrip():
    r = response(31, 3, torch.float32)
    model = build_model(r, Geometry(4, 8, 2.0, (2, 2)), list(range(31)))
    assert sum(p.numel() for p in model.parameters()) == 16081
    assert model.stages == 1
    x = torch.randn(2, 5, 16, 24, dtype=torch.complex64)
    torch.testing.assert_close(alias_unpack(alias_pack(x, 4), 4), x, rtol=0, atol=0)


@pytest.mark.parametrize("phase", [(0, 1), (1, 1)])
def test_analytical_solution_against_dense_image_system(phase):
    torch.manual_seed(11)
    r = response()
    geometry = Geometry(2, 2, 0.8, phase)
    model = build_model(r, geometry, [0, 1, 2]).double()
    y = torch.rand(1, 3, 2, 2, dtype=torch.float64)
    m = torch.rand(1, 2, 4, 4, dtype=torch.float64)
    p = torch.rand(1, 3, 4, 4, dtype=torch.float64)
    ctx = model.make_context(y, m)
    rho = torch.full_like(ctx["lam"], 0.2)
    prior = torch.fft.fft2(model.rotate(p), norm="ortho")
    one = y.new_ones(1, 1, 1, 1)
    analytic, imaginary = model.solve(ctx, rho, prior, one, one, ctx["otf"])
    basis = torch.eye(48, dtype=torch.float64).reshape(48, 3, 4, 4)
    a = model.obs.A(basis).flatten(1).T
    b = model.obs.R(basis).flatten(1).T
    lhs = a.T @ a + b.T @ b + 0.2 * torch.eye(48, dtype=torch.float64)
    rhs = a.T @ y.flatten() + b.T @ m.flatten() + 0.2 * p.flatten()
    dense = torch.linalg.solve(lhs, rhs).reshape_as(p)
    torch.testing.assert_close(analytic, dense, rtol=1e-10, atol=1e-10)
    assert imaginary < 1e-12


@pytest.mark.parametrize(
    "variant", ["full", "no_cnn", "diagonal_alias", "direct_cnn", "no_cnn_diagonal"]
)
def test_variants_have_finite_training_gradients(variant):
    model = build_model(
        response(dtype=torch.float32), Geometry(2, 4, 1.0, (1, 1)), [0, 1, 2], variant
    )
    target = torch.rand(1, 3, 12, 12)
    batch = {
        "target": target,
        "lr_hsi": model.obs.A(target),
        "hr_msi": model.obs.R(target),
    }
    result = model(batch["lr_hsi"], batch["hr_msi"])
    value, _ = objective(model, result, batch, [0, 1, 2])
    value.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients and all(
        g is not None and torch.isfinite(g).all() for g in gradients
    )
    assert torch.isfinite(result["prediction"]).all()


def test_conjugate_weights_and_identity_metrics():
    weights = torch.rand(1, 3, 12, 16)
    even = hermitian_even(weights)
    torch.testing.assert_close(even, hermitian_even(even))
    rng = np.random.default_rng(5)
    image = rng.uniform(0.1, 0.9, (16, 16, 3))
    scores = scene_scores(image, image, scale=4)["metrics"]
    assert scores["MPSNR_dB"] == 120.0
    assert scores["MSSIM_Wang"] == 1.0
    assert scores["SAM_degrees"] < 2e-6
    assert scores["ERGAS"] == 0.0


@pytest.mark.parametrize(
    "blocks,count", [(1, 10417), (2, 13249), (3, 16081), (4, 18913)]
)
def test_sensitivity_depth_and_precision_floor(blocks, count):
    from alias.sensitivity import model_factory

    model = model_factory(
        response(31, 3, torch.float32),
        Geometry(2, 4, 1.0, (1, 1)),
        list(range(31)),
        {"precision_floor": 0.01, "center_blocks": blocks},
    )
    assert sum(p.numel() for p in model.parameters()) == count
    y, m = torch.rand(1, 31, 6, 6), torch.rand(1, 3, 12, 12)
    result = model(y, m)
    assert result["stages"] == 1 and result["precision"].min() >= 0.01
    ctx = model.make_context(y, m)
    expected = hermitian_even(
        0.01 + torch.nn.functional.softplus(model.predict_precision(ctx))
    )
    torch.testing.assert_close(result["precision"], expected)
