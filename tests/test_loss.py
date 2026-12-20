import pytest
import torch

from neuralngen import Config
from neuralngen.training.loss import energy_distance, ngenLoss


def criterion(residual="mse", var=0, fdc=0):
    return ngenLoss(
        Config(
            {
                "residual_loss": residual,
                "residual_weight": int(not (var or fdc)),
                "variogram_weight": var,
                "fdc_weight": fdc,
            }
        )
    )


@pytest.mark.parametrize("kind", ["nse", "rmse", "mse"])
def test_perfect(kind):
    p = torch.randn(3, 5, 2, requires_grad=True)
    y = p.detach().clone()
    y[0, 1] = torch.nan
    v, _ = criterion(kind)({"y_hat": p}, {"y": y})
    v.backward()
    assert v == 0 and torch.isfinite(p.grad).all()


def test_spatial_loss():
    loss = criterion(var=1)
    p = torch.arange(12.0).reshape(3, 4, 1).requires_grad_()
    y = p.detach().clone()
    y[0, 1] = torch.nan
    for _ in range(5):
        assert loss({"y_hat": p}, {"y": y})[0] == 0
    y[2] += 1
    w = torch.zeros(3, 3)
    w[0, 1] = 1
    assert loss({"y_hat": p}, {"y": y, "distance_matrix": w})[0] == 0
    w[0, 2] = 1
    v = loss({"y_hat": p}, {"y": y, "distance_matrix": w})[0]
    assert v > 0
    v.backward()
    assert torch.isfinite(p.grad).all()


def test_energy():
    x = torch.tensor([1.0, 3.0, 5.0], requires_grad=True)
    y = torch.tensor([2.0, 4.0, 9.0])

    def mean_abs(a, b):
        return (a[:, None] - b).abs().mean()

    ref = mean_abs(x, y) - (mean_abs(x, x) + mean_abs(y, y)) / 2
    v = energy_distance(x, y)
    torch.testing.assert_close(v, ref)
    torch.testing.assert_close(
        torch.autograd.grad(v, x)[0], torch.autograd.grad(ref, x)[0]
    )
    p = torch.stack([x, y]).unsqueeze(-1)
    assert criterion(fdc=1)({"y_hat": p}, {"y": p.flip(0)})[0] > 0


def test_empty_and_constant():
    x = torch.ones(2, 3, 1, requires_grad=True)
    v, _ = criterion("nse")({"y_hat": x}, {"y": x.detach()})
    assert v == 0 and not v.requires_grad
    v, _ = criterion()({"y_hat": x}, {"y": torch.full_like(x, float("nan"))})
    v.backward()
    assert (x.grad == 0).all()
    with pytest.raises(FloatingPointError):
        criterion()({"y_hat": x * float("nan")}, {"y": x})
    with pytest.raises(ValueError):
        criterion("unknown")


def test_fdc_perfect_gradient():
    p = torch.arange(4.0, requires_grad=True)
    energy_distance(p, p.detach()).backward()
    assert (p.grad == 0).all()
