"""Masked losses for tensors with [batch, time, target] axes."""

import math

import torch
from torch import nn


def energy_distance(x, y):
    """Half the energy distance in 1D, integrating squared empirical CDF differences."""
    values, order = torch.cat([x, y]).sort()
    mass = torch.cat([torch.ones_like(x) / len(x), -torch.ones_like(y) / len(y)])
    gap = mass[order].cumsum(0)[:-1]
    # Zero-width intervals at ties must have zero gradient at an exact fit.
    return (values.diff().relu() * gap.square()).sum()


class ngenLoss(nn.Module):
    def __init__(self, cfg, distance_matrix=None, v_order=2):
        super().__init__()
        self.distance_matrix = distance_matrix
        self.v_order = v_order
        self.residual_loss = cfg.residual_loss.lower()
        if self.residual_loss not in ("mse", "rmse", "nse"):
            raise ValueError(f"Unknown residual loss {self.residual_loss}")
        self.weights = {
            "residual": cfg.residual_weight,
            "variogram": cfg.variogram_weight,
            "fdc": cfg.fdc_weight,
        }
        if not any(self.weights.values()) or not all(
            math.isfinite(w) and w >= 0 for w in self.weights.values()
        ):
            raise ValueError(
                "Loss weights must be nonnegative, finite and at least one positive"
            )
        self.reduction = getattr(cfg, "nse_reduction", "basin")
        if self.reduction not in ("pooled", "basin"):
            raise ValueError("Unknown nse_reduction")

    def forward(self, prediction, data):
        p, y = prediction["y_hat"], data["y"]
        if p.shape != y.shape or y.ndim != 3:
            raise ValueError("Expected matching [batch,time,target] tensors")
        if not torch.isfinite(p).all():
            raise FloatingPointError("Nonfinite prediction")
        mask = torch.isfinite(y)
        terms = {}
        if self.weights["residual"]:
            terms["residual"] = self._compute_residual_loss(p, y, mask)
        if self.weights["variogram"]:
            terms["variogram"] = self._variogram_loss(
                p, y, mask, data.get("distance_matrix", self.distance_matrix)
            )
        if self.weights["fdc"]:
            terms["fdc"] = self._fdc_loss(p, y, mask)
        total = sum((self.weights[k] * v for k, v in terms.items()), p.new_zeros(()))
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        losses = {
            f"{self.residual_loss if k == 'residual' else k}_loss": v
            for k, v in terms.items()
        }
        return total, dict(losses, total_loss=total)

    def _compute_residual_loss(self, p, y, mask):
        if not mask.any():
            return p.sum() * 0
        error = (p - y).masked_fill(~mask, 0)
        if self.residual_loss == "mse":
            return error.square().sum() / mask.sum()
        if self.residual_loss == "rmse":
            return torch.linalg.vector_norm(error) / mask.sum().sqrt()
        dims = (0, 1) if self.reduction == "pooled" else (1,)
        count = mask.sum(dims, keepdim=True)
        mean = y.masked_fill(~mask, 0).sum(dims, keepdim=True) / count.clamp_min(1)
        variance = (y - mean).masked_fill(~mask, 0).square().sum(dims, keepdim=True)
        low = y.masked_fill(~mask, float("inf")).amin(dims, keepdim=True)
        high = y.masked_fill(~mask, -float("inf")).amax(dims, keepdim=True)
        valid = (high > low) & (variance > 0)
        if not valid.any():
            return p.new_zeros(())
        return (
            error.square().sum(dims, keepdim=True)[valid]
            / variance[valid].clamp_min(1e-6)
        ).mean()

    def _variogram_loss(self, p, y, mask, weights=None):
        """One shared empirical quantile, calculated on pairwise common dates."""
        n = p.shape[0]
        if n < 2:
            return p.new_zeros(())
        if weights is None:
            weights = p.new_ones(n, n)
        weights = weights.to(p)
        if (
            weights.shape != (n, n)
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
        ):
            raise ValueError("Invalid spatial weights")
        i, j = torch.triu_indices(n, n, 1, device=p.device)
        valid = mask[i] & mask[j]
        count = valid.sum(1)
        q = torch.rand((), device=p.device) * 0.9 + 0.05
        rank = ((count - 1).clamp_min(0) * q).long().unsqueeze(1)

        def contrast(x):
            def characteristic(rows):
                ordered = x[rows].masked_fill(~valid, float("inf")).sort(1).values
                return ordered.gather(1, rank).squeeze(1).masked_fill(count == 0, 0)

            return (characteristic(i) - characteristic(j)).abs().pow(self.v_order)

        weight = weights[i, j, None] * (count > 0)
        if not weight.any():
            return p.new_zeros(())
        return (
            (contrast(p) - contrast(y)).square() * weight
        ).sum() / weight.sum().clamp_min(1e-12)

    def _fdc_loss(self, p, y, mask):
        scores = []
        for a, b, m in zip(
            p.transpose(1, 2).flatten(0, 1),
            y.transpose(1, 2).flatten(0, 1),
            mask.transpose(1, 2).flatten(0, 1),
        ):
            if m.any():
                scores.append(energy_distance(a[m], b[m]))
        return torch.stack(scores).mean() if scores else p.sum() * 0
