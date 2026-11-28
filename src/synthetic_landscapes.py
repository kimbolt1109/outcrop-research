"""Four canonical 2D geological synthetic optimization landscapes for Tier 1 benchmarking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class GeologicalLandscape:
    """Canonical 2D synthetic loss surface with known geological structure."""

    name: str
    title: str
    description: str
    default_init: Tuple[float, float]
    init_jitter: float
    bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    optimum_point: Tuple[float, float]
    optimum_loss: float
    loss_fn: Callable[[torch.Tensor], torch.Tensor]

    def eval_grid(self, grid_n: int = 81) -> Dict[str, np.ndarray]:
        """Evaluate loss and gradient norm on a 2D meshgrid for plotting."""
        xmin, xmax, ymin, ymax = self.bounds
        xs = np.linspace(xmin, xmax, grid_n)
        ys = np.linspace(ymin, ymax, grid_n)
        X, Y = np.meshgrid(xs, ys)
        pts = torch.tensor(
            np.stack([X.ravel(), Y.ravel()], axis=-1),
            dtype=torch.float64,
            requires_grad=True,
        )
        losses = self.loss_fn(pts)
        total = losses.sum()
        grads = torch.autograd.grad(total, pts)[0]
        Z = losses.detach().numpy().reshape(grid_n, grid_n)
        G_norm = torch.linalg.norm(grads.detach(), dim=-1).numpy().reshape(grid_n, grid_n)
        return {"X": X, "Y": Y, "Z": Z, "G_norm": G_norm}


def _rotate_2d(theta: torch.Tensor, angle_deg: float) -> Tuple[torch.Tensor, torch.Tensor]:
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    x = theta[..., 0]
    y = theta[..., 1]
    u = c * x + s * y
    v = -s * x + c * y
    return u, v


def _syncline_valley_loss(theta: torch.Tensor) -> torch.Tensor:
    """Rotated curved syncline valley with condition number kappa = 120 at the origin."""
    u, v = _rotate_2d(theta, 35.0)
    return 0.5 * (u**2 + 120.0 * (v - 0.15 * u**2) ** 2)


def _anticline_ridge_loss(theta: torch.Tensor) -> torch.Tensor:
    """Rotated anticline saddle ridge: positive dip curvature (30), negative crest strike (-4)."""
    u, v = _rotate_2d(theta, 25.0)
    return 0.25 * (u**2 - 4.0) ** 2 + 15.0 * (v**2)


def _fault_cliff_loss(theta: torch.Tensor) -> torch.Tensor:
    """Tilted smooth basin bisected by a steep oblique logistic fault scarp (k=12, H=8)."""
    u, v = _rotate_2d(theta, 30.0)
    return 0.5 * (u + 1.5) ** 2 + 1.5 * (v**2) + 8.0 * torch.sigmoid(12.0 * u)


def _composite_unconformity_loss(theta: torch.Tensor) -> torch.Tensor:
    """Composite curved syncline valley crossed by two oblique fault scarps and subtle strata ripples."""
    u, v = _rotate_2d(theta, 40.0)
    valley = 0.5 * (u + 2.0) ** 2 + 40.0 * (v - 0.12 * u**2) ** 2
    faults = 4.0 * torch.sigmoid(20.0 * (u - 0.3)) + 3.0 * torch.sigmoid(18.0 * (u + 0.8))
    strata = 0.15 * (1.0 - torch.cos(4.0 * u) * torch.cos(4.0 * v))
    return valley + faults + strata


def _inv_rotate(u: float, v: float, angle_deg: float) -> Tuple[float, float]:
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    x = c * u - s * v
    y = s * u + c * v
    return (x, y)


def get_all_landscapes() -> Dict[str, GeologicalLandscape]:
    """Return dictionary of all 4 canonical synthetic geological landscapes."""
    comp_opt_xy = _inv_rotate(-2.0, 0.12 * 4.0, 40.0)
    with torch.no_grad():
        comp_opt_loss = float(
            _composite_unconformity_loss(torch.tensor(comp_opt_xy, dtype=torch.float64)).item()
        )
        fault_opt_xy = _inv_rotate(-1.5, 0.0, 30.0)
        fault_opt_loss = float(
            _fault_cliff_loss(torch.tensor(fault_opt_xy, dtype=torch.float64)).item()
        )

    landscapes = [
        GeologicalLandscape(
            name="syncline_valley",
            title="Rotated Curved Syncline Valley (kappa=120)",
            description="35-deg rotated curved narrow trough with kappa=120 wall-to-floor anisotropy.",
            default_init=_inv_rotate(2.2, 0.9, 35.0),
            init_jitter=0.15,
            bounds=(-2.5, 3.0, -2.5, 3.0),
            optimum_point=(0.0, 0.0),
            optimum_loss=0.0,
            loss_fn=_syncline_valley_loss,
        ),
        GeologicalLandscape(
            name="anticline_ridge",
            title="Anticline Saddle Ridge",
            description="25-deg rotated hyperbolic saddle crest with steep walls and downward strike escape.",
            default_init=_inv_rotate(0.12, 0.75, 25.0),
            init_jitter=0.04,
            bounds=(-3.0, 3.0, -2.5, 2.5),
            optimum_point=_inv_rotate(2.0, 0.0, 25.0),
            optimum_loss=0.0,
            loss_fn=_anticline_ridge_loss,
        ),
        GeologicalLandscape(
            name="fault_cliff",
            title="Fault-Plane Logistic Cliff",
            description="30-deg oblique smooth hanging-wall terrace dropping across a steep k=12 fault scarp.",
            default_init=_inv_rotate(1.1, 0.7, 30.0),
            init_jitter=0.1,
            bounds=(-3.0, 2.5, -2.5, 2.5),
            optimum_point=fault_opt_xy,
            optimum_loss=fault_opt_loss,
            loss_fn=_fault_cliff_loss,
        ),
        GeologicalLandscape(
            name="composite_unconformity",
            title="Composite Multi-Strata Unconformity",
            description="40-deg curved syncline crossed by dual fault scarps and periodic strata ripples.",
            default_init=_inv_rotate(1.5, 0.65, 40.0),
            init_jitter=0.1,
            bounds=(-3.2, 2.8, -2.8, 2.8),
            optimum_point=comp_opt_xy,
            optimum_loss=comp_opt_loss,
            loss_fn=_composite_unconformity_loss,
        ),
    ]
    return {ls.name: ls for ls in landscapes}


def get_landscape(name: str) -> GeologicalLandscape:
    """Lookup a canonical synthetic geological landscape by name."""
    all_ls = get_all_landscapes()
    if name not in all_ls:
        raise KeyError(f"Unknown landscape '{name}'. Available: {list(all_ls.keys())}")
    return all_ls[name]


def list_landscape_names() -> List[str]:
    return list(get_all_landscapes().keys())
