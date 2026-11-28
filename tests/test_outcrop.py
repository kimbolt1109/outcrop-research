"""Unit tests for OUTCROP optimizer, synthetic landscapes, models, and outcrop mapper."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import CausalTransformerLM, DeepNarrowReLUMLP, PreActResNet18, count_parameters
from src.outcrop_mapper import OutcropMapper, compute_trajectory_pca_basis, flatten_params
from src.outcrop_optimizer import OUTCROPOptimizer, SAMOptimizer
from src.synthetic_landscapes import get_all_landscapes, get_landscape
from src.utils import paired_significance_test, set_seed


def test_equivalence_sgd_when_outcrop_disabled() -> None:
    """With use_strike_dip=False and use_fault_guard=False, OUTCROP-SGD matches torch.optim.SGD."""
    set_seed(0)
    m_ref = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    m_out = copy.deepcopy(m_ref)

    opt_ref = torch.optim.SGD(m_ref.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-3)
    opt_out = OUTCROPOptimizer(
        m_out.parameters(),
        lr=0.05,
        base_optimizer="sgd",
        momentum=0.9,
        weight_decay=1e-3,
        use_strike_dip=False,
        use_fault_guard=False,
    )

    for step in range(10):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))
        opt_ref.zero_grad()
        nn.functional.cross_entropy(m_ref(x), y).backward()
        opt_ref.step()

        opt_out.zero_grad()
        nn.functional.cross_entropy(m_out(x), y).backward()
        opt_out.step()

    for p_ref, p_out in zip(m_ref.parameters(), m_out.parameters()):
        assert torch.allclose(p_ref, p_out, atol=1e-6, rtol=1e-5)


def test_equivalence_adamw_when_outcrop_disabled() -> None:
    """With use_strike_dip=False and use_fault_guard=False, OUTCROP-AdamW matches torch.optim.AdamW."""
    set_seed(1)
    m_ref = nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 3))
    m_out = copy.deepcopy(m_ref)

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=3e-3, betas=(0.9, 0.999), weight_decay=1e-2)
    opt_out = OUTCROPOptimizer(
        m_out.parameters(),
        lr=3e-3,
        base_optimizer="adamw",
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        use_strike_dip=False,
        use_fault_guard=False,
    )

    for _ in range(10):
        x = torch.randn(8, 16)
        y = torch.randint(0, 3, (8,))
        opt_ref.zero_grad()
        nn.functional.cross_entropy(m_ref(x), y).backward()
        opt_ref.step()

        opt_out.zero_grad()
        nn.functional.cross_entropy(m_out(x), y).backward()
        opt_out.step()

    for p_ref, p_out in zip(m_ref.parameters(), m_out.parameters()):
        assert torch.allclose(p_ref, p_out, atol=1e-6, rtol=1e-5)


def test_subspace_orthonormality_and_curvature_recovery() -> None:
    """Verify U_t = [u1, u2] is orthonormal and recovers eigenvalues on a 2D rotated quadratic."""
    theta = torch.tensor([2.0, -1.5], dtype=torch.float64, requires_grad=True)
    # 35 deg rotated quadratic with lambda_min=1, lambda_max=100
    ang = torch.tensor(35.0 * 3.141592653589793 / 180.0, dtype=torch.float64)
    c, s = torch.cos(ang), torch.sin(ang)
    R = torch.tensor([[c, s], [-s, c]], dtype=torch.float64)
    H = R.T @ torch.diag(torch.tensor([1.0, 100.0], dtype=torch.float64)) @ R

    opt = OUTCROPOptimizer(
        [theta],
        lr=0.015,
        base_optimizer="sgd",
        momentum=0.5,
        beta_h=0.2,
        mu_h=1e-6,
        use_strike_dip=True,
        use_fault_guard=False,
    )

    for _ in range(15):
        opt.zero_grad()
        loss = 0.5 * (theta @ H @ theta)
        loss.backward()
        opt.step(loss=float(loss.item()))

    stats = opt.get_basis_stats()
    assert stats["has_subspace"] == 1.0
    assert abs(stats["u1_norm"] - 1.0) < 1e-5
    assert abs(stats["u2_norm"] - 1.0) < 1e-5
    assert stats["u1_dot_u2"] < 1e-5
    # Verify recovered eigenvalues match (100.0, 1.0) closely
    assert stats["lambda_dip"] > 80.0
    assert stats["lambda_strike"] < 5.0
    assert stats["lambda_dip"] / max(1e-6, stats["lambda_strike"]) > 40.0


def test_fault_guard_triggers_on_cliff_and_prevents_overshoot() -> None:
    """Fault-Aware Trust Region triggers on a sudden gradient spike and bounds displacement."""
    ls = get_landscape("fault_cliff")
    theta_out = torch.tensor(ls.default_init, dtype=torch.float64, requires_grad=True)
    theta_sgd = torch.tensor(ls.default_init, dtype=torch.float64, requires_grad=True)

    opt_out = OUTCROPOptimizer([theta_out], lr=0.12, base_optimizer="sgd", momentum=0.8)
    opt_sgd = torch.optim.SGD([theta_sgd], lr=0.12, momentum=0.8)

    max_step_out = 0.0
    max_step_sgd = 0.0
    for _ in range(80):
        prev_o = theta_out.detach().clone()
        opt_out.zero_grad()
        lo = ls.loss_fn(theta_out)
        lo.backward()
        opt_out.step(loss=float(lo.item()))
        max_step_out = max(max_step_out, float(torch.linalg.norm(theta_out.detach() - prev_o).item()))

        prev_s = theta_sgd.detach().clone()
        opt_sgd.zero_grad()
        lsg = ls.loss_fn(theta_sgd)
        lsg.backward()
        opt_sgd.step()
        max_step_sgd = max(max_step_sgd, float(torch.linalg.norm(theta_sgd.detach() - prev_s).item()))

    tel = opt_out.get_telemetry()
    assert tel["fault_trigger_count"] >= 1
    assert torch.isfinite(theta_out).all()
    assert max_step_out < max_step_sgd


def test_nan_inf_and_zero_grad_safety() -> None:
    """OUTCROP handles zero, huge, and NaN/Inf gradients without corrupting parameters."""
    p = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32, requires_grad=True)
    opt = OUTCROPOptimizer([p], lr=1e-2, base_optimizer="adamw")

    # Zero grad
    p.grad = torch.zeros_like(p)
    opt.step(loss=1.0)
    assert torch.isfinite(p).all()

    # Normal steps
    for _ in range(5):
        p.grad = torch.tensor([0.3, -0.4, 0.2])
        opt.step(loss=0.8)
    snap_before_nan = p.detach().clone()

    # NaN grad must be skipped safely
    p.grad = torch.tensor([float("nan"), 1.0, 0.0])
    opt.step(loss=float("nan"))
    assert torch.equal(p.detach(), snap_before_nan)
    assert opt.get_telemetry()["nan_skipped_steps"] == 1

    # Inf grad must be skipped safely
    p.grad = torch.tensor([float("inf"), -1.0, 0.0])
    opt.step(loss=1.0)
    assert torch.equal(p.detach(), snap_before_nan)
    assert opt.get_telemetry()["nan_skipped_steps"] == 2


def test_ablation_flags_and_telemetry_completeness() -> None:
    """Verify random_subspace, event_triggered=False, and telemetry keys work deterministically."""
    set_seed(42)
    m = nn.Linear(8, 2)
    x = torch.randn(4, 8)
    y = torch.randn(4, 2)

    for kwargs in [
        dict(use_strike_dip=True, use_fault_guard=True, random_subspace=True),
        dict(use_strike_dip=True, use_fault_guard=False),
        dict(use_strike_dip=False, use_fault_guard=True),
        dict(use_strike_dip=True, use_fault_guard=True, event_triggered=False),
    ]:
        model = copy.deepcopy(m)
        opt = OUTCROPOptimizer(model.parameters(), lr=0.02, base_optimizer="sgd", **kwargs)
        for _ in range(6):
            def _closure():
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(x), y)
                loss.backward()
                return loss
            opt.step(closure=_closure)
        tel = opt.get_telemetry()
        for key in (
            "total_steps",
            "fault_trigger_count",
            "fault_trigger_rate",
            "mean_strike_to_dip_ratio",
            "final_ema_fault_index",
            "extra_closure_evals",
        ):
            assert key in tel
        assert tel["total_steps"] == 6
        if not kwargs.get("event_triggered", True):
            assert tel["extra_closure_evals"] == 6


def test_sam_optimizer_and_models_forward() -> None:
    """Smoke check SAMOptimizer and all 3 benchmark architectures."""
    set_seed(7)
    resnet = PreActResNet18(num_classes=10, width_mult=0.25)
    mlp = DeepNarrowReLUMLP(in_dim=3 * 32 * 32, hidden_dim=64, bottleneck_dim=32, depth=6, num_classes=10)
    lm = CausalTransformerLM(vocab_size=65, d_model=64, n_heads=4, n_layers=2, max_seq_len=32)

    assert count_parameters(resnet) > 100_000
    assert count_parameters(mlp) > 100_000
    assert count_parameters(lm) > 50_000

    img = torch.randn(2, 3, 32, 32)
    assert resnet(img).shape == (2, 10)
    assert mlp(img).shape == (2, 10)

    toks = torch.randint(0, 65, (2, 16))
    assert lm(toks).shape == (2, 16, 65)

    sam = SAMOptimizer(mlp.parameters(), base_optimizer_cls=torch.optim.SGD, lr=0.01, momentum=0.9, rho=0.05)
    tgt = torch.randint(0, 10, (2,))
    loss = nn.functional.cross_entropy(mlp(img), tgt)
    loss.backward()
    sam.first_step(zero_grad=True)
    nn.functional.cross_entropy(mlp(img), tgt).backward()
    sam.second_step(zero_grad=True)


def test_outcrop_mapper_and_landscapes_and_stats() -> None:
    """Verify OutcropMapper 5x5 scan restores weights and returns valid strata/fault grids."""
    set_seed(3)
    mlp = DeepNarrowReLUMLP(in_dim=16, hidden_dim=24, bottleneck_dim=12, depth=4, num_classes=4)
    x = torch.randn(6, 16)
    y = torch.randint(0, 4, (6,))

    snaps = [flatten_params(mlp)]
    opt = torch.optim.SGD(mlp.parameters(), lr=0.05)
    for _ in range(3):
        opt.zero_grad()
        nn.functional.cross_entropy(mlp(x), y).backward()
        opt.step()
        snaps.append(flatten_params(mlp))

    center, e1, e2 = compute_trajectory_pca_basis(snaps)
    assert abs(float(torch.dot(e1, e2).item())) < 1e-5
    orig = flatten_params(mlp)

    mapper = OutcropMapper(mlp, nn.CrossEntropyLoss(), device=torch.device("cpu"))
    res = mapper.scan_2d(center, e1, e2, x, y, grid_size=5, span=0.5)
    assert len(res["loss_grid"]) == 5
    assert len(res["strata_grid"]) == 5
    assert len(res["fault_grid"]) == 5
    assert torch.allclose(flatten_params(mlp), orig, atol=1e-6)

    # All 4 synthetic landscapes evaluate cleanly
    for name, ls in get_all_landscapes().items():
        g = ls.eval_grid(grid_n=11)
        assert g["Z"].shape == (11, 11)
        assert not torch.isnan(torch.tensor(g["Z"])).any()

    # Paired significance fallback works cleanly
    st = paired_significance_test([0.91, 0.92, 0.90, 0.93, 0.915], [0.88, 0.89, 0.87, 0.885, 0.89])
    assert st["p_value_ttest"] is not None and st["p_value_ttest"] < 0.01
