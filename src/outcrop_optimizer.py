"""OUTCROP Optimizer (OUTCROP-SGD & OUTCROP-AdamW) and SAM baseline wrapper.

Implements:
1. Online sign-consistent orthonormal 2D geological cross-section U_t = [u1, u2].
2. Scale-invariant 3-point subspace curvature inversion (closed-form 3x3 normal equations
   + closed-form 2x2 Strike-Dip spectral decomposition).
3. Confidence-gated anisotropic Strike-Dip preconditioning.
4. Dimensionless Fault Index F_t and event-triggered Fault-Aware Trust-Region Step.
5. Full ablation flags (`use_strike_dip`, `use_fault_guard`, `event_triggered`,
   `random_subspace`) and machine-precision base equivalence when disabled.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


def _solve_3x3(mat: List[List[float]], rhs: List[float]) -> Optional[Tuple[float, float, float]]:
    """Exact analytical 3x3 linear solver (Cramer/Gaussian elimination in Python float64)."""
    a00, a01, a02 = mat[0]
    a10, a11, a12 = mat[1]
    a20, a21, a22 = mat[2]
    b0, b1, b2 = rhs

    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    if not math.isfinite(det) or abs(det) < 1e-18:
        return None

    x0 = (
        b0 * (a11 * a22 - a12 * a21)
        - a01 * (b1 * a22 - a12 * b2)
        + a02 * (b1 * a21 - a11 * b2)
    ) / det
    x1 = (
        a00 * (b1 * a22 - a12 * b2)
        - b0 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * b2 - b1 * a20)
    ) / det
    x2 = (
        a00 * (a11 * b2 - b1 * a21)
        - a01 * (a10 * b2 - b1 * a20)
        + b0 * (a10 * a21 - a11 * a20)
    ) / det

    if not (math.isfinite(x0) and math.isfinite(x1) and math.isfinite(x2)):
        return None
    return (x0, x1, x2)


def _basis_transform_3x3(q00: float, q01: float, q10: float, q11: float) -> List[List[float]]:
    """3x3 matrix T(Q) mapping symmetric 2x2 vector h=[h11,h12,h22] under H' = Q H Q^T."""
    return [
        [q00 * q00, 2.0 * q00 * q01, q01 * q01],
        [q00 * q10, q00 * q11 + q01 * q10, q01 * q11],
        [q10 * q10, 2.0 * q10 * q11, q11 * q11],
    ]


def _rotate_normal_equations(
    G: List[List[float]],
    b: List[float],
    q00: float,
    q01: float,
    q10: float,
    q11: float,
) -> Tuple[List[List[float]], List[float]]:
    """Transform accumulated 3x3 normal equations from U_{t-1} into U_t via Q = U_t^T U_{t-1}.

    Since H_old = Q^T H_new Q, h_old = M h_new where M = T(Q^T), giving:
        G_new = M^T G_old M,   b_new = M^T b_old.
    """
    # M = T(Q^T) uses transpose entries (q00, q10, q01, q11)
    M = _basis_transform_3x3(q00, q10, q01, q11)
    # b_new = M^T b
    b_new = [
        M[0][j] * b[0] + M[1][j] * b[1] + M[2][j] * b[2]
        for j in range(3)
    ]
    # tmp = G M
    tmp = [
        [G[i][0] * M[0][j] + G[i][1] * M[1][j] + G[i][2] * M[2][j] for j in range(3)]
        for i in range(3)
    ]
    # G_new = M^T tmp
    G_new = [
        [M[0][i] * tmp[0][j] + M[1][i] * tmp[1][j] + M[2][i] * tmp[2][j] for j in range(3)]
        for i in range(3)
    ]
    return G_new, b_new


def _eig_2x2_symmetric(
    h11: float, h12: float, h22: float
) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
    """Closed-form eigendecomposition of symmetric 2x2 matrix [[h11, h12], [h12, h22]].

    Returns (lambda_dip, lambda_strike, e_dip, e_strike) with lambda_dip >= lambda_strike.
    """
    half_trace = 0.5 * (h11 + h22)
    half_diff = 0.5 * (h11 - h22)
    disc = math.hypot(half_diff, h12)
    lam_dip = half_trace + disc
    lam_strike = half_trace - disc
    if disc < 1e-15:
        return lam_dip, lam_strike, (1.0, 0.0), (0.0, 1.0)
    theta = 0.5 * math.atan2(2.0 * h12, h11 - h22)
    c = math.cos(theta)
    s = math.sin(theta)
    return lam_dip, lam_strike, (c, s), (-s, c)


class OUTCROPOptimizer(Optimizer):
    """Outcrop-Guided Subspace Optimizer supporting SGD and AdamW base engines.

    Memory overhead: O(r * d) with r = 2 (specifically 3 parameter-sized auxiliary
    buffers: `g_prev`, `s_prev`, `u2_state`, plus O(1) scalar state).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        base_optimizer: str = "adamw",
        momentum: float = 0.9,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        # OUTCROP subspace & Strike-Dip parameters
        beta_u: float = 0.5,
        beta_h: float = 0.7,
        beta_r: float = 0.6,
        beta_f: float = 0.8,
        mu_h: float = 1e-3,
        rho_max: float = 5.0,
        gamma_dip: float = 0.75,
        gamma_strike: float = 0.6,
        alpha_dip_min: float = 0.2,
        alpha_strike_max: float = 3.0,
        # Fault-Aware Trust Region parameters
        tau_fault: float = 1.25,
        lambda_fault: float = 1.5,
        gamma_fault_min: float = 0.1,
        trust_region_mult: float = 1.25,
        w_ang: float = 0.85,
        w_norm: float = 1.4,
        w_strata: float = 0.5,
        warmup_steps: int = 2,
        # Ablation toggles
        use_strike_dip: bool = True,
        use_fault_guard: bool = True,
        event_triggered: bool = True,
        random_subspace: bool = False,
        subspace_seed: int = 42,
        max_history: int = 2000,
    ) -> None:
        base_opt = base_optimizer.lower()
        if base_opt not in ("sgd", "adamw"):
            raise ValueError(f"Unsupported base_optimizer='{base_optimizer}'. Choose 'sgd' or 'adamw'.")
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

        self.base_optimizer = base_opt
        self.beta_u = float(beta_u)
        self.beta_h = float(beta_h)
        self.beta_r = float(beta_r)
        self.beta_f = float(beta_f)
        self.mu_h = float(mu_h)
        self.rho_max = float(rho_max)
        self.gamma_dip = float(gamma_dip)
        self.gamma_strike = float(gamma_strike)
        self.alpha_dip_min = float(alpha_dip_min)
        self.alpha_strike_max = float(alpha_strike_max)

        self.tau_fault = float(tau_fault)
        self.lambda_fault = float(lambda_fault)
        self.gamma_fault_min = float(gamma_fault_min)
        self.trust_region_mult = float(trust_region_mult)
        self.w_ang = float(w_ang)
        self.w_norm = float(w_norm)
        self.w_strata = float(w_strata)
        self.warmup_steps = int(warmup_steps)

        self.use_strike_dip = bool(use_strike_dip)
        self.use_fault_guard = bool(use_fault_guard)
        self.event_triggered = bool(event_triggered)
        self.random_subspace = bool(random_subspace)
        self.subspace_seed = int(subspace_seed)
        self.max_history = int(max_history)

        # Global O(1) subspace & fault state (float64 scalars)
        self._global_step: int = 0
        self._G: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(3)]
        self._b: List[float] = [0.0, 0.0, 0.0]
        self._h_est: Tuple[float, float, float] = (1.0, 0.0, 1.0)
        self._ema_rayleigh: float = 1.0
        self._has_rayleigh: bool = False
        self._ema_r2: float = 0.0
        self._ema_gnorm: float = 0.0
        self._ema_step_norm: float = 0.0
        self._ema_fault: float = 0.0
        self._prev_fault_triggered: bool = False
        self._prev_loss: Optional[float] = None
        self._ema_loss_delta: float = 0.0
        self._has_subspace: bool = False
        self._last_basis_orthogonality: float = 0.0
        self._last_u1_norm: float = 0.0
        self._last_u2_norm: float = 0.0
        self._last_e_dip: Tuple[float, float] = (1.0, 0.0)
        self._last_e_strike: Tuple[float, float] = (0.0, 1.0)
        self._last_lambdas: Tuple[float, float] = (1.0, 1.0)
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(self.subspace_seed)

        # Telemetry accumulators
        self._fault_trigger_count: int = 0
        self._extra_closure_evals: int = 0
        self._nan_skipped_steps: int = 0
        self._sum_alpha_dip: float = 0.0
        self._sum_alpha_strike: float = 0.0
        self._sum_ratio: float = 0.0
        self._sum_rho: float = 0.0
        self._sum_r2: float = 0.0
        self._fault_history: List[float] = []
        self._ema_fault_history: List[float] = []
        self._ratio_history: List[float] = []

    def _iter_active_params(self) -> List[Tuple[Dict[str, Any], torch.nn.Parameter, torch.Tensor]]:
        active: List[Tuple[Dict[str, Any], torch.nn.Parameter, torch.Tensor]] = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    active.append((group, p, p.grad))
        return active

    def _record_history(self, fault_val: float, ema_fault: float, ratio: float) -> None:
        if len(self._fault_history) < self.max_history:
            self._fault_history.append(float(fault_val))
            self._ema_fault_history.append(float(ema_fault))
            self._ratio_history.append(float(ratio))

    def get_basis_stats(self) -> Dict[str, float]:
        """Return latest subspace orthonormality diagnostics."""
        return {
            "has_subspace": float(self._has_subspace),
            "u1_norm": self._last_u1_norm,
            "u2_norm": self._last_u2_norm,
            "u1_dot_u2": self._last_basis_orthogonality,
            "lambda_dip": self._last_lambdas[0],
            "lambda_strike": self._last_lambdas[1],
        }

    def get_telemetry(self) -> Dict[str, Any]:
        """Return JSON-serializable telemetry metrics accumulated during optimization."""
        steps = max(1, self._global_step)
        return {
            "base_optimizer": self.base_optimizer,
            "total_steps": self._global_step,
            "fault_trigger_count": self._fault_trigger_count,
            "fault_trigger_rate": self._fault_trigger_count / float(steps),
            "extra_closure_evals": self._extra_closure_evals,
            "nan_skipped_steps": self._nan_skipped_steps,
            "mean_alpha_dip": self._sum_alpha_dip / float(steps),
            "mean_alpha_strike": self._sum_alpha_strike / float(steps),
            "mean_strike_to_dip_ratio": self._sum_ratio / float(steps),
            "mean_anisotropy_rho": self._sum_rho / float(steps),
            "mean_confidence_r2": self._sum_r2 / float(steps),
            "final_ema_fault_index": self._ema_fault,
            "fault_index_history": list(self._fault_history),
            "ema_fault_index_history": list(self._ema_fault_history),
            "strike_dip_ratio_history": list(self._ratio_history),
        }

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], torch.Tensor]] = None,
        loss: Optional[float] = None,
        strata_flip_rate: float = 0.0,
    ) -> Optional[torch.Tensor]:
        """Perform one OUTCROP optimization step."""
        loss_tensor: Optional[torch.Tensor] = None
        if closure is not None:
            with torch.enable_grad():
                loss_tensor = closure()
            if loss is None and loss_tensor is not None:
                loss = float(loss_tensor.detach().item())

        active = self._iter_active_params()
        if not active:
            return loss_tensor

        # 0. Strict NaN/Inf safety check on incoming gradients
        for _, _, g in active:
            if not torch.isfinite(g).all():
                self._nan_skipped_steps += 1
                return loss_tensor

        self._global_step += 1
        outcrop_active = self.use_strike_dip or self.use_fault_guard

        # Fast path: exact machine-precision equivalence when both OUTCROP modules are disabled
        if not outcrop_active:
            for group, p, g in active:
                state = self.state[p]
                if self.base_optimizer == "sgd":
                    d_p = g
                    wd = group["weight_decay"]
                    if wd != 0.0:
                        d_p = d_p.add(p, alpha=wd)
                    mom = group["momentum"]
                    if mom != 0.0:
                        buf = state.get("momentum_buffer")
                        if buf is None:
                            buf = d_p.clone().detach()
                            state["momentum_buffer"] = buf
                        else:
                            buf.mul_(mom).add_(d_p)
                        d_p = buf
                    p.add_(d_p, alpha=-group["lr"])
                else:
                    beta1, beta2 = group["betas"]
                    eps = group["eps"]
                    lr = group["lr"]
                    wd = group["weight_decay"]
                    if "exp_avg" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    p.addcdiv_(exp_avg, denom, value=-step_size)

            self._sum_alpha_dip += 1.0
            self._sum_alpha_strike += 1.0
            self._sum_ratio += 1.0
            self._sum_rho += 1.0
            self._record_history(0.0, 0.0, 1.0)
            return loss_tensor

        # ------------------------------------------------------------------
        # 1. Compute raw gradient norms & Fault Index F_t BEFORE momentum update
        #    (prevents cliff gradient spikes from poisoning momentum / exp_avg)
        # ------------------------------------------------------------------
        dev = active[0][1].device
        g_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)
        gprev_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)
        g_dot_gprev_t = torch.zeros((), device=dev, dtype=torch.float64)

        has_prev_grad = True
        for _, p, g in active:
            state = self.state[p]
            if "g_prev" not in state:
                has_prev_grad = False
                state["g_prev"] = torch.zeros_like(p)
                state["s_prev"] = torch.zeros_like(p)
                state["u1_state"] = torch.zeros_like(p)
                state["u2_state"] = torch.zeros_like(p)
            g_f = g.detach()
            g_norm_sq_t = g_norm_sq_t + torch.sum(g_f.double() * g_f.double())
            if has_prev_grad:
                gp = state["g_prev"]
                gprev_norm_sq_t = gprev_norm_sq_t + torch.sum(gp.double() * gp.double())
                g_dot_gprev_t = g_dot_gprev_t + torch.sum(g_f.double() * gp.double())

        s1_vals = torch.stack([g_norm_sq_t, gprev_norm_sq_t, g_dot_gprev_t]).tolist()
        g_norm = math.sqrt(max(0.0, s1_vals[0]))
        gprev_norm = math.sqrt(max(0.0, s1_vals[1]))
        g_dot_gprev = float(s1_vals[2])
        eps_safe = 1e-12

        phi_t = 0.0
        zeta_t = 0.0
        psi_t = max(0.0, float(strata_flip_rate))

        if has_prev_grad and g_norm > eps_safe and gprev_norm > eps_safe:
            cos_g = max(-1.0, min(1.0, g_dot_gprev / (g_norm * gprev_norm + eps_safe)))
            phi_t = 1.0 - cos_g

        if self._global_step > 1 and self._ema_gnorm > eps_safe:
            zeta_t = max(0.0, (g_norm / (self._ema_gnorm + eps_safe)) - 1.0)

        if loss is not None and math.isfinite(loss):
            if self._prev_loss is not None:
                loss_diff = loss - self._prev_loss
                if self._ema_loss_delta > eps_safe and loss_diff > 0.0:
                    psi_t += max(0.0, (loss_diff / (self._ema_loss_delta + eps_safe)) - 1.0)
                abs_ld = abs(loss_diff)
                if self._ema_loss_delta == 0.0:
                    self._ema_loss_delta = abs_ld
                else:
                    self._ema_loss_delta = self.beta_f * self._ema_loss_delta + (1.0 - self.beta_f) * abs_ld
            self._prev_loss = float(loss)

        fault_index = (
            self.w_ang * phi_t
            + self.w_norm * math.log1p(zeta_t)
            + self.w_strata * math.log1p(psi_t)
        )
        if self._global_step == 1:
            self._ema_fault = fault_index
        else:
            self._ema_fault = self.beta_f * self._ema_fault + (1.0 - self.beta_f) * fault_index

        effective_fault = max(fault_index, self._ema_fault)
        fault_triggered = (
            self.use_fault_guard
            and self._global_step > self.warmup_steps
            and effective_fault > self.tau_fault
        )
        gamma_fault = 1.0
        grad_gate = 1.0
        if fault_triggered:
            self._fault_trigger_count += 1
            excess = max(0.0, effective_fault - self.tau_fault)
            gamma_fault = max(self.gamma_fault_min, 1.0 / (1.0 + self.lambda_fault * excess))
            # Prevent cliff gradient spikes from poisoning momentum / Adam first moment
            if self._ema_gnorm > eps_safe and g_norm > self._ema_gnorm:
                grad_gate = min(1.0, (self._ema_gnorm * self.trust_region_mult) / (g_norm + eps_safe))
            grad_gate = min(grad_gate, gamma_fault)

        # ------------------------------------------------------------------
        # 2. Compute base step directions (with fault-gated gradient if triggered)
        # ------------------------------------------------------------------
        m_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)
        base_dirs: List[torch.Tensor] = []
        trend_vecs: List[torch.Tensor] = []

        for group, p, g in active:
            state = self.state[p]
            g_f = g.detach() if grad_gate == 1.0 else (g.detach() * grad_gate)

            if self.base_optimizer == "sgd":
                d_p = g_f
                wd = group["weight_decay"]
                if wd != 0.0:
                    d_p = d_p.add(p, alpha=wd)
                mom = group["momentum"]
                if mom != 0.0:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = d_p.clone().detach()
                        state["momentum_buffer"] = buf
                    else:
                        # Damp stale pre-fault momentum on acute fault reversal
                        mom_eff = mom * (gamma_fault if (fault_triggered and phi_t > 1.2) else 1.0)
                        buf.mul_(mom_eff).add_(d_p)
                    step_dir = buf.clone()
                    trend = buf
                else:
                    tbuf = state.get("trend_buffer")
                    if tbuf is None:
                        tbuf = g_f.clone().detach()
                        state["trend_buffer"] = tbuf
                    else:
                        tbuf.mul_(0.85).add_(g_f, alpha=0.15)
                    step_dir = d_p.clone()
                    trend = tbuf
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                if "exp_avg" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                bc1 = 1.0 - beta1 ** state["step"]
                bc2 = 1.0 - beta2 ** state["step"]
                denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                step_dir = (exp_avg / bc1) / denom
                trend = exp_avg

            m_norm_sq_t = m_norm_sq_t + torch.sum(trend.double() * trend.double())
            base_dirs.append(step_dir)
            trend_vecs.append(trend)

        m_norm = math.sqrt(max(0.0, float(m_norm_sq_t.item())))

        # ------------------------------------------------------------------
        # 3. Construct Orthonormal 2D Subspace U_t = [u1, u2]
        # ------------------------------------------------------------------
        u1_list: List[torch.Tensor] = []
        u2_list: List[torch.Tensor] = []
        subspace_valid = False
        frame_q = (1.0, 0.0, 0.0, 1.0)  # Q = U_t^T U_{t-1}
        plane_overlap = 1.0
        had_prev_subspace = self._has_subspace

        if self.use_strike_dip and m_norm > eps_safe and g_norm > eps_safe:
            if self.random_subspace:
                # Seeded random orthonormal 2D subspace ablation
                raw1: List[torch.Tensor] = []
                raw2: List[torch.Tensor] = []
                n1_sq = torch.zeros((), device=dev, dtype=torch.float64)
                for _, p, _ in active:
                    r1 = torch.randn(p.shape, generator=self._rng, dtype=torch.float32).to(
                        device=p.device, dtype=p.dtype
                    )
                    r2 = torch.randn(p.shape, generator=self._rng, dtype=torch.float32).to(
                        device=p.device, dtype=p.dtype
                    )
                    raw1.append(r1)
                    raw2.append(r2)
                    n1_sq = n1_sq + torch.sum(r1.double() * r1.double())
                n1 = math.sqrt(max(eps_safe, float(n1_sq.item())))
                u1_list = [r / n1 for r in raw1]

                dot12_t = torch.zeros((), device=dev, dtype=torch.float64)
                for u1, r2 in zip(u1_list, raw2):
                    dot12_t = dot12_t + torch.sum(u1.double() * r2.double())
                dot12 = float(dot12_t.item())

                n2_sq = torch.zeros((), device=dev, dtype=torch.float64)
                orth2: List[torch.Tensor] = []
                for u1, r2 in zip(u1_list, raw2):
                    o2 = r2 - dot12 * u1
                    orth2.append(o2)
                    n2_sq = n2_sq + torch.sum(o2.double() * o2.double())
                n2 = math.sqrt(max(0.0, float(n2_sq.item())))
                if n2 > 1e-10:
                    u2_list = [o / n2 for o in orth2]
                    subspace_valid = True
                    plane_overlap = 0.0  # Independent random plane each step
            else:
                inv_m = 1.0 / (m_norm + eps_safe)
                u1_list = [t * inv_m for t in trend_vecs]

                # Compute g^T u1 in one pass
                g_dot_u1_t = torch.zeros((), device=dev, dtype=torch.float64)
                for (_, _, g), u1 in zip(active, u1_list):
                    g_dot_u1_t = g_dot_u1_t + torch.sum(g.double() * u1.double())
                g_dot_u1 = float(g_dot_u1_t.item())

                # Residual r = g - (g^T u1) u1, plus alignment with previous u2_state
                r_list: List[torch.Tensor] = []
                r_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)
                r_dot_u2p_t = torch.zeros((), device=dev, dtype=torch.float64)
                u2p_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)

                for (_, p, g), u1 in zip(active, u1_list):
                    r = g.detach() - g_dot_u1 * u1
                    r_list.append(r)
                    u2p = self.state[p]["u2_state"]
                    r_norm_sq_t = r_norm_sq_t + torch.sum(r.double() * r.double())
                    r_dot_u2p_t = r_dot_u2p_t + torch.sum(r.double() * u2p.double())
                    u2p_norm_sq_t = u2p_norm_sq_t + torch.sum(u2p.double() * u2p.double())

                r_vals = torch.stack([r_norm_sq_t, r_dot_u2p_t, u2p_norm_sq_t]).tolist()
                r_norm = math.sqrt(max(0.0, r_vals[0]))
                r_dot_u2p = float(r_vals[1])
                u2p_norm = math.sqrt(max(0.0, r_vals[2]))

                # Build smoothed, sign-consistent, re-orthogonalized u2
                w_list: List[torch.Tensor] = []
                w_dot_u1_t = torch.zeros((), device=dev, dtype=torch.float64)
                has_u2p = had_prev_subspace and u2p_norm > 0.5

                if r_norm > 1e-10:
                    sign = -1.0 if (has_u2p and r_dot_u2p < 0.0) else 1.0
                    inv_r = sign / (r_norm + eps_safe)
                    for (_, p, _), r, u1 in zip(active, r_list, u1_list):
                        if has_u2p:
                            w = self.beta_u * self.state[p]["u2_state"] + (1.0 - self.beta_u) * (r * inv_r)
                        else:
                            w = r * inv_r
                        w_list.append(w)
                        w_dot_u1_t = w_dot_u1_t + torch.sum(w.double() * u1.double())
                elif has_u2p:
                    for (_, p, _), u1 in zip(active, u1_list):
                        w = self.state[p]["u2_state"].clone()
                        w_list.append(w)
                        w_dot_u1_t = w_dot_u1_t + torch.sum(w.double() * u1.double())

                if w_list:
                    w_dot_u1 = float(w_dot_u1_t.item())
                    wt_list: List[torch.Tensor] = []
                    wt_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)
                    for w, u1 in zip(w_list, u1_list):
                        wt = w - w_dot_u1 * u1
                        wt_list.append(wt)
                        wt_norm_sq_t = wt_norm_sq_t + torch.sum(wt.double() * wt.double())
                    wt_norm = math.sqrt(max(0.0, float(wt_norm_sq_t.item())))

                    if wt_norm > 1e-10:
                        inv_wt = 1.0 / (wt_norm + eps_safe)
                        u2_list = [wt * inv_wt for wt in wt_list]
                        subspace_valid = True

                        # Compute exact 2x2 basis transition Q = U_t^T U_{t-1} and diagnostics in one pass
                        q00_t = torch.zeros((), device=dev, dtype=torch.float64)
                        q01_t = torch.zeros((), device=dev, dtype=torch.float64)
                        q10_t = torch.zeros((), device=dev, dtype=torch.float64)
                        q11_t = torch.zeros((), device=dev, dtype=torch.float64)
                        orth_t = torch.zeros((), device=dev, dtype=torch.float64)
                        u1n_t = torch.zeros((), device=dev, dtype=torch.float64)
                        u2n_t = torch.zeros((), device=dev, dtype=torch.float64)

                        for (_, p, _), u1, u2 in zip(active, u1_list, u2_list):
                            u1d = u1.double()
                            u2d = u2.double()
                            if has_u2p:
                                pu1 = self.state[p]["u1_state"].double()
                                pu2 = self.state[p]["u2_state"].double()
                                q00_t = q00_t + torch.sum(u1d * pu1)
                                q01_t = q01_t + torch.sum(u1d * pu2)
                                q10_t = q10_t + torch.sum(u2d * pu1)
                                q11_t = q11_t + torch.sum(u2d * pu2)
                            orth_t = orth_t + torch.sum(u1d * u2d)
                            u1n_t = u1n_t + torch.sum(u1d * u1d)
                            u2n_t = u2n_t + torch.sum(u2d * u2d)
                            self.state[p]["u1_state"].copy_(u1)
                            self.state[p]["u2_state"].copy_(u2)

                        diag_vals = torch.stack(
                            [q00_t, q01_t, q10_t, q11_t, orth_t, u1n_t, u2n_t]
                        ).tolist()
                        if has_u2p:
                            q00, q01, q10, q11 = [float(v) for v in diag_vals[:4]]
                            frame_q = (q00, q01, q10, q11)
                            plane_overlap = max(
                                0.0, min(1.0, 0.5 * (q00 * q00 + q01 * q01 + q10 * q10 + q11 * q11))
                            )
                        self._last_basis_orthogonality = abs(float(diag_vals[4]))
                        self._last_u1_norm = math.sqrt(max(0.0, float(diag_vals[5])))
                        self._last_u2_norm = math.sqrt(max(0.0, float(diag_vals[6])))
                        self._has_subspace = True

        # ------------------------------------------------------------------
        # 4. 3-Point Subspace Curvature Inversion & Strike-Dip Decomposition
        # ------------------------------------------------------------------
        alpha_dip = 1.0
        alpha_strike = 1.0
        rho_t = 1.0
        e_dip = (1.0, 0.0)
        e_strike = (0.0, 1.0)
        strike_dip_ready = False

        # Unconformity reset: do not fit smooth quadratic strata across a fault discontinuity
        if fault_triggered or self._prev_fault_triggered:
            self._ema_r2 *= 0.25

        if (
            self.use_strike_dip
            and subspace_valid
            and has_prev_grad
            and self._global_step >= 2
            and not fault_triggered
            and not self._prev_fault_triggered
        ):
            # Project s_t = s_prev and y_t = g_t - g_prev onto U_t = [u1, u2]
            s1_t = torch.zeros((), device=dev, dtype=torch.float64)
            s2_t = torch.zeros((), device=dev, dtype=torch.float64)
            y1_t = torch.zeros((), device=dev, dtype=torch.float64)
            y2_t = torch.zeros((), device=dev, dtype=torch.float64)
            p_u1_t = torch.zeros((), device=dev, dtype=torch.float64)
            p_u2_t = torch.zeros((), device=dev, dtype=torch.float64)
            m_u1_t = torch.zeros((), device=dev, dtype=torch.float64)
            m_u2_t = torch.zeros((), device=dev, dtype=torch.float64)

            for (_, p, g), u1, u2, p_dir, tr in zip(active, u1_list, u2_list, base_dirs, trend_vecs):
                sp = self.state[p]["s_prev"].double()
                yt = (g.detach() - self.state[p]["g_prev"]).double()
                u1d = u1.double()
                u2d = u2.double()
                pd = p_dir.double()
                td = tr.double()
                s1_t = s1_t + torch.sum(u1d * sp)
                s2_t = s2_t + torch.sum(u2d * sp)
                y1_t = y1_t + torch.sum(u1d * yt)
                y2_t = y2_t + torch.sum(u2d * yt)
                p_u1_t = p_u1_t + torch.sum(u1d * pd)
                p_u2_t = p_u2_t + torch.sum(u2d * pd)
                m_u1_t = m_u1_t + torch.sum(u1d * td)
                m_u2_t = m_u2_t + torch.sum(u2d * td)

            proj = torch.stack([s1_t, s2_t, y1_t, y2_t, p_u1_t, p_u2_t, m_u1_t, m_u2_t]).tolist()
            ts1, ts2, ty1, ty2, p_u1, p_u2, m_u1, m_u2 = [float(v) for v in proj]
            s_sq = ts1 * ts1 + ts2 * ts2
            y_sq = ty1 * ty1 + ty2 * ty2

            if s_sq > 1e-24 and math.isfinite(s_sq) and math.isfinite(y_sq):
                # Scalar Rayleigh curvature prior
                rayleigh = (ts1 * ty1 + ts2 * ty2) / (s_sq + 1e-24)
                rayleigh_clamped = max(-1e6, min(1e6, rayleigh))
                if not self._has_rayleigh:
                    self._ema_rayleigh = rayleigh_clamped
                    self._has_rayleigh = True
                else:
                    self._ema_rayleigh = (
                        self.beta_h * self._ema_rayleigh + (1.0 - self.beta_h) * rayleigh_clamped
                    )

                # Scale-invariant 3x3 normal equations: A = [[ts1, ts2, 0], [0, ts1, ts2]]
                inv_ssq = 1.0 / (s_sq + 1e-24)
                ata = [
                    [ts1 * ts1 * inv_ssq, ts1 * ts2 * inv_ssq, 0.0],
                    [ts1 * ts2 * inv_ssq, (ts1 * ts1 + ts2 * ts2) * inv_ssq, ts1 * ts2 * inv_ssq],
                    [0.0, ts1 * ts2 * inv_ssq, ts2 * ts2 * inv_ssq],
                ]
                aty = [
                    ts1 * ty1 * inv_ssq,
                    (ts2 * ty1 + ts1 * ty2) * inv_ssq,
                    ts2 * ty2 * inv_ssq,
                ]

                # Rotate accumulated 3x3 normal equations from U_{t-1} into U_t via Q = U_t^T U_{t-1}
                if had_prev_subspace and not self.random_subspace:
                    G_prev, b_prev = _rotate_normal_equations(self._G, self._b, *frame_q)
                else:
                    G_prev, b_prev = self._G, self._b

                eff_beta_h = self.beta_h * plane_overlap
                w_new = 1.0 - eff_beta_h
                for i in range(3):
                    self._b[i] = eff_beta_h * b_prev[i] + w_new * aty[i]
                    for j in range(3):
                        self._G[i][j] = eff_beta_h * G_prev[i][j] + w_new * ata[i][j]

                # Solve regularized (G + mu_h * I) h = b + mu_h * [rayleigh, 0, rayleigh]
                reg_mat = [
                    [self._G[i][j] + (self.mu_h if i == j else 0.0) for j in range(3)]
                    for i in range(3)
                ]
                iso_prior = max(1e-4, self._ema_rayleigh)
                reg_rhs = [
                    self._b[0] + self.mu_h * iso_prior,
                    self._b[1],
                    self._b[2] + self.mu_h * iso_prior,
                ]
                sol = _solve_3x3(reg_mat, reg_rhs)
                if sol is not None:
                    self._h_est = sol

                h11, h12, h22 = self._h_est
                lam_dip, lam_strike, e_dip, e_strike = _eig_2x2_symmetric(h11, h12, h22)
                self._last_e_dip = e_dip
                self._last_e_strike = e_strike
                self._last_lambdas = (lam_dip, lam_strike)

                # Instantaneous secant fit confidence R^2
                pred_y1 = h11 * ts1 + h12 * ts2
                pred_y2 = h12 * ts1 + h22 * ts2
                err_sq = (pred_y1 - ty1) ** 2 + (pred_y2 - ty2) ** 2
                r2_inst = max(0.0, min(1.0, 1.0 - err_sq / (y_sq + 1e-24)))
                self._ema_r2 = self.beta_r * self._ema_r2 + (1.0 - self.beta_r) * r2_inst

                # Anisotropy ratio rho_t
                curv_eps = 1e-6
                if lam_dip > curv_eps:
                    if lam_strike > curv_eps:
                        rho_raw = math.sqrt(lam_dip / lam_strike)
                        rho_t = max(1.0, min(self.rho_max, rho_raw))
                    else:
                        # Anticline saddle (negative or flat strike curvature)
                        rho_t = self.rho_max
                else:
                    rho_t = 1.0

                # Projections of base step p_t and trend m_t onto Dip and Strike
                p_dip_c = p_u1 * e_dip[0] + p_u2 * e_dip[1]
                p_strike_c = p_u1 * e_strike[0] + p_u2 * e_strike[1]
                m_strike_c = m_u1 * e_strike[0] + m_u2 * e_strike[1]

                coh_t = max(
                    0.0,
                    min(1.0, (p_strike_c * m_strike_c) / (abs(p_strike_c) * abs(m_strike_c) + eps_safe)),
                )

                target_dip = max(self.alpha_dip_min, rho_t ** (-self.gamma_dip))
                target_strike = min(self.alpha_strike_max, rho_t ** self.gamma_strike)
                alpha_dip = 1.0 - self._ema_r2 * (1.0 - target_dip)
                # Suppress strike boost during active fault events to avoid cliff acceleration
                alpha_strike = (
                    1.0
                    if fault_triggered
                    else (1.0 + self._ema_r2 * coh_t * (target_strike - 1.0))
                )
                strike_dip_ready = True

        # ------------------------------------------------------------------
        # 5. Fault Damping, Trust-Region Cap & Optional Event-Triggered Probe
        # ------------------------------------------------------------------
        # Construct candidate parameter updates delta_p = -lr * gamma_fault * p_SD
        deltas: List[torch.Tensor] = []
        delta_norm_sq_t = torch.zeros((), device=dev, dtype=torch.float64)

        if strike_dip_ready:
            # Delta coefficients in U_t basis:
            # p_SD = p_t + (alpha_dip - 1) p_dip_c d_hat + (alpha_strike - 1) p_strike_c k_hat
            c_dip = (alpha_dip - 1.0) * p_dip_c
            c_strike = (alpha_strike - 1.0) * p_strike_c
            coef_u1 = c_dip * e_dip[0] + c_strike * e_strike[0]
            coef_u2 = c_dip * e_dip[1] + c_strike * e_strike[1]

            for (group, p, _), p_dir, u1, u2 in zip(active, base_dirs, u1_list, u2_list):
                p_sd = p_dir + coef_u1 * u1 + coef_u2 * u2
                dp = p_sd * (-group["lr"] * gamma_fault)
                deltas.append(dp)
                delta_norm_sq_t = delta_norm_sq_t + torch.sum(dp.double() * dp.double())
        else:
            for (group, p, _), p_dir in zip(active, base_dirs):
                dp = p_dir * (-group["lr"] * gamma_fault)
                deltas.append(dp)
                delta_norm_sq_t = delta_norm_sq_t + torch.sum(dp.double() * dp.double())

        delta_norm = math.sqrt(max(0.0, float(delta_norm_sq_t.item())))

        # Trust-region radius cap when fault is triggered
        tr_scale = 1.0
        if fault_triggered and self._ema_step_norm > eps_safe:
            max_allowed = self.trust_region_mult * self._ema_step_norm
            if delta_norm > max_allowed:
                tr_scale = max_allowed / (delta_norm + eps_safe)
                delta_norm = max_allowed

        # Acute reversal momentum damping on dip axis (prevents pre-cliff momentum catapult)
        if fault_triggered and phi_t > 1.2 and self.base_optimizer == "sgd" and strike_dip_ready:
            d_damp = 1.0 - gamma_fault
            m_dip_c = m_u1 * e_dip[0] + m_u2 * e_dip[1]
            mc1 = d_damp * m_dip_c * e_dip[0]
            mc2 = d_damp * m_dip_c * e_dip[1]
            for (_, p, _), u1, u2 in zip(active, u1_list, u2_list):
                mb = self.state[p].get("momentum_buffer")
                if mb is not None:
                    mb.sub_(mc1 * u1 + mc2 * u2)

        # Apply decoupled weight decay (for AdamW) + final parameter update & save s_prev, g_prev
        applied_deltas: List[torch.Tensor] = []
        for (group, p, g), dp in zip(active, deltas):
            if self.base_optimizer == "adamw" and group["weight_decay"] != 0.0:
                p.mul_(1.0 - group["lr"] * group["weight_decay"])
            dp_final = dp * tr_scale if tr_scale != 1.0 else dp
            p.add_(dp_final)
            applied_deltas.append(dp_final)

        # Optional closure safety probe:
        # - event_triggered=True: probes ONLY when fault_triggered and closure is given
        # - event_triggered=False: probes EVERY step when closure is given (ablation)
        should_probe = closure is not None and (
            (not self.event_triggered) or fault_triggered
        )
        if should_probe and loss is not None and math.isfinite(loss):
            self._extra_closure_evals += 1
            with torch.enable_grad():
                probe_loss_t = closure()
            probe_loss = float(probe_loss_t.detach().item())
            if (not math.isfinite(probe_loss)) or (probe_loss > loss * 1.15 + 1e-6):
                # Half-step backtrack to prevent cliff overshoot
                for (_, p, _), dp_final in zip(active, applied_deltas):
                    p.add_(dp_final, alpha=-0.5)
                    dp_final.mul_(0.5)
                delta_norm *= 0.5

        # Update persistent state buffers (s_prev, g_prev) and fault memory
        self._prev_fault_triggered = bool(fault_triggered)
        for (_, p, g), dp_final in zip(active, applied_deltas):
            self.state[p]["s_prev"].copy_(dp_final)
            self.state[p]["g_prev"].copy_(g.detach())

        # Update lagged EMA gradient norm and step norm trackers
        if self._global_step == 1:
            self._ema_gnorm = g_norm
            self._ema_step_norm = delta_norm
        else:
            # Update EMA gently on fault steps so a single giant spike doesn't inflate baseline
            eff_bf = 0.95 if fault_triggered else self.beta_f
            self._ema_gnorm = eff_bf * self._ema_gnorm + (1.0 - eff_bf) * g_norm
            self._ema_step_norm = eff_bf * self._ema_step_norm + (1.0 - eff_bf) * delta_norm

        # Accumulate telemetry
        ratio = alpha_strike / max(eps_safe, alpha_dip)
        self._sum_alpha_dip += alpha_dip
        self._sum_alpha_strike += alpha_strike
        self._sum_ratio += ratio
        self._sum_rho += rho_t
        self._sum_r2 += self._ema_r2
        self._record_history(fault_index, self._ema_fault, ratio)

        return loss_tensor


class SAMOptimizer(Optimizer):
    """Sharpness-Aware Minimization (Foret et al., 2021) baseline wrapper around SGD/AdamW."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer_cls: type = torch.optim.SGD,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs: Any,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"Invalid rho: {rho}")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if "old_p" in self.state[p]:
                    p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self) -> torch.Tensor:
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0, device=shared_device)
        return torch.norm(torch.stack(norms), p=2)

    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        if closure is None:
            raise RuntimeError("SAMOptimizer.step() requires a closure or explicit first_step/second_step calls.")
        loss = closure()
        self.first_step(zero_grad=True)
        with torch.enable_grad():
            closure()
        self.second_step(zero_grad=True)
        return loss
