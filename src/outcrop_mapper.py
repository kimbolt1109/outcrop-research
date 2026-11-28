"""2D Geological Outcrop Loss Landscape Scanner (Contours x ReLU Strata x Fault Zones).

Evaluates a 2D parameter cross-section theta(a, b) = theta_0 + a * e1 + b * e2 using a
memory-bounded 2-row streaming neighbor comparator so even 11M-param ResNet-18 scans at
41x41 resolution stay below ~25 MB auxiliary RAM.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def flatten_params(model: nn.Module) -> torch.Tensor:
    """Return detached 1D FP32 parameter vector on CPU."""
    return torch.cat([p.detach().float().cpu().reshape(-1) for p in model.parameters()])


def unflatten_into_model(model: nn.Module, flat: torch.Tensor) -> None:
    """Copy a 1D parameter vector into a model in-place without tracking gradients."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype))
            offset += n


def compute_trajectory_pca_basis(
    snapshots: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (center, e1, e2) orthonormal 2D trajectory PCA basis from flattened checkpoints."""
    if len(snapshots) < 2:
        raise ValueError("Need at least 2 parameter snapshots to compute trajectory basis.")
    mat = torch.stack([s.detach().float().cpu() for s in snapshots], dim=0)  # (T, d)
    center = mat[-1].clone()
    centered = mat - mat.mean(dim=0, keepdim=True)

    # Dual Gram matrix (T x T) avoids O(d^2) SVD when d >> T
    gram = centered @ centered.T  # (T, T)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    order = torch.argsort(eigvals, descending=True)
    eigvecs = eigvecs[:, order]

    def _lift(col_idx: int, seed_offset: int) -> torch.Tensor:
        if col_idx < eigvecs.shape[1] and eigvals[order[col_idx]] > 1e-12:
            v = centered.T @ eigvecs[:, col_idx]
        else:
            gen = torch.Generator(device="cpu").manual_seed(1234 + seed_offset)
            v = torch.randn(center.numel(), generator=gen, dtype=torch.float32)
        return v

    e1 = _lift(0, 0)
    e1 = e1 / (torch.linalg.norm(e1) + 1e-12)
    e2 = _lift(1, 1)
    e2 = e2 - torch.dot(e2, e1) * e1
    if torch.linalg.norm(e2) < 1e-10:
        gen = torch.Generator(device="cpu").manual_seed(5678)
        e2 = torch.randn(center.numel(), generator=gen, dtype=torch.float32)
        e2 = e2 - torch.dot(e2, e1) * e1
    e2 = e2 / (torch.linalg.norm(e2) + 1e-12)
    return center, e1, e2


def project_trajectory(
    snapshots: Sequence[torch.Tensor],
    center: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
) -> List[List[float]]:
    """Project flattened parameter snapshots onto the 2D basis (center, e1, e2)."""
    coords: List[List[float]] = []
    c = center.detach().float().cpu()
    b1 = e1.detach().float().cpu()
    b2 = e2.detach().float().cpu()
    for s in snapshots:
        diff = s.detach().float().cpu() - c
        coords.append([float(torch.dot(diff, b1).item()), float(torch.dot(diff, b2).item())])
    return coords


class OutcropMapper:
    """2D Geological-Map Scanner computing Loss Contours, ReLU Strata, and Fault Intensity."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        device: torch.device,
        max_grad_sketch: int = 32768,
        max_act_units: int = 32768,
        gamma_dir: float = 0.5,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.device = device
        self.max_grad_sketch = int(max_grad_sketch)
        self.max_act_units = int(max_act_units)
        self.gamma_dir = float(gamma_dir)

    def _collect_activation_signature(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[float, np.ndarray, float, np.ndarray]:
        """Run one forward + backward pass on probe batch to extract loss, grad sketch, and ReLU sign bits."""
        act_chunks: List[torch.Tensor] = []
        hooks = []

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor):
                flat = (out.detach() > 0).reshape(-1)
                act_chunks.append(flat)

        # Hook ReLU / LeakyReLU / GELU modules; fallback to Linear/Conv2d outputs if none
        target_modules = [
            m for m in self.model.modules() if isinstance(m, (nn.ReLU, nn.LeakyReLU, nn.GELU))
        ]
        if not target_modules:
            target_modules = [
                m for m in self.model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))
            ]

        for m in target_modules:
            hooks.append(m.register_forward_hook(_hook))

        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(inputs)
            if logits.ndim == 3 and targets.ndim == 2:
                loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            else:
                loss = self.loss_fn(logits, targets)
            loss.backward()
            loss_val = float(loss.detach().item())
        finally:
            for h in hooks:
                h.remove()

        # Compact deterministic strided activation sign signature
        if act_chunks:
            all_act = torch.cat(act_chunks)
            total_act = all_act.numel()
            if total_act > self.max_act_units:
                stride = max(1, total_act // self.max_act_units)
                all_act = all_act[::stride][: self.max_act_units]
            act_bits = all_act.to(dtype=torch.uint8, device="cpu").numpy()
        else:
            act_bits = np.zeros((1,), dtype=np.uint8)

        # Compact deterministic gradient sketch + exact full L2 norm
        grad_sq = 0.0
        g_chunks: List[torch.Tensor] = []
        total_params = sum(p.numel() for p in self.model.parameters())
        stride_g = max(1, total_params // self.max_grad_sketch) if total_params > self.max_grad_sketch else 1
        offset = 0
        for p in self.model.parameters():
            n = p.numel()
            g = p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(n, device=p.device)
            grad_sq += float(torch.sum(g.double() * g.double()).item())
            start = (stride_g - (offset % stride_g)) % stride_g
            if start < n:
                g_chunks.append(g[start::stride_g].cpu())
            offset += n

        grad_norm = math.sqrt(max(0.0, grad_sq))
        g_sketch = (
            torch.cat(g_chunks)[: self.max_grad_sketch].numpy().astype(np.float32)
            if g_chunks
            else np.zeros((1,), dtype=np.float32)
        )
        return loss_val, g_sketch, grad_norm, act_bits

    @staticmethod
    def _pair_metrics(
        g_a: np.ndarray,
        n_a: float,
        act_a: np.ndarray,
        g_b: np.ndarray,
        n_b: float,
        act_b: np.ndarray,
        gamma_dir: float,
    ) -> Tuple[float, float, float]:
        """Compute (hamming_flip_rate, strata_intensity, fault_intensity) between two adjacent grid points."""
        hamming = float(np.mean(act_a != act_b)) if act_a.size > 0 else 0.0
        na_s = float(np.linalg.norm(g_a))
        nb_s = float(np.linalg.norm(g_b))
        if na_s > 1e-12 and nb_s > 1e-12:
            cos_sim = float(np.clip(np.dot(g_a, g_b) / (na_s * nb_s + 1e-12), -1.0, 1.0))
        else:
            cos_sim = 1.0
        ang_turn = 0.5 * (1.0 - cos_sim)
        strata = hamming + gamma_dir * ang_turn

        diff_s = float(np.linalg.norm(g_a - g_b))
        min_s = min(na_s, nb_s) + 1e-8
        norm_jump = math.log1p(diff_s / min_s)
        # Also include exact full gradient magnitude ratio
        full_ratio = abs(n_a - n_b) / (min(n_a, n_b) + 1e-8)
        fault = (1.0 - cos_sim) + 0.5 * norm_jump + 0.5 * math.log1p(full_ratio)
        return hamming, strata, fault

    def scan_2d(
        self,
        center: torch.Tensor,
        e1: torch.Tensor,
        e2: torch.Tensor,
        probe_inputs: torch.Tensor,
        probe_targets: torch.Tensor,
        grid_size: int = 11,
        span: float = 1.0,
        span_x: Optional[Tuple[float, float]] = None,
        span_y: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Scan an N x N 2D geological cross-section and restore original model weights afterward."""
        orig_flat = flatten_params(self.model)
        was_training = self.model.training
        self.model.eval()

        x_lo, x_hi = span_x if span_x is not None else (-span, span)
        y_lo, y_hi = span_y if span_y is not None else (-span, span)
        alphas = np.linspace(x_lo, x_hi, grid_size)
        betas = np.linspace(y_lo, y_hi, grid_size)

        c_cpu = center.detach().float().cpu()
        e1_cpu = e1.detach().float().cpu()
        e2_cpu = e2.detach().float().cpu()
        inp = probe_inputs.to(self.device)
        tgt = probe_targets.to(self.device)

        loss_grid = np.zeros((grid_size, grid_size), dtype=np.float64)
        grad_norm_grid = np.zeros((grid_size, grid_size), dtype=np.float64)
        hamming_accum = np.zeros((grid_size, grid_size), dtype=np.float64)
        strata_accum = np.zeros((grid_size, grid_size), dtype=np.float64)
        fault_accum = np.zeros((grid_size, grid_size), dtype=np.float64)
        neighbor_cnt = np.zeros((grid_size, grid_size), dtype=np.float64)

        prev_row: List[Optional[Tuple[np.ndarray, float, np.ndarray]]] = [None] * grid_size

        try:
            for j, b in enumerate(betas):
                curr_row: List[Optional[Tuple[np.ndarray, float, np.ndarray]]] = [None] * grid_size
                for i, a in enumerate(alphas):
                    theta_ab = c_cpu + float(a) * e1_cpu + float(b) * e2_cpu
                    unflatten_into_model(self.model, theta_ab)
                    loss_val, g_sketch, g_norm, act_bits = self._collect_activation_signature(inp, tgt)

                    loss_grid[j, i] = loss_val
                    grad_norm_grid[j, i] = g_norm
                    curr_row[i] = (g_sketch, g_norm, act_bits)

                    # Compare with left neighbor (j, i-1)
                    if i > 0 and curr_row[i - 1] is not None:
                        lg, ln, la = curr_row[i - 1]
                        ham, st, fl = self._pair_metrics(
                            g_sketch, g_norm, act_bits, lg, ln, la, self.gamma_dir
                        )
                        hamming_accum[j, i] += ham
                        hamming_accum[j, i - 1] += ham
                        strata_accum[j, i] += st
                        strata_accum[j, i - 1] += st
                        fault_accum[j, i] += fl
                        fault_accum[j, i - 1] += fl
                        neighbor_cnt[j, i] += 1.0
                        neighbor_cnt[j, i - 1] += 1.0

                    # Compare with bottom neighbor (j-1, i)
                    if j > 0 and prev_row[i] is not None:
                        bg, bn, ba = prev_row[i]
                        ham, st, fl = self._pair_metrics(
                            g_sketch, g_norm, act_bits, bg, bn, ba, self.gamma_dir
                        )
                        hamming_accum[j, i] += ham
                        hamming_accum[j - 1, i] += ham
                        strata_accum[j, i] += st
                        strata_accum[j - 1, i] += st
                        fault_accum[j, i] += fl
                        fault_accum[j - 1, i] += fl
                        neighbor_cnt[j, i] += 1.0
                        neighbor_cnt[j - 1, i] += 1.0

                prev_row = curr_row
        finally:
            unflatten_into_model(self.model, orig_flat)
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

        denom = np.maximum(1.0, neighbor_cnt)
        hamming_grid = hamming_accum / denom
        strata_grid = strata_accum / denom
        fault_grid = fault_accum / denom

        return {
            "grid_size": int(grid_size),
            "alphas": alphas.tolist(),
            "betas": betas.tolist(),
            "loss_grid": loss_grid.tolist(),
            "grad_norm_grid": grad_norm_grid.tolist(),
            "hamming_strata_grid": hamming_grid.tolist(),
            "strata_grid": strata_grid.tolist(),
            "fault_grid": fault_grid.tolist(),
            "summary": {
                "loss_min": float(np.min(loss_grid)),
                "loss_max": float(np.max(loss_grid)),
                "mean_hamming_strata": float(np.mean(hamming_grid)),
                "max_hamming_strata": float(np.max(hamming_grid)),
                "mean_fault_intensity": float(np.mean(fault_grid)),
                "max_fault_intensity": float(np.max(fault_grid)),
            },
        }
