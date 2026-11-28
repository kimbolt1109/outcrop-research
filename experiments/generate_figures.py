"""Generate all 4 publication-grade 300 DPI PDF + PNG figures for OUTCROP.

Figures generated:
  1. fig1_outcrop_concept_and_map.{pdf,png}
  2. fig2_synthetic_landscapes.{pdf,png}
  3. fig3_nn_benchmarks.{pdf,png}
  4. fig4_ablations_and_pareto.{pdf,png}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic_landscapes import get_all_landscapes
from src.utils import load_json

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "SGD": "#7F7F7F",
    "SGD+Momentum": "#0072B2",
    "sgd_m": "#0072B2",
    "AdamW": "#E69F00",
    "adamw": "#E69F00",
    "adamw_highlr": "#CC79A7",
    "RMSProp": "#56B4E9",
    "SAM-SGD": "#CC79A7",
    "sam_sgd": "#CC79A7",
    "OUTCROP-SGD": "#D55E00",
    "outcrop_sgd": "#D55E00",
    "outcrop_full": "#D55E00",
    "OUTCROP-AdamW": "#009E73",
    "outcrop_adamw": "#009E73",
    "outcrop_adamw_highlr": "#009E73",
    "no_strike_dip": "#56B4E9",
    "no_fault_guard": "#E69F00",
    "random_subspace": "#8C564B",
    "every_step_probe": "#9467BD",
}

LABELS = {
    "sgd_m": "SGD+M",
    "adamw": "AdamW",
    "sam_sgd": "SAM-SGD",
    "outcrop_sgd": "OUTCROP-SGD",
    "outcrop_adamw": "OUTCROP-AdamW",
    "adamw_highlr": "AdamW (high LR)",
    "outcrop_adamw_highlr": "OUTCROP-AdamW (high LR)",
    "outcrop_full": "OUTCROP (Full)",
    "no_strike_dip": "w/o Strike-Dip",
    "no_fault_guard": "w/o Fault Guard",
    "random_subspace": "Random Subspace",
    "every_step_probe": "Every-Step Probe",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig1(input_dir: Path, output_dir: Path) -> None:
    """Fig 1: Conceptual Geological Outcrop Schematic + Real NN 2D Outcrop Map."""
    maps_path = input_dir / "outcrop_maps.json"
    maps_data = load_json(maps_path) if maps_path.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # Panel A: Conceptual Outcrop Schematic (Syncline + Strata + Strike/Dip + Fault)
    ax = axes[0]
    xs = np.linspace(-2.2, 2.2, 120)
    ys = np.linspace(-2.2, 2.2, 120)
    X, Y = np.meshgrid(xs, ys)
    ang = np.radians(30.0)
    U = np.cos(ang) * X + np.sin(ang) * Y
    V = -np.sin(ang) * X + np.cos(ang) * Y
    loss_demo = 0.4 * (U + 0.8) ** 2 + 6.0 * (V - 0.1 * U**2) ** 2 + 2.5 / (1.0 + np.exp(-10.0 * (U - 0.55)))
    strata_demo = 0.5 * (1.0 + np.sin(5.0 * V + 1.2 * U))
    ax.contourf(X, Y, strata_demo, levels=12, cmap="cividis", alpha=0.45)
    cs = ax.contour(X, Y, np.log1p(loss_demo), levels=10, colors="#222222", linewidths=0.7, alpha=0.8)
    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.1f")

    # Draw fault line u = 0.55
    t_line = np.linspace(-1.8, 1.8, 40)
    fx = 0.55 * np.cos(ang) - t_line * np.sin(ang)
    fy = 0.55 * np.sin(ang) + t_line * np.cos(ang)
    ax.plot(fx, fy, color="#D55E00", linestyle="--", linewidth=2.0, label="Fault Plane ($F_t > \\tau$)")

    # Strike & Dip arrows at a sample iterate inside valley
    p0 = np.array([-0.4, -0.25])
    strike_vec = np.array([np.cos(ang), np.sin(ang)]) * 0.95
    dip_vec = np.array([-np.sin(ang), np.cos(ang)]) * 0.75
    ax.annotate(
        "", xy=p0 + strike_vec, xytext=p0,
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=2.2),
    )
    ax.annotate(
        "", xy=p0 + dip_vec, xytext=p0,
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=2.2),
    )
    ax.text(*(p0 + strike_vec + np.array([-0.15, 0.15])), "Strike $\\hat{k}_t$\n(accelerate)", color="#00664B", fontsize=7.5, fontweight="bold")
    ax.text(*(p0 + dip_vec + np.array([-0.55, 0.05])), "Dip $\\hat{d}_t$\n(damp)", color="#004C7A", fontsize=7.5, fontweight="bold")
    ax.scatter([p0[0]], [p0[1]], color="black", s=28, zorder=5)
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-2.1, 2.1)
    ax.set_title("(a) OUTCROP 2D Geological Section $\\mathcal{P}_t$")
    ax.set_xlabel("$u_1$ (Coherent Trajectory Axis)")
    ax.set_ylabel("$u_2$ (Orthogonal Residual Axis)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B & C: Real Neural Network Outcrop Maps
    if maps_data and maps_data.get("maps"):
        available = list(maps_data["maps"].keys())
        primary_key = "mlp" if "mlp" in available else available[0]
        m = maps_data["maps"][primary_key]
        A = np.asarray(m["alphas"], dtype=np.float64)
        B = np.asarray(m["betas"], dtype=np.float64)
        AA, BB = np.meshgrid(A, B)
        L = np.asarray(m["loss_grid"], dtype=np.float64)
        S = np.asarray(m["hamming_strata_grid"], dtype=np.float64)
        F = np.asarray(m["fault_grid"], dtype=np.float64)
        t_sgd = np.asarray(m["traj_sgd_2d"], dtype=np.float64)
        t_out = np.asarray(m["traj_outcrop_2d"], dtype=np.float64)

        ax1 = axes[1]
        im1 = ax1.contourf(AA, BB, S, levels=16, cmap="viridis")
        ax1.contour(AA, BB, np.log1p(np.maximum(0.0, L)), levels=10, colors="white", linewidths=0.7, alpha=0.8)
        ax1.plot(t_sgd[:, 0], t_sgd[:, 1], color="#56B4E9", lw=1.8, linestyle="--", label="SGD+M")
        ax1.plot(t_out[:, 0], t_out[:, 1], color="#D55E00", lw=2.0, label="OUTCROP-SGD")
        ax1.scatter([t_out[0, 0]], [t_out[0, 1]], color="white", edgecolors="black", s=35, zorder=6, label="Init")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="ReLU Strata Flip Density $\\mathcal{S}$")
        ax1.set_title(f"(b) {primary_key.upper()} Outcrop Map: Loss $\\times$ Strata")
        ax1.set_xlabel("PCA Direction $e_1$")
        ax1.set_ylabel("PCA Direction $e_2$")
        ax1.legend(loc="best", frameon=True, framealpha=0.85)

        ax2 = axes[2]
        secondary_key = "resnet18" if "resnet18" in available else primary_key
        m2 = maps_data["maps"][secondary_key]
        A2 = np.asarray(m2["alphas"], dtype=np.float64)
        B2 = np.asarray(m2["betas"], dtype=np.float64)
        AA2, BB2 = np.meshgrid(A2, B2)
        L2 = np.asarray(m2["loss_grid"], dtype=np.float64)
        F2 = np.asarray(m2["fault_grid"], dtype=np.float64)
        t_sgd2 = np.asarray(m2["traj_sgd_2d"], dtype=np.float64)
        t_out2 = np.asarray(m2["traj_outcrop_2d"], dtype=np.float64)

        im2 = ax2.contourf(AA2, BB2, F2, levels=16, cmap="magma")
        ax2.contour(AA2, BB2, np.log1p(np.maximum(0.0, L2)), levels=10, colors="white", linewidths=0.7, alpha=0.75)
        ax2.plot(t_sgd2[:, 0], t_sgd2[:, 1], color="#56B4E9", lw=1.8, linestyle="--", label="SGD+M")
        ax2.plot(t_out2[:, 0], t_out2[:, 1], color="#009E73", lw=2.0, label="OUTCROP-SGD")
        f_idx = m2.get("fault_snap_indices", [])
        if f_idx:
            pts = np.asarray([t_out2[i] for i in f_idx if i < len(t_out2)])
            if pts.size > 0:
                ax2.scatter(pts[:, 0], pts[:, 1], color="#F0E442", edgecolors="black", marker="^", s=38, zorder=7, label="Fault Guard")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Fault Intensity $\\mathcal{F}$")
        ax2.set_title(f"(c) {secondary_key.upper()} Fault-Plane Field $\\mathcal{{F}}$")
        ax2.set_xlabel("PCA Direction $e_1$")
        ax2.set_ylabel("PCA Direction $e_2$")
        ax2.legend(loc="best", frameon=True, framealpha=0.85)
    else:
        for ax_empty, ttl in zip(axes[1:], ["(b) NN Outcrop Map (Pending)", "(c) Fault Field (Pending)"]):
            ax_empty.text(0.5, 0.5, "Run run_outcrop_maps.py", ha="center", va="center", transform=ax_empty.transAxes)
            ax_empty.set_title(ttl)

    fig.tight_layout()
    _save_fig(fig, output_dir, "fig1_outcrop_concept_and_map")


def make_fig2(input_dir: Path, output_dir: Path) -> None:
    """Fig 2: 4 Synthetic Geological Trajectories + LR Stability Phase Diagram."""
    syn_path = input_dir / "synthetic_results.json"
    if not syn_path.exists():
        # Fall back to repo root results/synthetic_results.json if smoke dir lacks it
        alt = ROOT / "results" / "synthetic_results.json"
        syn_path = alt if alt.exists() else syn_path
    if not syn_path.exists():
        return

    syn = load_json(syn_path)
    landscapes = get_all_landscapes()
    ls_names = [n for n in ["syncline_valley", "anticline_ridge", "fault_cliff", "composite_unconformity"] if n in syn["representative_trajectories"]]

    fig = plt.figure(figsize=(14.0, 7.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.34)
    gs_top = outer[0].subgridspec(1, 4, wspace=0.26)
    gs_bot = outer[1].subgridspec(1, 3, width_ratios=[1.95, 1.0, 1.0], wspace=0.38)

    plot_opts = ["SGD+Momentum", "AdamW", "SAM-SGD", "OUTCROP-SGD", "OUTCROP-AdamW"]
    for idx, ls_name in enumerate(ls_names):
        ax = fig.add_subplot(gs_top[0, idx])
        ls = landscapes[ls_name]
        grid = ls.eval_grid(grid_n=71)
        ax.contourf(grid["X"], grid["Y"], np.log1p(np.maximum(0.0, grid["Z"])), levels=18, cmap="cividis", alpha=0.75)
        ax.contour(grid["X"], grid["Y"], np.log1p(np.maximum(0.0, grid["Z"])), levels=12, colors="white", linewidths=0.45, alpha=0.55)
        ax.scatter([ls.optimum_point[0]], [ls.optimum_point[1]], color="#F0E442", edgecolors="black", marker="*", s=95, zorder=10, label="Optimum")

        for opt_name in plot_opts:
            rec = syn["representative_trajectories"][ls_name].get(opt_name)
            if not rec:
                continue
            tr = np.asarray(rec["trajectory"], dtype=np.float64)
            lw = 2.0 if "OUTCROP" in opt_name else 1.25
            style = "-" if "OUTCROP" in opt_name else "--"
            ax.plot(tr[:, 0], tr[:, 1], color=PALETTE.get(opt_name, "#333333"), lw=lw, linestyle=style, label=opt_name, alpha=0.92)

        xmin, xmax, ymin, ymax = ls.bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        short_titles = {
            "syncline_valley": "(a) Syncline Valley ($\\kappa=120$)",
            "anticline_ridge": "(b) Anticline Saddle Ridge",
            "fault_cliff": "(c) Fault-Plane Cliff",
            "composite_unconformity": "(d) Composite Unconformity",
        }
        ax.set_title(short_titles.get(ls_name, ls_name))
        ax.set_xlabel("$\\theta_1$")
        if idx == 0:
            ax.set_ylabel("$\\theta_2$")
        if idx == 3:
            ax.legend(loc="lower right", fontsize=6.5, framealpha=0.88)

    # Bottom Left: LR Stability Phase Diagram (mean stable rate across 4 landscapes)
    ax_stab = fig.add_subplot(gs_bot[0, 0])
    lrs = syn["meta"]["lrs"]
    all_opts = syn["meta"]["optimizers"]
    mat = np.zeros((len(all_opts), len(lrs)), dtype=np.float64)
    for oi, opt_name in enumerate(all_opts):
        for li in range(len(lrs)):
            rates = [
                syn["lr_sweep"][ls_n][opt_name][li]["stable_rate"]
                for ls_n in ls_names
                if ls_n in syn["lr_sweep"] and opt_name in syn["lr_sweep"][ls_n]
            ]
            mat[oi, li] = 100.0 * float(np.mean(rates)) if rates else 0.0

    im = ax_stab.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=100.0)
    ax_stab.set_yticks(range(len(all_opts)))
    ax_stab.set_yticklabels(all_opts)
    tick_idx = np.linspace(0, len(lrs) - 1, min(6, len(lrs)), dtype=int)
    ax_stab.set_xticks(tick_idx)
    ax_stab.set_xticklabels([f"{lrs[i]:.0e}" for i in tick_idx])
    ax_stab.set_xlabel("Learning Rate $\\eta$ (Log Sweep)")
    ax_stab.set_title("(e) LR Stability Phase Diagram (% Stable, 4 Landscapes $\\times$ 5 Seeds)")
    fig.colorbar(im, ax=ax_stab, fraction=0.04, pad=0.02, label="Stable Runs (%)")

    # Bottom Right (2 cols): Loss Convergence Curves on Syncline Valley & Fault Cliff
    for sub_i, ls_focus in enumerate(["syncline_valley", "fault_cliff"]):
        ax_c = fig.add_subplot(gs_bot[0, 1 + sub_i])
        for opt_name in plot_opts:
            rec = syn["representative_trajectories"].get(ls_focus, {}).get(opt_name)
            if not rec:
                continue
            curve = np.maximum(1e-7, np.asarray(rec["loss_curve"], dtype=np.float64))
            lw = 2.0 if "OUTCROP" in opt_name else 1.25
            ls_style = "-" if "OUTCROP" in opt_name else "--"
            ax_c.semilogy(curve, color=PALETTE.get(opt_name, "#333333"), lw=lw, linestyle=ls_style, label=opt_name)
        ax_c.set_xlabel("Optimization Step")
        if sub_i == 0:
            ax_c.set_ylabel("Loss (Log Scale)")
            ax_c.set_title("(f) Syncline Valley Convergence")
        else:
            ax_c.set_title("(g) Fault-Plane Cliff Convergence")
            ax_c.legend(loc="upper right", fontsize=6.5, framealpha=0.88)

    _save_fig(fig, output_dir, "fig2_synthetic_landscapes")


def make_fig3(input_dir: Path, output_dir: Path) -> None:
    """Fig 3: Multi-Seed Vision & Causal Transformer Benchmarks (+/- 1 std shading)."""
    vis_path = input_dir / "vision_results.json"
    seq_path = input_dir / "sequence_results.json"
    vis = load_json(vis_path) if vis_path.exists() else None
    seq = load_json(seq_path) if seq_path.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel A & B: ResNet-18 and Deep ReLU-MLP
    for idx, (m_key, title) in enumerate(
        [("resnet18", "(a) CIFAR-10 PreAct-ResNet-18"), ("mlp", "(b) CIFAR-10 Deep ReLU-MLP")]
    ):
        ax = axes[idx]
        if vis and m_key in vis.get("runs", {}):
            for opt_name, seed_runs in vis["runs"][m_key].items():
                if not seed_runs:
                    continue
                min_len = min(len(r["history"]) for r in seed_runs)
                epochs = np.arange(1, min_len + 1)
                curves = np.asarray(
                    [[r["history"][e]["test_acc"] for e in range(min_len)] for r in seed_runs],
                    dtype=np.float64,
                )
                mu = curves.mean(axis=0)
                sd = curves.std(axis=0, ddof=1) if curves.shape[0] > 1 else np.zeros_like(mu)
                col = PALETTE.get(opt_name, "#333333")
                lw = 2.0 if "outcrop" in opt_name else 1.35
                st = "-" if "outcrop" in opt_name else "--"
                ax.plot(epochs, mu, color=col, lw=lw, linestyle=st, label=LABELS.get(opt_name, opt_name))
                if curves.shape[0] > 1:
                    ax.fill_between(epochs, mu - sd, mu + sd, color=col, alpha=0.16)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Test Accuracy (%)")
            ax.legend(loc="lower right", frameon=True, framealpha=0.88)
        else:
            ax.text(0.5, 0.5, f"No {m_key} data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)

    # Panel C: Causal Transformer Validation Loss + Spike Markers
    ax = axes[2]
    if seq and seq.get("runs"):
        for cfg_name, seed_runs in seq["runs"].items():
            if not seed_runs:
                continue
            min_len = min(len(r["history"]) for r in seed_runs)
            epochs = np.arange(1, min_len + 1)
            curves = np.asarray(
                [[r["history"][e]["val_loss"] for e in range(min_len)] for r in seed_runs],
                dtype=np.float64,
            )
            mu = curves.mean(axis=0)
            sd = curves.std(axis=0, ddof=1) if curves.shape[0] > 1 else np.zeros_like(mu)
            col = PALETTE.get(cfg_name, "#333333")
            lw = 2.0 if "outcrop" in cfg_name else 1.35
            st = "-" if "outcrop" in cfg_name else "--"
            spikes_avg = float(np.mean([r["total_loss_spikes"] for r in seed_runs]))
            lbl = f"{LABELS.get(cfg_name, cfg_name)} (spikes={spikes_avg:.1f})"
            ax.plot(epochs, mu, color=col, lw=lw, linestyle=st, label=lbl)
            if curves.shape[0] > 1:
                ax.fill_between(epochs, mu - sd, mu + sd, color=col, alpha=0.16)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Cross-Entropy Loss")
        ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.88)
    else:
        ax.text(0.5, 0.5, "No sequence data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("(c) 4-Layer Causal Transformer LM")

    fig.tight_layout()
    _save_fig(fig, output_dir, "fig3_nn_benchmarks")


def make_fig4(input_dir: Path, output_dir: Path) -> None:
    """Fig 4: Ablation Bar Chart + Accuracy vs. Wall-Clock Overhead Pareto Frontier."""
    abl_path = input_dir / "ablation_results.json"
    abl = load_json(abl_path) if abl_path.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    if not abl or not abl.get("summary"):
        for ax in axes:
            ax.text(0.5, 0.5, "No ablation data", ha="center", va="center", transform=ax.transAxes)
        _save_fig(fig, output_dir, "fig4_ablations_and_pareto")
        return

    summary = abl["summary"]
    order = [
        v
        for v in [
            "outcrop_full",
            "no_strike_dip",
            "no_fault_guard",
            "random_subspace",
            "every_step_probe",
            "sgd_m",
            "adamw",
            "sam_sgd",
        ]
        if v in summary
    ]

    # Panel A: Bar Chart with +/- 1 std
    ax0 = axes[0]
    means = [summary[v]["best_test_acc_mean"] for v in order]
    stds = [summary[v]["best_test_acc_std"] for v in order]
    colors = [PALETTE.get(v, "#555555") for v in order]
    x_pos = np.arange(len(order))
    bars = ax0.bar(x_pos, means, yerr=stds, capsize=3.5, color=colors, alpha=0.9, edgecolor="#222222", linewidth=0.6)
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels([LABELS.get(v, v) for v in order], rotation=30, ha="right")
    ax0.set_ylabel("Best Test Accuracy (%)")
    ax0.set_title("(a) Controlled Component Ablation (Deep ReLU-MLP)")
    ymin = max(0.0, min(means) - max(2.0, max(stds) * 2.5))
    ymax = min(100.0, max(means) + max(2.0, max(stds) * 2.5))
    if ymax > ymin + 0.5:
        ax0.set_ylim(ymin, ymax)
    for b, m_val in zip(bars, means):
        ax0.text(b.get_x() + b.get_width() / 2.0, m_val + 0.15, f"{m_val:.1f}", ha="center", va="bottom", fontsize=7)

    # Panel B: Accuracy vs Relative Wall-Clock Overhead Pareto Plot
    ax1 = axes[1]
    xs = [summary[v]["relative_wall_clock"] for v in order]
    ys = [summary[v]["best_test_acc_mean"] for v in order]
    for v, xv, yv in zip(order, xs, ys):
        marker = "*" if v == "outcrop_full" else ("D" if v == "sam_sgd" else "o")
        size = 140 if v == "outcrop_full" else 65
        ax1.scatter([xv], [yv], color=PALETTE.get(v, "#555555"), marker=marker, s=size, edgecolors="black", linewidths=0.7, zorder=5)
        ax1.annotate(
            LABELS.get(v, v),
            xy=(xv, yv),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.3,
        )

    # Highlight Pareto-optimal frontier (lower overhead & higher accuracy)
    pts = sorted(zip(xs, ys), key=lambda p: p[0])
    pareto_x, pareto_y = [], []
    best_so_far = -1e9
    for px, py in pts:
        if py > best_so_far:
            pareto_x.append(px)
            pareto_y.append(py)
            best_so_far = py
    if len(pareto_x) >= 2:
        ax1.plot(pareto_x, pareto_y, linestyle=":", color="#222222", lw=1.2, label="Pareto Frontier")
        ax1.legend(loc="lower right", frameon=True)

    ax1.axvline(1.0, color="#888888", linestyle="--", lw=0.8, alpha=0.6)
    ax1.set_xlabel("Relative Wall-Clock Time per Epoch (vs. SGD+M = 1.0x)")
    ax1.set_ylabel("Best Test Accuracy (%)")
    ax1.set_title("(b) Accuracy vs. Wall-Clock Overhead Pareto Frontier")

    fig.tight_layout()
    _save_fig(fig, output_dir, "fig4_ablations_and_pareto")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all 4 OUTCROP publication figures.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _configure_style()
    make_fig1(args.input_dir, args.output_dir)
    make_fig2(args.input_dir, args.output_dir)
    make_fig3(args.input_dir, args.output_dir)
    make_fig4(args.input_dir, args.output_dir)
    created = sorted(args.output_dir.glob("fig*.pdf"))
    print(f"[FIGURES] Generated {len(created)} PDF (+PNG) figures in {args.output_dir}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
