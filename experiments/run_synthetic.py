"""Tier 1 Synthetic Geological Landscape Benchmarks (runs fast on PC-1 CPU).

Compares SGD, SGD+Momentum, AdamW, RMSProp, SAM-SGD, OUTCROP-SGD, and OUTCROP-AdamW
across 4 canonical geological landscapes over 5 seeds and a logarithmic LR stability sweep
(1e-3 to 1e0). Saves verified results to `results/synthetic_results.json`.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.outcrop_optimizer import OUTCROPOptimizer, SAMOptimizer
from src.synthetic_landscapes import GeologicalLandscape, get_all_landscapes
from src.utils import get_hardware_profile, mean_std, paired_significance_test, save_json, set_seed

OPTIMIZER_NAMES = [
    "SGD",
    "SGD+Momentum",
    "AdamW",
    "RMSProp",
    "SAM-SGD",
    "OUTCROP-SGD",
    "OUTCROP-AdamW",
]


def _make_optimizer(name: str, param: torch.Tensor, lr: float) -> Any:
    if name == "SGD":
        return torch.optim.SGD([param], lr=lr, momentum=0.0)
    if name == "SGD+Momentum":
        return torch.optim.SGD([param], lr=lr, momentum=0.9)
    if name == "AdamW":
        return torch.optim.AdamW([param], lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    if name == "RMSProp":
        return torch.optim.RMSprop([param], lr=lr, alpha=0.99)
    if name == "SAM-SGD":
        return SAMOptimizer([param], base_optimizer_cls=torch.optim.SGD, lr=lr, momentum=0.9, rho=0.05)
    if name == "OUTCROP-SGD":
        return OUTCROPOptimizer([param], lr=lr, base_optimizer="sgd", momentum=0.9)
    if name == "OUTCROP-AdamW":
        return OUTCROPOptimizer(
            [param], lr=lr, base_optimizer="adamw", betas=(0.9, 0.999), weight_decay=0.0
        )
    raise ValueError(f"Unknown optimizer: {name}")


def _seeded_init(ls: GeologicalLandscape, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(1000 + seed * 37)
    dx, dy = rng.normal(0.0, ls.init_jitter, size=2)
    return (ls.default_init[0] + float(dx), ls.default_init[1] + float(dy))


def run_single_trajectory(
    ls: GeologicalLandscape,
    opt_name: str,
    lr: float,
    seed: int,
    steps: int,
    record_trajectory: bool = False,
) -> Dict[str, Any]:
    """Run one deterministic 2D optimization trajectory and collect metrics."""
    set_seed(seed)
    init_xy = _seeded_init(ls, seed)
    theta = torch.tensor(init_xy, dtype=torch.float64, requires_grad=True)
    opt = _make_optimizer(opt_name, theta, lr)

    with torch.no_grad():
        init_loss = float(ls.loss_fn(theta).item())

    target_loss = ls.optimum_loss + 0.05
    diverged = False
    best_loss = init_loss
    steps_to_target = steps
    loss_curve: List[float] = [init_loss]
    traj: List[List[float]] = [[init_xy[0], init_xy[1]]] if record_trajectory else []
    max_step_norm = 0.0

    t0 = time.perf_counter()
    for step_idx in range(1, steps + 1):
        prev_xy = theta.detach().clone()
        if opt_name == "SAM-SGD":
            opt.zero_grad()
            loss_t = ls.loss_fn(theta)
            loss_val = float(loss_t.item())
            if (not math.isfinite(loss_val)) or loss_val > 1e5:
                diverged = True
                break
            loss_t.backward()
            opt.first_step(zero_grad=True)
            loss_t2 = ls.loss_fn(theta)
            if not torch.isfinite(loss_t2):
                diverged = True
                break
            loss_t2.backward()
            opt.second_step(zero_grad=True)
        else:
            opt.zero_grad()
            loss_t = ls.loss_fn(theta)
            loss_val = float(loss_t.item())
            if (not math.isfinite(loss_val)) or loss_val > 1e5:
                diverged = True
                break
            loss_t.backward()
            if isinstance(opt, OUTCROPOptimizer):
                opt.step(loss=loss_val)
            else:
                opt.step()

        with torch.no_grad():
            if not torch.isfinite(theta).all():
                diverged = True
                break
            step_norm = float(torch.linalg.norm(theta - prev_xy).item())
            max_step_norm = max(max_step_norm, step_norm)
            new_loss = float(ls.loss_fn(theta).item())
            if (not math.isfinite(new_loss)) or new_loss > 1e5:
                diverged = True
                break
            if new_loss < best_loss:
                best_loss = new_loss
            if steps_to_target == steps and new_loss <= target_loss:
                steps_to_target = step_idx
            loss_curve.append(new_loss)
            if record_trajectory:
                traj.append([float(theta[0].item()), float(theta[1].item())])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_loss = float(loss_curve[-1]) if (not diverged and loss_curve) else float("inf")
    stable = (not diverged) and math.isfinite(final_loss) and (final_loss < init_loss * 1.05)

    telemetry = opt.get_telemetry() if isinstance(opt, OUTCROPOptimizer) else None
    out: Dict[str, Any] = {
        "seed": seed,
        "lr": float(lr),
        "init_loss": init_loss,
        "final_loss": None if not math.isfinite(final_loss) else final_loss,
        "best_loss": best_loss,
        "diverged": diverged,
        "stable": stable,
        "steps_to_target": steps_to_target,
        "max_step_norm": max_step_norm,
        "wall_clock_ms": elapsed_ms,
    }
    if record_trajectory:
        out["loss_curve"] = loss_curve
        out["trajectory"] = traj
        if telemetry is not None:
            out["telemetry"] = {
                "fault_trigger_count": telemetry["fault_trigger_count"],
                "fault_trigger_rate": telemetry["fault_trigger_rate"],
                "mean_strike_to_dip_ratio": telemetry["mean_strike_to_dip_ratio"],
                "mean_alpha_dip": telemetry["mean_alpha_dip"],
                "mean_alpha_strike": telemetry["mean_alpha_strike"],
                "mean_anisotropy_rho": telemetry["mean_anisotropy_rho"],
                "mean_confidence_r2": telemetry["mean_confidence_r2"],
                "fault_index_history": telemetry["fault_index_history"],
                "ema_fault_index_history": telemetry["ema_fault_index_history"],
            }
    return out


def run_benchmark(
    seeds: List[int],
    lrs: List[float],
    steps: int,
    output_path: Path,
) -> Dict[str, Any]:
    """Execute full Tier 1 synthetic geological benchmark across all landscapes and optimizers."""
    landscapes = get_all_landscapes()
    results: Dict[str, Any] = {
        "meta": {
            "seeds": seeds,
            "lrs": [float(x) for x in lrs],
            "steps": steps,
            "optimizers": OPTIMIZER_NAMES,
            "landscapes": list(landscapes.keys()),
            "hardware": get_hardware_profile(),
        },
        "lr_sweep": {},
        "best_lr_summary": {},
        "representative_trajectories": {},
        "statistical_tests": {},
    }

    for ls_name, ls in landscapes.items():
        results["lr_sweep"][ls_name] = {}
        results["best_lr_summary"][ls_name] = {}
        results["representative_trajectories"][ls_name] = {}
        results["statistical_tests"][ls_name] = {}

        per_opt_best_seed_losses: Dict[str, List[float]] = {}

        for opt_name in OPTIMIZER_NAMES:
            sweep_entries = []
            best_score = float("inf")
            best_lr = lrs[0]

            for lr in lrs:
                runs = [
                    run_single_trajectory(ls, opt_name, lr, s, steps, record_trajectory=False)
                    for s in seeds
                ]
                div_rate = sum(1 for r in runs if r["diverged"]) / float(len(runs))
                stable_rate = sum(1 for r in runs if r["stable"]) / float(len(runs))
                finite_finals = [
                    r["final_loss"] if (r["final_loss"] is not None) else 1e5 for r in runs
                ]
                m_final, s_final = mean_std(finite_finals)
                m_best, s_best = mean_std([r["best_loss"] for r in runs])
                m_steps, s_steps = mean_std([float(r["steps_to_target"]) for r in runs])
                m_ms, _ = mean_std([r["wall_clock_ms"] for r in runs])

                sweep_entries.append(
                    {
                        "lr": float(lr),
                        "diverged_rate": div_rate,
                        "stable_rate": stable_rate,
                        "final_loss_mean": m_final,
                        "final_loss_std": s_final,
                        "best_loss_mean": m_best,
                        "best_loss_std": s_best,
                        "steps_to_target_mean": m_steps,
                        "steps_to_target_std": s_steps,
                        "wall_clock_ms_mean": m_ms,
                    }
                )

                # Select best LR prioritizing 0% divergence, then lowest final loss
                score = m_final + (1e6 * div_rate)
                if score < best_score:
                    best_score = score
                    best_lr = float(lr)

            results["lr_sweep"][ls_name][opt_name] = sweep_entries

            # Run detailed 5-seed trajectories at best_lr
            best_runs = [
                run_single_trajectory(ls, opt_name, best_lr, s, steps, record_trajectory=True)
                for s in seeds
            ]
            best_finals = [
                r["final_loss"] if (r["final_loss"] is not None) else 1e5 for r in best_runs
            ]
            per_opt_best_seed_losses[opt_name] = best_finals
            m_f, s_f = mean_std(best_finals)
            m_st, s_st = mean_std([float(r["steps_to_target"]) for r in best_runs])
            m_ms, s_ms = mean_std([r["wall_clock_ms"] for r in best_runs])
            m_maxstep, _ = mean_std([r["max_step_norm"] for r in best_runs])

            stable_lrs = [e["lr"] for e in sweep_entries if e["stable_rate"] >= 0.99]
            max_stable_lr = max(stable_lrs) if stable_lrs else 0.0
            stable_lr_frac = len(stable_lrs) / float(len(sweep_entries))

            summary_entry: Dict[str, Any] = {
                "best_lr": best_lr,
                "final_loss_mean": m_f,
                "final_loss_std": s_f,
                "seed_final_losses": best_finals,
                "steps_to_target_mean": m_st,
                "steps_to_target_std": s_st,
                "max_stable_lr": max_stable_lr,
                "stable_lr_count": len(stable_lrs),
                "stable_lr_fraction": stable_lr_frac,
                "max_step_norm_mean": m_maxstep,
                "wall_clock_ms_mean": m_ms,
                "wall_clock_ms_std": s_ms,
            }
            if best_runs[0].get("telemetry") is not None:
                summary_entry["mean_fault_trigger_rate"] = float(
                    np.mean([r["telemetry"]["fault_trigger_rate"] for r in best_runs])
                )
                summary_entry["mean_strike_to_dip_ratio"] = float(
                    np.mean([r["telemetry"]["mean_strike_to_dip_ratio"] for r in best_runs])
                )

            results["best_lr_summary"][ls_name][opt_name] = summary_entry
            # Keep seed-0 trajectory for clean 2D visualization
            results["representative_trajectories"][ls_name][opt_name] = {
                "lr": best_lr,
                "seed": seeds[0],
                "trajectory": best_runs[0]["trajectory"],
                "loss_curve": best_runs[0]["loss_curve"],
                "telemetry": best_runs[0].get("telemetry"),
            }

        # Paired statistical comparisons (OUTCROP vs base counterparts)
        results["statistical_tests"][ls_name] = {
            "OUTCROP-SGD_vs_SGD+Momentum": paired_significance_test(
                per_opt_best_seed_losses["OUTCROP-SGD"],
                per_opt_best_seed_losses["SGD+Momentum"],
            ),
            "OUTCROP-SGD_vs_SAM-SGD": paired_significance_test(
                per_opt_best_seed_losses["OUTCROP-SGD"],
                per_opt_best_seed_losses["SAM-SGD"],
            ),
            "OUTCROP-AdamW_vs_AdamW": paired_significance_test(
                per_opt_best_seed_losses["OUTCROP-AdamW"],
                per_opt_best_seed_losses["AdamW"],
            ),
        }

    # Aggregate stability summary across all 4 landscapes
    agg: Dict[str, Any] = {}
    for opt_name in OPTIMIZER_NAMES:
        stab_fracs = [
            results["best_lr_summary"][ls_n][opt_name]["stable_lr_fraction"]
            for ls_n in landscapes
        ]
        mean_steps = [
            results["best_lr_summary"][ls_n][opt_name]["steps_to_target_mean"]
            for ls_n in landscapes
        ]
        mean_losses = [
            results["best_lr_summary"][ls_n][opt_name]["final_loss_mean"]
            for ls_n in landscapes
        ]
        agg[opt_name] = {
            "mean_stable_lr_fraction": float(np.mean(stab_fracs)),
            "mean_steps_to_target": float(np.mean(mean_steps)),
            "mean_best_final_loss": float(np.mean(mean_losses)),
        }
    results["aggregate_summary"] = agg

    save_json(results, output_path)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Tier 1 OUTCROP synthetic geological benchmarks.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--num-lrs", type=int, default=13)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "synthetic_results.json"
    )
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        seeds = [0]
        steps = 25
        lrs = [1e-3, 1e-2, 1e-1]
    else:
        seeds = list(args.seeds)
        steps = int(args.steps)
        lrs = [float(x) for x in np.geomspace(1e-3, 1.0, args.num_lrs)]

    t0 = time.perf_counter()
    res = run_benchmark(seeds=seeds, lrs=lrs, steps=steps, output_path=args.output)
    elapsed = time.perf_counter() - t0
    print(f"[Tier 1 Synthetic] Completed in {elapsed:.2f}s -> {args.output}")
    print("\n=== Aggregate Stability & Convergence Summary (across 4 landscapes) ===")
    for opt_name, stats in res["aggregate_summary"].items():
        print(
            f"  {opt_name:14s} | stable_LR_frac={stats['mean_stable_lr_fraction']*100:5.1f}% "
            f"| avg_steps={stats['mean_steps_to_target']:6.1f} "
            f"| avg_final_loss={stats['mean_best_final_loss']:.6f}"
        )
    print("\n=== Per-Landscape Best-LR Final Loss (Mean +/- Std) & Max Stable LR ===")
    for ls_name in res["meta"]["landscapes"]:
        print(f"\n  [{ls_name}]")
        for opt_name in OPTIMIZER_NAMES:
            s = res["best_lr_summary"][ls_name][opt_name]
            print(
                f"    {opt_name:14s}: loss={s['final_loss_mean']:.5f} +/- {s['final_loss_std']:.5f} "
                f"| steps={s['steps_to_target_mean']:5.1f} | best_lr={s['best_lr']:.4g} "
                f"| max_stable_lr={s['max_stable_lr']:.4g} ({s['stable_lr_count']}/{len(lrs)})"
            )


if __name__ == "__main__":
    main()
