"""Controlled Ablations, Overhead Pareto Analysis, and Master Summary Consolidation.

Ablation variants tested on Deep Narrow ReLU-MLP (CIFAR-10):
  1. outcrop_full        (Strike-Dip ON, Fault Guard ON, Event-Triggered ON, Trajectory Subspace)
  2. no_strike_dip       (Strike-Dip OFF, Fault Guard ON)
  3. no_fault_guard      (Strike-Dip ON, Fault Guard OFF)
  4. random_subspace     (Strike-Dip ON with seeded random orthonormal 2D subspace)
  5. every_step_probe    (Event-Triggered OFF — closure probe every single step)
  6. sgd_m               (Base SGD+Momentum reference)
  7. adamw               (AdamW reference)
  8. sam_sgd             (SAM-SGD 2x-pass Pareto reference)

Also writes consolidated `results/master_summary.json` uniting Tier 1, Tier 2, Tier 3,
Ablations, and Outcrop Maps for programmatic LaTeX verification (`verify_paper_numbers.py`).
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_vision import build_vision_loaders, build_vision_model, evaluate
from src.outcrop_optimizer import OUTCROPOptimizer, SAMOptimizer
from src.utils import (
    default_num_workers,
    get_amp_context,
    get_device,
    get_hardware_profile,
    get_peak_vram_mb,
    load_json,
    mean_std,
    paired_significance_test,
    reset_peak_vram,
    save_json,
    set_seed,
)

ABLATION_VARIANTS = [
    "outcrop_full",
    "no_strike_dip",
    "no_fault_guard",
    "random_subspace",
    "every_step_probe",
    "sgd_m",
    "adamw",
    "sam_sgd",
]


def _make_ablation_optimizer(variant: str, model: nn.Module, seed: int) -> Any:
    lr_sgd = 0.02
    wd_sgd = 1e-4
    if variant == "outcrop_full":
        return OUTCROPOptimizer(
            model.parameters(),
            lr=lr_sgd,
            base_optimizer="sgd",
            momentum=0.9,
            weight_decay=wd_sgd,
            use_strike_dip=True,
            use_fault_guard=True,
            event_triggered=True,
            random_subspace=False,
        )
    if variant == "no_strike_dip":
        return OUTCROPOptimizer(
            model.parameters(),
            lr=lr_sgd,
            base_optimizer="sgd",
            momentum=0.9,
            weight_decay=wd_sgd,
            use_strike_dip=False,
            use_fault_guard=True,
        )
    if variant == "no_fault_guard":
        return OUTCROPOptimizer(
            model.parameters(),
            lr=lr_sgd,
            base_optimizer="sgd",
            momentum=0.9,
            weight_decay=wd_sgd,
            use_strike_dip=True,
            use_fault_guard=False,
        )
    if variant == "random_subspace":
        return OUTCROPOptimizer(
            model.parameters(),
            lr=lr_sgd,
            base_optimizer="sgd",
            momentum=0.9,
            weight_decay=wd_sgd,
            use_strike_dip=True,
            use_fault_guard=True,
            random_subspace=True,
            subspace_seed=100 + seed,
        )
    if variant == "every_step_probe":
        return OUTCROPOptimizer(
            model.parameters(),
            lr=lr_sgd,
            base_optimizer="sgd",
            momentum=0.9,
            weight_decay=wd_sgd,
            use_strike_dip=True,
            use_fault_guard=True,
            event_triggered=False,
        )
    if variant == "sgd_m":
        return torch.optim.SGD(model.parameters(), lr=lr_sgd, momentum=0.9, weight_decay=wd_sgd)
    if variant == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    if variant == "sam_sgd":
        return SAMOptimizer(
            model.parameters(),
            base_optimizer_cls=torch.optim.SGD,
            lr=lr_sgd,
            momentum=0.9,
            weight_decay=wd_sgd,
            rho=0.05,
        )
    raise ValueError(f"Unknown ablation variant '{variant}'")


def run_ablation_seed(
    variant: str,
    seed: int,
    epochs: int,
    tr_loader: Any,
    te_loader: Any,
    device: torch.device,
    use_amp: bool,
    smoke_test: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    model = build_vision_model("mlp", smoke_test=smoke_test).to(device)
    opt = _make_ablation_optimizer(variant, model, seed)
    sched_opt = opt.base_optimizer if isinstance(opt, SAMOptimizer) else opt
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(sched_opt, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    amp_ctx_fn, scaler, precision = get_amp_context(device, enabled=use_amp)

    reset_peak_vram(device)
    best_acc = 0.0
    final_acc = 0.0
    final_loss = 0.0
    epoch_secs: List[float] = []

    for _ in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if isinstance(opt, SAMOptimizer):
                opt.zero_grad(set_to_none=True)
                with amp_ctx_fn():
                    loss = criterion(model(x), y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt.base_optimizer)
                else:
                    loss.backward()
                opt.first_step(zero_grad=True)
                with amp_ctx_fn():
                    loss2 = criterion(model(x), y)
                if scaler is not None:
                    scaler.scale(loss2).backward()
                    scaler.unscale_(opt.base_optimizer)
                    opt.second_step(zero_grad=True)
                    scaler.update()
                else:
                    loss2.backward()
                    opt.second_step(zero_grad=True)
            elif variant == "every_step_probe":
                # Explicitly pass closure so event_triggered=False runs extra probe every step
                def _closure() -> torch.Tensor:
                    opt.zero_grad(set_to_none=True)
                    with amp_ctx_fn():
                        l_t = criterion(model(x), y)
                    l_t.backward()
                    return l_t

                opt.step(closure=_closure)
            else:
                opt.zero_grad(set_to_none=True)
                with amp_ctx_fn():
                    loss = criterion(model(x), y)
                loss_val = float(loss.detach().item())
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    if isinstance(opt, OUTCROPOptimizer):
                        opt.step(loss=loss_val)
                    else:
                        opt.step()
                    scaler.update()
                else:
                    loss.backward()
                    if isinstance(opt, OUTCROPOptimizer):
                        opt.step(loss=loss_val)
                    else:
                        opt.step()

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_secs.append(time.perf_counter() - ep_t0)
        te_loss, te_acc = evaluate(model, te_loader, criterion, device, amp_ctx_fn)
        final_loss = te_loss
        final_acc = te_acc
        best_acc = max(best_acc, te_acc)

    tel = opt.get_telemetry() if isinstance(opt, OUTCROPOptimizer) else None
    if tel is not None:
        tel = {
            k: v
            for k, v in tel.items()
            if k not in ("fault_index_history", "ema_fault_index_history", "strike_dip_ratio_history")
        }

    out_record = {
        "variant": variant,
        "seed": seed,
        "epochs": epochs,
        "precision": precision,
        "best_test_acc": best_acc,
        "final_test_acc": final_acc,
        "final_test_loss": final_loss,
        "sec_per_epoch": float(np.mean(epoch_secs)),
        "peak_vram_mb": get_peak_vram_mb(device),
        "telemetry": tel,
    }
    del model, opt, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_record


def consolidate_master_summary(results_dir: Path) -> Dict[str, Any]:
    """Build results/master_summary.json combining all available benchmark JSONs."""
    master: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": get_hardware_profile(),
        "synthetic": None,
        "vision": None,
        "sequence": None,
        "ablations": None,
        "outcrop_maps": None,
    }
    mapping = {
        "synthetic": results_dir / "synthetic_results.json",
        "vision": results_dir / "vision_results.json",
        "sequence": results_dir / "sequence_results.json",
        "ablations": results_dir / "ablation_results.json",
        "outcrop_maps": results_dir / "outcrop_maps.json",
    }
    for key, path in mapping.items():
        if path.exists():
            data = load_json(path)
            if key == "synthetic":
                master[key] = {
                    "meta": data.get("meta"),
                    "aggregate_summary": data.get("aggregate_summary"),
                    "best_lr_summary": data.get("best_lr_summary"),
                    "statistical_tests": data.get("statistical_tests"),
                }
            elif key == "outcrop_maps":
                master[key] = {
                    "meta": data.get("meta"),
                    "summaries": {
                        k: v.get("summary") for k, v in data.get("maps", {}).items() if isinstance(v, dict)
                    },
                }
            else:
                master[key] = {
                    "meta": data.get("meta"),
                    "summary": data.get("summary"),
                    "statistical_tests": data.get("statistical_tests"),
                }
    out_path = results_dir / "master_summary.json"
    save_json(master, out_path)
    return master


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OUTCROP Ablations & Master Summary Consolidation.")
    parser.add_argument("--variants", nargs="+", default=ABLATION_VARIANTS, choices=ABLATION_VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cifar10")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--consolidate-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.consolidate_only:
        consolidate_master_summary(args.output_dir)
        print(f"[ABLATIONS] Consolidated master summary -> {args.output_dir / 'master_summary.json'}")
        return

    device = get_device(prefer_cuda=not args.smoke_test)
    seeds = [0] if args.smoke_test else list(args.seeds)
    epochs = 1 if args.smoke_test else int(args.epochs)
    use_amp = (not args.no_amp) and (device.type == "cuda")

    tr_loader, te_loader = build_vision_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        smoke_test=args.smoke_test,
    )

    seed_dir = args.output_dir / "ablation_seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    runs: Dict[str, List[Dict[str, Any]]] = {}

    for variant in args.variants:
        runs[variant] = []
        for s in seeds:
            ckpt = seed_dir / f"{variant}_seed{s}.json"
            if args.resume and ckpt.exists():
                rec = load_json(ckpt)
                print(f"[RESUME] Loaded {ckpt.name} (best_acc={rec['best_test_acc']:.2f}%)")
            else:
                rec = run_ablation_seed(
                    variant=variant,
                    seed=s,
                    epochs=epochs,
                    tr_loader=tr_loader,
                    te_loader=te_loader,
                    device=device,
                    use_amp=use_amp,
                    smoke_test=args.smoke_test,
                )
                save_json(rec, ckpt)
                print(
                    f"[ABLATION] {variant:18s} | seed={s} | best_acc={rec['best_test_acc']:5.2f}% "
                    f"| sec/ep={rec['sec_per_epoch']:.3f}s"
                )
            runs[variant].append(rec)

    # Compute overhead ratio relative to base sgd_m
    base_sec = (
        float(np.mean([r["sec_per_epoch"] for r in runs["sgd_m"]]))
        if "sgd_m" in runs and runs["sgd_m"]
        else 1.0
    )
    summary: Dict[str, Any] = {}
    for variant, sruns in runs.items():
        m_ba, s_ba = mean_std([r["best_test_acc"] for r in sruns])
        m_fa, s_fa = mean_std([r["final_test_acc"] for r in sruns])
        m_se, s_se = mean_std([r["sec_per_epoch"] for r in sruns])
        m_vr, _ = mean_std([r["peak_vram_mb"] for r in sruns])
        summary[variant] = {
            "num_seeds": len(sruns),
            "best_test_acc_mean": m_ba,
            "best_test_acc_std": s_ba,
            "final_test_acc_mean": m_fa,
            "final_test_acc_std": s_fa,
            "sec_per_epoch_mean": m_se,
            "sec_per_epoch_std": s_se,
            "relative_wall_clock": m_se / max(1e-9, base_sec),
            "peak_vram_mb_mean": m_vr,
            "seed_best_test_accs": [r["best_test_acc"] for r in sruns],
        }

    stat_tests: Dict[str, Any] = {}
    if "outcrop_full" in runs:
        full_accs = [r["best_test_acc"] for r in runs["outcrop_full"]]
        for other in args.variants:
            if other != "outcrop_full" and other in runs:
                stat_tests[f"outcrop_full_vs_{other}"] = paired_significance_test(
                    full_accs, [r["best_test_acc"] for r in runs[other]]
                )

    out_obj = {
        "meta": {
            "model": "mlp",
            "variants": args.variants,
            "seeds": seeds,
            "epochs": epochs,
            "smoke_test": bool(args.smoke_test),
            "hardware": get_hardware_profile(),
        },
        "summary": summary,
        "statistical_tests": stat_tests,
        "runs": runs,
    }
    save_json(out_obj, args.output_dir / "ablation_results.json")
    consolidate_master_summary(args.output_dir)
    print(f"[ABLATIONS] Saved ablation_results.json & master_summary.json -> {args.output_dir}")


if __name__ == "__main__":
    main()
