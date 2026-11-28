"""Tier 2 Vision Benchmarks: CIFAR-10 PreAct-ResNet-18 & Deep Narrow ReLU-MLP (RTX 3060).

Features:
- Checkpoint-resumable per-seed JSON outputs (`--resume`).
- Automatic CUDA BF16/FP16 AMP, wall-clock sec/epoch, peak GPU VRAM, and loss-spike logging.
- Cross-platform Windows/Linux safe DataLoader (`if __name__ == "__main__":`, OS-aware num_workers).
- Fast CPU `--smoke-test` mode (1 epoch, 2 synthetic batches, <5 seconds).
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import DeepNarrowReLUMLP, PreActResNet18, count_parameters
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

DEFAULT_MODELS = ["resnet18", "mlp"]
DEFAULT_OPTIMIZERS = ["sgd_m", "adamw", "sam_sgd", "outcrop_sgd", "outcrop_adamw"]


def build_vision_loaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    smoke_test: bool,
) -> Tuple[DataLoader, DataLoader]:
    """Build CIFAR-10 DataLoaders (or tiny synthetic loaders in --smoke-test mode)."""
    if smoke_test:
        gen = torch.Generator().manual_seed(123)
        x_tr = torch.randn(16, 3, 32, 32, generator=gen)
        y_tr = torch.randint(0, 10, (16,), generator=gen)
        x_te = torch.randn(16, 3, 32, 32, generator=gen)
        y_te = torch.randint(0, 10, (16,), generator=gen)
        tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8, shuffle=True, num_workers=0)
        te_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=8, shuffle=False, num_workers=0)
        return tr_loader, te_loader

    import torchvision
    import torchvision.transforms as T

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    tr_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    te_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    data_dir.mkdir(parents=True, exist_ok=True)
    tr_ds = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=tr_tf)
    te_ds = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=te_tf)

    pin = torch.cuda.is_available()
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=True
    )
    te_loader = DataLoader(
        te_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    return tr_loader, te_loader


def build_vision_model(model_name: str, smoke_test: bool) -> nn.Module:
    if model_name == "resnet18":
        return PreActResNet18(num_classes=10, width_mult=0.25 if smoke_test else 1.0)
    if model_name == "mlp":
        return DeepNarrowReLUMLP(
            in_dim=3 * 32 * 32,
            hidden_dim=64 if smoke_test else 128,
            bottleneck_dim=32 if smoke_test else 64,
            depth=4 if smoke_test else 10,
            num_classes=10,
        )
    raise ValueError(f"Unknown vision model '{model_name}'")


def build_vision_optimizer(
    opt_name: str, model: nn.Module, model_name: str
) -> Tuple[Any, Dict[str, Any]]:
    """Build matched-hyperparameter optimizer for fair baseline comparison."""
    is_resnet = model_name == "resnet18"
    sgd_lr = 0.1 if is_resnet else 0.02
    sgd_wd = 5e-4 if is_resnet else 1e-4
    adam_lr = 1e-3
    adam_wd = 1e-2 if is_resnet else 1e-3

    if opt_name == "sgd_m":
        opt = torch.optim.SGD(model.parameters(), lr=sgd_lr, momentum=0.9, weight_decay=sgd_wd)
        cfg = {"lr": sgd_lr, "momentum": 0.9, "weight_decay": sgd_wd}
    elif opt_name == "sam_sgd":
        opt = SAMOptimizer(
            model.parameters(),
            base_optimizer_cls=torch.optim.SGD,
            lr=sgd_lr,
            momentum=0.9,
            weight_decay=sgd_wd,
            rho=0.05,
        )
        cfg = {"lr": sgd_lr, "momentum": 0.9, "weight_decay": sgd_wd, "rho": 0.05}
    elif opt_name == "outcrop_sgd":
        opt = OUTCROPOptimizer(
            model.parameters(),
            lr=sgd_lr,
            base_optimizer="sgd",
            momentum=0.9,
            weight_decay=sgd_wd,
        )
        cfg = {"lr": sgd_lr, "momentum": 0.9, "weight_decay": sgd_wd, "base": "sgd"}
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=adam_lr, betas=(0.9, 0.999), weight_decay=adam_wd)
        cfg = {"lr": adam_lr, "betas": [0.9, 0.999], "weight_decay": adam_wd}
    elif opt_name == "outcrop_adamw":
        opt = OUTCROPOptimizer(
            model.parameters(),
            lr=adam_lr,
            base_optimizer="adamw",
            betas=(0.9, 0.999),
            weight_decay=adam_wd,
        )
        cfg = {"lr": adam_lr, "betas": [0.9, 0.999], "weight_decay": adam_wd, "base": "adamw"}
    else:
        raise ValueError(f"Unknown optimizer '{opt_name}'")
    return opt, cfg


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, amp_ctx_fn: Any
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx_fn():
            logits = model(x)
            loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += bs
    return total_loss / max(1, total), 100.0 * correct / max(1, total)


def train_one_run(
    model_name: str,
    opt_name: str,
    seed: int,
    epochs: int,
    tr_loader: DataLoader,
    te_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    smoke_test: bool,
) -> Dict[str, Any]:
    """Train one (model, optimizer, seed) vision run and return verified metrics."""
    set_seed(seed)
    model = build_vision_model(model_name, smoke_test=smoke_test).to(device)
    n_params = count_parameters(model)
    opt, opt_cfg = build_vision_optimizer(opt_name, model, model_name)
    sched_opt = opt.base_optimizer if isinstance(opt, SAMOptimizer) else opt
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(sched_opt, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()
    amp_ctx_fn, scaler, precision = get_amp_context(device, enabled=use_amp)

    reset_peak_vram(device)
    history: List[Dict[str, Any]] = []
    best_test_acc = 0.0
    total_spikes = 0
    ema_batch_loss: Optional[float] = None
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0
        ep_spikes = 0

        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            if isinstance(opt, SAMOptimizer):
                opt.zero_grad(set_to_none=True)
                with amp_ctx_fn():
                    logits = model(x)
                    loss = criterion(logits, y)
                loss_val = float(loss.detach().item())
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
            else:
                opt.zero_grad(set_to_none=True)
                with amp_ctx_fn():
                    logits = model(x)
                    loss = criterion(logits, y)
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

            if ema_batch_loss is None:
                ema_batch_loss = loss_val
            else:
                if math.isfinite(loss_val) and loss_val > 1.5 * ema_batch_loss + 0.15:
                    ep_spikes += 1
                    total_spikes += 1
                ema_batch_loss = 0.95 * ema_batch_loss + 0.05 * (
                    loss_val if math.isfinite(loss_val) else ema_batch_loss
                )

            bs = y.size(0)
            tr_loss_sum += loss_val * bs
            tr_correct += int((logits.detach().argmax(dim=1) == y).sum().item())
            tr_total += bs

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - ep_t0
        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = 100.0 * tr_correct / max(1, tr_total)
        te_loss, te_acc = evaluate(model, te_loader, criterion, device, amp_ctx_fn)
        best_test_acc = max(best_test_acc, te_acc)

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "test_loss": te_loss,
                "test_acc": te_acc,
                "epoch_sec": ep_sec,
                "loss_spikes": ep_spikes,
            }
        )

    total_sec = time.perf_counter() - t_start
    peak_vram_mb = get_peak_vram_mb(device)
    sec_per_epoch = float(np.mean([h["epoch_sec"] for h in history])) if history else 0.0

    telemetry = opt.get_telemetry() if isinstance(opt, OUTCROPOptimizer) else None
    if telemetry is not None:
        # Keep concise telemetry in per-seed JSON
        telemetry = {
            k: v
            for k, v in telemetry.items()
            if k not in ("fault_index_history", "ema_fault_index_history", "strike_dip_ratio_history")
        }

    out_record = {
        "model": model_name,
        "optimizer": opt_name,
        "seed": seed,
        "epochs": epochs,
        "num_params": n_params,
        "precision": precision,
        "optimizer_config": opt_cfg,
        "final_train_loss": history[-1]["train_loss"],
        "final_train_acc": history[-1]["train_acc"],
        "final_test_loss": history[-1]["test_loss"],
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": best_test_acc,
        "total_loss_spikes": total_spikes,
        "sec_per_epoch": sec_per_epoch,
        "total_wall_clock_sec": total_sec,
        "peak_vram_mb": peak_vram_mb,
        "telemetry": telemetry,
        "history": history,
    }
    del model, opt, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_record


def aggregate_vision_results(
    runs: Dict[str, Dict[str, List[Dict[str, Any]]]],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    stat_tests: Dict[str, Any] = {}

    for m_name, opt_map in runs.items():
        summary[m_name] = {}
        stat_tests[m_name] = {}
        per_opt_best_accs: Dict[str, List[float]] = {}
        for o_name, seed_runs in opt_map.items():
            best_accs = [r["best_test_acc"] for r in seed_runs]
            final_accs = [r["final_test_acc"] for r in seed_runs]
            final_losses = [r["final_test_loss"] for r in seed_runs]
            sec_eps = [r["sec_per_epoch"] for r in seed_runs]
            vrams = [r["peak_vram_mb"] for r in seed_runs]
            spikes = [float(r["total_loss_spikes"]) for r in seed_runs]
            per_opt_best_accs[o_name] = best_accs

            m_ba, s_ba = mean_std(best_accs)
            m_fa, s_fa = mean_std(final_accs)
            m_fl, s_fl = mean_std(final_losses)
            m_sec, s_sec = mean_std(sec_eps)
            m_vr, _ = mean_std(vrams)
            m_sp, s_sp = mean_std(spikes)

            entry: Dict[str, Any] = {
                "num_seeds": len(seed_runs),
                "best_test_acc_mean": m_ba,
                "best_test_acc_std": s_ba,
                "final_test_acc_mean": m_fa,
                "final_test_acc_std": s_fa,
                "final_test_loss_mean": m_fl,
                "final_test_loss_std": s_fl,
                "sec_per_epoch_mean": m_sec,
                "sec_per_epoch_std": s_sec,
                "peak_vram_mb_mean": m_vr,
                "loss_spikes_mean": m_sp,
                "loss_spikes_std": s_sp,
                "seed_best_test_accs": best_accs,
            }
            if seed_runs and seed_runs[0].get("telemetry"):
                entry["fault_trigger_rate_mean"] = float(
                    np.mean([r["telemetry"]["fault_trigger_rate"] for r in seed_runs])
                )
                entry["strike_to_dip_ratio_mean"] = float(
                    np.mean([r["telemetry"]["mean_strike_to_dip_ratio"] for r in seed_runs])
                )
            summary[m_name][o_name] = entry

        if "outcrop_sgd" in per_opt_best_accs and "sgd_m" in per_opt_best_accs:
            stat_tests[m_name]["outcrop_sgd_vs_sgd_m"] = paired_significance_test(
                per_opt_best_accs["outcrop_sgd"], per_opt_best_accs["sgd_m"]
            )
        if "outcrop_sgd" in per_opt_best_accs and "sam_sgd" in per_opt_best_accs:
            stat_tests[m_name]["outcrop_sgd_vs_sam_sgd"] = paired_significance_test(
                per_opt_best_accs["outcrop_sgd"], per_opt_best_accs["sam_sgd"]
            )
        if "outcrop_adamw" in per_opt_best_accs and "adamw" in per_opt_best_accs:
            stat_tests[m_name]["outcrop_adamw_vs_adamw"] = paired_significance_test(
                per_opt_best_accs["outcrop_adamw"], per_opt_best_accs["adamw"]
            )

    return {
        "meta": meta,
        "summary": summary,
        "statistical_tests": stat_tests,
        "runs": runs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tier 2 Vision Benchmarks (CIFAR-10 ResNet-18 + Deep MLP).")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    parser.add_argument("--optimizers", nargs="+", default=DEFAULT_OPTIMIZERS, choices=DEFAULT_OPTIMIZERS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs-resnet", type=int, default=60)
    parser.add_argument("--epochs-mlp", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cifar10")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(prefer_cuda=not args.smoke_test)
    seeds = [0] if args.smoke_test else list(args.seeds)
    use_amp = (not args.no_amp) and (device.type == "cuda")

    tr_loader, te_loader = build_vision_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        smoke_test=args.smoke_test,
    )

    seed_dir = args.output_dir / "vision_seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    all_runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for m_name in args.models:
        all_runs[m_name] = {}
        epochs = 1 if args.smoke_test else (args.epochs_resnet if m_name == "resnet18" else args.epochs_mlp)
        for o_name in args.optimizers:
            all_runs[m_name][o_name] = []
            for s in seeds:
                ckpt_json = seed_dir / f"{m_name}_{o_name}_seed{s}.json"
                if args.resume and ckpt_json.exists():
                    rec = load_json(ckpt_json)
                    print(f"[RESUME] Loaded {ckpt_json.name} (best_acc={rec['best_test_acc']:.2f}%)")
                else:
                    rec = train_one_run(
                        model_name=m_name,
                        opt_name=o_name,
                        seed=s,
                        epochs=epochs,
                        tr_loader=tr_loader,
                        te_loader=te_loader,
                        device=device,
                        use_amp=use_amp,
                        smoke_test=args.smoke_test,
                    )
                    save_json(rec, ckpt_json)
                    print(
                        f"[VISION] {m_name:8s} | {o_name:13s} | seed={s} "
                        f"| best_acc={rec['best_test_acc']:5.2f}% | sec/ep={rec['sec_per_epoch']:.2f}s "
                        f"| spikes={rec['total_loss_spikes']} | vram={rec['peak_vram_mb']:.0f}MB"
                    )
                all_runs[m_name][o_name].append(rec)

    meta = {
        "models": args.models,
        "optimizers": args.optimizers,
        "seeds": seeds,
        "batch_size": args.batch_size,
        "smoke_test": bool(args.smoke_test),
        "hardware": get_hardware_profile(),
    }
    agg = aggregate_vision_results(all_runs, meta)
    out_path = args.output_dir / "vision_results.json"
    save_json(agg, out_path)
    print(f"[VISION] Saved aggregated results -> {out_path}")


if __name__ == "__main__":
    main()
