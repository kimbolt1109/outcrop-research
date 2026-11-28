"""High-Resolution 2D Outcrop Landscape Diagnostics (Loss Contours x ReLU Strata x Faults).

Trains matched SGD+Momentum vs OUTCROP-SGD trajectories from identical initial weights,
builds the shared 2D trajectory PCA geological cross-section, scans Loss, ReLU Polytope
Hamming Strata, and Fault Intensity across a configurable grid (41x41 on PC-2 RTX 3060,
7x7 in --smoke-test), and saves results to `results/outcrop_maps.json`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_vision import build_vision_loaders, build_vision_model
from src.outcrop_mapper import (
    OutcropMapper,
    compute_trajectory_pca_basis,
    flatten_params,
    project_trajectory,
)
from src.outcrop_optimizer import OUTCROPOptimizer
from src.utils import default_num_workers, get_device, get_hardware_profile, save_json, set_seed


def _collect_trajectory_pair(
    model_name: str,
    tr_loader: Any,
    device: torch.device,
    steps: int,
    snap_every: int,
    seed: int,
    smoke_test: bool,
) -> Tuple[nn.Module, List[torch.Tensor], List[torch.Tensor], List[float], List[float], List[int]]:
    """Run SGD+Momentum and OUTCROP-SGD from identical init and capture parameter snapshots."""
    set_seed(seed)
    base_model = build_vision_model(model_name, smoke_test=smoke_test).to(device)
    m_sgd = copy.deepcopy(base_model).to(device)
    m_out = copy.deepcopy(base_model).to(device)

    lr = 0.05 if model_name == "resnet18" else 0.025
    opt_sgd = torch.optim.SGD(m_sgd.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    opt_out = OUTCROPOptimizer(m_out.parameters(), lr=lr, base_optimizer="sgd", momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    snaps_sgd: List[torch.Tensor] = [flatten_params(m_sgd)]
    snaps_out: List[torch.Tensor] = [flatten_params(m_out)]
    losses_sgd: List[float] = []
    losses_out: List[float] = []
    fault_snap_indices: List[int] = []

    loader_iter = iter(tr_loader)
    prev_fault_count = 0
    for step_idx in range(1, steps + 1):
        try:
            x, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(tr_loader)
            x, y = next(loader_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        m_sgd.train()
        opt_sgd.zero_grad(set_to_none=True)
        ls = criterion(m_sgd(x), y)
        ls.backward()
        opt_sgd.step()
        losses_sgd.append(float(ls.detach().item()))

        m_out.train()
        opt_out.zero_grad(set_to_none=True)
        lo = criterion(m_out(x), y)
        lo.backward()
        opt_out.step(loss=float(lo.detach().item()))
        losses_out.append(float(lo.detach().item()))

        cur_fc = opt_out.get_telemetry()["fault_trigger_count"]
        triggered_recently = cur_fc > prev_fault_count
        prev_fault_count = cur_fc

        if step_idx % snap_every == 0 or step_idx == steps:
            snaps_sgd.append(flatten_params(m_sgd))
            snaps_out.append(flatten_params(m_out))
            if triggered_recently:
                fault_snap_indices.append(len(snaps_out) - 1)

    return m_out, snaps_sgd, snaps_out, losses_sgd, losses_out, fault_snap_indices


def scan_model_outcrop(
    model_name: str,
    tr_loader: Any,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
    device: torch.device,
    grid_size: int,
    steps: int,
    snap_every: int,
    seed: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model, snaps_sgd, snaps_out, losses_sgd, losses_out, fault_snaps = _collect_trajectory_pair(
        model_name=model_name,
        tr_loader=tr_loader,
        device=device,
        steps=steps,
        snap_every=snap_every,
        seed=seed,
        smoke_test=smoke_test,
    )
    combined = snaps_sgd + snaps_out
    center, e1, e2 = compute_trajectory_pca_basis(combined)
    traj_sgd_2d = project_trajectory(snaps_sgd, center, e1, e2)
    traj_out_2d = project_trajectory(snaps_out, center, e1, e2)

    all_pts = np.asarray(traj_sgd_2d + traj_out_2d, dtype=np.float64)
    xmin, xmax = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    ymin, ymax = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    pad_x = max(0.25, 0.35 * (xmax - xmin))
    pad_y = max(0.25, 0.35 * (ymax - ymin))

    mapper = OutcropMapper(model=model, loss_fn=nn.CrossEntropyLoss(), device=device)
    grid_data = mapper.scan_2d(
        center=center,
        e1=e1,
        e2=e2,
        probe_inputs=probe_x,
        probe_targets=probe_y,
        grid_size=grid_size,
        span_x=(xmin - pad_x, xmax + pad_x),
        span_y=(ymin - pad_y, ymax + pad_y),
    )
    elapsed = time.perf_counter() - t0
    grid_data["model"] = model_name
    grid_data["scan_wall_clock_sec"] = elapsed
    grid_data["traj_sgd_2d"] = traj_sgd_2d
    grid_data["traj_outcrop_2d"] = traj_out_2d
    grid_data["fault_snap_indices"] = fault_snaps
    grid_data["losses_sgd"] = losses_sgd
    grid_data["losses_outcrop"] = losses_out
    del model, mapper
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return grid_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="High-Res 2D Geological Outcrop Loss Landscape Scanner (RTX 3060 6GB safe).")
    parser.add_argument("--models", nargs="+", default=["mlp", "resnet18"], choices=["mlp", "resnet18"])
    parser.add_argument("--grid-size", type=int, default=41)
    parser.add_argument("--traj-steps", type=int, default=400)
    parser.add_argument("--snap-every", type=int, default=10)
    parser.add_argument("--probe-batch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cifar10")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(prefer_cuda=not args.smoke_test)
    grid_size = 7 if args.smoke_test else int(args.grid_size)
    traj_steps = 4 if args.smoke_test else int(args.traj_steps)
    snap_every = 1 if args.smoke_test else int(args.snap_every)
    models = ["mlp"] if args.smoke_test else list(args.models)

    tr_loader, te_loader = build_vision_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        smoke_test=args.smoke_test,
    )

    # Build deterministic fixed probe batch
    xs, ys = [], []
    collected = 0
    target_probe = 8 if args.smoke_test else int(args.probe_batch_size)
    for bx, by in te_loader:
        xs.append(bx)
        ys.append(by)
        collected += by.size(0)
        if collected >= target_probe:
            break
    probe_x = torch.cat(xs, dim=0)[:target_probe]
    probe_y = torch.cat(ys, dim=0)[:target_probe]

    maps: Dict[str, Any] = {}
    for m_name in models:
        print(f"[OUTCROP MAP] Scanning {m_name} at {grid_size}x{grid_size} on {device}...")
        maps[m_name] = scan_model_outcrop(
            model_name=m_name,
            tr_loader=tr_loader,
            probe_x=probe_x,
            probe_y=probe_y,
            device=device,
            grid_size=grid_size,
            steps=traj_steps,
            snap_every=snap_every,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
        s = maps[m_name]["summary"]
        print(
            f"[OUTCROP MAP] {m_name}: loss=[{s['loss_min']:.3f}, {s['loss_max']:.3f}], "
            f"mean_strata={s['mean_hamming_strata']:.4f}, max_fault={s['max_fault_intensity']:.3f} "
            f"({maps[m_name]['scan_wall_clock_sec']:.1f}s)"
        )

    out_obj = {
        "meta": {
            "models": models,
            "grid_size": grid_size,
            "traj_steps": traj_steps,
            "probe_batch_size": int(probe_x.size(0)),
            "seed": args.seed,
            "smoke_test": bool(args.smoke_test),
            "hardware": get_hardware_profile(),
        },
        "maps": maps,
    }
    out_path = args.output_dir / "outcrop_maps.json"
    save_json(out_obj, out_path)
    print(f"[OUTCROP MAP] Saved -> {out_path}")


if __name__ == "__main__":
    main()
