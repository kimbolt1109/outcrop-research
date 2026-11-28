"""Tier 3 Sequence Benchmark: 4-Layer Causal Transformer LM (RTX 3060).

Evaluates AdamW vs OUTCROP-AdamW at both standard (3e-4) and aggressive spike-stress
(1.5e-3) learning rates on TinyShakespeare (auto-download) with deterministic offline
Induction-Head / Associative-Recall fallback.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import CausalTransformerLM, count_parameters
from src.outcrop_optimizer import OUTCROPOptimizer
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

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DEFAULT_CONFIGS = ["adamw", "outcrop_adamw", "adamw_highlr", "outcrop_adamw_highlr"]


def generate_induction_corpus(num_tokens: int = 300_000, vocab_size: int = 64, seed: int = 2026) -> np.ndarray:
    """Deterministic algorithmic Induction-Head / Associative-Recall token sequence."""
    rng = np.random.default_rng(seed)
    tokens = np.empty(num_tokens, dtype=np.int64)
    # Tokens 0..31: keys/values, 32..61: filler, 62: MARKER, 63: SEP
    marker, sep = vocab_size - 2, vocab_size - 1
    pos = 0
    while pos < num_tokens:
        # Emit a key-value associative table followed by recall queries
        n_pairs = int(rng.integers(4, 10))
        keys = rng.choice(32, size=n_pairs, replace=False)
        vals = rng.integers(0, 32, size=n_pairs)
        seq: List[int] = [sep]
        for k, v in zip(keys, vals):
            seq.extend([marker, int(k), int(v)])
        # Distractor filler
        n_fill = int(rng.integers(6, 18))
        seq.extend(rng.integers(32, vocab_size - 2, size=n_fill).tolist())
        # Recall queries (triggers sharp induction-head phase transition)
        for q_idx in rng.permutation(n_pairs)[: max(2, n_pairs // 2)]:
            seq.extend([marker, int(keys[q_idx]), int(vals[q_idx])])
        take = min(len(seq), num_tokens - pos)
        tokens[pos : pos + take] = seq[:take]
        pos += take
    return tokens


def load_sequence_corpus(
    data_dir: Path, dataset_mode: str, smoke_test: bool
) -> Tuple[np.ndarray, int, str]:
    """Load TinyShakespeare or deterministic Induction-Head fallback."""
    if smoke_test:
        return generate_induction_corpus(num_tokens=2048, vocab_size=64, seed=7), 64, "induction_smoke"

    if dataset_mode in ("auto", "tinyshakespeare"):
        txt_path = data_dir / "input.txt"
        data_dir.mkdir(parents=True, exist_ok=True)
        if not txt_path.exists():
            try:
                urllib.request.urlretrieve(TINYSHAKESPEARE_URL, str(txt_path))
            except Exception:
                if dataset_mode == "tinyshakespeare":
                    raise
        if txt_path.exists() and txt_path.stat().st_size > 100_000:
            text = txt_path.read_text(encoding="utf-8")
            chars = sorted(set(text))
            stoi = {ch: i for i, ch in enumerate(chars)}
            arr = np.fromiter((stoi[c] for c in text), dtype=np.int64, count=len(text))
            return arr, len(chars), "tinyshakespeare"

    return generate_induction_corpus(num_tokens=600_000, vocab_size=64, seed=2026), 64, "induction_fallback"


class ChunkedTokenDataset(Dataset):
    """Non-overlapping contiguous token chunks for causal LM training."""

    def __init__(self, tokens: np.ndarray, seq_len: int) -> None:
        self.seq_len = int(seq_len)
        n_chunks = max(1, (len(tokens) - 1) // self.seq_len)
        usable = n_chunks * self.seq_len + 1
        self.data = torch.from_numpy(tokens[:usable].copy())
        self.n_chunks = n_chunks

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = idx * self.seq_len
        x = self.data[s : s + self.seq_len]
        y = self.data[s + 1 : s + self.seq_len + 1]
        return x, y


def build_seq_optimizer(cfg_name: str, model: nn.Module) -> Tuple[Any, Dict[str, Any]]:
    is_high = cfg_name.endswith("_highlr")
    lr = 1.5e-3 if is_high else 3e-4
    wd = 0.1
    if cfg_name.startswith("outcrop_adamw"):
        opt = OUTCROPOptimizer(
            model.parameters(), lr=lr, base_optimizer="adamw", betas=(0.9, 0.95), weight_decay=wd
        )
        meta = {"lr": lr, "betas": [0.9, 0.95], "weight_decay": wd, "type": "outcrop_adamw"}
    elif cfg_name.startswith("adamw"):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd)
        meta = {"lr": lr, "betas": [0.9, 0.95], "weight_decay": wd, "type": "adamw"}
    else:
        raise ValueError(f"Unknown sequence optimizer config '{cfg_name}'")
    return opt, meta


@torch.no_grad()
def eval_lm(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, amp_ctx_fn: Any
) -> Tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    tok_sum = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx_fn():
            logits = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        n = y.numel()
        loss_sum += float(loss.item()) * n
        tok_sum += n
    avg_loss = loss_sum / max(1, tok_sum)
    ppl = math.exp(min(20.0, avg_loss))
    return avg_loss, ppl


def train_sequence_run(
    cfg_name: str,
    seed: int,
    tokens: np.ndarray,
    vocab_size: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
    smoke_test: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    grad_accum = max(1, int(grad_accum))
    split = int(0.9 * len(tokens))
    tr_ds = ChunkedTokenDataset(tokens[:split], seq_len=seq_len)
    va_ds = ChunkedTokenDataset(tokens[split:], seq_len=seq_len)
    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = CausalTransformerLM(
        vocab_size=vocab_size,
        d_model=64 if smoke_test else 256,
        n_heads=4,
        n_layers=2 if smoke_test else 4,
        max_seq_len=seq_len,
        dropout=0.1,
    ).to(device)
    n_params = count_parameters(model)
    opt, opt_cfg = build_seq_optimizer(cfg_name, model)

    steps_per_epoch = max(1, math.ceil(len(tr_loader) / float(grad_accum)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    criterion = nn.CrossEntropyLoss()
    amp_ctx_fn, scaler, precision = get_amp_context(device, enabled=use_amp)

    reset_peak_vram(device)
    history: List[Dict[str, Any]] = []
    step_losses: List[float] = []
    spike_steps: List[int] = []
    best_val_loss = float("inf")
    ema_loss: Optional[float] = None
    global_step = 0
    t_start = time.perf_counter()

    max_batches = 2 if smoke_test else len(tr_loader)

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        tr_loss_sum = 0.0
        n_batches = 0
        ep_spikes = 0
        accum_loss = 0.0
        micro_count = 0
        opt.zero_grad(set_to_none=True)

        for b_idx, (x, y) in enumerate(tr_loader):
            if b_idx >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with amp_ctx_fn():
                logits = model(x)
                raw_loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss = raw_loss / float(grad_accum)
            loss_val = float(raw_loss.detach().item())
            accum_loss += loss_val
            micro_count += 1
            tr_loss_sum += loss_val
            n_batches += 1

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            is_last_batch = (b_idx + 1) >= max_batches or (b_idx + 1) == len(tr_loader)
            if micro_count >= grad_accum or is_last_batch:
                global_step += 1
                step_loss = accum_loss / float(max(1, micro_count))
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if isinstance(opt, OUTCROPOptimizer):
                        opt.step(loss=step_loss)
                    else:
                        opt.step()
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if isinstance(opt, OUTCROPOptimizer):
                        opt.step(loss=step_loss)
                    else:
                        opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()

                if ema_loss is None:
                    ema_loss = step_loss
                else:
                    if math.isfinite(step_loss) and step_loss > ema_loss * 1.25 + 0.1:
                        ep_spikes += 1
                        spike_steps.append(global_step)
                    ema_loss = 0.95 * ema_loss + 0.05 * (step_loss if math.isfinite(step_loss) else ema_loss)

                if len(step_losses) < 2000:
                    step_losses.append(step_loss)
                accum_loss = 0.0
                micro_count = 0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - ep_t0
        val_loss, val_ppl = eval_lm(model, va_loader, criterion, device, amp_ctx_fn)
        best_val_loss = min(best_val_loss, val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss_sum / max(1, n_batches),
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "epoch_sec": ep_sec,
                "loss_spikes": ep_spikes,
            }
        )

    total_sec = time.perf_counter() - t_start
    peak_vram_mb = get_peak_vram_mb(device)
    sec_per_epoch = float(np.mean([h["epoch_sec"] for h in history])) if history else 0.0
    tel = opt.get_telemetry() if isinstance(opt, OUTCROPOptimizer) else None
    if tel is not None:
        tel = {
            k: v
            for k, v in tel.items()
            if k not in ("fault_index_history", "ema_fault_index_history", "strike_dip_ratio_history")
        }

    out_record = {
        "config": cfg_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "num_params": n_params,
        "precision": precision,
        "optimizer_config": opt_cfg,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "final_val_ppl": history[-1]["val_ppl"],
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(20.0, best_val_loss)),
        "total_loss_spikes": len(spike_steps),
        "spike_steps": spike_steps[:200],
        "sec_per_epoch": sec_per_epoch,
        "total_wall_clock_sec": total_sec,
        "peak_vram_mb": peak_vram_mb,
        "telemetry": tel,
        "history": history,
        "step_losses": step_losses,
    }
    del model, opt, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tier 3 Causal Transformer Sequence Benchmark (RTX 3060 6GB safe).")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=DEFAULT_CONFIGS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2, help="Micro-batch accumulation steps (32x2 = effective bs 64).")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--dataset", choices=["auto", "tinyshakespeare", "induction"], default="auto")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "tinyshakespeare")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--num-workers", type=int, default=default_num_workers())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(prefer_cuda=not args.smoke_test)
    seeds = [0] if args.smoke_test else list(args.seeds)
    epochs = 1 if args.smoke_test else int(args.epochs)
    seq_len = 32 if args.smoke_test else int(args.seq_len)
    batch_size = 4 if args.smoke_test else int(args.batch_size)
    grad_accum = 1 if args.smoke_test else int(args.grad_accum)
    use_amp = (not args.no_amp) and (device.type == "cuda")

    tokens, vocab_size, corpus_name = load_sequence_corpus(
        data_dir=args.data_dir, dataset_mode=args.dataset, smoke_test=args.smoke_test
    )
    seed_dir = args.output_dir / "sequence_seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)

    runs: Dict[str, List[Dict[str, Any]]] = {}
    for cfg in args.configs:
        runs[cfg] = []
        for s in seeds:
            ckpt = seed_dir / f"{cfg}_seed{s}.json"
            if args.resume and ckpt.exists():
                rec = load_json(ckpt)
                print(f"[RESUME] Loaded {ckpt.name} (best_val_loss={rec['best_val_loss']:.4f})")
            else:
                rec = train_sequence_run(
                    cfg_name=cfg,
                    seed=s,
                    tokens=tokens,
                    vocab_size=vocab_size,
                    epochs=epochs,
                    batch_size=batch_size,
                    grad_accum=grad_accum,
                    seq_len=seq_len,
                    num_workers=0 if args.smoke_test else args.num_workers,
                    device=device,
                    use_amp=use_amp,
                    smoke_test=args.smoke_test,
                )
                save_json(rec, ckpt)
                print(
                    f"[SEQ] {cfg:20s} | seed={s} | best_val_loss={rec['best_val_loss']:.4f} "
                    f"| ppl={rec['best_val_ppl']:.2f} | spikes={rec['total_loss_spikes']} "
                    f"| sec/ep={rec['sec_per_epoch']:.2f}s | vram={rec['peak_vram_mb']:.0f}MB"
                )
            runs[cfg].append(rec)

    summary: Dict[str, Any] = {}
    for cfg, seed_runs in runs.items():
        m_vl, s_vl = mean_std([r["best_val_loss"] for r in seed_runs])
        m_pp, s_pp = mean_std([r["best_val_ppl"] for r in seed_runs])
        m_sp, s_sp = mean_std([float(r["total_loss_spikes"]) for r in seed_runs])
        m_se, s_se = mean_std([r["sec_per_epoch"] for r in seed_runs])
        m_vr, _ = mean_std([r["peak_vram_mb"] for r in seed_runs])
        entry: Dict[str, Any] = {
            "num_seeds": len(seed_runs),
            "best_val_loss_mean": m_vl,
            "best_val_loss_std": s_vl,
            "best_val_ppl_mean": m_pp,
            "best_val_ppl_std": s_pp,
            "loss_spikes_mean": m_sp,
            "loss_spikes_std": s_sp,
            "sec_per_epoch_mean": m_se,
            "sec_per_epoch_std": s_se,
            "peak_vram_mb_mean": m_vr,
            "seed_best_val_losses": [r["best_val_loss"] for r in seed_runs],
        }
        if seed_runs and seed_runs[0].get("telemetry"):
            entry["fault_trigger_rate_mean"] = float(
                np.mean([r["telemetry"]["fault_trigger_rate"] for r in seed_runs])
            )
            entry["strike_to_dip_ratio_mean"] = float(
                np.mean([r["telemetry"]["mean_strike_to_dip_ratio"] for r in seed_runs])
            )
        summary[cfg] = entry

    stat_tests: Dict[str, Any] = {}
    if "outcrop_adamw" in runs and "adamw" in runs:
        stat_tests["outcrop_adamw_vs_adamw"] = paired_significance_test(
            [r["best_val_loss"] for r in runs["outcrop_adamw"]],
            [r["best_val_loss"] for r in runs["adamw"]],
        )
    if "outcrop_adamw_highlr" in runs and "adamw_highlr" in runs:
        stat_tests["outcrop_adamw_highlr_vs_adamw_highlr"] = paired_significance_test(
            [r["best_val_loss"] for r in runs["outcrop_adamw_highlr"]],
            [r["best_val_loss"] for r in runs["adamw_highlr"]],
        )

    out_obj = {
        "meta": {
            "corpus": corpus_name,
            "vocab_size": vocab_size,
            "num_tokens": int(len(tokens)),
            "seq_len": seq_len,
            "batch_size": batch_size,
            "epochs": epochs,
            "seeds": seeds,
            "configs": args.configs,
            "smoke_test": bool(args.smoke_test),
            "hardware": get_hardware_profile(),
        },
        "summary": summary,
        "statistical_tests": stat_tests,
        "runs": runs,
    }
    out_path = args.output_dir / "sequence_results.json"
    save_json(out_obj, out_path)
    print(f"[SEQ] Saved aggregated sequence results -> {out_path}")


if __name__ == "__main__":
    main()
