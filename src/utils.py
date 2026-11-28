"""Shared utilities: deterministic seeding, AMP, hardware profiling, JSON I/O, statistics."""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import random
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, else CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def default_num_workers() -> int:
    """Return OS-safe default DataLoader num_workers (0 on Windows, 2 on Linux/macOS)."""
    return 0 if platform.system() == "Windows" else 2


def get_amp_context(
    device: torch.device, enabled: bool = True
) -> Tuple[Any, Optional[torch.amp.GradScaler], str]:
    """Return (autocast_context_factory, grad_scaler, precision_label)."""
    if not enabled or device.type != "cuda":
        return (lambda: contextlib.nullcontext()), None, "fp32"

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    precision = "bf16" if use_bf16 else "fp16"

    def _ctx():
        return torch.amp.autocast("cuda", dtype=dtype)

    scaler = None if use_bf16 else torch.amp.GradScaler("cuda")
    return _ctx, scaler, precision


def reset_peak_vram(device: torch.device) -> None:
    """Reset PyTorch CUDA peak memory statistics when running on GPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_vram_mb(device: torch.device) -> float:
    """Return peak allocated GPU VRAM in MiB (0.0 on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return 0.0


def get_hardware_profile() -> Dict[str, Any]:
    """Collect reproducible host hardware & PyTorch runtime metadata."""
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)
        if cuda_avail
        else 0.0
    )
    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda_avail else False,
        "cpu_count": os.cpu_count() or 1,
    }


def _to_json_compatible(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_compatible(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _to_json_compatible(obj.detach().cpu().tolist())
    return obj


def save_json(data: Any, path: Path | str) -> Path:
    """Atomically save JSON with explicit UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_to_json_compatible(data), indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target


def load_json(path: Path | str) -> Any:
    """Load JSON file using explicit UTF-8 encoding."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """Return (mean, sample std with ddof=1 if n>1 else 0.0)."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return m, s


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_significance_test(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Compute paired two-sided t-test and Wilcoxon signed-rank test with scipy fallback."""
    a = np.asarray(list(x), dtype=np.float64)
    b = np.asarray(list(y), dtype=np.float64)
    n = min(a.size, b.size)
    if n < 2:
        return {
            "n": int(n),
            "mean_diff": float(np.mean(a - b)) if n == 1 else 0.0,
            "t_stat": None,
            "p_value_ttest": None,
            "wilcoxon_stat": None,
            "p_value_wilcoxon": None,
            "backend": "insufficient_n",
        }

    diff = a[:n] - b[:n]
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))

    try:
        from scipy import stats as sp_stats  # type: ignore

        if std_d == 0.0:
            t_stat, p_t = (0.0, 1.0) if mean_d == 0.0 else (math.copysign(float("inf"), mean_d), 0.0)
        else:
            res_t = sp_stats.ttest_rel(a[:n], b[:n])
            t_stat, p_t = float(res_t.statistic), float(res_t.pvalue)

        nonzero = diff[diff != 0.0]
        if nonzero.size == 0:
            w_stat, p_w = 0.0, 1.0
        else:
            res_w = sp_stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
            w_stat, p_w = float(res_w.statistic), float(res_w.pvalue)

        return {
            "n": int(n),
            "mean_diff": mean_d,
            "t_stat": None if math.isinf(t_stat) else t_stat,
            "p_value_ttest": p_t,
            "wilcoxon_stat": w_stat,
            "p_value_wilcoxon": p_w,
            "backend": "scipy",
        }
    except ImportError:
        # Exact Student's t two-sided p-value + exact signed-rank permutation (for small n)
        if std_d == 0.0:
            t_stat = 0.0 if mean_d == 0.0 else math.copysign(1e9, mean_d)
            p_t = 1.0 if mean_d == 0.0 else 0.0
        else:
            t_stat = mean_d / (std_d / math.sqrt(n))
            df = n - 1
            x_beta = df / (df + t_stat * t_stat)
            p_t = float(_regularized_incomplete_beta(0.5 * df, 0.5, x_beta))

        nz = diff[diff != 0.0]
        m = nz.size
        if m == 0:
            w_stat, p_w = 0.0, 1.0
        else:
            abs_nz = np.abs(nz)
            order = np.argsort(abs_nz)
            ranks = np.empty(m, dtype=np.float64)
            i = 0
            while i < m:
                j = i
                while j + 1 < m and abs_nz[order[j + 1]] == abs_nz[order[i]]:
                    j += 1
                avg_rank = 0.5 * (i + j) + 1.0
                ranks[order[i : j + 1]] = avg_rank
                i = j + 1
            w_plus = float(np.sum(ranks[nz > 0]))
            w_minus = float(np.sum(ranks[nz < 0]))
            w_stat = min(w_plus, w_minus)
            if m <= 12:
                # Exact enumeration over 2^m sign assignments
                extreme = 0
                total = 1 << m
                for mask in range(total):
                    s_pos = 0.0
                    for bit in range(m):
                        if (mask >> bit) & 1:
                            s_pos += ranks[bit]
                    s_min = min(s_pos, (m * (m + 1) / 2.0) - s_pos)
                    if s_min <= w_stat + 1e-12:
                        extreme += 1
                p_w = min(1.0, extreme / float(total))
            else:
                mu = m * (m + 1) / 4.0
                sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
                z = abs(w_stat - mu) / (sigma + 1e-12)
                p_w = math.erfc(z / math.sqrt(2.0))

        return {
            "n": int(n),
            "mean_diff": mean_d,
            "t_stat": t_stat,
            "p_value_ttest": p_t,
            "wilcoxon_stat": w_stat,
            "p_value_wilcoxon": p_w,
            "backend": "numpy_fallback",
        }
