"""PC-2 RTX 3060 Environment Setup & Diagnostic Script (`scripts/setup_3060_env.py`).

Checks:
  1. CUDA GPU availability, GPU name (RTX 3060 12GB), VRAM, BF16/FP16 AMP support.
  2. Required Python packages from `requirements.txt` (installs missing deps unless `--no-install`).
  3. Available LaTeX engines (`pdflatex`, `bibtex`, `xelatex`, `tectonic`, `latexmk`).
  4. Integrity of Stage A pre-computed `results/synthetic_results.json`.
  5. Writes structured profile to `results/pc2_env_profile.json`.
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_hardware_profile, load_json, save_json

REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
    ("tqdm", "tqdm"),
]


def check_and_install_packages(auto_install: bool = True) -> Dict[str, Any]:
    installed: Dict[str, str] = {}
    missing: List[str] = []
    for mod_name, pip_name in REQUIRED_PACKAGES:
        try:
            m = importlib.import_module(mod_name)
            installed[mod_name] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            missing.append(pip_name)

    install_attempted = False
    install_ok = True
    if missing and auto_install:
        install_attempted = True
        print(f"[SETUP] Installing missing packages: {missing}")
        cmd = [sys.executable, "-m", "pip", "install", *missing]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        install_ok = proc.returncode == 0
        if not install_ok:
            print(f"[SETUP][WARN] pip install returned {proc.returncode}:\n{proc.stderr[:500]}")
        else:
            still_missing = []
            for mod_name, pip_name in REQUIRED_PACKAGES:
                if pip_name in missing:
                    try:
                        m = importlib.import_module(mod_name)
                        installed[mod_name] = str(getattr(m, "__version__", "installed"))
                    except ImportError:
                        still_missing.append(pip_name)
            missing = still_missing

    return {
        "installed": installed,
        "missing": missing,
        "install_attempted": install_attempted,
        "install_ok": install_ok,
    }


def detect_latex_tools() -> Dict[str, Any]:
    tools = ["pdflatex", "bibtex", "xelatex", "tectonic", "latexmk"]
    found = {t: shutil.which(t) for t in tools}
    preferred_engine = None
    if found["pdflatex"] and found["bibtex"]:
        preferred_engine = "pdflatex+bibtex"
    elif found["tectonic"]:
        preferred_engine = "tectonic"
    elif found["xelatex"] and found["bibtex"]:
        preferred_engine = "xelatex+bibtex"
    elif found["pdflatex"]:
        preferred_engine = "pdflatex"
    return {"paths": found, "preferred_engine": preferred_engine}


def check_stage_a_synthetic(results_dir: Path) -> Dict[str, Any]:
    syn_path = results_dir / "synthetic_results.json"
    if not syn_path.exists():
        return {"exists": False, "valid": False}
    try:
        data = load_json(syn_path)
        landscapes = list(data.get("best_lr_summary", {}).keys())
        seeds = data.get("meta", {}).get("seeds", [])
        return {
            "exists": True,
            "valid": len(landscapes) == 4 and len(seeds) >= 5,
            "landscapes": landscapes,
            "num_seeds": len(seeds),
        }
    except Exception as e:
        return {"exists": True, "valid": False, "error": str(e)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup and profile PC-2 RTX 3060 environment.")
    parser.add_argument("--no-install", action="store_true", help="Do not pip-install missing packages.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "pc2_env_profile.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hw = get_hardware_profile()
    pkgs = check_and_install_packages(auto_install=not args.no_install)
    latex = detect_latex_tools()
    syn = check_stage_a_synthetic(ROOT / "results")

    vram_gb = float(hw.get("gpu_vram_gb") or 0.0)
    vram_tier = "12gb+" if vram_gb >= 10.0 else ("6gb" if vram_gb >= 5.0 else "low_or_cpu")
    profile = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "vram_tier": vram_tier,
        "packages": pkgs,
        "latex": latex,
        "stage_a_synthetic": syn,
        "rtx3060_ready": bool(hw["cuda_available"] and vram_gb >= 5.0 and not pkgs["missing"]),
    }
    save_json(profile, args.output)

    print("=== PC-2 Environment Profile ===")
    print(f"  Host / OS    : {hw['hostname']} ({hw['os']} {hw['os_release']})")
    print(f"  Python/Torch : {hw['python_version']} / {hw['torch_version']} (CUDA={hw['cuda_version']})")
    print(f"  GPU          : {hw['gpu_name']} ({hw['gpu_vram_gb']} GB VRAM, tier={vram_tier}, BF16={hw['bf16_supported']})")
    print(f"  Missing Pkgs : {pkgs['missing']}")
    print(f"  LaTeX Engine : {latex['preferred_engine']}")
    print(f"  Tier 1 Synth : valid={syn['valid']} (seeds={syn.get('num_seeds', 0)})")
    print(f"  Saved Profile: {args.output}")
    if not hw["cuda_available"]:
        print("[WARN] CUDA GPU not detected! Heavy Stage B training expects an NVIDIA RTX 3060 6GB+ GPU.")


if __name__ == "__main__":
    main()
