"""End-to-end 1-2 batch smoke pipeline test covering EVERY PC-2 GPU script & figure pipeline.

Executes into temporary `results/_smoke_test` and `figures/_smoke_test` directories and
cleans them up automatically afterward, leaving real `results/synthetic_results.json` intact.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_full_pc2_smoke_pipeline() -> None:
    smoke_res = ROOT / "results" / "_smoke_test"
    smoke_fig = ROOT / "figures" / "_smoke_test"
    shutil.rmtree(smoke_res, ignore_errors=True)
    shutil.rmtree(smoke_fig, ignore_errors=True)
    smoke_res.mkdir(parents=True, exist_ok=True)
    smoke_fig.mkdir(parents=True, exist_ok=True)

    try:
        py = sys.executable

        # 1. Synthetic smoke check into temp dir
        _run(
            [
                py,
                "experiments/run_synthetic.py",
                "--smoke-test",
                "--output",
                str(smoke_res / "synthetic_results.json"),
            ]
        )
        assert (smoke_res / "synthetic_results.json").exists()

        # 2. Tier 2 Vision smoke check (ResNet-18 + Deep ReLU-MLP, all 5 optimizers, 1 epoch, 2 batches)
        _run(
            [
                py,
                "experiments/run_vision.py",
                "--smoke-test",
                "--output-dir",
                str(smoke_res),
            ]
        )
        assert (smoke_res / "vision_results.json").exists()

        # 3. Tier 3 Causal Transformer smoke check
        _run(
            [
                py,
                "experiments/run_sequence.py",
                "--smoke-test",
                "--output-dir",
                str(smoke_res),
            ]
        )
        assert (smoke_res / "sequence_results.json").exists()

        # 4. Outcrop 2D landscape map smoke check
        _run(
            [
                py,
                "experiments/run_outcrop_maps.py",
                "--smoke-test",
                "--output-dir",
                str(smoke_res),
            ]
        )
        assert (smoke_res / "outcrop_maps.json").exists()

        # 5. Controlled ablations + master_summary.json consolidation smoke check
        _run(
            [
                py,
                "experiments/run_ablations.py",
                "--smoke-test",
                "--output-dir",
                str(smoke_res),
            ]
        )
        assert (smoke_res / "ablation_results.json").exists()
        assert (smoke_res / "master_summary.json").exists()

        # 6. Publication figure generator across all 4 figures
        _run(
            [
                py,
                "experiments/generate_figures.py",
                "--input-dir",
                str(smoke_res),
                "--output-dir",
                str(smoke_fig),
            ]
        )
        for stem in [
            "fig1_outcrop_concept_and_map",
            "fig2_synthetic_landscapes",
            "fig3_nn_benchmarks",
            "fig4_ablations_and_pareto",
        ]:
            pdf_p = smoke_fig / f"{stem}.pdf"
            png_p = smoke_fig / f"{stem}.png"
            assert pdf_p.exists() and pdf_p.stat().st_size > 1024, f"Invalid {pdf_p}"
            assert png_p.exists() and png_p.stat().st_size > 1024, f"Invalid {png_p}"
    finally:
        shutil.rmtree(smoke_res, ignore_errors=True)
        shutil.rmtree(smoke_fig, ignore_errors=True)
