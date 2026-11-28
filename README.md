# OUTCROP — Geological-Map Inspired Subspace Optimization & Fault-Aware Loss Landscape Analysis

> **For the PC-2 (NVIDIA RTX 3060 12GB) Autonomous Agent:**  
> Start immediately by reading and executing **[HANDOFF_TO_3060_AGENT.md](HANDOFF_TO_3060_AGENT.md)** from Phase **B0** through Phase **B6** without stopping. When finished, `python scripts/return_to_origin.py` automatically audits all deliverables, verifies paper numbers against JSON logs, commits all results/figures/paper artifacts to branch `results/rtx3060-complete`, and pushes them back to this GitHub repository.

---

## Project Overview

**OUTCROP** (*Outcrop-Guided Subspace Optimization*) translates structural geology's geological-map inversion—**stratigraphic outcrop boundaries**, the **Three-Point Problem**, **Strike–Dip decomposition**, and **Fault/Unconformity remediation**—into deep neural network optimization and loss-landscape diagnostics:

1. **Outcrop Loss Landscape Diagnostic (`src/outcrop_mapper.py`):** Jointly scans empirical loss contours $L(\theta)$, ReLU activation-polytope Hamming flip density $\mathcal{S}$, and gradient-discontinuity fault intensity $\mathcal{F}$ over 2D trajectory cross-sections.
2. **OUTCROP Optimizer (`src/outcrop_optimizer.py`):** Supports `OUTCROP-SGD` and `OUTCROP-AdamW` inside an online orthonormal 2D trajectory subspace $U_t = [u_{1,t}, u_{2,t}] \in \mathbb{R}^{d\times 2}$ with frame-rotated $3\times 3$ Three-Point curvature inversion, confidence-gated Strike–Dip preconditioning, and an event-triggered dimensionless Fault Index $F_t$ with anti-poisoning trust-region gating.
3. **Theory (`docs/theory.md`, `paper/main.tex`):** Complete proofs of condition-number reduction with rotational invariance (Proposition 1), cliff-steepness-independent overshoot stability (Proposition 2), and $O(r\cdot d)$ ($r=2$) complexity analysis.

## Current Status

- **Stage A (PC-1 Prep): COMPLETE**
  - Unit & smoke pipeline suite: `pytest tests/test_outcrop.py tests/test_smoke_pipeline.py -v` (9/9 passed).
  - Tier 1 5-seed Synthetic Geological Benchmarks (`results/synthetic_results.json`):
    - `OUTCROP-SGD`: **19.0** mean steps to target (fastest of 7 optimizers; 1.95× faster than `SGD+Momentum`, 2.83× faster on the $35^\circ$-rotated $\kappa=120$ Syncline Valley).
    - `OUTCROP-AdamW`: **25.8** mean steps (27% faster than `AdamW`'s 35.5) with **100.0%** learning-rate stability across all 52 landscape–LR cells.
  - Paper anti-hallucination verification (`scripts/verify_paper_numbers.py`): 61 Tier 1 `\vnum` tags verified against JSON; strict mode enforces zero `{{PENDING_3060_RESULT}}` placeholders for Stage B.
- **Stage B (PC-2 RTX 3060 12GB): READY TO EXECUTE**
  - See [HANDOFF_TO_3060_AGENT.md](HANDOFF_TO_3060_AGENT.md) and [RESEARCH_STATE.md](RESEARCH_STATE.md).

## Quick Start on PC-2 (RTX 3060 12GB)

```bash
git clone https://github.com/kimbolt1109/outcrop-research.git
cd outcrop-research
python scripts/setup_3060_env.py
pytest tests/test_outcrop.py -v
# Then follow HANDOFF_TO_3060_AGENT.md Phases B1 -> B6
```

## Pulling Completed Stage B Results Back on PC-1

```bash
git fetch origin
git checkout results/rtx3060-complete
# Or merge into main: git checkout main && git merge origin/results/rtx3060-complete
```
