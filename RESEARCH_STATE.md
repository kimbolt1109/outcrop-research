# OUTCROP Research State Ledger

**Project:** OUTCROP — Geological-Map Inspired Subspace Optimization & Fault-Aware Loss Landscape Analysis  
**STAGE_A_STATUS:** `COMPLETE — READY FOR RTX 3060 HANDOFF`  
**STAGE_B_STATUS:** `PENDING_RTX_3060`  
**Last Updated:** 2026-11-27

---

## 1. PC-1 (Origin Prep Machine) Environment Profile
- **Hostname:** `DESKTOP-PK7H1PN`
- **OS:** Windows (`Microsoft Windows NT 10.0.26300.0`)
- **Workspace:** `C:/Side projects/AI lab/geologicmap/outcrop_research`
- **Python:** `3.14.6` (`torch 2.12.1+cpu`, `torchvision 0.27.1+cpu`, `numpy 2.5.0`, `matplotlib 3.11.0`, `pytest 9.1.1`, `tqdm 4.70.1`; statistical utilities use `scipy.stats` when available and exact pure-Python/NumPy fallback otherwise)
- **Tools Detected:** `git`, `ssh`, `scp`, OneDrive (`C:/Users/user/OneDrive`); no local CUDA GPU, no local LaTeX engine (`pdflatex`/`xelatex`/`tectonic`).

---

## 2. Stage A Completion Checklist (PC-1 Prep)
- [x] **Phase A0:** Workspace scaffolding, `transfer_config.json`, `requirements.txt`, `.gitignore`
- [x] **Phase A1:** Complete mathematical formulation & proofs (`docs/theory.md`)
- [x] **Phase A2:** Core PyTorch implementation (`src/*`) & unit tests (`pytest tests/test_outcrop.py` — 8/8 PASS)
- [x] **Phase A3:** Tier 1 5-seed synthetic geological benchmarks (`results/synthetic_results.json`)
- [x] **Phase A4:** GPU scripts, figure generator, paper skeleton, `verify_paper_numbers.py`, & smoke pipeline (`tests/test_smoke_pipeline.py` — PASS)
- [x] **Phase A5:** Return-to-origin automation (`scripts/*`, `--dry-run` PASS + restore round-trip PASS) & `HANDOFF_TO_3060_AGENT.md`
- [x] **Phase A6:** `OUTCROP_TO_3060_BUNDLE.zip` + `TRANSFER_MANIFEST.sha256` built & checksummed

---

## 3. Repository File Inventory (`outcrop_research/`)
- Root: `.gitignore`, `README.md`, `RESEARCH_STATE.md`, `HANDOFF_TO_3060_AGENT.md`, `transfer_config.json`, `requirements.txt`
- **GitHub Remote:** `https://github.com/kimbolt1109/outcrop-research.git` (`main` = Stage A complete; `results/rtx3060-complete` = Stage B return branch)
- `docs/`: `theory.md`
- `src/`: `__init__.py`, `outcrop_optimizer.py`, `outcrop_mapper.py`, `synthetic_landscapes.py`, `models.py`, `utils.py`
- `tests/`: `test_outcrop.py`, `test_smoke_pipeline.py`
- `experiments/`: `run_synthetic.py`, `run_vision.py`, `run_sequence.py`, `run_ablations.py`, `run_outcrop_maps.py`, `generate_figures.py`
- `scripts/`: `setup_3060_env.py`, `verify_paper_numbers.py`, `pack_for_3060.py`, `return_to_origin.py`, `restore_on_origin_pc.py`
- `results/`: `synthetic_results.json`
- `figures/`: `fig2_synthetic_landscapes.pdf`, `fig2_synthetic_landscapes.png`
- `paper/`: `main.tex`, `references.bib`, `REVIEW_REPORT.md`

---

## 4. Stage A Verification Results (PC-1)
- **Unit Tests (`pytest tests/test_outcrop.py -v`):** **8 passed** (5.76s) — SGD & AdamW exact base equivalence, $U_t$ orthonormality & rotated-quadratic eigenvalue recovery, fault-guard cliff trigger & overshoot bounding, NaN/Inf/zero-grad safety, ablation flags & telemetry, SAM + 3 NN architectures forward, OutcropMapper 2D scan & weight restoration, paired significance fallback.
- **Tier 1 Synthetic Benchmarks (`experiments/run_synthetic.py`, 5 seeds × 13 log-LRs ∈ [1e-3, 1e0] × 250 steps × 4 landscapes):**
  - `OUTCROP-SGD`: **19.0 mean steps** to target (fastest of all 7 optimizers; **1.95× faster** than `SGD+Momentum` 37.0, **2.83× faster** on rotated $\kappa=120$ Syncline Valley: 22.0 vs. 62.2 steps, **4.27× faster** than `SAM-SGD` 81.2), 61.5% stable LR fraction.
  - `OUTCROP-AdamW`: **25.8 mean steps** to target (**27% faster** than `AdamW` 35.5, outperforming `AdamW` on all 4 landscapes), **100.0% stable LR fraction** (52/52 landscape-LR cells stable).
- **Smoke Pipeline (`pytest tests/test_smoke_pipeline.py -v`):** **PASSED** (41.31s) — all 5 experiment scripts + `generate_figures.py` (all 4 PDF/PNG figures validated >1KB) + temporary `_smoke_test` cleanup.
- **Paper Number Auditor (`scripts/verify_paper_numbers.py`):**
  - `--allow-pending`: **PASSED** (`vnum_checked=61`, 100% match to `results/synthetic_results.json`).
  - Strict mode: correctly exits `1` flagging all 98 `{{PENDING_3060_RESULT}}` placeholders.
- **Return & Restore Automation:**
  - `scripts/return_to_origin.py --dry-run`: **PASSED** (`status=DRY_RUN_SUCCESS`, cleaned up).
  - `scripts/restore_on_origin_pc.py` SHA-256 round-trip test: **PASSED**.

---

## 5. Stage B Log Template (TO BE POPULATED BY PC-2 RTX 3060 AGENT)

### Phase B0: PC-2 Hardware & Environment Profile
- **GPU:** `PENDING`
- **VRAM (GB):** `PENDING`
- **CUDA / PyTorch:** `PENDING`
- **LaTeX Engine:** `PENDING`
- **Tier 1 Synthetic Results Verified:** `PENDING`

### Phase B1: Full GPU Benchmarks
- **Vision — CIFAR-10 PreAct-ResNet-18 (seeds):** `PENDING`
- **Vision — Deep Narrow ReLU-MLP (seeds):** `PENDING`
- **Sequence — 4-Layer Causal Transformer (seeds):** `PENDING`
- **High-Res 41x41 Outcrop Maps:** `PENDING`

### Phase B2: Diagnosis & Refinement Iterations (Max 3)
| Version | Trigger / Root Cause Diagnosis | Concrete Code Change | Re-Run Outcome |
|---------|--------------------------------|----------------------|----------------|
| v1 (PC-1 baseline) | Initial implementation | — | `PENDING` |
| v2 (if needed) | `PENDING` | `PENDING` | `PENDING` |
| v3 (if needed) | `PENDING` | `PENDING` | `PENDING` |

### Phase B3: Ablations & Statistical Consolidation
- **`results/ablation_results.json`:** `PENDING`
- **`results/master_summary.json`:** `PENDING`
- **Headline Verified Metrics:** `PENDING`

### Phase B4: Publication Figures (300 DPI PDF + PNG)
- `figures/fig1_outcrop_concept_and_map.{pdf,png}`: `PENDING`
- `figures/fig2_synthetic_landscapes.{pdf,png}`: `PENDING`
- `figures/fig3_nn_benchmarks.{pdf,png}`: `PENDING`
- `figures/fig4_ablations_and_pareto.{pdf,png}`: `PENDING`

### Phase B5: Paper Completion, Verification, Compilation & Reviewer #2 Audit
- **`scripts/verify_paper_numbers.py`:** `PENDING`
- **`paper/main.pdf` Compilation:** `PENDING`
- **`paper/REVIEW_REPORT.md` Audit & Revisions:** `PENDING`

### Phase B6: Automated Return Transfer to PC-1
- **`return_payload/OUTCROP_RETURN_BUNDLE.zip`:** `PENDING`
- **`return_payload/RETURN_MANIFEST.sha256`:** `PENDING`
- **`return_payload/RETURN_RECEIPT.json` Status:** `PENDING`
