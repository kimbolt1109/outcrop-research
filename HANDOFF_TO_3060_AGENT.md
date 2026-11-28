# AUTONOMOUS STAGE B EXECUTION DIRECTIVE (PC-2: NVIDIA RTX 3060 6GB)
# Project: OUTCROP — Geological-Map Inspired Subspace Optimization & Fault-Aware Loss Landscape Analysis

> **HOW TO USE THIS FILE ON PC-2 (RTX 3060 6GB):**  
> 1. Clone the repository from GitHub:
>    ```bash
>    git clone https://github.com/kimbolt1109/outcrop-research.git
>    cd outcrop-research
>    ```
>    *(Alternatively, extract `OUTCROP_TO_3060_BUNDLE.zip` if transferring offline.)*
> 2. Ensure GitHub push authentication is available on PC-2 (`gh auth status` or git HTTPS/SSH credentials) so Phase B6 automatically commits and pushes all completed Stage B deliverables back to branch `results/rtx3060-complete` on GitHub.
> 3. Execute Phases **B0 → B6** below continuously without stopping.

---

## 0. MISSION & NON-NEGOTIABLE EXECUTION CONTRACT

You are acting as Principal Investigator, Deep Learning Systems Engineer, and Paper Author on **PC-2 (an NVIDIA RTX 3060 6GB Laptop GPU machine)**.

Stage A (PC-1 Origin Prep) is **100% complete**:
- Complete theoretical formulation and proofs exist in `docs/theory.md`.
- Core optimizer (`src/outcrop_optimizer.py`), 2D geological landscape mapper (`src/outcrop_mapper.py`), synthetic landscapes (`src/synthetic_landscapes.py`), and RTX 3060 6GB-tuned models (`src/models.py`) are implemented and pass `pytest tests/test_outcrop.py`.
- Tier 1 5-seed synthetic geological benchmarks are ALREADY computed and verified in `results/synthetic_results.json`.
- All GPU scripts (`experiments/run_vision.py`, `experiments/run_sequence.py`, `experiments/run_ablations.py`, `experiments/run_outcrop_maps.py`, `experiments/generate_figures.py`) passed end-to-end smoke testing (`tests/test_smoke_pipeline.py`) and include explicit `gc.collect()` + `torch.cuda.empty_cache()` cleanup between runs.
- Pre-populated NeurIPS/ICLR LaTeX paper skeleton (`paper/main.tex` + `paper/references.bib`), anti-hallucination auditor (`scripts/verify_paper_numbers.py`), and automated return bundler (`scripts/return_to_origin.py`) are ready.

### Strict Rules for Stage B
1. **Zero-Stop Execution:** Run Phases **B0 → B1 → B2 → B3 → B4 → B5 → B6** sequentially from start to finish WITHOUT pausing to ask permission or confirmation.
2. **Absolute Scientific Integrity (Zero Fabrication):** Never fabricate, round dishonestly, or cherry-pick numbers, seeds, or citations. If `OUTCROP` underperforms a baseline on any task or regime, diagnose it honestly in Phase B2 and report the true final measurements in `paper/main.tex` and `paper/REVIEW_REPORT.md`.
3. **Mandatory Automated Number Verification:** Every empirical number written into `paper/main.tex` MUST be tagged with `\vnum{json.dot.path}{value}` and validated by `python scripts/verify_paper_numbers.py` exiting `0` (`ALL PAPER METRICS VERIFIED`). Zero `{{PENDING_3060_RESULT}}` placeholders may remain.
4. **RTX 3060 6GB VRAM Hygiene:** Keep BF16/FP16 AMP enabled (default in all scripts), keep `--batch-size 32 --grad-accum 2` for Transformer (effective batch size 64 at ~0.7 GB peak VRAM) and `--probe-batch-size 128` for 41×41 Outcrop Maps (~1.3 GB peak VRAM). If Windows desktop apps consume extra VRAM and any command hits OOM, immediately halve micro-batch size (never fail or skip a benchmark). Use `--resume` so no completed seed is ever lost.
5. **State Logging:** Update `RESEARCH_STATE.md` at the completion of each phase (B0 through B6).

---

## PHASE B0: ENVIRONMENT PROFILE & STAGE A INTEGRITY CHECK

Execute immediately from inside `outcrop-research/` (or `outcrop_research/`):

```bash
git status && git remote -v
python scripts/setup_3060_env.py
pytest tests/test_outcrop.py -v
```

Verify:
1. `git remote -v` points to `https://github.com/kimbolt1109/outcrop-research.git` (and check `gh auth status` or git credentials early so Phase B6 push succeeds smoothly).
2. `results/pc2_env_profile.json` confirms CUDA is available, RTX 3060 (~6 GB VRAM, `rtx3060_ready: true`) is active, all Python dependencies (including `scipy`) are installed, and LaTeX availability is recorded.
3. `pytest tests/test_outcrop.py -v` passes 100%.
4. `results/synthetic_results.json` exists and contains valid 5-seed Tier 1 results across all 4 landscapes.
5. Populate **Phase B0** in `RESEARCH_STATE.md`.

---

## PHASE B1: FULL GPU BENCHMARKS (RTX 3060 6GB)

Run the three GPU benchmark suites sequentially (use `--resume` so partial progress is safely preserved; peak VRAM stays under ~1.8 GB across all scripts on 6 GB VRAM):

### B1.1 Tier 2 Vision Benchmarks (CIFAR-10 PreAct-ResNet-18 + Deep Narrow ReLU-MLP)
```bash
python experiments/run_vision.py \
  --models resnet18 mlp \
  --optimizers sgd_m adamw sam_sgd outcrop_sgd outcrop_adamw \
  --seeds 0 1 2 \
  --epochs-resnet 60 \
  --epochs-mlp 40 \
  --batch-size 128 \
  --resume
```
*(Peak VRAM is ~1.1–1.4 GB with BF16 AMP; if system VRAM is tight, `--batch-size 64` reduces it below 0.9 GB. Never mix seed counts across optimizers.)*

### B1.2 Tier 3 Sequence Benchmark (4-Layer Causal Transformer LM)
```bash
python experiments/run_sequence.py \
  --configs adamw outcrop_adamw adamw_highlr outcrop_adamw_highlr \
  --seeds 0 1 2 \
  --epochs 15 \
  --batch-size 32 \
  --grad-accum 2 \
  --seq-len 256 \
  --dataset auto \
  --resume
```
*(`--batch-size 32 --grad-accum 2` preserves exact effective batch size 64 while halving peak activation VRAM to ~0.7 GB on RTX 3060 6GB. Automatically uses TinyShakespeare if network is reachable, or deterministic Induction-Head associative recall corpus if offline.)*

### B1.3 High-Resolution 2D Outcrop Landscape Diagnostics (41x41)
```bash
python experiments/run_outcrop_maps.py \
  --models mlp resnet18 \
  --grid-size 41 \
  --traj-steps 400 \
  --snap-every 10 \
  --probe-batch-size 128
```

Update **Phase B1** in `RESEARCH_STATE.md` with wall-clock timings, peak VRAM, and raw initial results.

---

## PHASE B2: AUTONOMOUS DIAGNOSIS & REFINEMENT LOOP (MAX 3 ITERATIONS)

Inspect `results/vision_results.json`, `results/sequence_results.json`, and OUTCROP telemetry (`fault_trigger_rate_mean`, `strike_to_dip_ratio_mean`, `loss_spikes_mean`, `sec_per_epoch_mean`) critically and objectively:

### Diagnostic Trigger Criteria
Trigger a refinement iteration (up to **max 3 iterations**: v1 → v2 → v3) ONLY if you observe a genuine algorithmic issue such as:
1. `OUTCROP-SGD` underperforms `SGD+Momentum` or `OUTCROP-AdamW` underperforms `AdamW` due to excessive false-positive fault triggers (`fault_trigger_rate > 0.25` during normal stochastic mini-batch training) or overly aggressive Strike/Dip distortion under mini-batch noise.
2. High wall-clock overhead (`sec_per_epoch` > `1.35x` base optimizer) caused by avoidable Python/tensor overhead in `src/outcrop_optimizer.py` (e.g., can be fused via `torch._foreach_*` ops on CUDA!).
3. Loss spikes on `outcrop_adamw_highlr` are not meaningfully suppressed relative to `adamw_highlr`.

### Disciplined Refinement Protocol (If Triggered)
1. Identify the exact mathematical/systems root cause from telemetry logs.
2. Edit `src/outcrop_optimizer.py` cleanly (e.g., calibrating `tau_fault`, `beta_h`, `alpha_dip_min`, `alpha_strike_max`, or fusing tensor loops with `torch._foreach_*`).
3. Re-run `pytest tests/test_outcrop.py -v` (100% pass required) AND re-run `python experiments/run_synthetic.py` so Tier 1 results stay 100% consistent with the final optimizer code!
4. Clear stale `results/vision_seeds/*outcrop*.json` and/or `results/sequence_seeds/*outcrop*.json` for modified variants and re-run on the **exact same seeds** without `--resume` overriding modified OUTCROP runs.
5. Log every iteration (`v1`, `v2`, `v3`), root cause, code change, and objective before/after delta in `RESEARCH_STATE.md` Section 5 (Phase B2 table).
6. **Hard Cap:** Stop after at most 3 iterations regardless of outcome, and report final verified numbers truthfully.

---

## PHASE B3: CONTROLLED ABLATIONS & STATISTICAL CONSOLIDATION

Run the controlled ablation and overhead Pareto suite (matching your final `src/outcrop_optimizer.py`):

```bash
python experiments/run_ablations.py \
  --seeds 0 1 2 \
  --epochs 30 \
  --batch-size 128 \
  --resume
```

This produces:
- `results/ablation_results.json` (Full OUTCROP vs. w/o Strike-Dip vs. w/o Fault Guard vs. Random Subspace vs. Every-Step Probe vs. SGD+M vs. AdamW vs. SAM-SGD, with exact relative wall-clock overhead and paired t-test / Wilcoxon p-values).
- `results/master_summary.json` (single authoritative source of truth consolidating Synthetic, Vision, Sequence, Ablations, and Outcrop Maps).

Verify `results/master_summary.json` has non-null entries for `synthetic`, `vision`, `sequence`, `ablations`, and `outcrop_maps`. Update **Phase B3** in `RESEARCH_STATE.md`.

---

## PHASE B4: PUBLICATION-GRADE FIGURE GENERATION (300 DPI PDF + PNG)

Run:
```bash
python experiments/generate_figures.py --input-dir results --output-dir figures
```

Programmatically verify every single figure:
- `figures/fig1_outcrop_concept_and_map.{pdf,png}`
- `figures/fig2_synthetic_landscapes.{pdf,png}`
- `figures/fig3_nn_benchmarks.{pdf,png}`
- `figures/fig4_ablations_and_pareto.{pdf,png}`

Confirm all 8 files exist, have size `> 10 KB`, have non-clipped readable axes/legends (inspect PNGs if your runtime supports image reading; fix any overlapping text/legend in `experiments/generate_figures.py` and re-generate if needed). Update **Phase B4** in `RESEARCH_STATE.md`.

---

## PHASE B5: PAPER COMPLETION, AUDIT, COMPILATION & REVIEWER #2 REVISION

### B5.1 Complete `paper/main.tex` Using Exact Verified Metrics
1. Read `results/master_summary.json` carefully.
2. Replace **EVERY** `{{PENDING_3060_RESULT}}` placeholder in `paper/main.tex` with exact verified numbers wrapped in `\vnum{json.dot.path}{value}` (note: `\vnum{path*100}{val}` multiplies by 100 automatically for percentages stored as fractions!).
3. Complete and polish:
   - **Abstract:** concise quantitative headline results across all 3 tiers + overhead.
   - **Section 6 (Experiments):** Tier 1 Synthetic, Tier 2 Vision (ResNet-18 + Deep ReLU-MLP), Tier 3 Causal Transformer (standard + high-LR spike stress), 2D Outcrop Landscape Diagnostics, and Controlled Ablations + Overhead Pareto. Report mean ± std AND paired statistical significance p-values honestly, including any negative or neutral findings!
   - **Section 7 (Limitations & Broader Impact):** explicitly discuss 2D rank-$r$ subspace limitations, memory overhead ($4d$ auxiliary tensors), stochastic mini-batch noise sensitivity, and regimes where base optimizers remain competitive.
   - **Section 8 (Conclusion):** grounded, evidence-backed takeaway.

### B5.2 Mandatory Anti-Hallucination Audit
```bash
python scripts/verify_paper_numbers.py
```
This MUST exit with code `0` and print **`ALL PAPER METRICS VERIFIED`**. Fix any mismatch immediately until 100% pass.

### B5.3 Compile `paper/main.pdf`
Check `results/pc2_env_profile.json` for `latex.preferred_engine`:
- If `pdflatex+bibtex`:
  ```bash
  cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && cd ..
  ```
- Else if `tectonic`:
  ```bash
  cd paper && tectonic main.tex && cd ..
  ```
- Else if `xelatex+bibtex`:
  ```bash
  cd paper && xelatex -interaction=nonstopmode main.tex && bibtex main && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex && cd ..
  ```
- Resolve ALL LaTeX errors, undefined citations (`?`), and undefined references (`??`). Verify `paper/main.pdf` exists and is valid (`> 50 KB`).
- **Fallback if zero LaTeX engines exist on PC-2:** Lint `paper/main.tex` thoroughly (balanced braces/environments, valid `\ref`/`\cite` matching `paper/references.bib`) AND generate a clean, complete Markdown rendering `paper/main_readable.md` containing the full paper text, verified tables, and relative figure links.

### B5.4 Harsh Simulated Reviewer #2 Audit & Revision Pass
1. Read your completed `paper/main.tex` adversarially as a strict NeurIPS/ICLR Reviewer #2.
2. Write a thorough, honest critique in `paper/REVIEW_REPORT.md` (replacing the entire Stage A template) covering:
   - Experimental fairness & statistical power (seed count, p-values, error bars)
   - Wall-clock & VRAM overhead trade-offs vs. SGD+M, AdamW, and SAM-SGD
   - Theory-to-practice gaps (deterministic 2D proofs vs. stochastic high-$d$ networks)
   - Where OUTCROP helps vs. where gains are modest or absent
   - Clarity, notation consistency, figure legibility, and citation accuracy
3. Apply all concrete, actionable improvements to `paper/main.tex` (and figures if needed).
4. **Re-verify & Re-compile:**
   - Re-run `python scripts/verify_paper_numbers.py` → confirm exit `0` (`ALL PAPER METRICS VERIFIED`).
   - Re-compile `paper/main.pdf` (or update `paper/main_readable.md`) and confirm zero LaTeX errors/undefined refs.
5. Update **Phase B5** in `RESEARCH_STATE.md`.

---

## PHASE B6: AUTOMATED GITHUB COMMIT/PUSH & RETURN PACKAGING TO PC-1

1. Finalize `RESEARCH_STATE.md`:
   - Set **`STAGE_B_STATUS: COMPLETE — PUSHED TO GITHUB (results/rtx3060-complete)`**
   - Populate all Phase B0–B6 fields with exact verified numbers and file paths.
2. Execute the automated pre-return audit, SHA-256 packaging, and GitHub commit + push script (`transfer_config.json` already has `git.enabled = true`, pushing to `origin` branch `results/rtx3060-complete` while also creating the local backup archive in `return_payload/`):
   ```bash
   python scripts/return_to_origin.py
   ```
3. Verify the GitHub push and local receipt:
   ```bash
   git ls-remote --heads origin results/rtx3060-complete
   ```
   Inspect `return_payload/RETURN_RECEIPT.json` and confirm:
   - `"status": "SUCCESS"`
   - In `transports`, the `"git"` entry has `"status": "SUCCESS"` with your pushed `commit_sha` on branch `results/rtx3060-complete` (if git push failed due to missing credentials on PC-2, report the exact auth error clearly while noting the local verified `return_payload/OUTCROP_RETURN_BUNDLE.zip` fallback succeeded!).
   - `return_payload/OUTCROP_RETURN_BUNDLE.zip` exists and matches `return_payload/RETURN_MANIFEST.sha256`.
4. Output a concise final report summarizing:
   - Verified headline metrics across Tier 1 (Synthetic), Tier 2 (CIFAR-10 ResNet-18 & Deep ReLU-MLP), Tier 3 (4-Layer Causal Transformer), and Ablations + Overhead Pareto.
   - `verify_paper_numbers.py` exit status and `paper/main.pdf` compilation status.
   - Exact GitHub branch (`results/rtx3060-complete`), pushed commit SHA, and the pull instruction for PC-1:
     ```bash
     git fetch origin && git checkout results/rtx3060-complete
     ```

**BEGIN PHASE B0 IMMEDIATELY ON PC-2. DO NOT STOP UNTIL PHASE B6 PUSHES `results/rtx3060-complete` TO GITHUB AND `RETURN_RECEIPT.json` SHOWS `"status": "SUCCESS"`.**
