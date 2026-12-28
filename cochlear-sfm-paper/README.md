# CT-SFM: Cochlear Tonotopic Spectral Multiplexing for Continual LLM Adaptation

**Camera-Ready Research Package (NeurIPS / ICLR / ACL Main-Track Standard)**  
**Manuscript:** [paper.pdf](paper.pdf) ([paper.tex](paper.tex)) | **Independent Audit Report:** [AUDIT6_FINAL_REPORT.md](AUDIT6_FINAL_REPORT.md)

## Overview
**CT-SFM** (*Cochlear Tonotopic Active Spectral Frequency Multiplexing*) addresses **Sub-Rank-1 continual adaptation** ($k \ll d$ trainable parameters per $d \times d$ projection) of frozen LLMs with exact zero forgetting ($\text{BWT}=0.0$) and split-conformal out-of-distribution (OOD) safety:
1. **Matrix-Free Half-Spectrum `rfft`/`irfft` Hair-Cell 2D-DCT Operator (`cochlear_sfm_core.py`)**: Saves only `z_sel: (N, k)` ($2.0\text{ MB/layer}$) across layers. At $d=12{,}288$ on Tesla T4, runs **$27.1\times$ faster in training**, **$45.4\times$ faster in prefill**, and **$991\times$ faster ($1.11\text{ ms}$, $293\times$ lower peak extra VRAM)** in 8-task mixed-batch decode than an $\mathcal{O}(d^2 \log d)$ materialized 2D-FFT FourierFT baseline.
2. **1-Step Coherent Active Probing + Exact Tonotopic Lateral Repulsion (`cap=1`)**: Guarantees $\mathrm{rank}(\Delta W_t) = \min(k, d)$ and $\text{BWT}=0.0$, eliminating unconstrained top-$k$ rank collapse ($28.4 \to 256.0$, $+2.60\text{ pp}, p=0.00055$).
3. **Freeze-Safe Sympathetic Harmonic Resonance ($\beta_{t,i}$)**: Enables interpretable cross-task forward transfer inside one shared `DCT -> iDCT` pass with strict $\text{BWT}=0.0$ (15-task Oracle $+0.30\text{ pp}, p=0.038$).
4. **Drift-Free Split-Conformal OOD Gating**: Order-invariant `Raw-Subspace` preserves OOD `MMLU-Wrap` at `65.6%` ($-0.0\text{ pp}$ vs. frozen base; `O-LoRA` collapses to `39.2%`) and `WikiText-2` PPL at `15.80` (base `15.79`).

## Verified Results Summary (All Official Leak-Free Splits, NVIDIA Tesla T4)
| Suite | Key Verified Headline | Raw JSON |
|---|---|---|
| **Suite 1** (`d=896..12288`) | All FP32 unit tests `< 5e-6`, `rank=256/256`, `0.0` drift; `CT-SFM (k=256)` vs 2D-FFT: **27.1× train / 991× decode / 293× VRAM** | [`outputs/suite1_systems_v2.json`](outputs/suite1_systems_v2.json) |
| **Suite 2A** (`Qwen2.5-0.5B`, `n=5`) | **`k=64` (5.1K params)**: `CT-SFM` **74.87%** (`+Symp` **75.04%**) beats EVERY competitor (`p <= 0.00134`). **`k=256` (20.5K)**: matches 7× larger `LoRA-Bank` (`77.06%` vs `76.93%`). **`k=1792`**: beats `LoRA-Bank` (`+2.04 pp, p=0.0016`). | [`outputs/suite2a_subrank1_05b.json`](outputs/suite2a_subrank1_05b.json) |
| **Suite 2B** (15 Tasks, `Qwen2.5-1.5B`, `n=3`) | **`k=256` (61K params / 360 KB incl. `uint16` coords)**: `CT-SFM+Symp` **66.15%** Blind-LI / **75.48%** Oracle matches 12× larger `LoRA-Bank` (`65.17%`, 1,440 KB), significantly beats `VeRA-Bank` (`p=0.0047`, 1,656 KB), `Spatial-Probed` (`p=0.045`), `LoRA-XS` (`p=0.0022`), `Layer-Sparse-LoRA` (`p=0.0046`), and collapses `O-LoRA`/`FourierFT-Seq` (`3.8%`). | [`outputs/suite2b_15task_15b.json`](outputs/suite2b_15task_15b.json) |
| **Suite 3** (Open-Ended Gen, `Qwen2.5-1.5B`, `n=5`) | Active `cap=1` (`Spatial-Probed` **53.85**, `CT-SFM@k1024` **53.42**, `CT-SFM@k256` **52.69**) beats `DCT-Random`, `Spatial-RandMask`, `LoRA-XS`, `Layer-Sparse-LoRA`, `Seq-LoRA`, `O-LoRA` (`p <= 0.029`); `Raw-Subspace` preserves `MMLU-Wrap` at **65.6%** (`O-LoRA` `39.2%`). | [`outputs/suite3_generative_15b_v2.json`](outputs/suite3_generative_15b_v2.json) |

## Repository Structure
- `cochlear_sfm_core.py` — Core `HairCellDCTFunction`, `TonotopicHairCellLayer`, `CochlearSFMLayer`, `LateralInhibitedSubspaceRouter`, and exact FP32 unit tests.
- `bench1_systems_v2.py` — Suite 1 exact unit tests & GPU scaling benchmark vs. $\mathcal{O}(d^2\log d)$ 2D-FFT.
- `bench2_subrank1_15task.py` — Suite 2A (Sub-Rank-1 sweep + repulsion ablation) & Suite 2B (15-task stream).
- `bench3_generative_15b_v2.py` — Suite 3 (open-ended continual generation + direct joint gated H3 Pareto).
- `plot_v2_figures.py` — Reproduces all 5 publication vector PDFs/PNGs in `figures/` directly from `outputs/*.json`.
- `paper.tex` / `paper.pdf` — Camera-ready LaTeX manuscript compiled with `tectonic`.
- `AUDIT6_FINAL_REPORT.md` — Blank-context independent post-run audit report & claim calibration.

## Reproduction
```bash
# 1. Run Suite 1 unit tests & systems scaling on CUDA GPU
python bench1_systems_v2.py

# 2. Run Suite 2A (5-task 0.5B Sub-Rank-1) & Suite 2B (15-task 1.5B)
python bench2_subrank1_15task.py

# 3. Run Suite 3 (5-task 1.5B open-ended generation + Joint H3 OOD Pareto)
python bench3_generative_15b_v2.py

# 4. Regenerate all 5 publication figures & compile camera-ready PDF
uv run --with matplotlib --with numpy python3 plot_v2_figures.py
tectonic paper.tex
```
