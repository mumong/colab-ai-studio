# SFM-PEFT: Matrix-Free Sparse 2D-DCT Frequency Multiplexing & Split-Conformal Subspace Routing

Reproducible code, raw machine-generated Tesla T4 benchmark artifacts, vector publication figures, and compiled camera-ready LaTeX manuscript (`paper.pdf`) for **SFM-PEFT**.

## Repository Structure

- `paper.tex` & `paper.pdf` — 9-page two-column camera-ready manuscript compiled via `tectonic` (all claims calibrated strictly to independent Cold Post-Run Audit #4).
- `PAPER_BENCHMARK_SPEC.md` — Pre-run audited experimental specification (v2, incorporating all 8 Senior Area Chair pre-run revisions).
- `sfm_core.py` — Exact FP32 Makhoul Fast-DCT (`dct1d_ortho` / `idct1d_ortho`) + custom cuSPARSE CSR autograd (`SparseSpectralCSRFunction`) with `C=128` chunked `grad_c` and mixed-batch serving (`MatrixFreeSFMLayer`).
- `bench1_systems_scaling.py` → `outputs/bench1_systems.json` — Exact FP32 numerical equivalence unit tests (`d=896, 1536`) and Tesla T4 scaling (`d=896 → 12,288`, `k=2d`) across training, mixed-batch decode, and mixed-batch prefill.
- `bench2_generative_15b.py` → `outputs/bench2_generative_15b.json` — 3-order open-ended continual generation on frozen `Qwen/Qwen2.5-1.5B` (5 tasks, exact `245,760` adapter params = `0.0159%`) + Blind H3 split-conformal OOD preservation (200 WikiText-2 + 500 stratified MMLU Standard & Matched-Wrapper).
- `bench3_multiorder_05b.py` → `outputs/bench3_multiorder_05b.json` — 3 independent `(split, order)` configurations on frozen `Qwen/Qwen2.5-0.5B` (17-class continual learning, exact `143,360` adapter params).
- `plot_paper_figures.py` → `figures/fig1..fig4.{pdf,png}` — Publication figures regenerated directly from `outputs/*.json`.

## Reproduction

```bash
# 1. Benchmark 1 (GPU): Numerical equivalence + systems scaling (d=896..12288)
python3 bench1_systems_scaling.py

# 2. Benchmark 2 (GPU): 3-order open-ended continual generation on Qwen2.5-1.5B + H3 Conformal OOD
python3 bench2_generative_15b.py

# 3. Benchmark 3 (GPU): 3-split/3-order 17-class CIL on Qwen2.5-0.5B
python3 bench3_multiorder_05b.py

# 4. Regenerate publication figures & recompile LaTeX paper
uv run --with matplotlib --with numpy plot_paper_figures.py
tectonic paper.tex
```

## Independent Cold Audit Status

- **Verified**: 100% exact numerical match on all means, sample stds (`ddof=1`), paired two-sided `t`-tests, `p`-values, and integer parameter ledgers.
- **Peer-Review Readiness**: Rated **Weak Accept / Accept (6.0–6.5/10)** for ACL/EMNLP Findings or NeurIPS/ICLR Workshops; **Weak Reject (4/10)** for Main Track pending (1) `O(d^2 log d)` 2D-FFT materialized baseline + `irfft` backward optimization, (2) sub-Rank-1 (`k < 2d`) experiments where LoRA cannot exist, and (3) direct gated ID generative ACC measurement + official `validation` splits.
