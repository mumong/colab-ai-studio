# Publishable Research Specification v2 (All 8 Pre-Run Area Chair Revisions Locked In):
# SFM-PEFT — Matrix-Free Sparse 2D-DCT Frequency Multiplexing with Split-Conformal Subspace Routing for Continual LLMs

> **Pre-Run Audit Revision Log (All 8 Mandatory Fixes Applied)**:
> 1. `[C1 CUDA Safety]`: Makhoul `rfft`/`irfft` (`DCT1D`/`iDCT1D`) strictly runs in `fp32` (preventing cuFFT half-precision crash on non-power-of-2 `d=896, 1536, 12288`) and casts $\Delta y$ back to `x.dtype`.
> 2. `[C1 Memory/Speed]`: Custom `torch.autograd.Function` (`SparseSpectralCSRFunction`) uses cuSPARSE `torch.sparse.mm` (CSR) for forward & `grad_z` and token-chunked (`C=128`) accumulation for `grad_c` (strictly `O(BL d + k)` VRAM, zero `(BL, k)` materialization); Benchmark 1 tests BOTH `L=128` (prefill/train) AND `L=1` (heterogeneous mixed-batch decode) against a **fair batched-`einsum` `LoRA-Bank`** and `Materialized-FourierFT`.
> 3. `[C2 EOS & Masking]`: Labels masked strictly by explicit `[prompt | target + eos | pad]` lengths (unit-tested to contain exact 1 unmasked EOS per sample); `max_new_tokens=64`; single-line `\n`/EOS truncation applied identically to all methods including `Zero-Shot`; `padding_side="left"` enforced for batched `generate()`.
> 4. `[C2 Metrics & Baselines]`: `sacrebleu` BLEU + chrF++ on `OPUS-100 De->En`, Normalized EM + Token F1 on `SQL-Gen`, question-only `SciQ`, standard $\alpha/r$ scaling for `O-LoRA` (never $\alpha/\sqrt{T}$), per-family `(lr, alpha)` tuned strictly on `T0`'s `200`-sample internal `train-calib` split, router features pinned strictly to pre-adaptation frozen `h_19` prompt-mean pooling (`r_s = 16`).
> 5. `[C3 Two-Stage Conformal Gate]`: Fixes unnormalized margin bug via Two-Stage Split-Conformal Gate: propose $t^* = \arg\max_t s(x, t)$, activate iff $s(x, t^*) \ge \tau_{t^*}$ (distribution-free finite-sample guarantee on `200`-sample internal `train-calib`).
> 6. `[C3 Drift-Free PPCA Mahalanobis]`: Introduces rehearsal-free, future-task-invariant per-task low-rank PPCA Mahalanobis ($\Sigma_t = U_t \Lambda_t U_t^T + \sigma_t^2 I$, strictly $O(T r_s d)$) alongside Pooled-$S_W$ Mahalanobis.
> 7. `[C3 500-Question Stratified MMLU + Wrapper Control]`: Unified 500 MMLU questions (5 Science + 5 Non-Science subjects, 4-choice log-likelihood) under **BOTH** Standard MMLU prompt AND **Matched-Wrapper (`Input:...\nOutput:`) MMLU**, across $q \in \{0.01, 0.02, 0.05, 0.10, 0.20\}$, reporting Science vs Non-Science breakdown + WikiText-2 blind PPL.
> 8. `[Benchmark 3 & Compute]`: 3 independent `(split, order)` configurations on `Qwen2.5-0.5B` (explicitly documented datasets/splits/grids, fixed trainable-only `param_ledger`), order-invariant disjoint training reuse + verified frozen Layer-19 cache + left-padded batched `generate()`.

## 1. Benchmark 1 — Systems Scaling (`d = 896 → 12,288`)
- Exact FP32 unit tests (`< 1e-5` max abs diff): Forward, `grad_x`, `grad_c`, and Mixed-Batch (`B=4` hitting 4 distinct tasks) vs materialized `U^T S U`.
- Real GPU Peak VRAM & Wall-Clock Latency across $d \in \{896, 2048, 4096, 8192, 12288\}$ ($k = 2d$ = exact Rank-1 LoRA):
  - **1A Homogeneous Training (Fwd+Bwd, `B=16, L=128`)**: `Materialized-FourierFT`, `Matrix-Free SFM-PEFT (CSR)`, `LoRA (r=1)`, `Spatial-RandMask (CSR)`.
  - **1B Heterogeneous Mixed-Batch Decode (`B=32, L=1`, 8 tasks) & Prefill (`B=16, L=128`, 8 tasks)**: `Materialized-FourierFT`, `Matrix-Free SFM-PEFT`, **Fair Batched-`einsum` `LoRA-Bank`**.

## 2. Benchmark 2 — Open-Ended Generative CL on Frozen `Qwen/Qwen2.5-1.5B` (3 Orders)
- Frozen `Qwen/Qwen2.5-1.5B` (28 layers, $d=1536$), top 8 layers (`20..27`) `q_proj, o_proj` ($16 \times 1536^2$), $k=3,072$ (`245,760` trainable params = `0.0159%` of backbone, exact 1.000× match to Rank-1 LoRA).
- 5 Tasks (`1,000` train / `200` internal train-calib / `200` test):
  - `T0: SciQ` (question-only -> Token F1)
  - `T1: SQuAD` (context + question -> Token F1)
  - `T2: DialogSum` (dialogue -> ROUGE-L)
  - `T3: SQL-Gen` (`b-mc2/sql-create-context` -> Token F1 + Normalized EM)
  - `T4: OPUS-100 De->En` -> `sacrebleu` chrF++ & BLEU (primary normalized 0–100 score = chrF++ for consistent averaging with 0–100 F1/ROUGE-L; BLEU also logged explicitly!)
- 3 Task Orders: `[0,1,2,3,4]`, `[4,2,0,3,1]`, `[2,4,1,0,3]`.
- 9 Methods + Blind H3 Suite (200 `WikiText-2` + 500 Stratified MMLU Standard & Matched-Wrapper across $q \in \{0.01, 0.02, 0.05, 0.10, 0.20\}$).

## 3. Benchmark 3 — Multi-Order, Multi-Split 17-Class CIL on Frozen `Qwen/Qwen2.5-0.5B`
- 3 independent `(split, order)` configurations (`seeds=[42, 123, 2026]`, orders `[0,1,2,3,4]`, `[4,2,0,3,1]`, `[3,1,4,0,2]`), each sampling a brand-new `2,000` train / `500` test split from the 5 cleaned datasets (`AG News`, `DBPedia-14`, `SST-2` detokenized, `Emotion`, `MNLI` natural join), `k=1,792` (`143,360` exact trainable params), decoupled wider `(lr, alpha)` grid (`SFM/Spatial`: `lr in {3e-3, 1e-2, 3e-2}`, `alpha=10`; `LoRA/O-LoRA`: `lr in {3e-4, 1e-3, 3e-3}`, `alpha=16`).
