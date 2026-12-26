# Experimental Specification v2 (Post-Audit Approved Revisions):
# Self-Resonant Sparse 2D-DCT PEFT on Frozen `Qwen/Qwen2.5-0.5B` (Task-Agnostic Continual Learning)

> **Audit Revision Log**: Incorporates ALL 9 mandatory fixes from Blank-Context Independent Pre-Run Auditor #1 (`REVISE_BEFORE_RUN` -> v2):
> 1. Removed mathematically vacuous `V` (1D DCT) from the router; renamed honestly to **Thymic Background-Subtracted Subspace Routing** (citing Mu & Viswanath, ICLR 2018) with $m \in \{0, 1, 8, 16\}$ ablation + background-subtracted `Cosine-Proto`.
> 2. Replaced `wikitext-2` with streamed non-Wikipedia general web text (`HuggingFaceFW/fineweb-edu` / `allenai/c4` fallback) to eliminate `wikitext-2` $\leftrightarrow$ `DBPedia-14` corpus collision (plus sensitivity check).
> 3. Replaced tautological H3 with **blind OOD base-channel rejection** ($\min_t \Delta\text{NLL}(x; t) > 0$ for Stage-2; $\max_t s_1 < \tau$ calibrated on background corpus for Stage-1) evaluated blindly on held-out `wikitext-2` (reporting blind PPL delta + false-activation rate).
> 4. Upgraded Stage-2 Free-Energy tie-breaker to **FP32 $\Delta\text{NLL}(x; t) = \text{NLL}_{\text{text}}(x; t) - \text{NLL}_{\text{text, base}}(x)$** strictly over `<raw_input_text>` tokens, $\beta = 0$ default zero-tuning tie-breaking, plus explicit `Oracle-TaskID` for the $\lambda_{\text{LM}} = 0.2$ checkpoint.
> 5. Eliminated ALL dataset surface leaks: natural `"<premise> <hypothesis>"` for `MNLI` (zero `" || "` delimiter), detokenized PTB punctuation in `SST-2`, cleaned HTML entities in `AG News`, plus a **lowercased + punctuation-stripped `T2` vs `T3` semantic stress test**.
> 6. Verified single-token space-prefixed verbalizers in `Qwen2.5-0.5B`, prompt ending strictly at `"Category:"`, `max_len = 128` with premise-capped `MNLI`, masked content-only pooling for `h_16`.
> 7. Enforced **exact 1.000× iso-parameter budget** ($k = 1,792$ scalars/matrix = `143,360` adapter params across 5 tasks, matching Rank-1 `O-LoRA`/`LoRA-Bank`/`Seq-LoRA` to the exact scalar) and explicit breakdown of `Adapter Params`, `Router/Aux State Params`, and `Total Persistent Params`.
> 8. Corrected H2 theory to **basis incoherence / zero dead rows & attention heads** (acknowledging identical rank/singular values of $U^T S_t U$ and $S_t$), added independent `(lr, α)` tuning on `T0` val per adapter family, and added an **ultra-sparse percolation probe at $k = 256$** (~75% dead spatial rows).
> 9. Mandated uniform **full-vocabulary causal LM cross-entropy** on target verbalizer token across all adapters, per-task isolated `nn.Parameter` modules (exact 0.0 `wd=0.1` drift), rehearsal-free pooled shrunk-cov Mahalanobis (`S_W`), and full $5\times 5$ evaluation for both `Blind-BWT` and `Oracle-BWT`.

## 1. Backbone, Budget & Training Protocol
- **Frozen Pretrained LLM**: `Qwen/Qwen2.5-0.5B` (494M params, 24 layers, $d=896$, 14 Q heads, 2 KV heads, `bf16` on Colab L4 or `fp16` fallback).
- **Adapted Modules**: Layers `16..23`, `q_proj` ($896 \times 896$) and `o_proj` ($896 \times 896$) — 16 square matrices.
- **Exact Iso-Parameter Adapter Budget**:
  - Primary regime: **$k = 1,792$** scalars/matrix/task (`143,360` total across 5 tasks = **0.029% of backbone**), exact 1.000× match to Rank-1 `LoRA-Bank` / `O-LoRA` and Rank-5 `Seq-LoRA` (`16 * 5 * 2 * 896 = 143,360`).
  - Ultra-sparse percolation regime (H2 stress test): **$k = 256$** scalars/matrix/task (`20,480` total = **0.004% of backbone**, avg `0.286` nonzeros/row $\implies e^{-0.286} \approx \mathbf{75.1\%}$ dead output rows in `Spatial-RandMask`!).
- **Training Hyperparameters (Uniform Across Methods, Per-Family `(lr, α)` Tuned Strictly on `T0` Val)**:
  - Optimizer: `AdamW(weight_decay=0.01)` with cosine LR schedule (10% warmup), `grad_clip = 1.0`, `batch_size = 32`, `epochs = 3` (`~188` steps/task on 2,000 train examples), 3 seeds (`[42, 123, 2026]`).
  - Loss: Standard full-vocab causal LM cross-entropy on the single space-prefixed target verbalizer token (plus optional $\lambda_{\text{LM}} = 0.2$ causal LM loss on `<raw_input_text>` tokens ONLY for the `2-Stage FreeEnergy` variant, with its own `Oracle-TaskID` reported!).
  - Exact Layer-16 Activation Caching: Precompute `(h_16, attention_mask, content_mask, input_ids, target_pos, target_tok_id)` once through frozen layers `0..15`, verified against full 24-layer forward in Unit Test #4.

## 2. Unified 17-Class Task-Agnostic Benchmark (5 Real NLP Domains)
Prompt template (100% identical across all tasks, zero task hints):
`Text: <cleaned_raw_text>\nCategory:` -> space-prefixed single token `" " + label`:
- `T0` (`fancyzhx/ag_news`, HTML cleaned): `World`, `Sports`, `Business`, `Technology` (4)
- `T1` (`fancyzhx/dbpedia_14`): `Company`, `School`, `Artist`, `Athlete` (4)
- `T2` (`nyu-mll/glue` `sst2`, PTB detokenized): `Negative`, `Positive` (2)
- `T3` (`dair-ai/emotion`): `Sad`, `Joy`, `Anger`, `Fear` (4)
- `T4` (`nyu-mll/glue` `mnli`, natural `"<premise> <hypothesis>"` with premise capped at 75 tokens): `True`, `Neutral`, `False` (3)

## 3. Methods Audited (15 Entries, 100% Machine-Generated `per_seed` JSON)
1. `Zero-Shot Qwen2.5`
2. `Seq-LoRA` ($r=5$, `143,360` params)
3. `O-LoRA` ($r=1 \times 5$, $\lambda_{\text{orth}} = 0.5$, old $(A_i, B_i)$ frozen, summed at test time, `143,360` params)
4. `FourierFT-Seq` (shared 2D DCT `k=8960`, `143,360` params)
5. `RanPAC-Frozen` (frozen Layer-24 last-token features + `4096` ReLU RP + ridge regression; reports its `16.78M` Gram matrix state explicitly)
6. `Chladni(λ=0) + Seq-Router` (sequential linear router)
7. `Chladni(λ=0) + Entropy` (min 17-class output entropy across all 5 bands)
8. `Chladni(λ=0) + Cosine-Proto` (raw L2 centroid cosine on masked content `h_16`)
9. `Chladni(λ=0) + BgSub-Cosine` (background-subtracted centroid cosine — isolates $r_s=16$ subspace vs anisotropy removal!)
10. `Chladni(λ=0) + Mahalanobis` (rehearsal-free pooled shrunk-covariance $S_W$ Mahalanobis on `h_16`)
11. **`Chladni(λ=0) + Thymic-Subspace` (Primary 1-Stage $O(1)$ Method)**: `c4/fineweb` background $P_{\text{self}}$ ($m=16$) removal + per-task top-$r_s=16$ eigen-subspace affinity (`14,336` floats/task; plus ablations over $m \in \{0, 1, 8, 16\}$ and `wikitext-2` sensitivity!)
12. **`Chladni(λ=0.2) + 2-Stage FreeEnergy` (Primary 2-Stage Precision Method)**: Top-2 `Thymic-Subspace` + FP32 $\Delta\text{NLL}_{\text{text}}(x; t)$ tie-breaking ($\beta=0$) + **zero-hyperparameter blind base-channel reject gate ($\min_t \Delta\text{NLL} > 0$)** for H3!
13. `Spatial-RandMask(k=1792) + Thymic-Subspace` (exact iso-parameter spatial sparse ablation)
14. `LoRA-Bank(r=1) + Thymic-Subspace` (exact iso-parameter low-rank ablation)
15. `Chladni(λ=0) + Oracle-TaskID` & `Chladni(λ=0.2) + Oracle-TaskID` (exact upper bounds & Routing Gap!)
- **Plus Dedicated Stress Probes**:
  - **Probe A (Ultra-Sparse Percolation, $k=256$)**: `Chladni(k=256)` vs `Spatial-RandMask(k=256)` (75% dead rows) across 3 seeds!
  - **Probe B (Surface-Stripped Semantic Acid Test)**: Lowercased + punctuation-stripped `T2 (SST-2)` vs `T3 (Emotion)` routing accuracy!
  - **Probe C (Blind H3 General-Ability Preservation)**: Held-out `wikitext-2` perplexity passed **blindly** through the active router (`Stage-2 ΔNLL>0` gate & `Stage-1 τ` gate) vs `Seq-LoRA`, `O-LoRA`, `FourierFT-Seq`!
