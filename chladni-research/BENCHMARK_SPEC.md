# Benchmark Specification v2 (Post-Reviewer Audit — All 8 Mandatory Fixes Applied)

## Audit Status
- Independent Reviewer pre-run verdict: `REVISE_BEFORE_RUN` -> All 8 mandatory revisions integrated below.
- Scope explicitly declared: `Chladni-Spectral`, `Spatial-RandMask`, `RandOrth-Spectral`, `LowRank-IsoParam`, and `Independent-Narrow` operate in **Fixed-$T$ Task-IL** ($T$ known upfront for $1/T$ capacity partitioning); `Dense-Seq`, `Dense-EWC`, `PSP-Random`, and `Chladni-Spatial` require no upfront $T$ partitioning.

## Zero-Loophole Shared-Component Protocol (Identical Across All Methods)
- **Backbone**: Bidirectional 4-layer Pre-Norm Transformer Encoder ($d=128$, 4 heads, $d_{\text{ff}}=256$, `bias=False` on all 6 linear projections per block = 24 matrices = **524,288** trainable params in Dense).
- **Embeddings (0 trainable params)**:
  - Suite 1: Frozen exact orthonormal rows ($V \times 128$ via QR, unit-norm scaled by $\sqrt{d}$ before RMSNorm).
  - Suite 2: Frozen native 128-dim static word embeddings from `prajjwal1/bert-tiny` (zero projection, zero dataset leakage). For `Independent-Narrow` ($d_{\text{narrow}} < 128$), fixed frozen orthonormal projection $128 \to d_{\text{narrow}}$.
- **Positional Encoding (0 trainable params)**: Frozen Sinusoidal PE.
- **Normalization (0 trainable params)**: Parameter-free `RMSNorm(elementwise_affine=False)`.
- **Output Head (0 trainable params)**: Frozen orthonormal readout $W_{\text{head}} \in \mathbb{R}^{C \times d}$ with **unit L2-norm rows** (`W_head @ W_head.T = I_C`), giving logits in $[-\sqrt{d}, +\sqrt{d}]$.
- **Task Conditioning**: Frozen orthogonal `[TASK_t]` prefix token for `Dense-Seq`, `Dense-EWC`, `Dense-Joint`.
- **Pooling**: Suite 1 reads out at the final position (or `[CLS]`/`[TASK_t]`); Suite 2 uses masked mean-pooling over non-padding tokens.

## 10 Competing Methods (Strict 3-Column Parameter Audit + Automated Unit Tests)
1. `Dense-Seq` (Lower bound: sequential training)
2. `Dense-EWC` (Exact multi-task EWC, full-train normalized diagonal Fisher, $\lambda \in \{10^1, 10^2, 10^3, 10^4, 10^5\}$ sweep)
3. `PSP-Random` (Cheung et al. NeurIPS 2019: exact orthogonal Walsh-Hadamard keys $c_t \in \{-1, +1\}^{d_{\text{in}}}$, sequential SGD)
4. `Chladni-Spatial` (1787 Chladni 2D spatial standing wave, $\sqrt{2}$ normalized so $\text{RMS}=1$, DCT-II midpoint grid $(i+0.5)/d$, 0 extra params/task)
5. `Spatial-RandMask` (PackNet-static equal-budget disjoint spatial masking, $BWT=0$ enforced via masked AdamW)
6. `LowRank-IsoParam` ($W_{\text{eff}}(t) = B_t A_t$, no frozen base $W_0$, $\le 1\times$ total Dense params, $BWT=0$)
7. `Independent-Narrow` ($T$ independent narrow Dense Transformers: $d=56$ for $T=5$, $d=64$ for $T=4$, $\le 1\times$ total Dense params, $BWT=0$)
8. `RandOrth-Spectral` (Haar-random orthogonal basis ablation $Q_{\text{out}}^T (W_{\text{spec}} \odot M_t) Q_{\text{in}}$, falsification control for 2D DCT inductive bias, $BWT=0$)
9. `Chladni-Spectral` (Our 2D DCT harmonic frequency-division multiplexing: deterministic radial-rank interleaved masks $M_t$, analytic parameter-free DCT basis, masked AdamW so $BWT=0$)
10. `Dense-Joint` (Oracle Upper Bound: simultaneous joint multi-task batches)
+ `Frozen-Emb Linear Probe` sanity baseline on Suite 2.

## Mandatory Pre-Run Automated Assertions
1. `assert_masked_adamw_zero_leakage`: Verify `max_abs_diff(W_spec[~M_t]) == 0.0` after 10 steps of `AdamW(weight_decay=0.5)`.
2. `assert_chladni_spatial_math`: Verify `RMS(C_{m,n}) ≈ 1.0` and `|<C_{m1,n1}, C_{m2,n2}>| < 1e-5` on DCT-II midpoint grid.
3. `assert_iso_param_budget`: Verify all Iso-Parameter methods have `Total Stored Params <= Dense` (except `RandOrth-Spectral` which is explicitly logged with its stored random basis overhead!).
4. `assert_suite1_single_task_grokking`: Verify single-task `Dense` achieves $>95\%$ val accuracy on all 5 modular arithmetic tasks ($p=53$).

## Suites & Multi-Seed Rigor
- **Suite 1 (High-Conflict Relational Sequence-Reasoning, Len-8 Sequences of Distinct Ints in `0..15`)**: 4,000 train / 1,000 disjoint held-out val sequences shared identically across 5 mutually contradictory rules (`T0: argmax`, `T1: argmin`, `T2: 2nd-max`, `T3: 2nd-min`, `T4: (x[0]+x[7]) mod 8`), 8-class frozen orthonormal readout, hard pre-run gate `min(single-task Dense val acc) >= 85%`. 3 seeds (`42, 123, 2026`). *(Note: initial p=53 modular arithmetic failed the Reviewer's pre-run grokking gate on non-commutative tasks `[75.6, 1.4, 0.4, 76.7, 4.3]` within 1,200 steps, so Suite 1 was upgraded to a reliably learnable, genuinely non-linear relational sequence benchmark.)*
- **Suite 2 (Real-World Rehearsal-Free Continual NLP, 4 Non-Overlapping Domains)**: `AG News` (World vs Sports), `AG News` (Business vs Sci/Tech), `SST-2` (Sentiment), `DBPedia-14` (Company vs Athlete) — 4,000 train / 1,000 val per task, `max_len=64`. 3 seeds (`42, 123, 2026`).
- **Metrics**: `ACC`, `BWT`, corrected `FM` ($l \in \{i..T-2\}$), `Plasticity` (peak current-task acc), 3-column param table, training ms/step, uncached & cached inference ms/batch, peak VRAM (MB).
- **Bonus Physics Experiment**: Energy-preserving spherical chord interpolation $M(\alpha) = \cos(\frac{\pi}{2}\alpha)M_0 + \sin(\frac{\pi}{2}\alpha)M_1$ across `Chladni-Spectral`, `Spatial-RandMask`, and `RandOrth-Spectral`.
