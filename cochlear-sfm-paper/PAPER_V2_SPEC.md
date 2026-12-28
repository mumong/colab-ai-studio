# Main-Track Research Specification (v2):
# Cochlear-SFM — Active Resonance-Probed Critical-Band 2D-DCT Multiplexing with Sympathetic Transfer and Lateral-Inhibited Conformal Routing for Sub-Rank-1 Continual LLMs

## 1. Core Thesis & Biophysical-Mathematical Innovation
Standard low-rank adaptation (`LoRA`) has a hard integer-rank floor ($r \ge 1 \Rightarrow k \ge 2d$ parameters per $d \times d$ matrix), while coordinate-space sparse adapters (`Spatial-RandMask`) suffer catastrophic neuron disconnection when $k \ll d$ (at least $1 - k/d$ rows/columns receive zero updates), and materialized spectral adapters (`FourierFT`, `DF-CL`) pay $\mathcal{O}(d^2)$ per-layer weight materialization memory that prevents large-$d$ multi-tenant serving.

Inspired by **mammalian cochlear-cortical auditory processing** (von Békésy critical bands, outer hair cell active resonance tuning, sympathetic harmonic coupling, and retinal/cochlear lateral inhibition), **Cochlear-SFM (CR-SFM)** introduces three tightly unified mathematical mechanisms:

1. **Active Cochlear Critical-Band Matrix-Free 2D-DCT Operator (`CriticalBandDCTFunction`)**:
   - Partitions the $d \times d$ 2D-DCT plane into $(d/b)^2$ strictly orthogonal $b \times b$ contiguous critical-band tiles (e.g., $b=16 \Rightarrow 256$ params/tile, $9{,}216$ disjoint tiles at $d=1536$; $b=8 \Rightarrow 64$ params/tile).
   - **Full-Coverage Sub-Rank-1 Theorem**: Even a single $b \times b$ spectral tile ($k = b^2 \ll 2d$, e.g., $1/12\times$ to $1/48\times$ of Rank-1 LoRA) induces a spatially **100% dense** weight delta $\Delta W = \alpha U^\top S U$ coupling all $d$ input dimensions to all $d$ output dimensions with rank up to $b$ (vs.\ $1-k/d$ dead neurons in `Spatial-RandMask` and impossibility of per-layer `LoRA` below $2d$), using **0 bytes of per-layer SVD storage** (unlike `LoRA-XS`, which stores $2bd$ frozen SVD weights per layer).
   - **1-Step Active Cochlear Resonance Probing**: Before training Task $t$, one lightweight matrix-free probe pass on Task $t$'s own training mini-batches computes the exact Frobenius gradient resonance energy $E(r, c) = \|G_{\text{DCT}, r}^\top Z_{\text{DCT}, c}\|_F^2$ across all unoccupied tiles $(r, c) \notin \bigcup_{i<t}\Omega_i$ and assigns Task $t$ the top-$M$ resonant unoccupied tiles.
   - **Tensor-Core Micro-Block GEMM + Exact `irfft` + Recomputed Backward**: Eliminates irregular `cuSPARSE CSR` scatter/gather (replacing it with contiguous batched `(N, M, b) @ (M, b, b)` Tensor-Core GEMMs), replaces full complex `ifft` with exact Hermitian `irfft` (half FFT memory/compute), and saves ONLY `z_bands` (`(N, M, b)`, $8\times$–$768\times$ smaller than `(N, d)`) in `ctx.save_for_backward`.

2. **Sympathetic Harmonic Resonance ($\beta_{t,i}$, Freeze-Safe Positive Forward Transfer)**:
   - All prior tasks' tiles $S_1, \dots, S_{t-1}$ remain strictly frozen (`BWT = 0.00` guaranteed).
   - Task $t$ learns $t-1$ scalar resonance couplings $\beta_{t,i} \in \mathbb{R}$ so $S_t^{\text{eff}} = S_t + \sum_{i<t} \beta_{t,i} S_i$, evaluated inside the **same single shared `DCT` $\to$ `iDCT` pass** (zero extra FFTs, only $t-1$ extra scalars per layer).

3. **Lateral-Inhibited Background-Subtracted Conformal Router (`LI-Subspace`)**:
   - Extracts strictly stationary pre-adaptation representations $h^{(L_0)}(x)$ from frozen lower layers.
   - Subtracts the zero-external-data common-mode narrow-cone anisotropy direction $V_{\text{bg}}$ ($r_{\text{bg}}=1$, fitted strictly on the FIRST arriving task in each continual order, leaving all task domain directions intact), yielding residual features $\tilde{h}(x) = (I - V_{\text{bg}} V_{\text{bg}}^\top) h(x)$.
   - Applies genuine Mexican-Hat Cross-Task Lateral Inhibition in Stage-2 OOD Gating: $s_{\text{LI}}(x, t) = e_t(x) - \gamma \max_{j \neq t} e_j(x)$ ($\gamma = 0.5$), with zero-rehearsal causal Split-Conformal calibration on each task's internal 200-sample `train-calib` slice ($s_{\text{causal}}(x, t) = e_t(x) - \gamma \max_{j \in \mathcal{P}_t} e_j(x)$). We run a full 3-way router ablation: `Raw-Subspace` ($r_{\text{bg}}=0, \gamma=0$) vs `BG-Subtracted` ($r_{\text{bg}}=1, \gamma=0$) vs `LI-Subspace` ($r_{\text{bg}}=1, \gamma=0.5$).
   - *Baseline disclosure*: `VeRA-Bank` omits VeRA's $d$-dim output vector $b \in \mathbb{R}^d$ (denoted `VeRA-d`), since $b$ alone would exceed Sub-Rank-1 budgets $k \in \{64, 256\}$ by $3.5\times$–$24\times$.

---

## 2. Three Audited Main-Track Experimental Suites (NVIDIA Tesla T4)

### Suite 1: Systems Scaling & Exact Equivalence (`bench1_systems_v2.py`, $d \in \{896, 2048, 4096, 8192, 12288\}$)
- **Unit Tests (Exact FP32)**:
  - `dct1d_ortho` vs dense $U$, `idct1d_ortho_irfft` vs dense $U^\top$ (tested on both even $d=896, 1536$ and odd $d=513$), roundtrip error $< 10^{-5}$.
  - `CriticalBandDCTFunction` fwd, `grad_x` ($< 10^{-5}$ abs), `grad_c` ($< 10^{-5}$ rel), mixed-batch decode ($L=1$) & prefill ($L=16$), Sympathetic Resonance $\beta_{t,i}$ equivalence, `AdamW(wd=0.1)` strictly $0.0$ inactive-task drift.
- **Fair Systems Baselines (NO $\mathcal{O}(d^3)$ Strawman!)**:
  1. **`CR-SFM` (`k=256` Sub-Rank-1 $16\times 16$ AND `k=2d` Rank-1 parity)**
  2. **`Materialized-FourierFT-FFT` (Real $\mathcal{O}(d^2 \log d)$ separable 2D-DCT via `rfft`/`irfft`!)** — fair algorithmic compute baseline still paying $\mathcal{O}(d^2)$ materialization VRAM!
  3. **`Legacy CSR SFM-PEFT (v1)`** — directly measures speedup & VRAM savings of `b×b` Critical-Band + `irfft` + recomputed backward.
  4. **`VeRA-Bank` (ICLR'24)** & **`LoRA-XS-Bank`** (reporting both dynamic VRAM and frozen per-layer basis VRAM!).
  5. **`Fair Batched-Einsum LoRA-Bank (r=1)`** (Rank-1 reference).
- **Regimes**: Training Fwd+Bwd (`B=16, L=128`), Mixed-Batch Decode (`B=32, L=1`, 8 tasks), Mixed-Batch Prefill (`B=16, L=128`, 8 tasks).

### Suite 2: Sub-Rank-1 Showdown & 15-Task Continual Stream (`bench2_subrank1_15task.py`)
- **2A: Sub-Rank-1 Budget Sweep on Frozen `Qwen2.5-0.5B` (Official `validation`/`test` Splits, `n=5` Independent Orders/Seeds!)**:
  - 5 cleaned verbalizer tasks totaling 17 classes using **STRICTLY OFFICIAL `test`/`validation` splits** (`ag_news` test, `dbpedia_14` test, `sst2` validation, `emotion` test, `mnli` validation_matched — ZERO intra-`train` leakage!).
  - Parameter budgets per projection: **`k=64` ($8\times 8$, 1/28th of Rank-1)**, **`k=256` ($16\times 16$, 1/7th of Rank-1)**, **`k=1024` ($4\times 16\times 16$, 0.57× of Rank-1)**, and **`k=1792` (Rank-1 parity)**.
  - Matched-parameter competitors: `CR-SFM (Probed)`, `CR-SFM + Sympathetic`, `Random-Block-DCT` (ablation of Active Tuning), `Spatial-RandMask` (tests Dead-Zone Theorem), `Layer-Sparse LoRA (r=1)` (iso-total-params), `VeRA-Bank` (ICLR'24, iso-total-params), `LoRA-XS-Bank` (iso-trainable-params, noting $2bd$ frozen SVD overhead), plus full `LoRA-Bank (r=1)` and `RanPAC-Frozen` references.
- **2B: 15-Task Long Continual Stream on Frozen `Qwen2.5-1.5B` (`T=15` Distinct Real NLP Tasks, Official Splits, `n=3` Task Orders, Sub-Rank-1 `k=256`!)**:
  - 15 distinct real classification/NLU tasks drawn from official HuggingFace splits (`AG News`, `DBPedia-14`, `SST-2`, `Emotion`, `MNLI`, `QNLI`, `QQP`, `RTE`, `MRPC`, `BoolQ`, `Yelp Polarity`, `Amazon Polarity`, `IMDB`, `TweetEval-Sentiment`, `TweetEval-Irony` — or verified available clean splits with exact disjoint evaluation!).
  - Budget: $k = 256$ params/projection ($16\times 16$ tile) $\Rightarrow$ ALL 15 tasks combined use only $61{,}440$ adapter params ($0.004\%$ of 1.54B, $12\times$ smaller than 15-task Rank-1 `LoRA-Bank`!).
  - Evaluates: `Seq-LoRA`, `O-LoRA`, `FourierFT-Seq`, `Spatial-RandMask (k=256)`, `VeRA-Bank (k=256)`, `LoRA-XS-Bank (k=256)`, `Layer-Sparse LoRA (k=256)`, `Random-Block-DCT (k=256)`, **`CR-SFM (k=256)`**, **`CR-SFM + Sympathetic (k=256)`** (explicitly quantifying **Forward Transfer** with `BWT=0.0`!), plus 15-task blind routing comparison (`Raw-Subspace` vs `LI-Subspace` vs `Pooled-Mahalanobis`).

### Suite 3: Open-Ended Continual Generation on `Qwen2.5-1.5B` (`bench3_generative_15b_v2.py`, Official Splits, `n=5` Orders, JOINT Gated H3 Pareto)
- **Official Leak-Free Splits**:
  - `T0: SciQ` (official `test` split, question-only $\to$ Token F1)
  - `T1: SQuAD` (official `validation` split $\to$ Token F1, ZERO shared Wikipedia paragraphs with `train`!)
  - `T2: DialogSum` (official `test` split $\to$ ROUGE-L)
  - `T3: SQL-Gen` (`b-mc2/sql-create-context` grouped strictly by `context` schema so ZERO `CREATE TABLE` schema overlaps between train, calib, and test $\to$ Token F1 + Normalized EM)
  - `T4: OPUS-100 De->En` (official `test` split $\to$ `sacrebleu` chrF++ & BLEU)
- **5 Task Orders (`n=5`, $df=4$)** + wider decoupled 4-point LR grid per family (fixing v1's lower-boundary hit!).
- **Methods**: `Zero-Shot`, `Seq-LoRA`, `O-LoRA`, `FourierFT-Seq`, Sub-Rank-1 `k=256` (`CR-SFM`, `CR-SFM + Sympathetic`, `Random-Block-DCT`, `Spatial-RandMask`, `VeRA-Bank`, `LoRA-XS-Bank`, `Layer-Sparse LoRA`), `CR-SFM (k=1024)`, and full Rank-1 `LoRA-Bank (k=3072)`.
- **JOINT Gated ID-ACC vs OOD-Preservation Pareto (`q ∈ {0.01, 0.02, 0.05, 0.10, 0.20}`)**:
  - Directly evaluates **ACTUAL Gated In-Distribution Generative ACC** at every $q$ alongside OOD preservation for BOTH `Raw-Subspace` and **`LI-Subspace`** (Lateral-Inhibited Background-Subtracted Conformal Gate).
  - OOD Suite: (1) Near-domain `WikiText-2` (200 chunks), (2) 500 Stratified `MMLU-Std` AND `MMLU-Wrap` (evaluated on ALL sequential baselines too!), (3) Far-domain 200 `GSM8K` math questions.
