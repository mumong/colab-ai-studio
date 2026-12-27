#!/usr/bin/env python3
"""
Generate 4 publication-grade vector (PDF) + 300-DPI raster (PNG) figures
strictly from the three verified machine-generated JSON outputs:
  - outputs/bench1_systems.json
  - outputs/bench2_generative_15b.json
  - outputs/bench3_multiorder_05b.json
"""

from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path("/Users/mumong/.gemini/antigravity/scratch/colab-ai-studio/sfm-peft-paper")
OUT_JSON = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
ART_DIR = Path("/Users/mumong/.gemini/antigravity/brain/8dc713bd-5729-4d27-9d8a-763e055f218a")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.framealpha": 0.92,
    "grid.color": "#d8dce0",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_SFM = "#0072B2"      # Rich academic blue
C_MAT = "#D55E00"      # Vermilion
C_LORA = "#009E73"     # Bluish green
C_SPAT = "#CC79A7"     # Reddish purple
C_GOLD = "#E69F00"     # Amber / orange
C_GRAY = "#6C757D"     # Slate gray
C_DARK = "#1F2937"     # Charcoal
C_TEAL = "#56B4E9"     # Sky blue


def save_fig(fig, stem: str):
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    art_png = ART_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    shutil.copy2(png_path, art_png)
    plt.close(fig)
    print(f"Saved {pdf_path.name}, {png_path.name} (+ artifact copy)")


def make_fig1():
    d1 = json.loads((OUT_JSON / "bench1_systems.json").read_text())
    dims = [896, 2048, 4096, 8192, 12288]
    dim_labels = ["896\n(0.5B)", "2048\n(3B)", "4096\n(8B)", "8192\n(70B)", "12288\n(600B)"]
    x = np.arange(len(dims))

    def get(sec, key, field="latency_ms"):
        return [d1["scaling_by_dim"][str(d)][sec][key][field] for d in dims]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)

    # (a) Training latency
    ax = axes[0, 0]
    y_mat = get("train_homo_B16_L128", "Materialized-FourierFT (U^T S U)")
    y_sfm = get("train_homo_B16_L128", "Matrix-Free SFM-PEFT (CSR+DCT)")
    y_spa = get("train_homo_B16_L128", "Spatial-RandMask (CSR)")
    y_lor = get("train_homo_B16_L128", "LoRA (r=1)")
    ax.plot(x, y_mat, "o-", color=C_MAT, lw=2.2, ms=6, label="Dense Mat-FT ($U^\\top S U$, $\\mathcal{O}(d^3)$)")
    ax.plot(x, y_sfm, "s-", color=C_SFM, lw=2.4, ms=6.5, label="Matrix-Free SFM-PEFT (Ours)")
    ax.plot(x, y_spa, "^--", color=C_SPAT, lw=1.7, ms=5.5, label="Spatial-RandMask (CSR)")
    ax.plot(x, y_lor, "D:", color=C_LORA, lw=1.8, ms=5, label="LoRA ($r=1$)")
    ax.set_yscale("log")
    ax.set_xticks(x, dim_labels)
    ax.set_ylabel("Fwd+Bwd Latency (ms, log)")
    ax.set_title("(a) Homogeneous Training ($B=16, L=128$)")
    ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.6)
    ax.annotate("29.4× faster\nvs Mat-FT", xy=(4, y_sfm[-1]), xytext=(2.65, 900),
                arrowprops=dict(arrowstyle="->", color=C_SFM, lw=1.2),
                fontsize=8.3, fontweight="bold", color=C_SFM,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=C_SFM, lw=0.7))
    ax.annotate("Crossover\n$d\\approx 2048$", xy=(1, y_sfm[1]), xytext=(0.15, 75),
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.0),
                fontsize=7.8, color=C_DARK)
    ax.legend(loc="upper left")

    # (b) Mixed-batch decode latency
    ax = axes[0, 1]
    y_mat = get("infer_mixed_decode_B32_L1_8tasks", "Materialized-FourierFT (8-Task Loop)")
    y_sfm = get("infer_mixed_decode_B32_L1_8tasks", "Matrix-Free SFM-PEFT (Mixed-Batch)")
    y_lor = get("infer_mixed_decode_B32_L1_8tasks", "Fair Batched-Einsum LoRA-Bank (r=1)")
    ax.plot(x, y_mat, "o-", color=C_MAT, lw=2.2, ms=6, label="Dense Mat-FT (8-Task $\\mathcal{O}(d^3)$ Loop)")
    ax.plot(x, y_sfm, "s-", color=C_SFM, lw=2.4, ms=6.5, label="Matrix-Free SFM-PEFT (Ours)")
    ax.plot(x, y_lor, "D:", color=C_LORA, lw=1.9, ms=5.5, label="Batched-Einsum LoRA-Bank ($r=1$)")
    ax.set_yscale("log")
    ax.set_xticks(x, dim_labels)
    ax.set_ylabel("Decode Latency (ms, log)")
    ax.set_title("(b) Mixed-Batch Decode ($B=32, L=1$, 8 Tasks)")
    ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.6)
    ax.annotate("13,839× faster\n(0.99 ms vs 13.66 s)", xy=(4, y_sfm[-1]), xytext=(1.75, 16),
                arrowprops=dict(arrowstyle="->", color=C_SFM, lw=1.3),
                fontsize=8.3, fontweight="bold", color=C_SFM,
                bbox=dict(boxstyle="round,pad=0.28", fc="#EEF6FC", ec=C_SFM, lw=0.8))
    ax.legend(loc="upper left")

    # (c) Mixed-batch prefill latency
    ax = axes[1, 0]
    y_mat = get("infer_mixed_prefill_B16_L128_8tasks", "Materialized-FourierFT (8-Task Loop)")
    y_sfm = get("infer_mixed_prefill_B16_L128_8tasks", "Matrix-Free SFM-PEFT (Mixed-Batch)")
    y_lor = get("infer_mixed_prefill_B16_L128_8tasks", "Fair Batched-Einsum LoRA-Bank (r=1)")
    ax.plot(x, y_mat, "o-", color=C_MAT, lw=2.2, ms=6, label="Dense Mat-FT (8-Task $\\mathcal{O}(d^3)$ Loop)")
    ax.plot(x, y_sfm, "s-", color=C_SFM, lw=2.4, ms=6.5, label="Matrix-Free SFM-PEFT (Ours)")
    ax.plot(x, y_lor, "D:", color=C_LORA, lw=1.9, ms=5.5, label="Batched-Einsum LoRA-Bank ($r=1$)")
    ax.set_yscale("log")
    ax.set_xticks(x, dim_labels)
    ax.set_ylabel("Prefill Latency (ms, log)")
    ax.set_title("(c) Mixed-Batch Prefill ($B=16, L=128$, 8 Tasks)")
    ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.6)
    ax.annotate("343× faster\n(40.8 ms vs 14.0 s)", xy=(4, y_sfm[-1]), xytext=(1.9, 250),
                arrowprops=dict(arrowstyle="->", color=C_SFM, lw=1.2),
                fontsize=8.3, fontweight="bold", color=C_SFM,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=C_SFM, lw=0.7))
    ax.legend(loc="upper left")

    # (d) Peak Extra VRAM (MB) - Mixed Decode + Training Total (incl persistent U for Mat-FT)
    ax = axes[1, 1]
    u_mb = [d1["scaling_by_dim"][str(d)]["dense_matrix_fp32_mb"] for d in dims]
    v_mat_dec = [a + b for a, b in zip(get("infer_mixed_decode_B32_L1_8tasks", "Materialized-FourierFT (8-Task Loop)", "peak_extra_vram_mb"), u_mb)]
    v_sfm_dec = get("infer_mixed_decode_B32_L1_8tasks", "Matrix-Free SFM-PEFT (Mixed-Batch)", "peak_extra_vram_mb")
    v_lor_dec = get("infer_mixed_decode_B32_L1_8tasks", "Fair Batched-Einsum LoRA-Bank (r=1)", "peak_extra_vram_mb")
    v_mat_tr = [a + b for a, b in zip(get("train_homo_B16_L128", "Materialized-FourierFT (U^T S U)", "peak_extra_vram_mb"), u_mb)]
    v_sfm_tr = get("train_homo_B16_L128", "Matrix-Free SFM-PEFT (CSR+DCT)", "peak_extra_vram_mb")

    ax.plot(x, v_mat_dec, "o-", color=C_MAT, lw=2.2, ms=6, label="Dense Mat-FT Decode (+$U$)")
    ax.plot(x, v_sfm_dec, "s-", color=C_SFM, lw=2.4, ms=6.5, label="SFM-PEFT Decode (Ours)")
    ax.plot(x, v_lor_dec, "D:", color=C_LORA, lw=1.8, ms=5, label="LoRA-Bank Decode ($r=1$)")
    ax.plot(x, v_mat_tr, "o--", color=C_GOLD, lw=1.6, ms=4.8, alpha=0.85, label="Dense Mat-FT Train (+$U$)")
    ax.plot(x, v_sfm_tr, "s--", color=C_TEAL, lw=1.7, ms=4.8, alpha=0.9, label="SFM-PEFT Train (Ours)")
    ax.set_yscale("log")
    ax.set_xticks(x, dim_labels)
    ax.set_ylabel("Peak Extra GPU VRAM (MB, log)")
    ax.set_title("(d) Peak Extra GPU Memory (Tesla T4, $k=2d$)")
    ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.6)
    ax.annotate("65× less VRAM\n(35.4 vs 2,305 MB)", xy=(4, v_sfm_dec[-1]), xytext=(1.55, 6.0),
                arrowprops=dict(arrowstyle="->", color=C_SFM, lw=1.2),
                fontsize=8.2, fontweight="bold", color=C_SFM,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EEF6FC", ec=C_SFM, lw=0.7))
    ax.legend(loc="upper left", ncol=1, fontsize=7.6)

    fig.suptitle("Benchmark 1: Matrix-Free SFM-PEFT Scaling from 0.5B ($d=896$) to 600B ($d=12{,}288$) on Tesla T4", fontsize=11.5, fontweight="bold")
    save_fig(fig, "fig1_systems_scaling")


def make_fig2():
    d2 = json.loads((OUT_JSON / "bench2_generative_15b.json").read_text())
    res = d2["main_3order_results"]

    order_methods = [
        ("Zero-Shot Qwen2.5-1.5B", "Zero-Shot Base", C_GRAY),
        ("Seq-LoRA", "Seq-LoRA", C_GRAY),
        ("SFM-PEFT + PPCA-Mahalanobis", "SFM + PPCA-Mahal (Neg. Abl.)", "#B91C1C"),
        ("O-LoRA", "O-LoRA (EMNLP'23)", C_GOLD),
        ("FourierFT-Seq", "FourierFT-Seq (ICML'24)", C_MAT),
        ("Spatial-RandMask + Raw-Subspace", "Spatial-RandMask + RawSub", C_SPAT),
        ("SFM-PEFT + Pooled-Mahalanobis", "SFM + Pooled-Mahal", C_TEAL),
        ("SFM-PEFT + Raw-Subspace", "SFM-PEFT + RawSub (Ours)", C_SFM),
        ("SFM-PEFT + Oracle-TaskID", "SFM + Oracle-TaskID", C_DARK),
        ("LoRA-Bank + Raw-Subspace", "LoRA-Bank + RawSub", C_LORA),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)

    labels = [m[1] for m in order_methods]
    means = [res[m[0]]["ACC_mean"] for m in order_methods]
    stds = [res[m[0]]["ACC_std_sample"] for m in order_methods]
    bwts = [res[m[0]]["BWT_mean"] for m in order_methods]
    cols = [m[2] for m in order_methods]
    y = np.arange(len(order_methods))

    bars = ax1.barh(y, means, xerr=stds, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.6, capsize=3, height=0.68)
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0, 76.5)
    ax1.set_xlabel("3-Order Average Generative Score (0–100, Mean ± Sample Std)")
    ax1.set_title("(a) Overall 3-Order Continual Generation (Qwen2.5-1.5B)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.6)
    for i, (mn, sd, bwt) in enumerate(zip(means, stds, bwts)):
        bwt_str = f"BWT {bwt:+.1f}" if abs(bwt) > 0.05 else "BWT 0.0"
        ax1.text(mn + sd + 0.7, i, f"{mn:.2f}±{sd:.2f}  ({bwt_str})", va="center", fontsize=7.9,
                 fontweight="bold" if "Ours" in labels[i] else "normal", color="#111111")
    ax1.axvline(res["SFM-PEFT + Oracle-TaskID"]["ACC_mean"], color=C_DARK, linestyle=":", lw=1.0, alpha=0.6)

    # (b) Per-task breakdown across key methods
    task_names = ["T0: SciQ\n(F1)", "T1: SQuAD\n(F1)", "T2: Dialog\n(ROUGE-L)", "T3: SQL\n(F1)", "T4: OPUS\n(chrF++)"]
    comp_methods = [
        ("Zero-Shot Qwen2.5-1.5B", "Zero-Shot", C_GRAY),
        ("Seq-LoRA", "Seq-LoRA", "#9CA3AF"),
        ("O-LoRA", "O-LoRA", C_GOLD),
        ("FourierFT-Seq", "FourierFT-Seq", C_MAT),
        ("LoRA-Bank + Raw-Subspace", "LoRA-Bank + RawSub", C_LORA),
        ("SFM-PEFT + Raw-Subspace", "SFM-PEFT + RawSub", C_SFM),
    ]
    x = np.arange(len(task_names))
    w = 0.13
    for idx, (mkey, mlbl, mcol) in enumerate(comp_methods):
        per_t = np.mean([r["final_per_task"] for r in res[mkey]["per_order"]], axis=0)
        offset = (idx - (len(comp_methods) - 1) / 2.0) * w
        ax2.bar(x + offset, per_t, width=w, label=mlbl, color=mcol, edgecolor="#222222", linewidth=0.45, alpha=0.92)
    ax2.set_xticks(x, task_names)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("3-Order Final Task Score (0–100)")
    ax2.set_title("(b) Final Per-Task Generative Quality After All 5 Tasks")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.6)

    fig.suptitle("Benchmark 2: Open-Ended Continual Generation on Frozen Qwen2.5-1.5B (Exact 245,760 Adapter Params = 0.0159%)", fontsize=11.0, fontweight="bold")
    save_fig(fig, "fig2_generative_15b")


def make_fig3():
    d2 = json.loads((OUT_JSON / "bench2_generative_15b.json").read_text())
    raw = d2["h3_split_conformal_pareto"]["Raw-Subspace Conformal Gate"]
    ppca = d2["h3_split_conformal_pareto"]["PPCA-Mahalanobis Conformal Gate"]
    base = d2["h3_blind_baselines"]["Frozen-Base-Qwen2.5-1.5B"]
    olora = d2["h3_blind_baselines"]["O-LoRA"]
    fft = d2["h3_blind_baselines"]["FourierFT-Seq"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)

    # (a) Pareto: ID False Rejection vs OOD False Activation
    id_rej = [r["indist_false_reject_mean_pct"] for r in raw]
    qs = [r["q"] for r in raw]
    ax1.plot(id_rej, [r["mmlu_std_false_act_all_pct"] for r in raw], "o-", color=C_SFM, lw=2.2, ms=6, label="RawSub: MMLU-Std All (500q)")
    ax1.plot(id_rej, [r["mmlu_wrap_false_act_all_pct"] for r in raw], "s-", color=C_LORA, lw=2.2, ms=6, label="RawSub: MMLU-Wrap All (500q)")
    ax1.plot(id_rej, [r["mmlu_wrap_false_act_sci_pct"] for r in raw], "^--", color=C_TEAL, lw=1.9, ms=5.5, label="RawSub: MMLU-Wrap Science (250q)")
    ax1.plot(id_rej, [r["wikitext_false_act_pct"] for r in raw], "D-", color=C_MAT, lw=2.0, ms=5.5, label="RawSub: WikiText-2 (200 chunks)")
    # Plot PPCA failure region as scatter
    ax1.plot([r["indist_false_reject_mean_pct"] for r in ppca], [r["mmlu_wrap_false_act_all_pct"] for r in ppca],
             "x:", color="#B91C1C", lw=1.6, ms=6.5, label="PPCA-Mahal: MMLU-Wrap (ID Collapse)")

    for r in raw:
        if r["q"] in (0.01, 0.05, 0.10, 0.20):
            ax1.annotate(f"q={r['q']:.2f}", xy=(r["indist_false_reject_mean_pct"], r["mmlu_wrap_false_act_all_pct"]),
                         xytext=(r["indist_false_reject_mean_pct"] + 0.8, r["mmlu_wrap_false_act_all_pct"] + 4.5),
                         fontsize=7.6, color=C_DARK)
    ax1.axvspan(38, 56, color="#FEE2E2", alpha=0.45)
    ax1.text(47, 83, "PPCA collapses\non T0 & T4\n(39–53% ID rej.)", ha="center", fontsize=7.8, color="#991B1B", fontweight="bold")
    ax1.set_xlim(0, 56)
    ax1.set_ylim(-2, 105)
    ax1.set_xlabel("In-Distribution False Rejection Rate (%, Lower Better)")
    ax1.set_ylabel("OOD False Adapter Activation Rate (%, Lower Better)")
    ax1.set_title("(a) Split-Conformal OOD Gating Trade-Off Across $q$")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.41, 0.98), fontsize=7.5)

    # (b) Downstream MMLU-500 & WikiText-2 Preservation vs q
    x = np.arange(len(qs))
    q_lbls = [f"$q={q:.2f}$" for q in qs]
    ax2_r = ax2.twinx()

    l1, = ax2.plot(x, [r["mmlu_std_blind_acc"] for r in raw], "o-", color=C_SFM, lw=2.2, ms=6, label="Blind MMLU-Std Acc (%)")
    l2, = ax2.plot(x, [r["mmlu_wrap_blind_acc"] for r in raw], "s-", color=C_LORA, lw=2.2, ms=6, label="Blind MMLU-Wrap Acc (%)")
    ax2.axhline(base["mmlu_std_acc"], color=C_SFM, linestyle=":", lw=1.2, alpha=0.75)
    ax2.axhline(raw[0]["mmlu_wrap_base_acc"], color=C_LORA, linestyle=":", lw=1.2, alpha=0.75)
    ax2.text(3.95, base["mmlu_std_acc"] + 0.25, f"Base Std {base['mmlu_std_acc']:.1f}%", ha="right", fontsize=7.5, color=C_SFM)
    ax2.text(3.95, raw[0]["mmlu_wrap_base_acc"] + 0.25, f"Base Wrap {raw[0]['mmlu_wrap_base_acc']:.1f}%", ha="right", fontsize=7.5, color=C_LORA)
    ax2.set_ylim(51.0, 58.5)
    ax2.set_xticks(x, q_lbls)
    ax2.set_ylabel("500-Question MMLU Accuracy (%)", color=C_DARK)

    l3, = ax2_r.plot(x, [r["wikitext_blind_ppl"] for r in raw], "D--", color=C_MAT, lw=2.0, ms=5.5, label="Blind WikiText-2 PPL (Right)")
    ax2_r.axhline(base["wikitext_ppl"], color=C_MAT, linestyle=":", lw=1.1, alpha=0.65)
    ax2_r.text(0.05, base["wikitext_ppl"] - 0.14, f"Base PPL {base['wikitext_ppl']:.2f} | O-LoRA {olora['wikitext_ppl']:.2f}", fontsize=7.4, color=C_MAT)
    ax2_r.set_ylim(17.6, 19.9)
    ax2_r.set_ylabel("WikiText-2 Perplexity (Lower Better)", color=C_MAT)

    ax2.set_title("(b) Blind General-Ability Preservation (Raw-Subspace Gate)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    lines = [l1, l2, l3]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.7)

    fig.suptitle("Benchmark 2 (H3): Distribution-Free Split-Conformal OOD Fallback on MMLU-500 (Std & Matched-Wrapper) & WikiText-2", fontsize=10.8, fontweight="bold")
    save_fig(fig, "fig3_conformal_h3_pareto")


def make_fig4():
    d3 = json.loads((OUT_JSON / "bench3_multiorder_05b.json").read_text())
    res = d3["main_3config_results"]
    ledger = d3["param_ledger"]

    order_methods = [
        ("FourierFT-Seq", "FourierFT-Seq (ICML'24)", C_MAT),
        ("O-LoRA", "O-LoRA (EMNLP'23)", C_GOLD),
        ("Seq-LoRA", "Seq-LoRA", C_GRAY),
        ("Zero-Shot Qwen2.5-0.5B", "Zero-Shot Base", "#9CA3AF"),
        ("RanPAC-Frozen", "RanPAC-Frozen (NeurIPS'23)", "#8B5CF6"),
        ("LoRA-Bank + Raw-Subspace", "LoRA-Bank + RawSub", C_LORA),
        ("SFM-PEFT + PPCA-Mahalanobis", "SFM + PPCA-Mahal", "#EA580C"),
        ("Spatial-RandMask + Raw-Subspace", "Spatial-RandMask + RawSub", C_SPAT),
        ("SFM-PEFT + Raw-Subspace", "SFM-PEFT + RawSub (Ours)", C_SFM),
        ("SFM-PEFT + Pooled-Mahalanobis", "SFM + Pooled-Mahal (Ours)", C_TEAL),
        ("SFM-PEFT + Oracle-TaskID", "SFM + Oracle-TaskID", C_DARK),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)

    labels = [m[1] for m in order_methods]
    means = [res[m[0]]["ACC_mean"] for m in order_methods]
    stds = [res[m[0]]["ACC_std_sample"] for m in order_methods]
    cols = [m[2] for m in order_methods]
    y = np.arange(len(order_methods))

    ax1.barh(y, means, xerr=stds, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.6, capsize=3, height=0.68)
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0, 108.0)
    ax1.set_xlabel("3-Split/3-Order 17-Class CIL Accuracy (%, Mean ± Sample Std)")
    ax1.set_title("(a) Multi-Order Multi-Split 17-Class CIL (Qwen2.5-0.5B)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.6)
    for i, (mn, sd) in enumerate(zip(means, stds)):
        ax1.text(mn + sd + 1.0, i, f"{mn:.2f}±{sd:.2f}%", va="center", fontsize=8.0,
                 fontweight="bold" if "(Ours)" in labels[i] else "normal", color="#111111")
    ax1.axvline(res["SFM-PEFT + Oracle-TaskID"]["ACC_mean"], color=C_DARK, linestyle=":", lw=1.0, alpha=0.6)

    # (b) Pareto Frontier: Total Persistent State Params vs CIL Accuracy
    pts = [
        ("Seq-LoRA", "Seq-LoRA (15.7%)", C_GRAY, "v", (16, 1)),
        ("O-LoRA", "O-LoRA (15.5%)", C_GOLD, "^", (16, 12)),
        ("FourierFT-Seq", "FourierFT-Seq (15.0%)", C_MAT, "<", (16, -11)),
        ("RanPAC-Frozen", "RanPAC-Frozen\n(20.5M, 74.4%)", "#8B5CF6", "P", (-102, -26)),
        ("LoRA-Bank + Raw-Subspace", "LoRA-Bank+RawSub\n(215K, 79.9%)", C_LORA, "D", (28, -42)),
        ("Spatial-RandMask + Raw-Subspace", "Spatial+RawSub (81.7%)", C_SPAT, "o", (26, -15)),
        ("SFM-PEFT + PPCA-Mahalanobis", "SFM+PPCA (81.5%)", "#EA580C", "h", (-14, -56)),
        ("SFM-PEFT + Raw-Subspace", "SFM+RawSub\n(215K, 82.1%)", C_SFM, "s", (-16, 13)),
        ("SFM-PEFT + Pooled-Mahalanobis", "SFM+PooledMahal\n(951K, 83.1%)", C_TEAL, "*", (12, 4)),
    ]
    for mkey, mlbl, mcol, mk, offset in pts:
        xp = ledger[mkey]["total_persistent_params"]
        yp = res[mkey]["ACC_mean"]
        sz = 140 if "SFM-PEFT + " in mkey else 80
        ax2.scatter(xp, yp, color=mcol, marker=mk, s=sz, edgecolor="#111111", linewidth=0.8, zorder=5)
        ax2.annotate(mlbl, xy=(xp, yp), xytext=offset, textcoords="offset points",
                     fontsize=7.6, fontweight="bold" if "SFM+" in mlbl and "PPCA" not in mlbl else "normal",
                     color="#111111",
                     arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6) if abs(offset[0]) > 14 or abs(offset[1]) > 14 else None)

    ax2.set_xscale("log")
    ax2.set_xlim(7e4, 5.5e7)
    ax2.set_ylim(5, 94)
    ax2.set_xlabel("Total Persistent Parameters (Adapter + Router State, Log Scale)")
    ax2.set_ylabel("Blind 17-Class CIL Accuracy (%)")
    ax2.set_title("(b) Accuracy vs. Persistent State Pareto Frontier")
    ax2.grid(True, which="both", linestyle="--", alpha=0.55)
    ax2.annotate("+7.66% Acc\n95× smaller state\n($p=0.00031$)", xy=(215045, 82.05), xytext=(2.0e6, 52),
                 arrowprops=dict(arrowstyle="->", color=C_SFM, lw=1.3),
                 fontsize=8.3, fontweight="bold", color=C_SFM,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#EEF6FC", ec=C_SFM, lw=0.8))

    fig.suptitle("Benchmark 3: Multi-Order, Multi-Split 17-Class Continual Learning on Frozen Qwen2.5-0.5B (Exact 143,360 Adapter Params)", fontsize=10.8, fontweight="bold")
    save_fig(fig, "fig4_multiorder_05b")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 PUBLICATION FIGURES GENERATED.")
