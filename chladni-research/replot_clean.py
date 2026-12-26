"""Regenerate final publication-grade PNG charts from v3_verified_results.json + Suite 1 data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/mumong/.gemini/antigravity/scratch/colab-ai-studio/chladni-research/outputs")
ART = Path("/Users/mumong/.gemini/antigravity/brain/8dc713bd-5729-4d27-9d8a-763e055f218a")
V2 = json.loads((ROOT / "benchmark_results.json").read_text(encoding="utf-8"))
V3 = json.loads((ROOT / "v3_verified_results.json").read_text(encoding="utf-8"))

ORDER = [
    "Dense-Seq",
    "Dense-EWC",
    "PSP-Random",
    "Chladni-Spatial",
    "Spatial-RandMask",
    "LowRank-IsoParam",
    "Independent-Narrow",
    "RandOrth-Spectral",
    "Chladni-Spectral",
    "Dense-Joint",
]


def color_for(m: str) -> str:
    if m == "Chladni-Spectral":
        return "#38bdf8"
    if m == "Chladni-Spatial":
        return "#818cf8"
    if m == "Dense-Joint":
        return "#f59e0b"
    if m == "RandOrth-Spectral":
        return "#c084fc"
    if m in ("Spatial-RandMask", "LowRank-IsoParam", "Independent-Narrow"):
        return "#34d399"
    return "#64748b"


def style_ax(ax):
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")


def plot_suite(summary: dict, std_key: str, suptitle: str, out_name: str, std_label: str, ref_line=None, bwt_xlim=None, ttests=None):
    labels = [m for m in ORDER if m in summary]
    acc_m = [summary[m]["ACC_mean"] for m in labels]
    acc_s = [summary[m][std_key] for m in labels]
    pla_m = [summary[m]["Plasticity_mean"] for m in labels]
    bwt_m = [summary[m]["BWT_mean"] for m in labels]
    colors = [color_for(m) for m in labels]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(suptitle, color="#f8fafc", fontsize=13.8, fontweight="bold", y=0.97)
    for ax in axes:
        style_ax(ax)

    # Left: Horizontal Bar Chart
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos, acc_m, xerr=acc_s, color=colors, height=0.62, capsize=4, ecolor="#f8fafc", alpha=0.95)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9.8, color="#f8fafc")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 118)
    axes[0].set_xlabel(f"Final Average Accuracy ACC (%) — {std_label}", fontsize=10.3)
    axes[0].set_title("Final Accuracy (Higher is Better)", fontsize=11.5, pad=10)

    if ref_line is not None:
        r_val, r_lbl = ref_line
        axes[0].axvline(r_val, color="#f43f5e", linestyle=":", linewidth=1.6)
        axes[0].text(r_val - 1.2, 0.35, r_lbl, color="#fda4af", fontsize=8.8, fontweight="bold", va="top", ha="right",
                     bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="#f43f5e", alpha=0.85))

    for i, (m, m_v, s_v) in enumerate(zip(labels, acc_m, acc_s)):
        star = ""
        if ttests and m in ttests and ttests[m]["significant_p05"]:
            star = " *" if ttests[m]["p_value_two_sided"] >= 0.01 else " **"
        axes[0].text(m_v + s_v + 1.3, i, f"{m_v:.1f}±{s_v:.1f}%{star}", va="center",
                     color="#38bdf8" if m == "Chladni-Spectral" else "#f8fafc",
                     fontsize=8.8, fontweight="bold")

    if ttests:
        fig.text(0.02, 0.015, "* p<0.05, ** p<0.01 vs Chladni-Spectral (two-sided paired t-test on per-seed ACC)",
                 ha="left", va="bottom", color="#94a3b8", fontsize=8.4, style="italic")

    # Right: Stability (BWT) vs Plasticity — completely non-overlapping callout column
    axes[1].axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.3)
    axes[1].scatter(bwt_m, pla_m, s=135, c=colors, edgecolors="#f8fafc", linewidths=1.3, zorder=5)

    y_span = max(max(pla_m) - min(pla_m), 4.0)
    y_min = min(pla_m) - 0.16 * y_span
    y_max = max(pla_m) + 0.14 * y_span
    axes[1].set_ylim(y_min, y_max)

    if bwt_xlim is not None:
        axes[1].set_xlim(*bwt_xlim)
    else:
        min_bwt = min(bwt_m)
        axes[1].set_xlim(min_bwt - max(abs(min_bwt) * 0.15, 2.5), max(abs(min_bwt) * 0.08, 1.5))

    x0, x1 = axes[1].get_xlim()
    x_span = x1 - x0
    min_dy = (y_max - y_min) * 0.088

    # Separate near-zero BWT points (|BWT| < 8.0) into a clean stacked vertical list on the right-center
    zero_pts = [(labels[i], bwt_m[i], pla_m[i]) for i in range(len(labels)) if abs(bwt_m[i]) < 8.0]
    nonzero_pts = [(labels[i], bwt_m[i], pla_m[i]) for i in range(len(labels)) if abs(bwt_m[i]) >= 8.0]

    zero_pts.sort(key=lambda t: t[2], reverse=True)
    # Evenly space labels vertically if they cluster
    n_z = len(zero_pts)
    top_y = y_max - (y_max - y_min) * 0.06
    bot_y = max(y_min + (y_max - y_min) * 0.08, top_y - (n_z - 1) * min_dy)
    ys_target = np.linspace(top_y, bot_y, n_z) if n_z > 1 else [zero_pts[0][2]]

    for (lbl, bx, py), ty in zip(zero_pts, ys_target):
        tx = bx - x_span * 0.14 if bx == 0 else bx - x_span * 0.14
        axes[1].annotate(
            f"{lbl} ({py:.1f}%)",
            xy=(bx, py),
            xytext=(tx, ty),
            ha="right",
            va="center",
            fontsize=8.6,
            color="#38bdf8" if lbl == "Chladni-Spectral" else "#e2e8f0",
            fontweight="bold" if lbl == "Chladni-Spectral" else "normal",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    nonzero_pts.sort(key=lambda t: t[1])
    for lbl, bx, py in nonzero_pts:
        dx = x_span * 0.04 if bx < (x0 + x1) * 0.55 else -x_span * 0.04
        dy = -y_span * 0.05 if lbl == "PSP-Random" and abs(bx) < 10 else 0.0
        ha = "left" if dx > 0 else "right"
        axes[1].annotate(
            f"{lbl} ({py:.1f}%)",
            xy=(bx, py),
            xytext=(bx + dx, py + dy),
            ha=ha,
            va="center",
            fontsize=8.6,
            color="#e2e8f0",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    axes[1].set_xlabel("Backward Transfer BWT (%)  [0% = Zero Forgetting]", fontsize=10.3)
    axes[1].set_ylabel("Peak Current-Task Plasticity (%)", fontsize=10.3)
    axes[1].set_title("Stability (BWT) vs. Plasticity Trade-Off", fontsize=11.5, pad=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    for dest in (ROOT / out_name, ART / out_name):
        fig.savefig(dest, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    # Suite 1 (v2 verified, 3 seeds)
    plot_suite(
        V2["suite1"]["methods"],
        "ACC_std",
        "Suite 1: 5 High-Conflict Relational Sequence Tasks (d=128, 4 Layers, 3 Seeds)",
        "suite1_results.png",
        "Mean ± Std (3 Seeds)",
        bwt_xlim=(-96, 6),
    )
    # Suite 1B (v3 bug-fixed, 5 seeds, unbiased sample std, paired t-tests)
    plot_suite(
        V3["suite1b_5seed"]["methods"],
        "ACC_std_sample",
        "Suite 1B (v3 Verified): Extreme Compression (d=64, 3L, T=8 = 12.5%/Task, 5 Seeds)",
        "suite1b_stress.png",
        "Mean ± Sample Std (5 Seeds, ddof=1)",
        bwt_xlim=(-88, 5),
        ttests=V3["suite1b_5seed"]["paired_ttests_vs_chladni"],
    )
    # Suite 2 (v3 bug-fixed, 3 seeds, unbiased sample std, paired t-tests)
    plot_suite(
        V3["suite2_fixed"]["methods"],
        "ACC_std_sample",
        "Suite 2 (v3 Fixed): 4 Real Continual NLP Domains (Unit-RMS bert-tiny, 3 Seeds)",
        "suite2_results.png",
        "Mean ± Sample Std (3 Seeds, ddof=1)",
        ref_line=(V3["suite2_fixed"]["linear_probe_sanity"]["mean"], "Frozen Linear Probe (88.8%)"),
        bwt_xlim=(-32, 2.5),
        ttests=V3["suite2_fixed"]["paired_ttests_vs_chladni"],
    )
    print("All v3 final charts regenerated cleanly!")


if __name__ == "__main__":
    main()
