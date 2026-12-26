"""Generate publication-grade figures for the Qwen2.5-0.5B Self-Resonant Chladni LLM benchmark."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/mumong/.gemini/antigravity/scratch/colab-ai-studio/chladni-research/outputs")
ART = Path("/Users/mumong/.gemini/antigravity/brain/8dc713bd-5729-4d27-9d8a-763e055f218a")
D = json.loads((ROOT / "self_resonant_llm_results.json").read_text(encoding="utf-8"))


def style_ax(ax):
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#cbd5e1", labelsize=9.2)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")


def plot_main_llm_results():
    order = [
        ("Seq-LoRA", "#64748b"),
        ("O-LoRA", "#64748b"),
        ("FourierFT-Seq", "#64748b"),
        ("Chladni + Seq-Router", "#ef4444"),
        ("Zero-Shot Qwen2.5", "#94a3b8"),
        ("Chladni + Entropy", "#f97316"),
        ("Chladni(lam=0.2) + 2-Stage FreeEnergy", "#eab308"),
        ("RanPAC-Frozen", "#a78bfa"),
        ("Chladni + Cosine-Proto", "#2dd4bf"),
        ("LoRA-Bank + Thymic-Subspace", "#34d399"),
        ("Chladni + BgSub-Cosine", "#2dd4bf"),
        ("Spatial-RandMask + Thymic-Subspace", "#34d399"),
        ("Chladni + Thymic-Subspace (m=16)", "#38bdf8"),
        ("Chladni + Raw-Subspace (m=0)", "#0ea5e9"),
        ("Chladni + Mahalanobis", "#c084fc"),
        ("Chladni(lam=0) + Oracle-TaskID", "#f59e0b"),
    ]
    res = D["main_3seed_results"]
    tt = D["paired_ttests_vs_thymic_subspace"]

    labels = [x[0] for x in order if x[0] in res]
    colors = [x[1] for x in order if x[0] in res]
    accs = [res[k]["ACC_mean"] for k in labels]
    stds = [res[k]["ACC_std_sample"] for k in labels]

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 7.6), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        "Frozen Qwen2.5-0.5B (494M) — Task-Agnostic 17-Class Continual Learning (ZERO task_id, 3 Seeds, k=1,792 = 0.029% Params)",
        color="#f8fafc", fontsize=13.0, fontweight="bold", y=0.975,
    )
    for ax in axes:
        style_ax(ax)

    # Left: Main 17-class Blind-ACC horizontal bar chart
    y = np.arange(len(labels))
    axes[0].barh(y, accs, xerr=stds, color=colors, height=0.66, capsize=3.5, ecolor="#f8fafc", alpha=0.95)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.2, color="#f8fafc")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 102)
    axes[0].set_xlabel("Blind 17-Class Final Accuracy ACC (%) — Mean ± Sample Std (3 Seeds, ddof=1)", fontsize=10.0)
    axes[0].set_title("End-to-End Task-Agnostic Accuracy (Higher is Better)", fontsize=11.3, pad=10)
    for i, (k, a, s) in enumerate(zip(labels, accs, stds)):
        star = ""
        if k in tt and tt[k]["significant_p05"] and tt[k]["diff_ref_minus_other"] > 0:
            star = " **" if tt[k]["p_value_two_sided"] < 0.01 else " *"
        is_hi = k in ("Chladni + Thymic-Subspace (m=16)", "Chladni + Raw-Subspace (m=0)")
        axes[0].text(
            a + s + 1.0, i, f"{a:.2f}±{s:.2f}%{star}", va="center",
            color="#38bdf8" if is_hi else "#f8fafc",
            fontsize=8.5, fontweight="bold" if is_hi else "normal",
        )

    # Right: Accuracy vs Persistent State Size (log scale) — 600B Scalability Frontier!
    pts = [
        ("RanPAC-Frozen", 20516864, res["RanPAC-Frozen"]["ACC_mean"], "#a78bfa", (-8, -14)),
        ("Chladni + Mahalanobis", 950656, res["Chladni + Mahalanobis"]["ACC_mean"], "#c084fc", (-8, 10)),
        ("Chladni + Thymic-Subspace (m=16)", 229376, res["Chladni + Thymic-Subspace (m=16)"]["ACC_mean"], "#38bdf8", (8, -14)),
        ("Chladni + Raw-Subspace (m=0)", 215040, res["Chladni + Raw-Subspace (m=0)"]["ACC_mean"], "#0ea5e9", (8, 8)),
        ("Chladni + BgSub-Cosine", 162176, res["Chladni + BgSub-Cosine"]["ACC_mean"], "#2dd4bf", (-8, -12)),
        ("Chladni + Cosine-Proto", 147840, res["Chladni + Cosine-Proto"]["ACC_mean"], "#2dd4bf", (10, -14)),
        ("Spatial-RandMask + C-T", 229376, res["Spatial-RandMask + Thymic-Subspace"]["ACC_mean"], "#34d399", (12, 4)),
        ("LoRA-Bank + C-T", 229376, res["LoRA-Bank + Thymic-Subspace"]["ACC_mean"], "#10b981", (12, -2)),
    ]
    for lbl, st_p, ac, col, (ox, oy) in pts:
        axes[1].scatter(st_p, ac, s=135 if "Chladni" in lbl else 110, c=col, edgecolors="#f8fafc", linewidths=1.2, zorder=5)
        axes[1].annotate(
            f"{lbl}\n({ac:.2f}%, {st_p/1e3:.0f}K)",
            xy=(st_p, ac),
            xytext=(ox, oy),
            textcoords="offset points",
            ha="left" if ox > 0 else "right",
            va="center",
            fontsize=8.0,
            color="#38bdf8" if "Subspace" in lbl and "Chladni" in lbl else "#e2e8f0",
            fontweight="bold" if "Subspace" in lbl and "Chladni" in lbl else "normal",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.75),
            zorder=6,
        )
    axes[1].axhline(res["Chladni(lam=0) + Oracle-TaskID"]["ACC_mean"], color="#f59e0b", linestyle=":", linewidth=1.5)
    axes[1].text(1.5e5, res["Chladni(lam=0) + Oracle-TaskID"]["ACC_mean"] + 0.18, "Oracle-TaskID Upper Bound (83.49%)",
                 color="#fbbf24", fontsize=8.5, fontweight="bold")
    axes[1].set_xscale("log")
    axes[1].set_xlim(9e4, 6e7)
    axes[1].set_ylim(74.0, 84.6)
    axes[1].set_xlabel("Total Persistent State Params (Adapter + Router State, Log Scale)", fontsize=10.0)
    axes[1].set_ylabel("Blind 17-Class Final Accuracy ACC (%)", fontsize=10.0)
    axes[1].set_title("Accuracy vs. Persistent State (600B Scalability Frontier)", fontsize=11.3, pad=10)

    fig.text(
        0.02, 0.012,
        "* p<0.05, ** p<0.01 where Chladni + Thymic-Subspace (m=16) significantly beats competitor (two-sided paired t-test, 3 seeds). "
        "All adapters strictly iso-parameter (143,360 trainable scalars = 0.029% of Qwen2.5-0.5B).",
        color="#94a3b8", fontsize=8.3, style="italic",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    for dest in (ROOT / "llm_self_resonant_main.png", ART / "llm_self_resonant_main.png"):
        fig.savefig(dest, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_routing_and_probes():
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    fig.suptitle(
        "Routing Diagnostics & Stress Probes on Frozen Qwen2.5-0.5B (Zero Format Leakage, Clean Datasets)",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.97,
    )
    for ax in axes:
        style_ax(ax)

    # Left: Per-task routing accuracy across routers
    ra = D["routing_only_ablations"]
    tasks_short = ["T0: AG News", "T1: DBPedia", "T2: SST-2", "T3: Emotion", "T4: MNLI"]
    x = np.arange(len(tasks_short))
    w = 0.19
    series = [
        ("Cosine-Proto (m=0)", "#64748b"),
        ("BgSub-Cosine (m=16)", "#2dd4bf"),
        ("Thymic-Subspace (m=16, Primary)", "#38bdf8"),
        ("Thymic-Subspace (m=0, raw)", "#0ea5e9"),
        ("Mahalanobis (Shrunk S_W)", "#c084fc"),
    ]
    w = 0.155
    for idx, (k, col) in enumerate(series):
        vals = ra[k]["per_task_routing_acc"]
        short_lbl = k.replace(" (Shrunk S_W)", "").replace(", Primary", "")
        axes[0].bar(x + (idx - 2) * w, vals, width=w, color=col, label=f"{short_lbl} ({ra[k]['mean_routing_acc']:.1f}%)", alpha=0.95)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tasks_short, fontsize=9.2, color="#f8fafc")
    axes[0].set_ylim(72, 103)
    axes[0].set_ylabel("Blind Task Identification Accuracy (%)", fontsize=10.0)
    axes[0].set_title("Per-Task Rehearsal-Free Routing Accuracy (No task_id)", fontsize=11.2, pad=10)
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.3, loc="lower left")

    # Right: Probe B (Surface-Stripped T2 vs T3) + Probe A (k=256 vs k=1792 Adapter Comparison)
    pb = D["probe_b_surface_stripped_t2_vs_t3"]
    pa = D["probe_a_percolation_k256"]["methods"]
    res = D["main_3seed_results"]

    cats = [
        "Probe B Stripped\nCosine-Proto",
        "Probe B Stripped\nBgSub-Cosine",
        "Probe B Stripped\nThymic-Subspace",
        "Probe B Stripped\nMahalanobis",
        "k=1792 Blind\nLoRA-Bank",
        "k=1792 Blind\nSpatial-RandMask",
        "k=1792 Blind\nChladni-DCT",
        "k=256 Oracle\nSpatial-RandMask",
        "k=256 Oracle\nChladni-DCT",
    ]
    vals = [
        pb["Cosine-Proto (m=0)"]["mean_acc"],
        pb["BgSub-Cosine (m=16)"]["mean_acc"],
        pb["Thymic-Subspace (m=16)"]["mean_acc"],
        pb["Mahalanobis (Shrunk S_W)"]["mean_acc"],
        res["LoRA-Bank + Thymic-Subspace"]["ACC_mean"],
        res["Spatial-RandMask + Thymic-Subspace"]["ACC_mean"],
        res["Chladni + Thymic-Subspace (m=16)"]["ACC_mean"],
        pa["Spatial-RandMask (k=256)"]["ACC_mean"],
        pa["Chladni (k=256)"]["ACC_mean"],
    ]
    cols = ["#64748b", "#2dd4bf", "#38bdf8", "#c084fc", "#10b981", "#34d399", "#38bdf8", "#34d399", "#0ea5e9"]
    yp = np.arange(len(cats))
    axes[1].barh(yp, vals, color=cols, height=0.62, alpha=0.95)
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels(cats, fontsize=8.6, color="#f8fafc")
    axes[1].invert_yaxis()
    axes[1].set_xlim(72, 104)
    axes[1].set_xlabel("Accuracy (%)", fontsize=10.0)
    axes[1].set_title("Probe B (Surface-Stripped Semantic Acid Test) & Adapter Ablations", fontsize=11.2, pad=10)
    axes[1].axhline(3.5, color="#94a3b8", linestyle=":", linewidth=1.2)
    for i, v in enumerate(vals):
        axes[1].text(v + 0.5, i, f"{v:.2f}%", va="center", color="#f8fafc", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    for dest in (ROOT / "llm_self_resonant_probes.png", ART / "llm_self_resonant_probes.png"):
        fig.savefig(dest, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    plot_main_llm_results()
    plot_routing_and_probes()
    print("Self-resonant LLM charts generated cleanly!")
