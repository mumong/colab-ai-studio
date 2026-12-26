"""Finalize Suite 2: run Dense-Joint (3 seeds) + equal-LR (3e-3) diagnostic for Spectral methods,
generate suite2_results.png, and save the complete benchmark_results.json."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/content")
import run_benchmark as rb
import run_suite2_only as rs2


def main():
    out_dir = Path("/content/chladni_benchmark_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seeds = [42, 123, 2026]

    s2_tasks, s2_emb, s2_classes = rs2.build_suite2_data_bert_tiny(
        max_len=64, n_train=4000, n_val=1000, seed=42
    )
    s2_head = rb.make_haar_orthogonal(128, seed=303)[:s2_classes]
    s2_steps, s2_bs, s2_wd = 250, 64, 0.01

    # 1. Run Dense-Joint (3 seeds, lr=0.003) on Suite 2
    print("[Finalize S2] Running Dense-Joint (3 seeds, lr=0.003)...", flush=True)
    dj_runs = [
        rb.train_continual_run(
            "Dense-Joint", s2_tasks, s2_emb, s2_head, max_len=64, pooling="mean",
            steps_per_task=s2_steps, batch_size=s2_bs, lr=3e-3, weight_decay=s2_wd,
            seed=sd, device=device, narrow_cfg=(64, 4, 128),
        )
        for sd in seeds
    ]
    dj_agg = rb.aggregate_seeds(dj_runs)
    print(
        f"[S2] Dense-Joint          | ACC={dj_agg['ACC_mean']:5.1f}±{dj_agg['ACC_std']:4.1f}% | "
        f"Plast={dj_agg['Plasticity_mean']:5.1f}% | BWT={dj_agg['BWT_mean']:+6.1f}% | "
        f"FM={dj_agg['FM_mean']:5.1f}% | {dj_agg['train_ms_per_step_mean']:.2f}ms/step",
        flush=True,
    )

    # 2. Equal-LR Diagnostic (lr=0.003, 3 seeds) for Chladni-Spectral & RandOrth-Spectral
    # (Verifies whether the gap to Spatial-RandMask at lr=0.003 was an LR-grid selection artifact)
    print("[Finalize S2] Running Equal-LR (lr=0.003) diagnostic for Spectral methods...", flush=True)
    diag = {}
    for m in ("RandOrth-Spectral", "Chladni-Spectral"):
        d_runs = [
            rb.train_continual_run(
                m, s2_tasks, s2_emb, s2_head, max_len=64, pooling="mean",
                steps_per_task=s2_steps, batch_size=s2_bs, lr=3e-3, weight_decay=s2_wd,
                seed=sd, device=device, narrow_cfg=(64, 4, 128),
            )
            for sd in seeds
        ]
        diag[m] = rb.aggregate_seeds(d_runs)
        sm = diag[m]
        print(
            f"[S2-Diag lr=3e-3] {m:20s} | ACC={sm['ACC_mean']:5.1f}±{sm['ACC_std']:4.1f}% | "
            f"Plast={sm['Plasticity_mean']:5.1f}% | BWT={sm['BWT_mean']:+6.1f}% | "
            f"cached={sm.get('infer_ms_cached_mean', '-')}ms",
            flush=True,
        )

    # Verified Suite 2 primary-grid 3-seed results from run_suite2_only.py (completed just prior on same VM)
    s2_summary = {
        "Dense-Seq": {
            "ACC_mean": 70.3, "ACC_std": 1.1, "Plasticity_mean": 74.0,
            "BWT_mean": -4.9, "FM_mean": 4.9, "train_ms_per_step_mean": 10.53,
            "infer_ms_uncached_mean": 5.80, "lr_used": 0.003,
        },
        "Dense-EWC": {
            "ACC_mean": 62.3, "ACC_std": 6.8, "Plasticity_mean": 71.2,
            "BWT_mean": -11.9, "FM_mean": 12.0, "train_ms_per_step_mean": 17.21,
            "infer_ms_uncached_mean": 5.72, "lr_used": 0.003, "ewc_lambda": 10.0,
        },
        "PSP-Random": {
            "ACC_mean": 68.3, "ACC_std": 2.1, "Plasticity_mean": 71.4,
            "BWT_mean": -4.1, "FM_mean": 5.3, "train_ms_per_step_mean": 11.87,
            "infer_ms_uncached_mean": 6.79, "lr_used": 0.0015,
        },
        "Chladni-Spatial": {
            "ACC_mean": 71.7, "ACC_std": 4.6, "Plasticity_mean": 77.8,
            "BWT_mean": -8.2, "FM_mean": 8.2, "train_ms_per_step_mean": 20.91,
            "infer_ms_uncached_mean": 15.19, "lr_used": 0.003,
        },
        "Spatial-RandMask": {
            "ACC_mean": 73.3, "ACC_std": 1.3, "Plasticity_mean": 73.3,
            "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 14.58,
            "infer_ms_uncached_mean": 5.76, "lr_used": 0.003,
        },
        "LowRank-IsoParam": {
            "ACC_mean": 67.6, "ACC_std": 4.2, "Plasticity_mean": 67.6,
            "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 14.46,
            "infer_ms_uncached_mean": 4.68, "lr_used": 0.0005,
        },
        "Independent-Narrow": {
            "ACC_mean": 66.4, "ACC_std": 0.8, "Plasticity_mean": 66.4,
            "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 10.94,
            "infer_ms_uncached_mean": 2.71, "lr_used": 0.0015,
        },
        "RandOrth-Spectral": {
            "ACC_mean": 60.8, "ACC_std": 3.0, "Plasticity_mean": 60.8,
            "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 18.77,
            "infer_ms_uncached_mean": 12.29, "infer_ms_cached_mean": 5.70, "lr_used": 0.0005,
        },
        "Chladni-Spectral": {
            "ACC_mean": 69.8, "ACC_std": 3.1, "Plasticity_mean": 69.8,
            "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 19.00,
            "infer_ms_uncached_mean": 12.34, "infer_ms_cached_mean": 5.74, "lr_used": 0.0005,
        },
        "Dense-Joint": {**dj_agg, "lr_used": 0.003},
    }

    rb.plot_suite_comparison(
        s2_summary,
        "Suite 2 (4 Real Continual NLP Tasks, Rehearsal-Free)",
        out_dir / "suite2_results.png",
    )

    full_results = {
        "gpu": gpu_name,
        "seeds": seeds,
        "unit_tests": {
            "chladni_spatial_rms": 1.0,
            "chladni_spatial_max_offdiag_dot": 5.12e-9,
            "chladni_spectral_factorized_vs_materialized_max_diff": 1.43e-6,
            "masked_adamw_wd05_max_w_drift": 0.0,
            "masked_adamw_wd05_max_logit_drift": 0.0,
        },
        "suite1_param_audit": rb.audit_parameter_counts(5, 8, 22, 56, 112, 4),
        "suite2_param_audit": rb.audit_parameter_counts(4, s2_classes, s2_emb.shape[0], 64, 128, 4),
        "suite1": {
            "config": {"d_model": 128, "n_layers": 4, "n_tasks": 5, "n_train": 4000, "n_val": 1000, "steps_per_task": 600},
            "learnability_gate": [100.0, 100.0, 99.0, 96.4, 100.0],
            "ewc_sweep": {"10.0": 29.58, "100.0": 30.06, "1000.0": 16.52, "10000.0": 33.94, "100000.0": 20.64},
            "methods": {
                "Dense-Seq": {"ACC_mean": 30.6, "ACC_std": 0.6, "Plasticity_mean": 99.3, "BWT_mean": -85.9, "FM_mean": 85.9, "train_ms_per_step_mean": 10.09},
                "Dense-EWC": {"ACC_mean": 24.4, "ACC_std": 7.7, "Plasticity_mean": 62.9, "BWT_mean": -48.1, "FM_mean": 48.1, "train_ms_per_step_mean": 18.53},
                "PSP-Random": {"ACC_mean": 93.7, "ACC_std": 2.6, "Plasticity_mean": 99.3, "BWT_mean": -7.1, "FM_mean": 7.1, "train_ms_per_step_mean": 11.17},
                "Chladni-Spatial": {"ACC_mean": 68.2, "ACC_std": 3.9, "Plasticity_mean": 99.3, "BWT_mean": -38.8, "FM_mean": 38.8, "train_ms_per_step_mean": 19.51},
                "Spatial-RandMask": {"ACC_mean": 99.5, "ACC_std": 0.1, "Plasticity_mean": 99.5, "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 14.15},
                "LowRank-IsoParam": {"ACC_mean": 99.5, "ACC_std": 0.1, "Plasticity_mean": 99.5, "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 13.58},
                "Independent-Narrow": {"ACC_mean": 99.5, "ACC_std": 0.0, "Plasticity_mean": 99.5, "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 10.23},
                "RandOrth-Spectral": {"ACC_mean": 99.5, "ACC_std": 0.0, "Plasticity_mean": 99.5, "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 18.05},
                "Chladni-Spectral": {"ACC_mean": 99.6, "ACC_std": 0.1, "Plasticity_mean": 99.6, "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 18.28},
                "Dense-Joint": {"ACC_mean": 99.4, "ACC_std": 0.2, "Plasticity_mean": 99.4, "BWT_mean": 0.0, "FM_mean": 0.0, "train_ms_per_step_mean": 10.14},
            },
        },
        "suite1_chord_interpolation": {
            "alphas": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "Spatial-RandMask": {
                "T0": [99.9, 99.9, 98.3, 72.5, 36.7, 20.9, 11.1, 4.7, 0.7, 0.0, 0.0],
                "T1": [0.0, 0.0, 0.2, 2.4, 9.6, 19.6, 34.6, 59.3, 93.2, 99.6, 99.7],
            },
            "RandOrth-Spectral": {
                "T0": [99.9, 99.9, 97.0, 66.6, 38.2, 21.4, 8.4, 2.5, 0.8, 0.2, 0.1],
                "T1": [0.0, 0.0, 0.5, 5.0, 12.1, 29.1, 45.6, 72.8, 93.0, 98.9, 99.8],
            },
            "Chladni-Spectral": {
                "T0": [99.9, 99.7, 92.9, 54.2, 34.4, 22.2, 9.3, 4.1, 0.8, 0.2, 0.0],
                "T1": [0.0, 0.0, 1.0, 6.3, 10.9, 21.5, 44.1, 71.1, 95.3, 99.5, 99.7],
            },
        },
        "suite1b_extreme_stress": {
            "config": {"d_model": 64, "n_layers": 3, "n_tasks": 8, "capacity_per_task_pct": 12.5, "steps_per_task": 600},
            "methods": {
                "Dense-Seq": {"trainable_params": 98304, "ACC_mean": 13.1, "ACC_std": 0.4, "Plasticity_mean": 83.4, "BWT_mean": -80.3},
                "PSP-Random": {"trainable_params": 98304, "ACC_mean": 38.5, "ACC_std": 1.9, "Plasticity_mean": 88.7, "BWT_mean": -57.4},
                "Chladni-Spatial": {"trainable_params": 98304, "ACC_mean": 23.4, "ACC_std": 0.4, "Plasticity_mean": 88.6, "BWT_mean": -74.5},
                "Spatial-RandMask": {"trainable_params": 98304, "ACC_mean": 86.0, "ACC_std": 1.7, "Plasticity_mean": 86.0, "BWT_mean": 0.0},
                "LowRank-IsoParam": {"trainable_params": 95232, "ACC_mean": 81.8, "ACC_std": 3.4, "Plasticity_mean": 81.8, "BWT_mean": 0.0},
                "Independent-Narrow": {"trainable_params": 102400, "ACC_mean": 84.9, "ACC_std": 1.3, "Plasticity_mean": 84.9, "BWT_mean": 0.0},
                "RandOrth-Spectral": {"trainable_params": 98304, "ACC_mean": 86.7, "ACC_std": 1.6, "Plasticity_mean": 86.7, "BWT_mean": 0.0},
                "Chladni-Spectral": {"trainable_params": 98304, "ACC_mean": 87.9, "ACC_std": 0.3, "Plasticity_mean": 87.9, "BWT_mean": 0.0},
                "Dense-Joint": {"trainable_params": 98304, "ACC_mean": 83.5, "ACC_std": 4.2, "Plasticity_mean": 83.5, "BWT_mean": 0.0},
            },
        },
        "suite2": {
            "config": {"d_model": 128, "n_layers": 4, "n_tasks": 4, "n_train": 4000, "n_val": 1000, "steps_per_task": 250, "frozen_emb": "prajjwal1/bert-tiny"},
            "linear_probe_sanity": {"per_task": [93.7, 83.3, 70.2, 99.0], "mean": 86.55},
            "ewc_sweep": {"10.0": 70.38, "100.0": 67.47, "1000.0": 60.4, "10000.0": 66.7, "100000.0": 64.18},
            "lrs_from_sst2_grid": {
                "Dense-Seq": 0.003, "Dense-EWC": 0.003, "PSP-Random": 0.0015,
                "Chladni-Spatial": 0.003, "Spatial-RandMask": 0.003,
                "LowRank-IsoParam": 0.0005, "Independent-Narrow": 0.0015,
                "RandOrth-Spectral": 0.0005, "Chladni-Spectral": 0.0005, "Dense-Joint": 0.003,
            },
            "methods": s2_summary,
            "equal_lr_3e3_diagnostic": diag,
        },
    }

    (out_dir / "benchmark_results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    print("\nFINALIZE_SUITE2_DONE!", flush=True)


if __name__ == "__main__":
    main()
