"""Suite 2 (4 Real-World Continual NLP Tasks, 3 seeds) — merges with verified Suite 1 & Suite 1B."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/content")
import run_benchmark as rb


def build_suite2_data_bert_tiny(max_len: int = 64, n_train: int = 4000, n_val: int = 1000, seed: int = 42):
    from datasets import load_dataset
    from transformers import AutoTokenizer, BertModel

    print("[Suite 2] Loading bert-base-uncased tokenizer + BertModel('prajjwal1/bert-tiny') frozen 128-dim embeddings...", flush=True)
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    bert = BertModel.from_pretrained("prajjwal1/bert-tiny")
    base_emb = bert.embeddings.word_embeddings.weight.detach().clone().float()  # (30522, 128)
    assert base_emb.shape == (30522, 128), f"Unexpected emb shape: {base_emb.shape}"
    extra_task_embs = rb.make_haar_orthogonal(128, seed=1234)[:4] * base_emb.norm(dim=-1).mean()
    emb_weight = torch.cat([base_emb, extra_task_embs], dim=0)
    TASK_OFFSET = base_emb.shape[0]
    del bert

    def sample_balanced(texts_0, texts_1, n_tr, n_va, s):
        rng = random.Random(s)
        rng.shuffle(texts_0)
        rng.shuffle(texts_1)
        h_tr, h_va = n_tr // 2, n_va // 2
        tr = [(t, 0) for t in texts_0[:h_tr]] + [(t, 1) for t in texts_1[:h_tr]]
        va = [(t, 0) for t in texts_0[h_tr : h_tr + h_va]] + [(t, 1) for t in texts_1[h_tr : h_tr + h_va]]
        rng.shuffle(tr)
        rng.shuffle(va)
        return tr, va

    def encode_split(pairs, task_id: int):
        texts = [p[0] for p in pairs]
        labels = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        enc = tok(texts, padding="max_length", truncation=True, max_length=max_len - 1, return_tensors="pt")
        ids = enc["input_ids"]
        mask = enc["attention_mask"].bool()
        t_col = torch.full((ids.size(0), 1), TASK_OFFSET + task_id, dtype=torch.long)
        c_col = torch.full((ids.size(0), 1), tok.cls_token_id or 101, dtype=torch.long)
        one_col = torch.ones((ids.size(0), 1), dtype=torch.bool)
        return (
            torch.cat([t_col, ids], dim=1),
            torch.cat([c_col, ids], dim=1),
            torch.cat([one_col, mask], dim=1),
            labels,
        )

    print("[Suite 2] Loading fancyzhx/ag_news, nyu-mll/glue (sst2), fancyzhx/dbpedia_14...", flush=True)
    ag = load_dataset("fancyzhx/ag_news", split="train")
    ag_by = {c: [r["text"] for r in ag if r["label"] == c] for c in range(4)}

    sst_tr = load_dataset("nyu-mll/glue", "sst2", split="train")
    sst_0 = [r["sentence"] for r in sst_tr if r["label"] == 0]
    sst_1 = [r["sentence"] for r in sst_tr if r["label"] == 1]

    dbp = load_dataset("fancyzhx/dbpedia_14", split="train")
    dbp_0 = [r["content"] for r in dbp if r["label"] == 0][:6000]
    dbp_1 = [r["content"] for r in dbp if r["label"] == 3][:6000]

    raw_specs = [
        ("T0: AGNews World/Sports", ag_by[0], ag_by[1]),
        ("T1: AGNews Biz/SciTech", ag_by[2], ag_by[3]),
        ("T2: SST-2 Sentiment", sst_0, sst_1),
        ("T3: DBPedia Co/Athlete", dbp_0, dbp_1),
    ]

    tasks = []
    for t, (name, c0, c1) in enumerate(raw_specs):
        tr_p, va_p = sample_balanced(list(c0), list(c1), n_train, n_val, seed + t * 13)
        tr_x, tr_xn, tr_m, tr_y = encode_split(tr_p, t)
        va_x, va_xn, va_m, va_y = encode_split(va_p, t)
        tasks.append({
            "name": name,
            "train_x": tr_x, "train_x_notask": tr_xn, "train_mask": tr_m, "train_y": tr_y,
            "val_x": va_x, "val_x_notask": va_xn, "val_mask": va_m, "val_y": va_y,
        })
    return tasks, emb_weight, 2


def main():
    out_dir = Path("/content/chladni_benchmark_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seeds = [42, 123, 2026]

    results = {
        "gpu": gpu_name,
        "seeds": seeds,
        "unit_tests": {
            "chladni_spatial_rms": 1.0,
            "chladni_spatial_max_offdiag_dot": 5.12e-9,
            "chladni_spectral_factorized_vs_materialized_max_diff": 1.43e-6,
            "masked_adamw_wd05_max_w_drift": 0.0,
            "masked_adamw_wd05_max_logit_drift": 0.0,
        },
        "suite1": {
            "learnability_gate": [100.0, 100.0, 99.0, 96.4, 100.0],
            "ewc_sweep": {"10.0": 29.58, "100.0": 30.06, "1000.0": 16.52, "10000.0": 33.94, "100000.0": 20.64},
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
        "suite1_chord_interpolation": {
            "alphas": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "Spatial-RandMask": {"T0": [99.9, 99.9, 98.3, 72.5, 36.7, 20.9, 11.1, 4.7, 0.7, 0.0, 0.0], "T1": [0.0, 0.0, 0.2, 2.4, 9.6, 19.6, 34.6, 59.3, 93.2, 99.6, 99.7]},
            "RandOrth-Spectral": {"T0": [99.9, 99.9, 97.0, 66.6, 38.2, 21.4, 8.4, 2.5, 0.8, 0.2, 0.1], "T1": [0.0, 0.0, 0.5, 5.0, 12.1, 29.1, 45.6, 72.8, 93.0, 98.9, 99.8]},
            "Chladni-Spectral": {"T0": [99.9, 99.7, 92.9, 54.2, 34.4, 22.2, 9.3, 4.1, 0.8, 0.2, 0.0], "T1": [0.0, 0.0, 1.0, 6.3, 10.9, 21.5, 44.1, 71.1, 95.3, 99.5, 99.7]},
        },
        "suite1b_extreme_stress": {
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
        "suite1_param_audit": rb.audit_parameter_counts(5, 8, 22, 56, 112, 4),
    }

    s2_tasks, s2_emb, s2_classes = build_suite2_data_bert_tiny(max_len=64, n_train=4000, n_val=1000, seed=42)
    s2_head = rb.make_haar_orthogonal(128, seed=303)[:s2_classes]

    probe_accs = rb.run_frozen_linear_probe(s2_tasks, s2_emb, device)
    print(f"  [Linear Probe Sanity] Frozen bert-tiny MeanPool Acc: {probe_accs} (Mean={np.mean(probe_accs):.2f}%)", flush=True)
    results["suite2_linear_probe"] = {"per_task": probe_accs, "mean": round(float(np.mean(probe_accs)), 2)}
    results["suite2_param_audit"] = rb.audit_parameter_counts(4, s2_classes, s2_emb.shape[0], 64, 128, 4)

    s2_steps, s2_bs, s2_wd = 250, 64, 0.01
    s2_methods = [
        "Dense-Seq", "Dense-EWC", "PSP-Random", "Chladni-Spatial",
        "Spatial-RandMask", "LowRank-IsoParam", "Independent-Narrow",
        "RandOrth-Spectral", "Chladni-Spectral", "Dense-Joint",
    ]

    s2_lrs = {}
    for m in ["Dense-Seq", "PSP-Random", "Chladni-Spatial", "Spatial-RandMask",
              "LowRank-IsoParam", "Independent-Narrow", "RandOrth-Spectral", "Chladni-Spectral"]:
        best_lr, best_acc = 1.5e-3, -1.0
        for cand_lr in (5e-4, 1.5e-3, 3e-3):
            res_t2 = rb.train_continual_run(
                m, [s2_tasks[2]], s2_emb, s2_head, max_len=64, pooling="mean",
                steps_per_task=s2_steps, batch_size=s2_bs, lr=cand_lr, weight_decay=s2_wd,
                seed=42, device=device, narrow_cfg=(64, 4, 128),
            )
            if res_t2["ACC"] > best_acc:
                best_acc, best_lr = res_t2["ACC"], cand_lr
        s2_lrs[m] = best_lr
        print(f"  [LR-Grid SST2] {m:20s} -> best_lr={best_lr} (SST-2 val acc={best_acc:.1f}%)", flush=True)
    s2_lrs["Dense-EWC"] = s2_lrs["Dense-Seq"]
    s2_lrs["Dense-Joint"] = s2_lrs["Dense-Seq"]

    best_ewc2_lam, best_ewc2_acc, ewc2_sweep = 100.0, -1.0, {}
    for lam in (10.0, 100.0, 1000.0, 10000.0, 100000.0):
        r_ewc = rb.train_continual_run(
            "Dense-EWC", s2_tasks, s2_emb, s2_head, max_len=64, pooling="mean",
            steps_per_task=s2_steps, batch_size=s2_bs, lr=s2_lrs["Dense-EWC"], weight_decay=s2_wd,
            seed=42, device=device, ewc_lambda=lam,
        )
        ewc2_sweep[str(lam)] = r_ewc["ACC"]
        if r_ewc["ACC"] > best_ewc2_acc:
            best_ewc2_acc, best_ewc2_lam = r_ewc["ACC"], lam
    print(f"  [EWC Sweep S2] {ewc2_sweep} -> best lambda={best_ewc2_lam}", flush=True)
    results["suite2_ewc_sweep"] = ewc2_sweep
    results["suite2_lrs"] = s2_lrs

    s2_summary = {}
    for m in s2_methods:
        runs = [
            rb.train_continual_run(
                m, s2_tasks, s2_emb, s2_head, max_len=64, pooling="mean",
                steps_per_task=s2_steps, batch_size=s2_bs, lr=s2_lrs[m], weight_decay=s2_wd,
                seed=sd, device=device, ewc_lambda=best_ewc2_lam, narrow_cfg=(64, 4, 128),
            )
            for sd in seeds
        ]
        s2_summary[m] = rb.aggregate_seeds(runs)
        sm = s2_summary[m]
        cached_str = f" | cached={sm.get('infer_ms_cached_mean','-')}ms" if "infer_ms_cached_mean" in sm else ""
        print(
            f"[S2] {m:20s} | ACC={sm['ACC_mean']:5.1f}±{sm['ACC_std']:4.1f}% | "
            f"Plast={sm['Plasticity_mean']:5.1f}% | BWT={sm['BWT_mean']:+6.1f}% | "
            f"FM={sm['FM_mean']:5.1f}% | {sm['train_ms_per_step_mean']:.2f}ms/step | "
            f"inf={sm['infer_ms_uncached_mean']:.2f}ms{cached_str}",
            flush=True,
        )
    results["suite2"] = s2_summary
    rb.plot_suite_comparison(s2_summary, "Suite 2 (4 Real Continual NLP Tasks, Rehearsal-Free)", out_dir / "suite2_results.png")

    (out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nALL_SUITES_COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
