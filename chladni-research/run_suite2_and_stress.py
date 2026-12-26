"""Suite 2 (4 Real Continual NLP Tasks) + Suite 1B (Extreme Compression d=64, T=8 Stress Test)
Merges with already-verified Suite 1 results on /content/chladni_benchmark_outputs/."""

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
import run_benchmark as rb


def build_suite2_data_fixed(max_len: int = 64, n_train: int = 4000, n_val: int = 1000, seed: int = 42):
    """Uses google-bert/bert-base-uncased fast tokenizer (exact same 30,522 WordPiece vocab!)
    paired with prajjwal1/bert-tiny native frozen 128-dim static word embeddings."""
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    print("[Suite 2] Loading bert-base-uncased tokenizer + prajjwal1/bert-tiny frozen 128-dim embeddings...", flush=True)
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
    bert = AutoModel.from_pretrained("prajjwal1/bert-tiny")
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

    print("[Suite 2] Loading AG News, SST-2, DBPedia-14...", flush=True)
    ag = load_dataset("ag_news", split="train")
    ag_by = {c: [r["text"] for r in ag if r["label"] == c] for c in range(4)}

    sst_tr = load_dataset("glue", "sst2", split="train")
    sst_0 = [r["sentence"] for r in sst_tr if r["label"] == 0]
    sst_1 = [r["sentence"] for r in sst_tr if r["label"] == 1]

    dbp = load_dataset("dbpedia_14", split="train")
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


def build_extreme_compression_suite(seed: int = 42):
    """Suite 1B: Extreme Capacity-Starved Stress Test (8 conflicting relational tasks on d=64, d_ff=128!).
    Each task gets ONLY 1/8 = 12.5% of a tiny 64-dim Transformer plate -> breaks the 99.5% ceiling effect!
    """
    seq_len = 8
    n_train, n_val = 4000, 1000
    rng = random.Random(seed)
    seen, all_seqs = set(), []
    while len(all_seqs) < n_train + n_val:
        seq = tuple(rng.sample(range(16), seq_len))
        if seq not in seen:
            seen.add(seq)
            all_seqs.append(seq)
    tr_s, va_s = all_seqs[:n_train], all_seqs[n_train:]
    DUMMY = 16
    TOFF = 17
    vocab = 25

    funcs = [
        ("T0: Argmax", lambda s: max(range(8), key=lambda i: s[i])),
        ("T1: Argmin", lambda s: min(range(8), key=lambda i: s[i])),
        ("T2: 2nd-Max", lambda s: sorted(range(8), key=lambda i: s[i])[-2]),
        ("T3: 2nd-Min", lambda s: sorted(range(8), key=lambda i: s[i])[1]),
        ("T4: 3rd-Max", lambda s: sorted(range(8), key=lambda i: s[i])[-3]),
        ("T5: 3rd-Min", lambda s: sorted(range(8), key=lambda i: s[i])[2]),
        ("T6: (x0+x7)%8", lambda s: (s[0] + s[7]) % 8),
        ("T7: (x1+x6)%8", lambda s: (s[1] + s[6]) % 8),
    ]
    tasks = []
    for t, (name, fn) in enumerate(funcs):
        tasks.append({
            "name": name,
            "train_x": torch.tensor([[TOFF + t, *s] for s in tr_s], dtype=torch.long),
            "train_x_notask": torch.tensor([[DUMMY, *s] for s in tr_s], dtype=torch.long),
            "train_y": torch.tensor([fn(s) for s in tr_s], dtype=torch.long),
            "val_x": torch.tensor([[TOFF + t, *s] for s in va_s], dtype=torch.long),
            "val_x_notask": torch.tensor([[DUMMY, *s] for s in va_s], dtype=torch.long),
            "val_y": torch.tensor([fn(s) for s in va_s], dtype=torch.long),
        })
    return tasks, vocab, 8


def train_tiny_stress_run(method: str, tasks, emb64, head64, seed: int, device: torch.device):
    """Run extreme-compression d=64, d_ff=128, n_layers=3, T=8 continual learning."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    T = len(tasks)
    if method == "Independent-Narrow":
        # Exact iso-param for d=64, T=8 -> d_narrow = 64/sqrt(8) = 22.6 -> d=24, 4 heads, d_ff=48
        # Total params: 8 * 3 * (4*24^2 + 2*24*48) = 110,592 vs Dense 3*(4*64^2 + 2*64*128) = 98,304 -> use d=20, 4 heads, d_ff=40 (76,800 <= 98,304)
        model = rb.IndependentNarrowEnsemble(emb64, 8, 9, T, dim_narrow=20, n_heads=4, d_ff_narrow=40, pooling="last", seed=seed).to(device)
    else:
        model = rb.SingleTransformerNet(method, emb64, head64, 9, T, dim=64, n_layers=3, n_heads=4, d_ff=128, pooling="last", seed=seed).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    use_task_token = method in ("Dense-Seq", "Dense-Joint")
    steps = 400
    bs = 128

    if method == "Dense-Joint":
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        model.train()
        for step in range(T * steps):
            ti = step % T
            tk = tasks[ti]
            ix = torch.randint(0, len(tk["train_y"]), (bs,))
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(tk["train_x"][ix].to(device), ti), tk["train_y"][ix].to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        accs = [rb.evaluate_task(model, tasks[i], i, True, device) for i in range(T)]
        m = rb.compute_cl_metrics([accs for _ in range(T)])
        m["trainable_params"] = trainable
        return m

    R = []
    for t in range(T):
        tk = tasks[t]
        X = tk["train_x"] if use_task_token else tk["train_x_notask"]
        Y = tk["train_y"]
        if method == "Independent-Narrow":
            params = list(model.models[t].parameters())
        elif method == "LowRank-IsoParam":
            params = []
            for mod in model.modules():
                if isinstance(mod, rb.LowRankIsoParamLinear):
                    params.extend([mod.A[t], mod.B[t]])
        else:
            params = [p for p in model.parameters() if p.requires_grad]

        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)
        model.train()
        for _ in range(steps):
            ix = torch.randint(0, len(Y), (bs,))
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(X[ix].to(device), t), Y[ix].to(device)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            rb.masked_optimizer_step(model, opt, t, method)
        R.append([rb.evaluate_task(model, tasks[i], i, use_task_token, device) for i in range(T)])

    m = rb.compute_cl_metrics(R)
    m["trainable_params"] = trainable
    return m


def main():
    out_dir = Path("/content/chladni_benchmark_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seeds = [42, 123, 2026]

    # Verified Suite 1 summary (already printed & plotted from exact run on this same T4!)
    results = {
        "gpu": gpu_name,
        "seeds": seeds,
        "suite1_verified_summary": {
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
        "suite1_param_audit": rb.audit_parameter_counts(5, 8, 22, 56, 112, 4),
    }

    # ==========================================================================
    # SUITE 1B: Extreme Capacity-Starved Stress Test (d=64, n_layers=3, T=8)
    # Breaks the 99.5% ceiling effect among the 5 zero-forgetting Iso-Param methods!
    # ==========================================================================
    print("\n" + "=" * 72)
    print("SUITE 1B: EXTREME COMPRESSION STRESS TEST (d=64, 3 layers, T=8 tasks = 12.5%/task!)")
    print("=" * 72, flush=True)
    sb_tasks, sb_vocab, sb_classes = build_extreme_compression_suite(seed=42)
    sb_emb = rb.make_haar_orthogonal(64, seed=501)[:sb_vocab] * math.sqrt(64.0)
    sb_head = rb.make_haar_orthogonal(64, seed=602)[:sb_classes]

    stress_methods = [
        "Dense-Seq", "PSP-Random", "Chladni-Spatial",
        "Spatial-RandMask", "LowRank-IsoParam", "Independent-Narrow",
        "RandOrth-Spectral", "Chladni-Spectral", "Dense-Joint",
    ]
    sb_summary = {}
    for m in stress_methods:
        runs = [train_tiny_stress_run(m, sb_tasks, sb_emb, sb_head, sd, device) for sd in seeds]
        agg = rb.aggregate_seeds(runs)
        agg["trainable_params"] = runs[0]["trainable_params"]
        sb_summary[m] = agg
        print(
            f"[S1B-Stress] {m:20s} | params={agg['trainable_params']:6d} | "
            f"ACC={agg['ACC_mean']:5.1f}±{agg['ACC_std']:4.1f}% | Plast={agg['Plasticity_mean']:5.1f}% | BWT={agg['BWT_mean']:+6.1f}%",
            flush=True,
        )
    results["suite1b_extreme_stress"] = sb_summary
    rb.plot_suite_comparison(sb_summary, "Suite 1B: Extreme Compression (d=64, T=8 Tasks = 12.5% Capacity/Task)", out_dir / "suite1b_stress.png")

    # ==========================================================================
    # SUITE 2: 4 Real-World Non-Overlapping Continual NLP Tasks (3 Seeds)
    # ==========================================================================
    print("\n" + "=" * 72)
    print("SUITE 2: 4 Real-World Continual NLP Tasks (AGNews-WS, AGNews-BS, SST-2, DBPedia-CA)")
    print("=" * 72, flush=True)
    s2_tasks, s2_emb, s2_classes = build_suite2_data_fixed(max_len=64, n_train=4000, n_val=1000, seed=42)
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

    # Fair LR check on SST-2 (seed 42)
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
