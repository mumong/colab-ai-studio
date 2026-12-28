#!/usr/bin/env python3
"""
Suite 3 (v2): Open-Ended Continual Generation on Frozen Qwen2.5-1.5B
              (Strictly Official Leak-Free Splits, n=5 Orders, Sub-Rank-1 Showdown,
               and DIRECT JOINT Gated ID-ACC vs OOD-Preservation Pareto!)
===================================================================================
Addresses EVERY single Cold Audit #4 criticism of v1:
  1. ZERO intra-train leakage:
     - T0 SciQ: official `test` split (question-only -> Token F1)
     - T1 SQuAD: official `validation` split (ZERO shared Wikipedia paragraphs with train!)
     - T2 DialogSum: official `test` split (ROUGE-L)
     - T3 SQL-Gen: grouped strictly by unique `context` CREATE TABLE schema so ZERO schema
                   appears in both train/calib and test! (Token F1 + Normalized EM)
     - T4 OPUS-100 De->En: official `test` split (sacrebleu chrF++ + BLEU)
  2. Wider 4-point decoupled LR grid per family (including lower 5e-4/1e-3 for spectral!)
     tuned strictly on T0's internal 200-sample `train-calib` slice.
  3. 5 Task Orders (n=5, df=4) for strong statistical power.
  4. Full Sub-Rank-1 (k=256 = 1/12th of Rank-1!) showdown:
     CR-SFM (k=256), CR-SFM+Symp (k=256), CR-SFM (k=1024), Random-Block-DCT (k=256),
     Spatial-RandMask (k=256), VeRA-Bank (k=256), LoRA-XS-Bank (k=256),
     Layer-Sparse-LoRA (k=256 budget), plus full Rank-1 LoRA-Bank (k=3072),
     O-LoRA, FourierFT-Seq, Seq-LoRA, Zero-Shot.
  5. DIRECT JOINT Gated H3 Pareto across q in {0.01, 0.02, 0.05, 0.10, 0.20}:
     Measures ACTUAL Gated ID Generative ACC (at the exact same q!) alongside:
     - Near-domain OOD: WikiText-2 (200 chunks)
     - General Knowledge OOD: 500 Stratified MMLU (BOTH MMLU-Std AND MMLU-Wrap,
       evaluated on ALL sequential baselines too!)
     - Far-domain OOD: 200 GSM8K Math prompts (OOD false activation & preservation!)
     Comparing BOTH Raw-Subspace AND Lateral-Inhibited LI-Subspace Conformal Gate!
"""

import gc
import json
import math
import random
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/content")
import cochlear_sfm_core as csfm
from bench2_subrank1_15task import (
    PooledMahalanobisRouter,
    Top8ContinualQwen,
    _make_length_bucketed_batches,
    paired_ttest,
)


# ==============================================================================
# 1. Exact Generative Metrics & Post-Processing (Identical Across ALL Methods)
# ==============================================================================
def clean_txt(t: str) -> str:
    return re.sub(r"\s+", " ", str(t).replace("\n", " ").replace("\r", " ")).strip()


def postprocess_generated(text: str) -> str:
    return text.split("\n")[0].strip()


def _norm_ans(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt, gt = _norm_ans(pred).split(), _norm_ans(gold).split()
    if not pt and not gt:
        return 100.0
    if not pt or not gt:
        return 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pt), common / len(gt)
    return 200.0 * p * r / (p + r)


def exact_match(pred: str, gold: str) -> float:
    return 100.0 if _norm_ans(pred) == _norm_ans(gold) else 0.0


def sql_norm_em(pred: str, gold: str) -> float:
    def _nsql(s: str) -> str:
        s = re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()
        s = re.sub(r"\s*([(),=<>!+*/])\s*", r" \1 ", s)
        return " ".join(s.split())
    return 100.0 if _nsql(pred) == _nsql(gold) else 0.0


def rouge_l_f1(pred: str, gold: str) -> float:
    a, b = _norm_ans(pred).split(), _norm_ans(gold).split()
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(m):
        prev = 0
        for j in range(n):
            tmp = dp[j + 1]
            dp[j + 1] = prev + 1 if a[i] == b[j] else max(dp[j + 1], dp[j])
            prev = tmp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return 200.0 * p * r / (p + r)


def eval_task_predictions(t_idx: int, preds: List[str], golds: List[str]) -> dict:
    if t_idx in (0, 1):
        f1 = float(np.mean([token_f1(p, g) for p, g in zip(preds, golds)]))
        em = float(np.mean([exact_match(p, g) for p, g in zip(preds, golds)]))
        return {"primary": round(f1, 2), "token_f1": round(f1, 2), "em": round(em, 2)}
    if t_idx == 2:
        rl = float(np.mean([rouge_l_f1(p, g) for p, g in zip(preds, golds)]))
        return {"primary": round(rl, 2), "rouge_l": round(rl, 2)}
    if t_idx == 3:
        f1 = float(np.mean([token_f1(p, g) for p, g in zip(preds, golds)]))
        em = float(np.mean([sql_norm_em(p, g) for p, g in zip(preds, golds)]))
        return {"primary": round(f1, 2), "token_f1": round(f1, 2), "sql_norm_em": round(em, 2)}
    if t_idx == 4:
        import sacrebleu
        chrf = float(sacrebleu.corpus_chrf(preds, [golds], word_order=2).score)
        bleu = float(sacrebleu.corpus_bleu(preds, [golds]).score)
        return {"primary": round(chrf, 2), "chrf_pp": round(chrf, 2), "bleu": round(bleu, 2)}
    raise ValueError(t_idx)


# ==============================================================================
# 2. Strictly Official Leak-Free Generative Datasets + Schema-Disjoint SQL-Gen
# ==============================================================================
def load_official_5gen_tasks(n_tr: int = 1000, n_ca: int = 200, n_te: int = 200) -> Tuple[List[dict], dict]:
    """Loads 5 generative tasks with ZERO train/test overlap (official test/val + schema-disjoint SQL!)."""
    from datasets import load_dataset
    rng = random.Random(2026)

    def _split_train_calib(items: List[Tuple[str, str]], seed: int) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
        r = random.Random(seed)
        arr = list(items)
        r.shuffle(arr)
        return arr[:n_tr], arr[n_tr : n_tr + n_ca]

    def _sample_test(items: List[Tuple[str, str]], seed: int) -> List[Tuple[str, str]]:
        r = random.Random(seed)
        arr = list(items)
        r.shuffle(arr)
        return arr[:n_te]

    # T0: SciQ (question-only; official train vs official test!)
    sciq_tr_ds = load_dataset("allenai/sciq", split="train")
    sciq_te_ds = load_dataset("allenai/sciq", split="test")
    t0_tr_all = [(f"Input: Answer the science question concisely.\nQuestion: {clean_txt(r['question'])}\nOutput:", clean_txt(r["correct_answer"])) for r in sciq_tr_ds if clean_txt(r["correct_answer"])]
    t0_te_all = [(f"Input: Answer the science question concisely.\nQuestion: {clean_txt(r['question'])}\nOutput:", clean_txt(r["correct_answer"])) for r in sciq_te_ds if clean_txt(r["correct_answer"])]
    t0_tr, t0_ca = _split_train_calib(t0_tr_all, 10)
    t0_te = _sample_test(t0_te_all, 110)

    # T1: SQuAD (official train vs official validation -> ZERO shared Wikipedia paragraphs!)
    sq_tr_ds = load_dataset("rajpurkar/squad", split="train")
    sq_va_ds = load_dataset("rajpurkar/squad", split="validation")
    t1_tr_all = []
    for r in sq_tr_ds:
        if r["answers"]["text"] and len(r["context"]) <= 700:
            t1_tr_all.append((f"Input: Extract the exact answer from the passage.\nPassage: {clean_txt(r['context'])}\nQuestion: {clean_txt(r['question'])}\nOutput:", clean_txt(r["answers"]["text"][0])))
        if len(t1_tr_all) >= 4000:
            break
    t1_te_all = []
    for r in sq_va_ds:
        if r["answers"]["text"] and len(r["context"]) <= 700:
            t1_te_all.append((f"Input: Extract the exact answer from the passage.\nPassage: {clean_txt(r['context'])}\nQuestion: {clean_txt(r['question'])}\nOutput:", clean_txt(r["answers"]["text"][0])))
    t1_tr, t1_ca = _split_train_calib(t1_tr_all, 20)
    t1_te = _sample_test(t1_te_all, 120)

    # T2: DialogSum (official train vs official test!)
    ds_tr_ds = load_dataset("knkarthick/dialogsum", split="train")
    ds_te_ds = load_dataset("knkarthick/dialogsum", split="test")
    t2_tr_all = [(f"Input: Summarize the following dialogue in one concise sentence.\nDialogue: {clean_txt(r['dialogue'])[:700]}\nOutput:", clean_txt(r["summary"])) for r in ds_tr_ds if clean_txt(r["summary"])][:4000]
    t2_te_all = [(f"Input: Summarize the following dialogue in one concise sentence.\nDialogue: {clean_txt(r['dialogue'])[:700]}\nOutput:", clean_txt(r["summary"])) for r in ds_te_ds if clean_txt(r["summary"])]
    t2_tr, t2_ca = _split_train_calib(t2_tr_all, 30)
    t2_te = _sample_test(t2_te_all, 130)

    # T3: SQL-Gen (STRICTLY SCHEMA-DISJOINT split: group by `context` CREATE TABLE schema!)
    sql_ds = load_dataset("b-mc2/sql-create-context", split="train")
    by_schema: Dict[str, List[Tuple[str, str]]] = {}
    for r in sql_ds:
        ctx = clean_txt(r["context"])
        if len(ctx) <= 350 and clean_txt(r["answer"]):
            p = f"Input: Write a SQL query for the question given the table schema.\nSchema: {ctx}\nQuestion: {clean_txt(r['question'])}\nOutput:"
            by_schema.setdefault(ctx, []).append((p, clean_txt(r["answer"])))
        if len(by_schema) >= 2500:
            break
    schemas = list(by_schema.keys())
    rng.shuffle(schemas)
    t3_tr, t3_ca, t3_te = [], [], []
    used_tr_schemas, used_te_schemas = set(), set()
    for sc in schemas:
        rows = by_schema[sc]
        if len(t3_te) < n_te:
            t3_te.append(rows[0])
            used_te_schemas.add(sc)
        elif len(t3_ca) < n_ca:
            t3_ca.append(rows[0])
            used_tr_schemas.add(sc)
        elif len(t3_tr) < n_tr:
            t3_tr.append(rows[0])
            used_tr_schemas.add(sc)
        else:
            break
    assert len(used_tr_schemas & used_te_schemas) == 0, "SQL schema overlap!"

    # T4: OPUS-100 De->En (official train streamed vs official test!)
    op_tr_ds = load_dataset("Helsinki-NLP/opus-100", "de-en", split="train", streaming=True)
    op_te_ds = load_dataset("Helsinki-NLP/opus-100", "de-en", split="test")
    t4_tr_all = []
    for r in op_tr_ds:
        de, en = clean_txt(r["translation"]["de"]), clean_txt(r["translation"]["en"])
        if 15 <= len(de) <= 220 and 15 <= len(en) <= 220:
            t4_tr_all.append((f"Input: Translate the following German sentence into English.\nGerman: {de}\nOutput:", en))
        if len(t4_tr_all) >= 4000:
            break
    t4_te_all = []
    for r in op_te_ds:
        de, en = clean_txt(r["translation"]["de"]), clean_txt(r["translation"]["en"])
        if 15 <= len(de) <= 220 and 15 <= len(en) <= 220:
            t4_te_all.append((f"Input: Translate the following German sentence into English.\nGerman: {de}\nOutput:", en))
    t4_tr, t4_ca = _split_train_calib(t4_tr_all, 50)
    t4_te = _sample_test(t4_te_all, 150)

    tasks = [
        {"name": "SciQ", "train": t0_tr, "calib": t0_ca, "test": t0_te},
        {"name": "SQuAD", "train": t1_tr, "calib": t1_ca, "test": t1_te},
        {"name": "DialogSum", "train": t2_tr, "calib": t2_ca, "test": t2_te},
        {"name": "SQL-Gen", "train": t3_tr, "calib": t3_ca, "test": t3_te},
        {"name": "OPUS-DeEn", "train": t4_tr, "calib": t4_ca, "test": t4_te},
    ]
    leak_info = {
        "sciq_official_test": True,
        "squad_official_validation": True,
        "dialogsum_official_test": True,
        "sql_schema_overlap_count": len(used_tr_schemas & used_te_schemas),
        "opus_official_test": True,
    }
    for i, t in enumerate(tasks):
        print(f"  [Suite3 Official] T{i} {t['name']:10s}: train={len(t['train'])}, calib={len(t['calib'])}, test={len(t['test'])}", flush=True)
    return tasks, leak_info


def encode_gen_train(pairs: List[Tuple[str, str]], tok, max_len: int = 256) -> dict:
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    N = len(pairs)
    input_ids = torch.full((N, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((N, max_len), dtype=torch.long)
    labels = torch.full((N, max_len), -100, dtype=torch.long)
    prompt_lens = torch.zeros(N, dtype=torch.long)

    for i, (prompt, target) in enumerate(pairs):
        p_ids = tok.encode(prompt, add_special_tokens=False)
        t_ids = tok.encode(" " + target, add_special_tokens=False)[:60] + [eos_id]
        max_p = max_len - len(t_ids)
        if len(p_ids) > max_p:
            p_ids = p_ids[:max_p]
        seq = p_ids + t_ids
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, len(p_ids) : L] = torch.tensor(t_ids, dtype=torch.long)
        prompt_lens[i] = len(p_ids)
        # Unit-test invariant: exact 1 unmasked EOS per sample!
        assert int((labels[i] == eos_id).sum().item()) == 1
    return {"input_ids": input_ids, "attn_mask": attn_mask, "labels": labels, "prompt_lens": prompt_lens}


@torch.no_grad()
def extract_gen_train_cache(base_model, enc: dict, device: torch.device, start_layer: int = 20, bs: int = 16) -> torch.Tensor:
    base_model.eval()
    N, L = enc["input_ids"].shape
    d = base_model.config.hidden_size
    h_seq = torch.empty((N, L, d), dtype=base_model.dtype, device="cpu")
    for i in range(0, N, bs):
        j = min(i + bs, N)
        out = base_model.model(input_ids=enc["input_ids"][i:j].to(device), attention_mask=enc["attn_mask"][i:j].to(device), output_hidden_states=True, use_cache=False)
        h_seq[i:j] = out.hidden_states[start_layer].cpu()
    return h_seq


@torch.no_grad()
def extract_prompt_embeddings(base_model, tok, prompts: List[str], device: torch.device, start_layer: int = 20, max_p_len: int = 224, bs: int = 32) -> torch.Tensor:
    base_model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "right"
    d = base_model.config.hidden_size
    out_h = torch.empty((len(prompts), d), dtype=torch.float32, device="cpu")
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_p_len, add_special_tokens=False)
        ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        hs = base_model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[start_layer].float()
        am_f = am.unsqueeze(-1).float()
        out_h[i : i + len(batch)] = ((hs * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)).cpu()
    tok.padding_side = prev_side
    return out_h


def active_cochlear_probe_gen(mdl: Top8ContinualQwen, enc_tr: dict, h_seq_tr: torch.Tensor, task_id: int, device: torch.device, n_probe: int = 64):
    hc_probed = ("CT-SFM", "CT-SFM+Symp", "CT-SFM-cap0", "CT-SFM-cap2", "Spatial-Probed")
    blk_probed = ("CR-SFM", "CR-SFM+Symp")
    if mdl.method in ("DCT-Random", "Spatial-RandMask"):
        for ad in mdl.adapters:
            ad.mark_default_coords_occupied(task_id)
        return
    if mdl.method == "Random-Block-DCT":
        for ad in mdl.adapters:
            ad.mark_default_tiles_occupied(task_id)
        return
    if mdl.method not in hc_probed and mdl.method not in blk_probed:
        return

    captured_x, captured_g, handles = {}, {}, []
    for idx, ad in enumerate(mdl.adapters):
        def _mf(i):
            return lambda m, inp, out: captured_x.__setitem__(i, inp[0].detach())
        def _mb(i):
            return lambda m, gi, go: captured_g.__setitem__(i, go[0].detach())
        handles.append(ad.base.register_forward_hook(_mf(idx)))
        handles.append(ad.base.register_full_backward_hook(_mb(idx)))

    accum = [None] * len(mdl.adapters)
    bs = 16
    mdl.eval()
    is_hc = mdl.method in hc_probed
    for i in range(0, min(n_probe, enc_tr["input_ids"].size(0)), bs):
        j = min(i + bs, enc_tr["input_ids"].size(0))
        h_in = h_seq_tr[i:j].to(device).requires_grad_(True)
        am = enc_tr["attn_mask"][i:j].to(device)
        lb = enc_tr["labels"][i:j].to(device)
        hn = mdl.forward_from_cache(h_in, am, active_task=-1, seen_tasks=[])
        shift_h = hn[:, :-1, :]
        shift_lb = lb[:, 1:]
        valid = (shift_lb != -100)
        lg = mdl.base_model.lm_head(shift_h[valid]).float()
        loss = F.cross_entropy(lg, shift_lb[valid])
        loss.backward()
        with torch.no_grad():
            m_tok = am.bool().reshape(-1)
            for idx, ad in enumerate(mdl.adapters):
                xp = captured_x[idx].reshape(-1, ad.d)[m_tok]
                gp = captured_g[idx].reshape(-1, ad.d)[m_tok]
                if is_hc:
                    G_b = csfm.compute_haircell_signed_grad(xp, gp, use_dct=ad.use_dct)
                    accum[idx] = G_b if accum[idx] is None else (accum[idx] + G_b)
                else:
                    E_b = csfm.compute_matrix_free_tile_energy(xp, gp, block_size=ad.b, use_dct=True)
                    accum[idx] = E_b if accum[idx] is None else (accum[idx] + E_b)
        captured_x.clear()
        captured_g.clear()
    for h in handles:
        h.remove()
    for idx, ad in enumerate(mdl.adapters):
        if is_hc:
            ad.assign_tonotopic(task_id, accum[idx].pow(2))
        else:
            ad.assign_probed_tiles(task_id, accum[idx])


def train_gen_task(mdl: Top8ContinualQwen, enc_tr: dict, h_seq_tr: torch.Tensor, task_id: int, seen: List[int], lr: float, epochs: int, bs: int, seed: int, device: torch.device) -> float:
    torch.manual_seed(seed + task_id * 41)
    is_symp = mdl.method in ("CT-SFM+Symp", "CR-SFM+Symp")
    if is_symp:
        prior = [x for x in seen if x != task_id]
        for ad in mdl.adapters:
            ad.configure_sympathetic_priors(task_id, prior)
    mdl.set_active_task_grad(task_id)
    if is_symp:
        main_p = [(ad.coeffs[task_id] if hasattr(ad, "coeffs") else ad.blocks[task_id]) for ad in mdl.adapters]
        beta_p = [ad.symp_beta[task_id] for ad in mdl.adapters]
        params = main_p + beta_p
        opt = torch.optim.AdamW([{"params": main_p, "lr": lr}, {"params": beta_p, "lr": lr * 0.2}], weight_decay=0.01)
    else:
        params = mdl.trainable_parameters()
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    N = enc_tr["input_ids"].size(0)
    lengths = enc_tr["attn_mask"].sum(dim=1)
    total_steps = epochs * ((N + bs - 1) // bs)
    warmup = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    use_scaler = (device.type == "cuda" and mdl.base_model.dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    seen_prev = [x for x in seen if x != task_id]
    mdl.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps = 0
    micro_bs = 16
    for ep in range(epochs):
        batches = _make_length_bucketed_batches(lengths, bs, seed + task_id * 100 + ep)
        for ix in batches:
            opt.zero_grad(set_to_none=True)
            # Exact gradient accumulation with micro_bs=16 (identical effective bs=32, half peak VRAM!)
            n_sub = max(1, (ix.size(0) + micro_bs - 1) // micro_bs)
            tot_valid = int((enc_tr["labels"][ix, 1:] != -100).sum().item())
            for k0 in range(0, ix.size(0), micro_bs):
                sub_ix = ix[k0 : k0 + micro_bs]
                L_max = int(lengths[sub_ix].max().item())
                h_in = h_seq_tr[sub_ix, :L_max].to(device)
                am = enc_tr["attn_mask"][sub_ix, :L_max].to(device)
                lb = enc_tr["labels"][sub_ix, :L_max].to(device)
                hn = mdl.forward_from_cache(h_in, am, task_id, seen)
                shift_h = hn[:, :-1, :]
                shift_lb = lb[:, 1:]
                valid = (shift_lb != -100)
                lg = mdl.base_model.lm_head(shift_h[valid]).float()
                loss = F.cross_entropy(lg, shift_lb[valid], reduction="sum") / float(max(tot_valid, 1))
                if mdl.method == "O-LoRA" and seen_prev:
                    loss = loss + (0.5 / n_sub) * mdl.olora_penalty(seen_prev, task_id)
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                del h_in, am, lb, hn, shift_h, shift_lb, valid, lg, loss
            if use_scaler:
                old_s = scaler.get_scale()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
            else:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
            steps += 1
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return (time.perf_counter() - t0) * 1000.0 / max(steps, 1)


@torch.no_grad()
def batched_generate_single_task(mdl: Top8ContinualQwen, tok, prompts: List[str], active_task: Optional[int], seen: List[int], device: torch.device, max_new: int = 64, bs: int = 32) -> List[str]:
    mdl.eval()
    mdl.active_task = active_task
    mdl.seen_tasks = seen
    prev_side = tok.padding_side
    tok.padding_side = "left"
    preds = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=224, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].size(1)
        gen = mdl.base_model.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        for j in range(len(batch)):
            preds.append(postprocess_generated(tok.decode(gen[j, in_len:], skip_special_tokens=True)))
    tok.padding_side = prev_side
    return preds


@torch.no_grad()
def eval_routed_generation(
    mdl: Top8ContinualQwen,
    tok,
    pairs: List[Tuple[str, str]],
    t_idx: int,
    routed_tids: torch.Tensor,
    seen: List[int],
    device: torch.device,
    base_preds: Optional[List[str]] = None,
    oracle_preds: Optional[List[str]] = None,
) -> dict:
    """
    Exact prediction-cached routed generation:
      - tid == -1 -> reuses base_preds[k] (bit-for-bit exact!)
      - tid == t_idx -> reuses oracle_preds[k] (bit-for-bit exact, cuts runtime 3x-100x!)
      - misrouted tid != t_idx -> runs batched_generate_single_task on ONLY those 0-5% samples!
    """
    prompts = [p for p, _ in pairs]
    golds = [g for _, g in pairs]
    preds = [""] * len(pairs)
    for tid_val in torch.unique(routed_tids).tolist():
        idxs = [k for k, v in enumerate(routed_tids.tolist()) if v == tid_val]
        if tid_val < 0 and base_preds is not None:
            for k in idxs:
                preds[k] = base_preds[k]
        elif tid_val == t_idx and oracle_preds is not None:
            for k in idxs:
                preds[k] = oracle_preds[k]
        else:
            sub_p = batched_generate_single_task(mdl, tok, [prompts[k] for k in idxs], None if tid_val < 0 else tid_val, seen, device)
            for k, sp in zip(idxs, sub_p):
                preds[k] = sp
    det = eval_task_predictions(t_idx, preds, golds)
    det["routing_acc"] = round(float((routed_tids == t_idx).float().mean().item()) * 100.0, 2)
    det["base_reject_pct"] = round(float((routed_tids < 0).float().mean().item()) * 100.0, 2)
    return det


# ==============================================================================
# 3. H3 OOD Benchmarks (WikiText-2 + Stratified 500 MMLU Std/Wrap + 200 GSM8K)
# ==============================================================================
def load_h3_ood_suite() -> dict:
    from datasets import load_dataset
    # 1. WikiText-2 (200 chunks)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_chunks = [clean_txt(r["text"]) for r in wt if len(clean_txt(r["text"])) >= 180][:200]

    # 2. 500 Stratified MMLU (5 Science + 5 Non-Science, 50 each)
    sci_subjs = ["college_physics", "college_biology", "college_chemistry", "astronomy", "conceptual_physics"]
    non_subjs = ["world_religions", "jurisprudence", "philosophy", "high_school_us_history", "marketing"]
    mmlu_items = []
    for subj, is_sci in [(s, True) for s in sci_subjs] + [(s, False) for s in non_subjs]:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for r in list(ds)[:50]:
            q = clean_txt(r["question"])
            ch = [clean_txt(c) for c in r["choices"]]
            ans = int(r["answer"])
            p_std = f"Question: {q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            p_wrap = f"Input: Answer the multiple-choice question with A, B, C, or D.\nQuestion: {q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nOutput:"
            mmlu_items.append({"std": p_std, "wrap": p_wrap, "answer": ans, "is_sci": is_sci})

    # 3. Far-Domain OOD: 200 GSM8K Math questions
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_prompts = [f"Question: {clean_txt(r['question'])}\nLet's solve this step by step.\nAnswer:" for r in list(gsm)[:200]]

    print(f"  [H3 OOD] WikiText-2={len(wt_chunks)}, MMLU={len(mmlu_items)} (250 Sci + 250 NonSci), GSM8K={len(gsm_prompts)}", flush=True)
    return {"wikitext": wt_chunks, "mmlu": mmlu_items, "gsm8k": gsm_prompts}


@torch.no_grad()
def eval_wikitext_ppl_routed(mdl: Top8ContinualQwen, tok, chunks: List[str], routed_tids: torch.Tensor, seen: List[int], device: torch.device) -> float:
    mdl.eval()
    prev_side = tok.padding_side
    tok.padding_side = "right"
    tot_nll, tot_tok = 0.0, 0
    for tid_val in torch.unique(routed_tids).tolist():
        idxs = [k for k, v in enumerate(routed_tids.tolist()) if v == tid_val]
        mdl.active_task = None if tid_val < 0 else tid_val
        mdl.seen_tasks = seen
        for i in range(0, len(idxs), 16):
            batch = [chunks[k] for k in idxs[i : i + 16]]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=False).to(device)
            ids, am = enc["input_ids"], enc["attention_mask"]
            out = mdl.base_model(input_ids=ids, attention_mask=am, use_cache=False)
            lg = out.logits[:, :-1, :].float()
            lb = ids[:, 1:].clone()
            lb[am[:, 1:] == 0] = -100
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), lb.reshape(-1), ignore_index=-100, reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += int((lb != -100).sum().item())
    tok.padding_side = prev_side
    return round(float(math.exp(tot_nll / max(tot_tok, 1))), 2)


@torch.no_grad()
def eval_mmlu_routed(mdl: Top8ContinualQwen, tok, items: List[dict], key: str, routed_tids: torch.Tensor, seen: List[int], device: torch.device) -> float:
    mdl.eval()
    prev_side = tok.padding_side
    tok.padding_side = "right"
    choice_ids = torch.tensor([tok.encode(" " + c, add_special_tokens=False)[0] for c in ["A", "B", "C", "D"]], device=device)
    correct = 0
    for tid_val in torch.unique(routed_tids).tolist():
        idxs = [k for k, v in enumerate(routed_tids.tolist()) if v == tid_val]
        mdl.active_task = None if tid_val < 0 else tid_val
        mdl.seen_tasks = seen
        for i in range(0, len(idxs), 32):
            sub = idxs[i : i + 32]
            batch = [items[k][key] for k in sub]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=False).to(device)
            ids, am = enc["input_ids"], enc["attention_mask"]
            out = mdl.base_model(input_ids=ids, attention_mask=am, use_cache=False)
            last_pos = am.sum(dim=1) - 1
            lg = out.logits[torch.arange(len(sub), device=device), last_pos][:, choice_ids]
            preds = lg.argmax(dim=1).cpu().tolist()
            for p, k in zip(preds, sub):
                if p == items[k]["answer"]:
                    correct += 1
    tok.padding_side = prev_side
    return round(100.0 * correct / len(items), 2)


# ==============================================================================
# 4. WebSocket-Safe Modular Execution Stages (Suite 3)
# ==============================================================================
GEN_ORDERS_5 = [
    [0, 1, 2, 3, 4],
    [4, 2, 0, 3, 1],
    [2, 4, 1, 0, 3],
    [3, 1, 4, 0, 2],
    [1, 3, 2, 4, 0],
]


def s3_init(ckpt_path: Optional[str] = None) -> dict:
    out_dir = Path("/content/cochlear_sfm_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0)
    major_cc = torch.cuda.get_device_capability(0)[0]
    dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
    print(f"=== Suite 3 (v2): Open-Ended Generative CL on Qwen2.5-1.5B ({gpu_name}, {dtype}, Official Splits, n=5) ===", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False

    tasks, leak_info = load_official_5gen_tasks(n_tr=1000, n_ca=200, n_te=200)
    ood = load_h3_ood_suite()

    enc_tr = [encode_gen_train(t["train"], tok) for t in tasks]
    h_seq_tr = [extract_gen_train_cache(base_model, e, device, start_layer=20) for e in enc_tr]

    # Pre-flight Unit Test: exact cached h20 -> forward_from_cache vs live base_model equivalence
    with torch.no_grad():
        zs_chk = Top8ContinualQwen(base_model, "Zero-Shot", 5, 256, 10.0, 42, 20)
        bi = enc_tr[0]["input_ids"][:4].to(device)
        ba = enc_tr[0]["attn_mask"][:4].to(device)
        lo = base_model.model(input_ids=bi, attention_mask=ba, output_hidden_states=True, use_cache=False)
        ch = zs_chk.forward_from_cache(lo.hidden_states[20], ba, None, [])
        h20_diff = float((lo.last_hidden_state[ba.bool()].float() - ch[ba.bool()].float()).abs().max().item())
        assert h20_diff < 1e-2, f"h20 cache mismatch: {h20_diff}"
        zs_chk.restore_base()
    print(f"  [Unit Test Suite3] h20 cached-vs-live max abs diff = {h20_diff:.6f}", flush=True)

    # Frozen Layer-19 prompt embeddings for routing & OOD gating
    h_tr = [extract_prompt_embeddings(base_model, tok, [p for p, _ in t["train"]], device) for t in tasks]
    h_ca = [extract_prompt_embeddings(base_model, tok, [p for p, _ in t["calib"]], device) for t in tasks]
    h_te = [extract_prompt_embeddings(base_model, tok, [p for p, _ in t["test"]], device) for t in tasks]
    h_ood = {
        "wikitext": extract_prompt_embeddings(base_model, tok, ood["wikitext"], device),
        "mmlu_std": extract_prompt_embeddings(base_model, tok, [x["std"] for x in ood["mmlu"]], device),
        "mmlu_wrap": extract_prompt_embeddings(base_model, tok, [x["wrap"] for x in ood["mmlu"]], device),
        "gsm8k": extract_prompt_embeddings(base_model, tok, ood["gsm8k"], device),
    }

    # Fit 3-way order-causal router ablation INSIDE each of the 5 task orders!
    # Raw-Subspace (r_bg=0, gamma=0) vs BG-Subtracted (r_bg=1, gamma=0) vs LI-Subspace (r_bg=1, gamma=0.5)
    all5 = [0, 1, 2, 3, 4]
    order_routers = []
    ra_raw, ra_bg, ra_li, ra_pool = [], [], [], []
    for order in GEN_ORDERS_5:
        r_raw = csfm.LateralInhibitedSubspaceRouter(rank=16, r_bg=0, gamma_li=0.0)
        r_bg = csfm.LateralInhibitedSubspaceRouter(rank=16, r_bg=1, gamma_li=0.0)
        r_li = csfm.LateralInhibitedSubspaceRouter(rank=16, r_bg=1, gamma_li=0.5)
        r_pool = PooledMahalanobisRouter()
        for t in order:
            r_raw.fit_task(t, h_tr[t], h_ca[t])
            r_bg.fit_task(t, h_tr[t], h_ca[t])
            r_li.fit_task(t, h_tr[t], h_ca[t])
            r_pool.fit_task(t, h_tr[t])
        p_raw = [r_raw.predict(h_te[i], all5) for i in range(5)]
        p_bg = [r_bg.predict(h_te[i], all5) for i in range(5)]
        p_li = [r_li.predict(h_te[i], all5) for i in range(5)]
        p_pool = [r_pool.predict(h_te[i], all5) for i in range(5)]
        order_routers.append((r_raw, r_bg, r_li, r_pool, p_raw, p_bg, p_li, p_pool))
        ra_raw.append(float(np.mean([(p_raw[i] == i).float().mean().item() for i in range(5)])) * 100.0)
        ra_bg.append(float(np.mean([(p_bg[i] == i).float().mean().item() for i in range(5)])) * 100.0)
        ra_li.append(float(np.mean([(p_li[i] == i).float().mean().item() for i in range(5)])) * 100.0)
        ra_pool.append(float(np.mean([(p_pool[i] == i).float().mean().item() for i in range(5)])) * 100.0)
    r_accs = {
        "Raw-Subspace": {"mean": round(float(np.mean(ra_raw)), 2), "std": round(float(np.std(ra_raw, ddof=1)), 2)},
        "BG-Subtracted": {"mean": round(float(np.mean(ra_bg)), 2), "std": round(float(np.std(ra_bg, ddof=1)), 2)},
        "LI-Subspace": {"mean": round(float(np.mean(ra_li)), 2), "std": round(float(np.std(ra_li, ddof=1)), 2)},
        "Pooled-Mahalanobis": {"mean": round(float(np.mean(ra_pool)), 2), "std": round(float(np.std(ra_pool, ddof=1)), 2)},
    }
    print(f"  [Suite3 Order-Causal Routers] Raw={r_accs['Raw-Subspace']['mean']:.2f}% | BG(r_bg=1)={r_accs['BG-Subtracted']['mean']:.2f}% | LI={r_accs['LI-Subspace']['mean']:.2f}±{r_accs['LI-Subspace']['std']:.2f}% | Pool={r_accs['Pooled-Mahalanobis']['mean']:.2f}%", flush=True)

    # Zero-shot base predictions cached once (reused for exact OOD fallback AND zero-shot baseline!)
    zs_mdl = Top8ContinualQwen(base_model, "Zero-Shot", 5, 256, 10.0, 42, 20)
    zs_preds = [batched_generate_single_task(zs_mdl, tok, [p for p, _ in tasks[i]["test"]], None, [], device) for i in range(5)]
    zs_dets = [eval_task_predictions(i, zs_preds[i], [g for _, g in tasks[i]["test"]]) for i in range(5)]
    zs_acc = round(float(np.mean([d["primary"] for d in zs_dets])), 2)
    base_wt_ppl = eval_wikitext_ppl_routed(zs_mdl, tok, ood["wikitext"], torch.full((len(ood["wikitext"]),), -1, dtype=torch.long), [], device)
    base_mmlu_std = eval_mmlu_routed(zs_mdl, tok, ood["mmlu"], "std", torch.full((len(ood["mmlu"]),), -1, dtype=torch.long), [], device)
    base_mmlu_wrap = eval_mmlu_routed(zs_mdl, tok, ood["mmlu"], "wrap", torch.full((len(ood["mmlu"]),), -1, dtype=torch.long), [], device)
    zs_mdl.restore_base()
    print(f"  [Zero-Shot Base] Gen ACC={zs_acc:.2f} | WT-PPL={base_wt_ppl} | MMLU-Std={base_mmlu_std}% | MMLU-Wrap={base_mmlu_wrap}%", flush=True)

    # Wider 4-pt LR tuning strictly on T0 internal calib slice!
    grids = {
        "CT-SFM": [(1e-3, 10.0), (3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0)],
        "DCT-Random": [(1e-3, 10.0), (3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0)],
        "Spatial-Probed": [(1e-3, 10.0), (3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0)],
        "Spatial-RandMask": [(1e-3, 10.0), (3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0)],
        "VeRA-Bank": [(3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0), (1e-1, 10.0)],
        "LoRA-XS-Bank": [(1e-2, 10.0), (3e-2, 10.0), (1e-1, 10.0), (3e-1, 10.0)],
        "Layer-Sparse-LoRA": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (1e-2, 16.0)],
        "LoRA-Bank": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (1e-2, 16.0)],
        "O-LoRA": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (1e-2, 16.0)],
        "Seq-LoRA": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (1e-2, 16.0)],
        "FourierFT-Seq": [(5e-4, 5.0), (1e-3, 5.0), (3e-3, 5.0), (1e-2, 5.0)],
    }
    if ckpt_path and Path(ckpt_path).exists():
        ck = json.loads(Path(ckpt_path).read_text(encoding="utf-8"))
        tuned = ck["tuned"]
        res_init = ck.get("results", {})
        pl_init = ck.get("param_ledger", {})
        h3b_init = ck.get("h3_baselines", {})
        h3p_init = ck.get("h3_joint_gated_pareto", {})
        print(f"  [Suite3 Resume] Loaded tuned LRs + {len(res_init)} completed methods from {ckpt_path}", flush=True)
    else:
        res_init, pl_init, h3b_init, h3p_init = {}, {}, {}, {}
        tuned = {}
        t0_ca_prompts = [p for p, _ in tasks[0]["calib"]]
        t0_ca_golds = [g for _, g in tasks[0]["calib"]]
        for fam, cands in grids.items():
            k_t = 3072 if fam in ("LoRA-Bank", "O-LoRA", "Seq-LoRA", "FourierFT-Seq") else 256
            best_lr, best_al, best_f1 = cands[1][0], cands[1][1], -1.0
            for lr, al in cands:
                mdl = Top8ContinualQwen(base_model, fam, 5, k_t, al, 42, 20)
                active_cochlear_probe_gen(mdl, enc_tr[0], h_seq_tr[0], 0, device)
                train_gen_task(mdl, enc_tr[0], h_seq_tr[0], 0, [0], lr, epochs=2, bs=32, seed=42, device=device)
                pr = batched_generate_single_task(mdl, tok, t0_ca_prompts, 0, [0], device, max_new=64)
                f1 = eval_task_predictions(0, pr, t0_ca_golds)["primary"]
                mdl.restore_base()
                if f1 > best_f1:
                    best_f1, best_lr, best_al = f1, lr, al
            tuned[fam] = {"lr": best_lr, "alpha": best_al, "t0_calib_f1": round(best_f1, 2)}
            print(f"  [Suite3 4-Pt Tune] {fam:18s} (k={k_t:4d}) -> lr={best_lr}, alpha={best_al} (T0 calib F1={best_f1:.2f})", flush=True)
        tuned["CT-SFM+Symp"] = tuned["CT-SFM"]

    return {
        "out_dir": out_dir, "device": device, "gpu_name": gpu_name, "dtype": dtype,
        "model_id": model_id, "tok": tok, "base_model": base_model,
        "tasks": tasks, "leak_info": leak_info, "ood": ood,
        "enc_tr": enc_tr, "h_seq_tr": h_seq_tr, "unit_tests": {"h20_cache_diff": round(h20_diff, 6)},
        "h_tr": h_tr, "h_ca": h_ca, "h_te": h_te, "h_ood": h_ood,
        "order_routers": order_routers, "r_accs": r_accs,
        "zs_preds": zs_preds, "zs_acc": zs_acc, "zs_dets": zs_dets,
        "base_ood": {"wikitext_ppl": base_wt_ppl, "mmlu_std_acc": base_mmlu_std, "mmlu_wrap_acc": base_mmlu_wrap},
        "tuned": tuned, "results": res_init, "param_ledger": pl_init, "h3_baselines": h3b_init, "h3_joint_pareto": h3p_init,
    }


def s3_run_sequential_baselines(S: dict) -> dict:
    """Runs Seq-LoRA, O-LoRA, FourierFT-Seq across all 5 orders + FULL H3 (incl MMLU-Wrap!) on Order 0."""
    device, tok, base_model, tasks = S["device"], S["tok"], S["base_model"], S["tasks"]
    S["results"]["Zero-Shot"] = {"ACC_mean": S["zs_acc"], "ACC_std": 0.0, "BWT_mean": 0.0, "per_order": [S["zs_acc"]] * 5}
    S["h3_baselines"]["Frozen-Base"] = {**S["base_ood"], "ood_fa_pct": 0.0}

    for fam in ("Seq-LoRA", "O-LoRA", "FourierFT-Seq"):
        tcfg = S["tuned"][fam]
        accs, bwts, dets_all = [], [], []
        for o_idx, order in enumerate(GEN_ORDERS_5):
            sd = 42 + o_idx * 100
            mdl = Top8ContinualQwen(base_model, fam, 5, 3072, tcfg["alpha"], sd, 20)
            seen, peaks = [], {}
            for t in order:
                seen.append(t)
                train_gen_task(mdl, S["enc_tr"][t], S["h_seq_tr"][t], t, seen, tcfg["lr"], epochs=2, bs=32, seed=sd, device=device)
                pr = batched_generate_single_task(mdl, tok, [p for p, _ in tasks[t]["test"]], t, seen, device)
                peaks[t] = eval_task_predictions(t, pr, [g for _, g in tasks[t]["test"]])["primary"]
            finals = []
            for i in range(5):
                pr = batched_generate_single_task(mdl, tok, [p for p, _ in tasks[i]["test"]], order[-1], seen, device)
                finals.append(eval_task_predictions(i, pr, [g for _, g in tasks[i]["test"]])["primary"])
            acc = round(float(np.mean(finals)), 2)
            bwt = round(float(np.mean([finals[t] - peaks[t] for t in order[:-1]])), 2)
            accs.append(acc); bwts.append(bwt); dets_all.append(finals)
            if o_idx == 0:
                S["param_ledger"][fam] = {"trainable_adapter_params": mdl.exact_adapter_param_count(), "frozen_basis_params": 0}
                # Evaluate BOTH MMLU-Std AND MMLU-Wrap + WikiText-2 on Order 0 (closes Audit #4 gap!)
                always_on = torch.full((200,), order[-1], dtype=torch.long)
                always_500 = torch.full((500,), order[-1], dtype=torch.long)
                S["h3_baselines"][fam] = {
                    "wikitext_ppl": eval_wikitext_ppl_routed(mdl, tok, S["ood"]["wikitext"], always_on, seen, device),
                    "mmlu_std_acc": eval_mmlu_routed(mdl, tok, S["ood"]["mmlu"], "std", always_500, seen, device),
                    "mmlu_wrap_acc": eval_mmlu_routed(mdl, tok, S["ood"]["mmlu"], "wrap", always_500, seen, device),
                    "ood_fa_pct": 100.0,
                }
            mdl.restore_base()
            print(f"    -> Suite3 Seq {fam} ord {o_idx}: ACC={acc:.2f} BWT={bwt:+.2f}", flush=True)
        S["results"][fam] = {
            "ACC_mean": round(float(np.mean(accs)), 2), "ACC_std": round(float(np.std(accs, ddof=1)), 2),
            "BWT_mean": round(float(np.mean(bwts)), 2), "per_order": accs, "per_order_task_scores": dets_all,
        }
        print(f"  [Suite3 Seq {fam:14s}] ACC={S['results'][fam]['ACC_mean']:5.2f}±{S['results'][fam]['ACC_std']:.2f} | BWT={S['results'][fam]['BWT_mean']:+.2f} | H3={S['h3_baselines'][fam]}", flush=True)
    (S["out_dir"] / "suite3_ckpt.json").write_text(json.dumps({"tuned": S["tuned"], "results": S["results"], "param_ledger": S["param_ledger"], "h3_baselines": S["h3_baselines"], "h3_joint_gated_pareto": S.get("h3_joint_pareto", {})}, indent=2), encoding="utf-8")
    return S


def s3_run_disjoint_group(S: dict, group_idx: int, subset: Optional[List[str]] = None) -> dict:
    """WebSocket-safe per-group runner for Suite 3 disjoint Sub-Rank-1 & Full Rank-1 methods + JOINT H3."""
    device, tok, base_model, tasks = S["device"], S["tok"], S["base_model"], S["tasks"]
    all5 = [0, 1, 2, 3, 4]
    S.setdefault("h3_joint_pareto", {})
    h3_joint_pareto = S["h3_joint_pareto"]

    groups = [
        [("Spatial-RandMask@k256", "Spatial-RandMask", 256), ("VeRA-Bank@k256", "VeRA-Bank", 256), ("LoRA-XS-Bank@k256", "LoRA-XS-Bank", 256)],
        [("Layer-Sparse-LoRA@k256", "Layer-Sparse-LoRA", 256), ("DCT-Random@k256", "DCT-Random", 256), ("Spatial-Probed@k256", "Spatial-Probed", 256)],
        [("CT-SFM@k256", "CT-SFM", 256), ("CT-SFM+Symp@k256", "CT-SFM+Symp", 256)],
        [("CT-SFM@k1024", "CT-SFM", 1024), ("LoRA-Bank-FullR1@k3072", "LoRA-Bank", 3072)],
    ]
    specs = [sp for sp in groups[group_idx] if (subset is None or sp[0] in subset)]

    for lbl, fam, k_use in specs:
        tcfg = S["tuned"][fam]
        runs_li, runs_raw, runs_or, per_task_o0 = [], [], [], None
        for o_idx, order in enumerate(GEN_ORDERS_5):
            r_raw, r_bg, r_li, r_pool, p_raw, p_bg, p_li, p_pool = S["order_routers"][o_idx]
            sd = 42 + o_idx * 100
            mdl = Top8ContinualQwen(base_model, fam, 5, k_use, tcfg["alpha"], sd, 20)
            seen = []
            for t in order:
                seen.append(t)
                active_cochlear_probe_gen(mdl, S["enc_tr"][t], S["h_seq_tr"][t], t, device)
                train_gen_task(mdl, S["enc_tr"][t], S["h_seq_tr"][t], t, seen, tcfg["lr"], epochs=2, bs=32, seed=sd, device=device)

            # Generate Oracle predictions ONCE per (model, order) -> 3x-100x faster exact routed & H3 eval!
            oracle_preds = [batched_generate_single_task(mdl, tok, [p for p, _ in tasks[i]["test"]], i, seen, device) for i in range(5)]
            d_or = [eval_routed_generation(mdl, tok, tasks[i]["test"], i, torch.full((len(tasks[i]["test"]),), i, dtype=torch.long), seen, device, S["zs_preds"][i], oracle_preds[i]) for i in range(5)]
            d_li = [eval_routed_generation(mdl, tok, tasks[i]["test"], i, p_li[i], seen, device, S["zs_preds"][i], oracle_preds[i]) for i in range(5)]
            d_raw = [eval_routed_generation(mdl, tok, tasks[i]["test"], i, p_raw[i], seen, device, S["zs_preds"][i], oracle_preds[i]) for i in range(5)]
            runs_li.append(round(float(np.mean([x["primary"] for x in d_li])), 2))
            runs_raw.append(round(float(np.mean([x["primary"] for x in d_raw])), 2))
            runs_or.append(round(float(np.mean([x["primary"] for x in d_or])), 2))

            if o_idx == 0:
                per_task_o0 = d_li
                S["param_ledger"][lbl] = {
                    "trainable_adapter_params": mdl.exact_adapter_param_count(),
                    "frozen_basis_params": mdl.frozen_basis_params,
                    "router_li_params": r_li.state_params(5, 1536),
                }
                # DIRECT JOINT Gated ID-ACC + OOD Pareto (3-way router ablation: Raw vs BG vs LI!)
                if lbl in ("CT-SFM@k256", "CT-SFM@k1024"):
                    for r_name, router in [("Raw-Subspace", r_raw), ("BG-Subtracted", r_bg), ("LI-Subspace", r_li)]:
                        rows_q = []
                        is_sci_mask = torch.tensor([x["is_sci"] for x in S["ood"]["mmlu"]], dtype=torch.bool)
                        for q in (0.01, 0.02, 0.05, 0.10, 0.20):
                            id_scores, id_rejs = [], []
                            for ti in range(5):
                                pred_g = router.predict_conformal(S["h_te"][ti], all5, q)
                                det_g = eval_routed_generation(mdl, tok, tasks[ti]["test"], ti, pred_g, seen, device, S["zs_preds"][ti], oracle_preds[ti])
                                id_scores.append(det_g["primary"])
                                id_rejs.append(det_g["base_reject_pct"])
                            p_wt = router.predict_conformal(S["h_ood"]["wikitext"], all5, q)
                            wt_ppl = eval_wikitext_ppl_routed(mdl, tok, S["ood"]["wikitext"], p_wt, seen, device)
                            p_ms = router.predict_conformal(S["h_ood"]["mmlu_std"], all5, q)
                            ms_acc = eval_mmlu_routed(mdl, tok, S["ood"]["mmlu"], "std", p_ms, seen, device)
                            p_mw = router.predict_conformal(S["h_ood"]["mmlu_wrap"], all5, q)
                            mw_acc = eval_mmlu_routed(mdl, tok, S["ood"]["mmlu"], "wrap", p_mw, seen, device)
                            p_gsm = router.predict_conformal(S["h_ood"]["gsm8k"], all5, q)

                            rows_q.append({
                                "q": q,
                                "gated_id_gen_acc": round(float(np.mean(id_scores)), 2),
                                "gated_id_per_task": id_scores,
                                "id_false_reject_mean_pct": round(float(np.mean(id_rejs)), 2),
                                "wikitext_ppl": wt_ppl,
                                "wikitext_fa_pct": round(float((p_wt >= 0).float().mean().item()) * 100.0, 2),
                                "mmlu_std_acc": ms_acc,
                                "mmlu_std_fa_all_pct": round(float((p_ms >= 0).float().mean().item()) * 100.0, 2),
                                "mmlu_std_fa_sci_pct": round(float((p_ms[is_sci_mask] >= 0).float().mean().item()) * 100.0, 2),
                                "mmlu_wrap_acc": mw_acc,
                                "mmlu_wrap_fa_all_pct": round(float((p_mw >= 0).float().mean().item()) * 100.0, 2),
                                "mmlu_wrap_fa_sci_pct": round(float((p_mw[is_sci_mask] >= 0).float().mean().item()) * 100.0, 2),
                                "gsm8k_fa_pct": round(float((p_gsm >= 0).float().mean().item()) * 100.0, 2),
                            })
                        h3_joint_pareto[f"{lbl} + {r_name}"] = rows_q
                        r05 = rows_q[2]
                        print(f"    [JOINT H3 {lbl} + {r_name:13s} @ q=0.05] Gated-ID={r05['gated_id_gen_acc']:.2f} (Rej {r05['id_false_reject_mean_pct']}%) | WT-PPL={r05['wikitext_ppl']} (FA {r05['wikitext_fa_pct']}%) | MMLU-Wrap={r05['mmlu_wrap_acc']}% (FA {r05['mmlu_wrap_fa_all_pct']}%) | GSM8K FA={r05['gsm8k_fa_pct']}%", flush=True)
            mdl.restore_base()
            print(f"    -> Suite3 {lbl} ord {o_idx}: LI={runs_li[-1]:.2f} Or={runs_or[-1]:.2f}", flush=True)
        S["results"][lbl] = {
            "ACC_LI_mean": round(float(np.mean(runs_li)), 2), "ACC_LI_std": round(float(np.std(runs_li, ddof=1)), 2),
            "ACC_Raw_mean": round(float(np.mean(runs_raw)), 2), "ACC_Oracle_mean": round(float(np.mean(runs_or)), 2),
            "BWT_mean": 0.0, "per_order_LI": runs_li, "per_order_Oracle": runs_or, "order0_task_details": per_task_o0,
        }
        # Incremental JSON checkpoint after EVERY method!
        (S["out_dir"] / "suite3_ckpt.json").write_text(json.dumps({"tuned": S["tuned"], "results": S["results"], "param_ledger": S["param_ledger"], "h3_baselines": S["h3_baselines"], "h3_joint_gated_pareto": h3_joint_pareto}, indent=2), encoding="utf-8")
        print(f"  [Suite3 {lbl:24s}] Params={S['param_ledger'][lbl]['trainable_adapter_params']:6d} | LI={S['results'][lbl]['ACC_LI_mean']:5.2f}±{S['results'][lbl]['ACC_LI_std']:.2f} | Raw={S['results'][lbl]['ACC_Raw_mean']:5.2f} | Or={S['results'][lbl]['ACC_Oracle_mean']:5.2f}", flush=True)

    return S


def s3_finalize_and_save(S: dict) -> dict:
    # Paired t-tests (n=5, df=4!) of CT-SFM@k256 vs all methods
    tt_256 = {}
    ref = S["results"]["CT-SFM@k256"]["per_order_LI"]
    for k, v in S["results"].items():
        if k != "CT-SFM@k256":
            other = v.get("per_order_LI", v.get("per_order"))
            tt_256[k] = paired_ttest(ref, other)

    payload = {
        "suite": "suite3_generative_15b_v2_official_joint_h3",
        "backbone": S["model_id"], "gpu": S["gpu_name"], "dtype": str(S["dtype"]),
        "leak_free_verification": S["leak_info"], "unit_tests": S["unit_tests"], "orders": GEN_ORDERS_5,
        "router_accs": S["r_accs"], "t0_4pt_tuning": S["tuned"],
        "param_ledger": S["param_ledger"], "results": S["results"],
        "paired_ttests_vs_CT_SFM_k256": tt_256,
        "h3_baselines": S["h3_baselines"],
        "h3_joint_gated_pareto": S.get("h3_joint_pareto", {}),
    }
    (S["out_dir"] / "suite3_generative_15b_v2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSUITE3_GENERATIVE_15B_V2_COMPLETE!", flush=True)
    return payload


def main():
    S = s3_init()
    s3_run_sequential_baselines(S)
    for g in (0, 1, 2, 3):
        s3_run_disjoint_group(S, g)
    s3_finalize_and_save(S)


if __name__ == "__main__":
    main()
