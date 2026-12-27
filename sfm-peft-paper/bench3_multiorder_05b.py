"""
Benchmark 3: Multi-Order, Multi-Split 17-Class Task-Agnostic CIL on Frozen Qwen/Qwen2.5-0.5B
============================================================================================
Directly addresses EVERY methodological flaw flagged in our earlier 0.5B audit:
  1. 3 INDEPENDENT (split, order) configurations:
       Config 0: split_seed=42,   order=[0, 1, 2, 3, 4]
       Config 1: split_seed=123,  order=[4, 2, 0, 3, 1]
       Config 2: split_seed=2026, order=[3, 1, 4, 0, 2]
     Every configuration draws a brand-new 2,000 train / 500 test split (genuine nonzero cross-split routing variance!).
  2. Exact trainable-only param_ledger (asserts == 143,360 adapter params across all 6 adapter families, ZERO frozen base weights!).
  3. Wider decoupled LR grid (4 points per family, tuned strictly on Config 0 T0 internal calib split — avoids grid boundaries!).
  4. Uses exact Matrix-Free CSR Fast-DCT operator (sfm_core.MatrixFreeSFMLayer) throughout!
  5. Compares Zero-Shot, Seq-LoRA, O-LoRA, FourierFT-Seq, RanPAC-Frozen, LoRA-Bank, Spatial-RandMask,
     SFM-PEFT + Raw-Subspace (m=0), SFM-PEFT + PPCA-Mahalanobis (drift-free O(Trd)), SFM-PEFT + Pooled-Mahalanobis, and Oracle!
"""

import html
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, "/content")
import sfm_core as core
from bench2_generative_15b import (
    IsoLoRAOrSeqAdapter,
    PPCAMahalanobisConformalRouter,
    PooledMahalanobisRouter,
    RawSubspaceConformalRouter,
)


# ==============================================================================
# 1. Clean Format-Leak-Free Preprocessing & Verified 17 Single-Token Verbalizers
# ==============================================================================
def clean_ag(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(s).replace("\\", " ")).strip()


def detok_sst2(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+([.,!?;:%)\]])", r"\1", s)
    s = re.sub(r"([(\[$])\s+", r"\1", s)
    s = re.sub(r"\s+n't\b", "n't", s)
    s = re.sub(r"\s+'(s|re|ve|ll|d|m)\b", r"'\1", s)
    s = re.sub(r"``\s*", '"', s)
    s = re.sub(r"\s*''", '"', s)
    return re.sub(r"\s+", " ", s).strip()


def clean_gen(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def join_mnli(p: str, h: str, tok, max_prem: int = 72) -> str:
    p, h = clean_gen(p), clean_gen(h)
    ids = tok.encode(p, add_special_tokens=False)
    if len(ids) > max_prem:
        p = tok.decode(ids[:max_prem], skip_special_tokens=True).strip()
    if p and p[-1] not in ".!?":
        p = p + "."
    return f"{p} {h}"


VERBALIZER_GROUPS = [
    ["World", "Sports", "Business", "Technology"],
    ["Company", "School", "Artist", "Player"],
    ["Negative", "Positive"],
    ["Sad", "Joy", "Angry", "Fear"],
    ["True", "Neutral", "False"],
]


def verify_17_verbalizers(tok) -> Tuple[List[str], List[int], List[List[int]]]:
    words, ids, offsets = [], [], []
    pref = tok.encode("Category:", add_special_tokens=False)
    for grp in VERBALIZER_GROUPS:
        o = []
        for w in grp:
            t_id = tok.encode(" " + w, add_special_tokens=False)
            assert len(t_id) == 1 and tok.encode("Category: " + w, add_special_tokens=False) == pref + t_id
            o.append(len(words))
            words.append(w)
            ids.append(t_id[0])
        offsets.append(o)
    assert len(set(ids)) == 17
    return words, ids, offsets


def load_raw_pools(tok) -> List[Dict[int, List[str]]]:
    from datasets import load_dataset

    print("[Bench3 Data] Loading raw corpora pools once (will draw 3 independent splits!)...", flush=True)
    ag = load_dataset("fancyzhx/ag_news", split="train")
    ag_by = {c: [] for c in range(4)}
    for r in ag:
        ag_by[r["label"]].append(clean_ag(r["text"]))

    dbp = load_dataset("fancyzhx/dbpedia_14", split="train")
    dbp_by = {c: [] for c in range(4)}
    for r in dbp:
        c = r["label"]
        if c in dbp_by and len(dbp_by[c]) < 4000:
            dbp_by[c].append(clean_gen(r["content"]))
        if all(len(v) >= 4000 for v in dbp_by.values()):
            break

    sst = load_dataset("nyu-mll/glue", "sst2", split="train")
    sst_by = {0: [], 1: []}
    for r in sst:
        sst_by[r["label"]].append(detok_sst2(r["sentence"]))

    emo = load_dataset("dair-ai/emotion", split="train")
    emo_by = {0: [], 1: [], 2: [], 3: []}
    emo_map = {0: 0, 1: 1, 3: 2, 4: 3}
    for r in emo:
        if r["label"] in emo_map:
            emo_by[emo_map[r["label"]]].append(clean_gen(r["text"]))

    mnli = load_dataset("nyu-mll/glue", "mnli", split="train")
    mnli_by = {0: [], 1: [], 2: []}
    for r in mnli:
        c = r["label"]
        if c in mnli_by and len(mnli_by[c]) < 3500:
            mnli_by[c].append(join_mnli(r["premise"], r["hypothesis"], tok))
        if all(len(v) >= 3500 for v in mnli_by.values()):
            break

    return [ag_by, dbp_by, sst_by, emo_by, mnli_by]


def encode_cls_split(pairs: List[Tuple[str, int]], offsets: List[int], verb_ids: List[int], tok, max_len: int = 128) -> dict:
    pref = tok.encode("Text: ", add_special_tokens=False)
    suff = tok.encode("\nCategory:", add_special_tokens=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_c = max_len - len(pref) - len(suff) - 1
    N = len(pairs)
    input_ids = torch.full((N, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((N, max_len), dtype=torch.long)
    content_mask = torch.zeros((N, max_len), dtype=torch.bool)
    target_pos = torch.zeros(N, dtype=torch.long)
    target_tok = torch.zeros(N, dtype=torch.long)
    global_y = torch.zeros(N, dtype=torch.long)

    for i, (txt, ly) in enumerate(pairs):
        c_ids = tok.encode(txt, add_special_tokens=False)[:max_c] or tok.encode("empty", add_special_tokens=False)[:1]
        gy = offsets[ly]
        tid = verb_ids[gy]
        seq = pref + c_ids + suff + [tid]
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
        content_mask[i, len(pref) : len(pref) + len(c_ids)] = True
        target_pos[i] = L - 1
        target_tok[i] = tid
        global_y[i] = gy

    return {"input_ids": input_ids, "attn_mask": attn_mask, "content_mask": content_mask, "target_pos": target_pos, "target_tok_id": target_tok, "global_y": global_y}


def sample_split_from_pools(pools: List[Dict[int, List[str]]], offsets: List[List[int]], verb_ids: List[int], tok, split_seed: int, n_tr: int = 2000, n_te: int = 500) -> List[dict]:
    tasks = []
    for t_idx, by_c in enumerate(pools):
        rng = random.Random(split_seed * 31 + t_idx * 7)
        C = len(by_c)
        per_tr, per_te = n_tr // C, n_te // C
        tr, te = [], []
        for lc in range(C):
            items = list(by_c[lc])
            rng.shuffle(items)
            tr.extend([(x, lc) for x in items[:per_tr]])
            te.extend([(x, lc) for x in items[per_tr : per_tr + per_te]])
        rng.shuffle(tr)
        rng.shuffle(te)
        tasks.append({
            "train": encode_cls_split(tr, offsets[t_idx], verb_ids, tok),
            "test": encode_cls_split(te, offsets[t_idx], verb_ids, tok),
        })
    return tasks


@torch.no_grad()
def extract_h16_caches(base_model, enc: dict, device: torch.device, start_layer: int = 16, bs: int = 32) -> dict:
    base_model.eval()
    N, L = enc["input_ids"].shape
    d = base_model.config.hidden_size
    dtype = base_model.dtype
    h16_seq = torch.empty((N, L, d), dtype=dtype, device="cpu")
    h16_pool = torch.empty((N, d), dtype=torch.float32, device="cpu")
    h24_last = torch.empty((N, d), dtype=torch.float32, device="cpu")
    for i in range(0, N, bs):
        j = min(i + bs, N)
        ids = enc["input_ids"][i:j].to(device)
        am = enc["attn_mask"][i:j].to(device)
        cm = enc["content_mask"][i:j].to(device)
        tpos = enc["target_pos"][i:j].to(device)
        out = base_model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
        h16 = out.hidden_states[start_layer]
        h24 = out.last_hidden_state
        h16_seq[i:j] = h16.cpu()
        cm_f = cm.unsqueeze(-1).float()
        h16_pool[i:j] = ((h16.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp(min=1.0)).cpu()
        h24_last[i:j] = h24[torch.arange(j - i, device=device), tpos - 1].float().cpu()
    return {"h16_seq": h16_seq, "h16_pool": h16_pool, "h24_last": h24_last}


# ==============================================================================
# 2. Top-8 Adapted Qwen2.5-0.5B Wrapper (Strictly Trainable-Only Param Count!)
# ==============================================================================
class Top8Qwen05B(nn.Module):
    def __init__(self, base_model, method: str, n_tasks: int, k_per_task: int, alpha: float, seed: int, start_layer: int = 16):
        super().__init__()
        self.base_model = base_model
        self.method = method
        self.start_layer = start_layer
        self.active_task: Optional[int] = 0
        self.seen_tasks: List[int] = [0]
        self._orig: List[Tuple[nn.Module, str, nn.Linear]] = []
        self.adapters: List[nn.Module] = []
        if method != "Zero-Shot":
            idx = 0
            for l_idx in range(start_layer, len(base_model.model.layers)):
                attn = base_model.model.layers[l_idx].self_attn
                for attr in ("q_proj", "o_proj"):
                    orig = getattr(attn, attr)
                    self._orig.append((attn, attr, orig))
                    if method == "SFM-PEFT":
                        ad = core.MatrixFreeSFMLayer(orig, n_tasks, k_per_task, alpha, seed + idx * 131, use_dct=True).to(orig.weight.device)
                    elif method == "Spatial-RandMask":
                        ad = core.MatrixFreeSFMLayer(orig, n_tasks, k_per_task, alpha, seed + idx * 131, use_dct=False).to(orig.weight.device)
                    else:
                        ad = IsoLoRAOrSeqAdapter(orig, method, n_tasks, k_per_task, alpha, seed + idx * 131).to(orig.weight.device)
                    parent_ref = self

                    class _Proxy(nn.Module):
                        def __init__(self, mod, is_mf: bool):
                            super().__init__()
                            self.mod = mod
                            self.is_mf = is_mf
                        def forward(self, x):
                            if self.is_mf:
                                return self.mod(x, active_task=parent_ref.active_task)
                            return self.mod(x, parent_ref.active_task, parent_ref.seen_tasks)

                    setattr(attn, attr, _Proxy(ad, method in ("SFM-PEFT", "Spatial-RandMask")))
                    self.adapters.append(ad)
                    idx += 1

    def restore_base(self):
        for attn, attr, orig in self._orig:
            setattr(attn, attr, orig)
        self._orig.clear()
        self.adapters.clear()

    def set_active_task_grad(self, task_id: int):
        for ad in self.adapters:
            ad.set_active_task_grad(task_id)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for ad in self.adapters for p in ad.parameters() if p.requires_grad]

    def exact_adapter_param_count(self) -> int:
        return sum(ad.trainable_adapter_params() for ad in self.adapters)

    def olora_penalty(self, seen_prev: List[int], cur_t: int) -> torch.Tensor:
        if self.method != "O-LoRA" or not seen_prev:
            return torch.tensor(0.0, device=self.base_model.device)
        return sum(ad.olora_penalty(seen_prev, cur_t) for ad in self.adapters)

    def _build_4d_mask(self, h16: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
        B, L, _ = h16.shape
        device = h16.device
        dtype = h16.dtype
        min_val = torch.finfo(dtype).min
        causal_ok = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool))
        key_ok = am.bool().unsqueeze(1).unsqueeze(2)
        allow = causal_ok.unsqueeze(0).unsqueeze(0) & key_ok
        eye = torch.eye(L, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        allow = allow | (~am.bool().unsqueeze(1).unsqueeze(3) & eye)
        return torch.where(allow, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), min_val, device=device, dtype=dtype))

    def forward_h_from_h16(self, h16: torch.Tensor, am: torch.Tensor, active_task: Optional[int], seen_tasks: List[int]) -> torch.Tensor:
        self.active_task = active_task
        self.seen_tasks = seen_tasks
        B, L, _ = h16.shape
        device = h16.device
        pos_ids = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, L)
        pos_emb = self.base_model.model.rotary_emb(h16, pos_ids)
        mask_4d = self._build_4d_mask(h16, am)
        h = h16
        for l_idx in range(self.start_layer, len(self.base_model.model.layers)):
            out = self.base_model.model.layers[l_idx](h, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
            h = out[0] if isinstance(out, tuple) else out
        return self.base_model.model.norm(h)


def train_cls_task(mdl: Top8Qwen05B, enc_tr: dict, c_tr: dict, task_id: int, seen: List[int], lr: float, epochs: int, bs: int, seed: int, device: torch.device) -> float:
    torch.manual_seed(seed + task_id * 37)
    mdl.set_active_task_grad(task_id)
    params = mdl.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    N = enc_tr["input_ids"].size(0)
    total_steps = epochs * ((N + bs - 1) // bs)
    warmup = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    use_scaler = (device.type == "cuda" and mdl.base_model.dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    seen_prev = [x for x in seen if x != task_id]
    mdl.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps = 0
    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed + task_id * 100 + ep)
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, bs):
            ix = perm[i : i + bs]
            h16 = c_tr["h16_seq"][ix].to(device)
            am = enc_tr["attn_mask"][ix].to(device)
            tpos = enc_tr["target_pos"][ix].to(device)
            ttok = enc_tr["target_tok_id"][ix].to(device)
            opt.zero_grad(set_to_none=True)
            hn = mdl.forward_h_from_h16(h16, am, task_id, seen)
            lg = mdl.base_model.lm_head(hn[torch.arange(ix.size(0), device=device), tpos - 1]).float()
            loss = F.cross_entropy(lg, ttok)
            if mdl.method == "O-LoRA" and seen_prev:
                loss = loss + 0.5 * mdl.olora_penalty(seen_prev, task_id)
            if use_scaler:
                old_s = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_s:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
            steps += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / max(steps, 1)


@torch.no_grad()
def eval_cls_logits17(mdl: Top8Qwen05B, enc_te: dict, c_te: dict, verb_ids_t: torch.Tensor, active_task: Optional[int], seen: List[int], device: torch.device, bs: int = 64) -> torch.Tensor:
    mdl.eval()
    N = enc_te["input_ids"].size(0)
    out = torch.empty((N, 17), dtype=torch.float32)
    for i in range(0, N, bs):
        j = min(i + bs, N)
        hn = mdl.forward_h_from_h16(c_te["h16_seq"][i:j].to(device), enc_te["attn_mask"][i:j].to(device), active_task, seen)
        tp = enc_te["target_pos"][i:j].to(device)
        out[i:j] = F.linear(hn[torch.arange(j - i, device=device), tp - 1], mdl.base_model.lm_head.weight[verb_ids_t]).float().cpu()
    return out


def run_ranpac_order(tasks: List[dict], c_tr: List[dict], c_te: List[dict], order: List[int], seed: int, rp_dim: int = 4096) -> dict:
    g = torch.Generator().manual_seed(seed + 777)
    d = c_tr[0]["h24_last"].shape[1]
    W_rp = torch.randn(d, rp_dim, generator=g, dtype=torch.float32) / math.sqrt(d)
    # Tune lambda on first task's internal calib slice (last 200 of train!)
    t0 = order[0]
    H0 = F.relu(c_tr[t0]["h24_last"][:1800].float() @ W_rp).double()
    Y0 = F.one_hot(tasks[t0]["train"]["global_y"][:1800], num_classes=17).double()
    H0c = F.relu(c_tr[t0]["h24_last"][1800:].float() @ W_rp).double()
    Y0c = tasks[t0]["train"]["global_y"][1800:]
    G0, C0 = H0.t() @ H0, H0.t() @ Y0
    best_lam, best_a = 100.0, -1.0
    for lam in (10.0, 100.0, 1000.0, 10000.0):
        W = torch.linalg.solve(G0 + lam * torch.eye(rp_dim, dtype=torch.float64), C0)
        a = float(((H0c @ W).argmax(dim=1) == Y0c).float().mean().item())
        if a > best_a:
            best_a, best_lam = a, lam

    G = torch.zeros((rp_dim, rp_dim), dtype=torch.float64)
    C_mat = torch.zeros((rp_dim, 17), dtype=torch.float64)
    peaks = {}
    for t in order:
        Ht = F.relu(c_tr[t]["h24_last"].float() @ W_rp).double()
        Yt = F.one_hot(tasks[t]["train"]["global_y"], num_classes=17).double()
        G += Ht.t() @ Ht
        C_mat += Ht.t() @ Yt
        W = torch.linalg.solve(G + best_lam * torch.eye(rp_dim, dtype=torch.float64), C_mat)
        Hte = F.relu(c_te[t]["h24_last"].float() @ W_rp).double()
        peaks[t] = float(((Hte @ W).argmax(dim=1) == tasks[t]["test"]["global_y"]).float().mean().item()) * 100.0
    W = torch.linalg.solve(G + best_lam * torch.eye(rp_dim, dtype=torch.float64), C_mat)
    finals = [float(((F.relu(c_te[i]["h24_last"].float() @ W_rp).double() @ W).argmax(dim=1) == tasks[i]["test"]["global_y"]).float().mean().item()) * 100.0 for i in range(5)]
    bwt = float(np.mean([finals[t] - peaks[t] for t in order[:-1]]))
    return {"ACC": round(float(np.mean(finals)), 2), "Plasticity": round(float(np.mean([peaks[i] for i in range(5)])), 2), "BWT": round(bwt, 2), "final_per_task": [round(x, 2) for x in finals], "best_lam": best_lam}


# ==============================================================================
# 3. 3 Independent (split, order) Configurations — WebSocket-Safe Per-Config Runs
# ==============================================================================
SPLIT_ORDER_CONFIGS = [
    {"idx": 0, "split_seed": 42, "order": [0, 1, 2, 3, 4]},
    {"idx": 1, "split_seed": 123, "order": [4, 2, 0, 3, 1]},
    {"idx": 2, "split_seed": 2026, "order": [3, 1, 4, 0, 2]},
]


def bench3_init() -> dict:
    out_dir = Path("/content/sfm_paper_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    major_cc = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    dtype = torch.bfloat16 if (device.type == "cuda" and major_cc >= 8) else (torch.float16 if device.type == "cuda" else torch.float32)
    print(f"=== Benchmark 3: Multi-Order Multi-Split 17-Class CIL on Qwen2.5-0.5B ({gpu_name}, {dtype}) ===", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False

    words, verb_ids, offsets = verify_17_verbalizers(tok)
    verb_ids_t = torch.tensor(verb_ids, dtype=torch.long, device=device)
    pools = load_raw_pools(tok)
    d_model = base_model.config.hidden_size  # 896
    k_primary = 2 * d_model  # 1792 -> exact 143,360 params!

    # Tune wider 4-point decoupled LR grid strictly on Config 0 T0 internal 200-sample calib slice!
    t_cfg0 = sample_split_from_pools(pools, offsets, verb_ids, tok, split_seed=42)
    t0_tr_sub = {k: v[:1800] for k, v in t_cfg0[0]["train"].items()}
    t0_ca_sub = {k: v[1800:] for k, v in t_cfg0[0]["train"].items()}
    c_t0_tr = extract_h16_caches(base_model, t0_tr_sub, device)
    c_t0_ca = extract_h16_caches(base_model, t0_ca_sub, device)

    # Pre-flight Unit Test: exact cached h16 -> forward_h_from_h16 vs live base_model equivalence
    with torch.no_grad():
        zs_check = Top8Qwen05B(base_model, "Zero-Shot", 5, k_primary, 10.0, 42)
        b_ids = t0_ca_sub["input_ids"][:8].to(device)
        b_am = t0_ca_sub["attn_mask"][:8].to(device)
        b_tp = t0_ca_sub["target_pos"][:8].to(device)
        live_out = base_model.model(input_ids=b_ids, attention_mask=b_am, output_hidden_states=True, use_cache=False)
        live_last = live_out.last_hidden_state[torch.arange(8, device=device), b_tp - 1].float()
        cached_hn = zs_check.forward_h_from_h16(live_out.hidden_states[16], b_am, None, [])
        cached_last = cached_hn[torch.arange(8, device=device), b_tp - 1].float()
        same_batch_diff = float((live_last - cached_last).abs().max().item())
        print(f"  [Unit Test] h16 cached-vs-live max abs diff = {same_batch_diff:.6f}", flush=True)
        assert same_batch_diff < 1e-2, f"Cache mismatch: {same_batch_diff}"
        zs_check.restore_base()

    print("=== Wider 4-Point Decoupled LR Tuning on Config 0 T0 Internal Calib Slice ===", flush=True)
    grids = {
        "SFM-PEFT": [(1e-3, 10.0), (3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0)],
        "Spatial-RandMask": [(1e-3, 10.0), (3e-3, 10.0), (1e-2, 10.0), (3e-2, 10.0)],
        "FourierFT-Seq": [(5e-4, 5.0), (2e-3, 5.0), (5e-3, 5.0), (1e-2, 5.0)],
        "Seq-LoRA": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (5e-3, 16.0)],
        "O-LoRA": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (5e-3, 16.0)],
        "LoRA-Bank": [(3e-4, 16.0), (1e-3, 16.0), (3e-3, 16.0), (5e-3, 16.0)],
    }
    tuned = {}
    for fam, cands in grids.items():
        best_lr, best_al, best_acc = cands[1][0], cands[1][1], -1.0
        for lr, al in cands:
            mdl = Top8Qwen05B(base_model, fam, 5, k_primary, al, 42)
            assert mdl.exact_adapter_param_count() == 143360
            train_cls_task(mdl, t0_tr_sub, c_t0_tr, 0, [0], lr, epochs=2, bs=64, seed=42, device=device)
            l17 = eval_cls_logits17(mdl, t0_ca_sub, c_t0_ca, verb_ids_t, 0, [0], device)
            acc = float((l17.argmax(dim=1) == t0_ca_sub["global_y"]).float().mean().item()) * 100.0
            mdl.restore_base()
            if acc > best_acc:
                best_acc, best_lr, best_al = acc, lr, al
        tuned[fam] = {"lr": best_lr, "alpha": best_al, "t0_calib_acc": round(best_acc, 2)}
        print(f"  [4-Pt Tune] {fam:18s} -> lr={best_lr}, alpha={best_al} (T0 calib={best_acc:.2f}%)", flush=True)

    return {
        "out_dir": out_dir, "device": device, "gpu_name": gpu_name, "dtype": dtype,
        "model_id": model_id, "tok": tok, "base_model": base_model, "d_model": d_model,
        "k_primary": k_primary, "verb_ids": verb_ids, "verb_ids_t": verb_ids_t,
        "offsets": offsets, "pools": pools, "tuned": tuned,
        "unit_tests": {"h16_same_batch_max_diff": round(same_batch_diff, 6)},
        "per_config_results": {}, "param_ledger": {},
    }


def bench3_run_config(S: dict, cfg_idx: int) -> dict:
    cfg = SPLIT_ORDER_CONFIGS[cfg_idx]
    sd, order = cfg["split_seed"], cfg["order"]
    device, base_model, tok, d_model, k_primary = S["device"], S["base_model"], S["tok"], S["d_model"], S["k_primary"]
    verb_ids, verb_ids_t, offsets, pools, tuned = S["verb_ids"], S["verb_ids_t"], S["offsets"], S["pools"], S["tuned"]

    print(f"\n=== Bench3 Config {cfg_idx}: Independent split_seed={sd}, order={order} ===", flush=True)
    tasks = sample_split_from_pools(pools, offsets, verb_ids, tok, split_seed=sd)
    c_tr = [extract_h16_caches(base_model, tk["train"], device) for tk in tasks]
    c_te = [extract_h16_caches(base_model, tk["test"], device) for tk in tasks]

    res_cfg = {}
    # 1. Zero-Shot
    zs = Top8Qwen05B(base_model, "Zero-Shot", 5, k_primary, 1.0, sd)
    zs_f = [float((eval_cls_logits17(zs, tasks[i]["test"], c_te[i], verb_ids_t, None, [], device).argmax(dim=1) == tasks[i]["test"]["global_y"]).float().mean().item()) * 100.0 for i in range(5)]
    zs.restore_base()
    res_cfg["Zero-Shot Qwen2.5-0.5B"] = {"ACC": round(float(np.mean(zs_f)), 2), "Plasticity": round(float(np.mean(zs_f)), 2), "BWT": 0.0, "final_per_task": [round(x, 2) for x in zs_f]}

    # 2. RanPAC-Frozen
    res_cfg["RanPAC-Frozen"] = run_ranpac_order(tasks, c_tr, c_te, order, sd, rp_dim=4096)
    S["param_ledger"]["RanPAC-Frozen"] = {"adapter_params": 0, "router_params": 4096 * 4096 + 4096 * 17 + d_model * 4096, "total_persistent_params": 4096 * 4096 + 4096 * 17 + d_model * 4096}
    print(f"  [RanPAC-Frozen] ACC={res_cfg['RanPAC-Frozen']['ACC']:.2f}% | BWT={res_cfg['RanPAC-Frozen']['BWT']:+.2f}%", flush=True)

    # 3. Sequential baselines (Seq-LoRA, O-LoRA, FourierFT-Seq)
    for m_name in ("Seq-LoRA", "O-LoRA", "FourierFT-Seq"):
        tcfg = tuned[m_name]
        mdl = Top8Qwen05B(base_model, m_name, 5, k_primary, tcfg["alpha"], sd)
        assert mdl.exact_adapter_param_count() == 143360
        S["param_ledger"][m_name] = {"adapter_params": 143360, "router_params": 0, "total_persistent_params": 143360}
        seen, peaks, ms_l = [], {}, []
        for t in order:
            seen.append(t)
            ms_l.append(train_cls_task(mdl, tasks[t]["train"], c_tr[t], t, seen, tcfg["lr"], epochs=3, bs=64, seed=sd, device=device))
            l17 = eval_cls_logits17(mdl, tasks[t]["test"], c_te[t], verb_ids_t, t, seen, device)
            peaks[t] = float((l17.argmax(dim=1) == tasks[t]["test"]["global_y"]).float().mean().item()) * 100.0
        finals = [float((eval_cls_logits17(mdl, tasks[i]["test"], c_te[i], verb_ids_t, order[-1], seen, device).argmax(dim=1) == tasks[i]["test"]["global_y"]).float().mean().item()) * 100.0 for i in range(5)]
        bwt = float(np.mean([finals[t] - peaks[t] for t in order[:-1]]))
        res_cfg[m_name] = {"ACC": round(float(np.mean(finals)), 2), "Plasticity": round(float(np.mean([peaks[i] for i in range(5)])), 2), "BWT": round(bwt, 2), "final_per_task": [round(x, 2) for x in finals], "train_ms_per_step": round(float(np.mean(ms_l)), 2)}
        print(f"  [{m_name:16s}] ACC={res_cfg[m_name]['ACC']:5.2f}% | BWT={bwt:+6.2f}% | {res_cfg[m_name]['train_ms_per_step']:.1f}ms/st", flush=True)
        mdl.restore_base()

    # 4. Fit rehearsal-free routers on THIS independent split!
    r_sub = RawSubspaceConformalRouter(r_s=16)
    r_ppca = PPCAMahalanobisConformalRouter(r_s=16)
    r_pool = PooledMahalanobisRouter(d_model, shrink=0.1)
    for t in order:
        r_sub.fit_task(t, c_tr[t]["h16_pool"][:1800], c_tr[t]["h16_pool"][1800:])
        r_ppca.fit_task(t, c_tr[t]["h16_pool"][:1800], c_tr[t]["h16_pool"][1800:])
        r_pool.fit_task(t, c_tr[t]["h16_pool"])
    all5 = [0, 1, 2, 3, 4]
    r_preds = {
        "Raw-Subspace": [r_sub.predict(c_te[i]["h16_pool"], all5) for i in range(5)],
        "PPCA-Mahalanobis": [r_ppca.predict(c_te[i]["h16_pool"], all5) for i in range(5)],
        "Pooled-Mahalanobis": [r_pool.predict(c_te[i]["h16_pool"], all5) for i in range(5)],
    }
    r_accs = {rn: round(float(np.mean([(r_preds[rn][i] == i).float().mean().item() for i in range(5)])) * 100.0, 2) for rn in r_preds}
    print(f"  [Routers Split {sd}] RawSub={r_accs['Raw-Subspace']:.2f}% | PPCA={r_accs['PPCA-Mahalanobis']:.2f}% | PooledMahal={r_accs['Pooled-Mahalanobis']:.2f}%", flush=True)

    # 5. Disjoint Matrix-Free Adapter Families (LoRA-Bank, Spatial-RandMask, SFM-PEFT)
    for fam in ("LoRA-Bank", "Spatial-RandMask", "SFM-PEFT"):
        tcfg = tuned[fam]
        mdl = Top8Qwen05B(base_model, fam, 5, k_primary, tcfg["alpha"], sd)
        assert mdl.exact_adapter_param_count() == 143360
        ms_l = []
        band_l = [[None] * 5 for _ in range(5)]
        for t in order:
            ms_l.append(train_cls_task(mdl, tasks[t]["train"], c_tr[t], t, [t], tcfg["lr"], epochs=3, bs=64, seed=sd, device=device))
            for i in range(5):
                band_l[i][t] = eval_cls_logits17(mdl, tasks[i]["test"], c_te[i], verb_ids_t, t, [t], device)
        avg_ms = round(float(np.mean(ms_l)), 2)

        def eval_with_preds(p_list):
            fs = []
            for i in range(5):
                N_i = tasks[i]["test"]["global_y"].size(0)
                ch = torch.empty((N_i, 17), dtype=torch.float32)
                for k in range(5):
                    m = (p_list[i] == k)
                    if m.any():
                        ch[m] = band_l[i][k][m]
                fs.append(float((ch.argmax(dim=1) == tasks[i]["test"]["global_y"]).float().mean().item()) * 100.0)
            return round(float(np.mean(fs)), 2), [round(x, 2) for x in fs]

        acc_s, f_s = eval_with_preds(r_preds["Raw-Subspace"])
        acc_or, f_or = eval_with_preds([torch.full((tasks[i]["test"]["global_y"].size(0),), i, dtype=torch.long) for i in range(5)])
        k_sub = f"{fam} + Raw-Subspace"
        S["param_ledger"][k_sub] = {"adapter_params": 143360, "router_params": r_sub.state_params(5, d_model), "total_persistent_params": 143360 + r_sub.state_params(5, d_model)}
        res_cfg[k_sub] = {"ACC": acc_s, "Oracle_ACC": acc_or, "BWT": 0.0, "Routing_ACC": r_accs["Raw-Subspace"], "final_per_task": f_s, "train_ms_per_step": avg_ms}
        print(f"  [{k_sub:30s}] Blind={acc_s:5.2f}% | Oracle={acc_or:5.2f}% | {avg_ms:.1f}ms/st", flush=True)

        if fam == "SFM-PEFT":
            for rn, r_p in [("PPCA-Mahalanobis", r_ppca.state_params(5, d_model)), ("Pooled-Mahalanobis", r_pool.state_params(5))]:
                a_r, f_r = eval_with_preds(r_preds[rn])
                ko = f"SFM-PEFT + {rn}"
                S["param_ledger"][ko] = {"adapter_params": 143360, "router_params": r_p, "total_persistent_params": 143360 + r_p}
                res_cfg[ko] = {"ACC": a_r, "Oracle_ACC": acc_or, "BWT": 0.0, "Routing_ACC": r_accs[rn], "final_per_task": f_r, "train_ms_per_step": avg_ms}
            S["param_ledger"]["SFM-PEFT + Oracle-TaskID"] = {"adapter_params": 143360, "router_params": 0, "total_persistent_params": 143360}
            res_cfg["SFM-PEFT + Oracle-TaskID"] = {"ACC": acc_or, "BWT": 0.0, "Routing_ACC": 100.0, "final_per_task": f_or, "train_ms_per_step": avg_ms}
        mdl.restore_base()

    S["per_config_results"][str(cfg_idx)] = {"config": cfg, "methods": res_cfg}
    print(f"[BENCH3 CONFIG {cfg_idx} COMPLETE]", flush=True)
    return S


def bench3_finalize_and_save(S: dict) -> dict:
    methods = list(S["per_config_results"]["0"]["methods"].keys())
    agg = {}
    for m in methods:
        runs = [S["per_config_results"][str(i)]["methods"][m] for i in range(3)]
        accs = [r["ACC"] for r in runs]
        bwts = [r["BWT"] for r in runs]
        rec = {
            "ACC_mean": round(float(np.mean(accs)), 2),
            "ACC_std_sample": round(float(np.std(accs, ddof=1)), 2),
            "BWT_mean": round(float(np.mean(bwts)), 2),
            "per_config": runs,
        }
        if "Routing_ACC" in runs[0]:
            ras = [r["Routing_ACC"] for r in runs]
            rec["Routing_ACC_mean"] = round(float(np.mean(ras)), 2)
            rec["Routing_ACC_std_sample"] = round(float(np.std(ras, ddof=1)), 2)
        agg[m] = rec

    ref = np.array([r["ACC"] for r in agg["SFM-PEFT + Raw-Subspace"]["per_config"]], dtype=np.float64)
    ttests = {}
    for m in methods:
        if m == "SFM-PEFT + Raw-Subspace":
            continue
        ov = np.array([r["ACC"] for r in agg[m]["per_config"]], dtype=np.float64)
        diff = ref - ov
        md, sd = float(np.mean(diff)), float(np.std(diff, ddof=1))
        if sd < 1e-12:
            tv, pv = (float("inf") if abs(md) > 1e-12 else 0.0), (0.0 if abs(md) > 1e-12 else 1.0)
        else:
            res = stats.ttest_rel(ref, ov)
            tv, pv = float(res.statistic), float(res.pvalue)
        ttests[m] = {"diff_sfm_minus_other": round(md, 2), "paired_t": round(tv, 3) if math.isfinite(tv) else "inf", "p_value_two_sided": round(pv, 5), "significant_p05": bool(pv < 0.05)}

    payload = {
        "benchmark": "bench3_multiorder_multisplit_qwen25_05b",
        "backbone": S["model_id"],
        "gpu": S["gpu_name"],
        "dtype": str(S["dtype"]),
        "split_order_configs": SPLIT_ORDER_CONFIGS,
        "t0_4pt_calib_tuning": S["tuned"],
        "unit_tests": S["unit_tests"],
        "param_ledger": S["param_ledger"],
        "main_3config_results": agg,
        "paired_ttests_vs_sfm_raw_subspace": ttests,
    }
    (S["out_dir"] / "bench3_multiorder_05b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nBENCH3_MULTIORDER_05B_COMPLETE!", flush=True)
    return payload


def main():
    S = bench3_init()
    for idx in range(3):
        bench3_run_config(S, idx)
    bench3_finalize_and_save(S)


if __name__ == "__main__":
    main()
