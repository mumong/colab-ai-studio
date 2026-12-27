"""
Benchmark 2: Open-Ended Generative Continual Learning on Frozen Qwen/Qwen2.5-1.5B (3 Task Orders)
=================================================================================================
Strictly implements ALL Senior Area Chair Pre-Run Audit mandates:
  - Frozen Qwen/Qwen2.5-1.5B (28 layers, d=1536), top 8 layers (20..27) q_proj & o_proj (16 matrices).
  - Exact 1.000x iso-parameter adapter budget: k=3,072 == Rank-1 LoRA -> 245,760 trainable params (0.0159% of 1.54B).
  - Uses our exact Matrix-Free CSR Fast-DCT operator (sfm_core.MatrixFreeSFMLayer) throughout training & generation!
  - 5 real open-ended generative tasks (1000 train / 200 internal train-calib / 200 disjoint test):
      T0: SciQ (question-only -> Token F1)
      T1: SQuAD (context+question -> Token F1)
      T2: DialogSum (dialogue -> ROUGE-L)
      T3: SQL-Gen (b-mc2/sql-create-context -> Token F1 + Normalized EM)
      T4: OPUS-100 De->En (German->English -> sacrebleu chrF++ & BLEU)
  - 3 Task Orders: [0,1,2,3,4], [4,2,0,3,1], [2,4,1,0,3].
  - Explicit span label masking ([prompt | target + eos | pad]), unit-tested for exact 1 unmasked EOS per sample.
  - TRUE autoregressive left-padded batched model.generate(max_new_tokens=64, do_sample=False), uniform first-newline truncation.
  - Pre-adaptation frozen Layer-19 prompt-mean router (Raw-Subspace r_s=16, Drift-Free PPCA-Mahalanobis r_s=16, Pooled-Mahalanobis).
  - Two-Stage Split-Conformal OOD Base-Fallback Gate calibrated strictly on internal 200-sample train-calib splits (zero leakage!)
    across q in {0.01, 0.02, 0.05, 0.10, 0.20}, tested blindly on 200 WikiText-2 passages + 500 Stratified MMLU (5 Science + 5 Non-Science)
    under BOTH Standard MMLU and Matched-Wrapper ("Input:...\\nOutput:") prompts!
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, "/content")
import sfm_core as core


# ==============================================================================
# 1. Standard Generative Metrics (Token F1, ROUGE-L, Normalized SQL EM, sacrebleu chrF++/BLEU)
# ==============================================================================
def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 100.0
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 100.0 * 2.0 * prec * rec / (prec + rec)


def rouge_l_f1(pred: str, gold: str) -> float:
    p = normalize_text(pred).split()
    g = normalize_text(gold).split()
    if not p or not g:
        return 0.0
    m, n = len(p), len(g)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if p[i - 1] == g[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / m, lcs / n
    return 100.0 * 2.0 * prec * rec / (prec + rec)


def sql_norm_em(pred: str, gold: str) -> float:
    def norm_sql(s: str) -> str:
        s = s.strip().rstrip(";").lower()
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"\s*([(),=<>!])\s*", r"\1", s)
        return s
    return 100.0 if norm_sql(pred) == norm_sql(gold) else 0.0


def score_task_predictions(task_id: int, preds: List[str], golds: List[str]) -> dict:
    """Computes task-appropriate ACL/NeurIPS standard metrics (primary 0-100 score + auxiliary)."""
    if task_id in (0, 1):  # SciQ, SQuAD
        f1 = float(np.mean([token_f1(p, g) for p, g in zip(preds, golds)]))
        em = float(np.mean([100.0 if normalize_text(p) == normalize_text(g) else 0.0 for p, g in zip(preds, golds)]))
        return {"primary": round(f1, 2), "token_f1": round(f1, 2), "em": round(em, 2)}
    if task_id == 2:  # DialogSum
        rl = float(np.mean([rouge_l_f1(p, g) for p, g in zip(preds, golds)]))
        return {"primary": round(rl, 2), "rouge_l": round(rl, 2)}
    if task_id == 3:  # SQL-Gen
        f1 = float(np.mean([token_f1(p, g) for p, g in zip(preds, golds)]))
        em = float(np.mean([sql_norm_em(p, g) for p, g in zip(preds, golds)]))
        return {"primary": round(f1, 2), "token_f1": round(f1, 2), "sql_norm_em": round(em, 2)}
    if task_id == 4:  # OPUS-100 De->En
        import sacrebleu
        chrf = float(sacrebleu.corpus_chrf(preds, [golds], word_order=2).score)
        bleu = float(sacrebleu.corpus_bleu(preds, [golds]).score)
        return {"primary": round(chrf, 2), "chrf_pp": round(chrf, 2), "bleu": round(bleu, 2)}
    raise ValueError(task_id)


def clean_single_line(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\n", " ").replace("\r", " ")).strip()


def postprocess_generated(text: str) -> str:
    """Uniform single-line truncation applied identically to ALL methods including Zero-Shot."""
    line = text.split("\n")[0].strip()
    return re.sub(r"\s+", " ", line).strip()


# ==============================================================================
# 2. Exact Iso-Parameter Adapters on Top-8 Layers (20..27) of Qwen2.5-1.5B
# ==============================================================================
class IsoLoRAOrSeqAdapter(nn.Module):
    """Handles Seq-LoRA (r=5), O-LoRA (r=1x5, standard alpha/r scaling), LoRA-Bank (r=1x5),
    and FourierFT-Seq (shared matrix-free k=15360) with EXACT trainable_adapter_params()!"""

    def __init__(self, base_linear: nn.Linear, method: str, n_tasks: int, k_per_task: int, alpha: float, seed: int):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.d = base_linear.in_features
        assert base_linear.out_features == self.d
        self.method = method
        self.n_tasks = n_tasks
        self.alpha = alpha
        g = torch.Generator().manual_seed(seed)

        if method == "Seq-LoRA":
            self.rank = (n_tasks * k_per_task) // (2 * self.d)
            assert 2 * self.d * self.rank == n_tasks * k_per_task
            self.A = nn.Parameter(torch.empty(self.rank, self.d))
            self.B = nn.Parameter(torch.zeros(self.d, self.rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=g)
        elif method in ("O-LoRA", "LoRA-Bank"):
            self.rank = k_per_task // (2 * self.d)
            assert self.rank == 1 and 2 * self.d * self.rank == k_per_task
            self.A = nn.ParameterList([nn.Parameter(torch.empty(self.rank, self.d)) for _ in range(n_tasks)])
            self.B = nn.ParameterList([nn.Parameter(torch.zeros(self.d, self.rank)) for _ in range(n_tasks)])
            for t in range(n_tasks):
                nn.init.kaiming_uniform_(self.A[t], a=math.sqrt(5), generator=g)
        elif method == "FourierFT-Seq":
            self.mf = core.MatrixFreeSFMLayer(base_linear, n_tasks=1, k_per_task=n_tasks * k_per_task, alpha=alpha, seed=seed, use_dct=True)
        else:
            raise ValueError(method)

    def set_active_task_grad(self, task_id: int):
        if self.method == "Seq-LoRA":
            self.A.requires_grad = True
            self.B.requires_grad = True
        elif self.method in ("O-LoRA", "LoRA-Bank"):
            for i in range(self.n_tasks):
                self.A[i].requires_grad = (i == task_id)
                self.B[i].requires_grad = (i == task_id)
        elif self.method == "FourierFT-Seq":
            self.mf.set_active_task_grad(0)

    def trainable_adapter_params(self) -> int:
        if self.method == "Seq-LoRA":
            return self.A.numel() + self.B.numel()
        if self.method in ("O-LoRA", "LoRA-Bank"):
            return sum(p.numel() for p in self.A) + sum(p.numel() for p in self.B)
        if self.method == "FourierFT-Seq":
            return self.mf.trainable_adapter_params()
        return 0

    def olora_penalty(self, seen_prev: List[int], cur_t: int) -> torch.Tensor:
        if self.method != "O-LoRA" or not seen_prev:
            return torch.tensor(0.0, device=self.base.weight.device)
        At = self.A[cur_t].float()
        pen = 0.0
        for i in seen_prev:
            Ai = self.A[i].detach().float()
            pen = pen + (Ai @ At.t()).pow(2).sum()
        return pen

    def forward(self, x: torch.Tensor, active_task: Optional[int], seen_tasks: List[int]) -> torch.Tensor:
        if self.method == "FourierFT-Seq":
            return self.mf(x, active_task=0)
        out = self.base(x)
        if self.method == "Seq-LoRA":
            # Standard LoRA scaling alpha / r
            scale = self.alpha / float(self.rank)
            return out + scale * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        if self.method == "LoRA-Bank":
            if active_task is None or active_task < 0:
                return out
            scale = self.alpha / float(self.rank)
            return out + scale * F.linear(F.linear(x, self.A[active_task].to(x.dtype)), self.B[active_task].to(x.dtype))
        if self.method == "O-LoRA":
            # Standard O-LoRA: sum over all learned orthogonal tasks with standard alpha/r (NEVER alpha/sqrt(T)!)
            scale = self.alpha / float(self.rank)
            delta = 0.0
            for i in seen_tasks:
                delta = delta + scale * F.linear(F.linear(x, self.A[i].to(x.dtype)), self.B[i].to(x.dtype))
            return out + delta
        raise ValueError(self.method)


class Top8Qwen15BContinual(nn.Module):
    """Wraps frozen Qwen2.5-1.5B layers 20..27 with Matrix-Free SFM-PEFT or iso-parameter baselines."""

    def __init__(self, base_model, method: str, n_tasks: int, k_per_task: int, alpha: float, seed: int, start_layer: int = 20):
        super().__init__()
        self.base_model = base_model
        self.method = method
        self.start_layer = start_layer
        self.active_task: Optional[int] = 0
        self.seen_tasks: List[int] = [0]
        self._orig_linears: List[Tuple[nn.Module, str, nn.Linear]] = []
        self.adapters: List[nn.Module] = []

        if method != "Zero-Shot":
            idx = 0
            for l_idx in range(start_layer, len(base_model.model.layers)):
                attn = base_model.model.layers[l_idx].self_attn
                for attr in ("q_proj", "o_proj"):
                    orig = getattr(attn, attr)
                    self._orig_linears.append((attn, attr, orig))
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
        for attn, attr, orig in self._orig_linears:
            setattr(attn, attr, orig)
        self._orig_linears.clear()
        self.adapters.clear()

    def set_active_task_grad(self, task_id: int):
        for ad in self.adapters:
            ad.set_active_task_grad(task_id)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for ad in self.adapters for p in ad.parameters() if p.requires_grad]

    def exact_adapter_param_count(self) -> int:
        """Strictly counts ONLY adapter parameters (ZERO frozen base weights!)."""
        return sum(ad.trainable_adapter_params() for ad in self.adapters)

    def olora_penalty(self, seen_prev: List[int], cur_t: int) -> torch.Tensor:
        if self.method != "O-LoRA" or not seen_prev:
            return torch.tensor(0.0, device=self.base_model.device)
        return sum(ad.olora_penalty(seen_prev, cur_t) for ad in self.adapters)

    def _build_4d_mask(self, h19: torch.Tensor, attn_mask_2d: torch.Tensor) -> torch.Tensor:
        B, L, _ = h19.shape
        device = h19.device
        try:
            from transformers.masking_utils import create_causal_mask
            m = create_causal_mask(
                config=self.base_model.config,
                input_embeds=h19,
                attention_mask=attn_mask_2d,
                cache_position=torch.arange(L, device=device, dtype=torch.long),
            )
            if m is not None:
                return m
        except Exception:
            pass
        dtype = h19.dtype
        min_val = torch.finfo(dtype).min
        causal_ok = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool))
        key_ok = attn_mask_2d.bool().unsqueeze(1).unsqueeze(2)
        allow = causal_ok.unsqueeze(0).unsqueeze(0) & key_ok
        eye = torch.eye(L, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        allow = allow | (~attn_mask_2d.bool().unsqueeze(1).unsqueeze(3) & eye)
        return torch.where(allow, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), min_val, device=device, dtype=dtype))

    def forward_h_from_h19(self, h19: torch.Tensor, attn_mask_2d: torch.Tensor, active_task: Optional[int], seen_tasks: List[int]) -> torch.Tensor:
        self.active_task = active_task
        self.seen_tasks = seen_tasks
        B, L, _ = h19.shape
        device = h19.device
        pos_ids = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, L)
        pos_emb = self.base_model.model.rotary_emb(h19, pos_ids)
        mask_4d = self._build_4d_mask(h19, attn_mask_2d)
        h = h19
        for l_idx in range(self.start_layer, len(self.base_model.model.layers)):
            out = self.base_model.model.layers[l_idx](h, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
            h = out[0] if isinstance(out, tuple) else out
        return self.base_model.model.norm(h)


# ==============================================================================
# 3. Rehearsal-Free Routers + Split-Conformal Two-Stage OOD Base-Fallback Gate
# ==============================================================================
class RawSubspaceConformalRouter:
    """100% future-task-invariant O(T r_s d) Raw-Subspace router with Two-Stage Split-Conformal OOD gate!"""

    def __init__(self, r_s: int = 16):
        self.r_s = r_s
        self.subspaces: Dict[int, torch.Tensor] = {}
        self.calib_scores: Dict[int, torch.Tensor] = {}  # sorted 1D scores on each task's 200-sample train-calib!

    def fit_task(self, task_id: int, train_h: torch.Tensor, calib_h: torch.Tensor):
        ht = F.normalize(train_h.double(), dim=-1)
        _, _, Vt = torch.linalg.svd(ht, full_matrices=False)
        Pt = Vt[: self.r_s].float()  # (r_s, d)
        self.subspaces[task_id] = Pt
        hc = F.normalize(calib_h.float(), dim=-1)
        sc = (hc @ Pt.t()).pow(2).sum(dim=-1)
        self.calib_scores[task_id] = torch.sort(sc).values

    def score_all(self, h: torch.Tensor, task_list: List[int]) -> torch.Tensor:
        hn = F.normalize(h.float(), dim=-1)
        return torch.stack([(hn @ self.subspaces[t].to(hn.device).t()).pow(2).sum(dim=-1) for t in task_list], dim=1)

    def predict(self, h: torch.Tensor, task_list: List[int]) -> torch.Tensor:
        idx = self.score_all(h, task_list).argmax(dim=1)
        return torch.tensor(task_list, dtype=torch.long)[idx]

    def predict_with_conformal_gate(self, h: torch.Tensor, task_list: List[int], q: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Two-Stage Split-Conformal Gate:
          Stage 1: propose t* = argmax_t s(x, t)
          Stage 2: activate t* iff s(x, t*) >= tau_{t*}(q), else -1 (untouched Frozen Base LLM)!"""
        sc = self.score_all(h, task_list)  # (N, T)
        best_val, best_col = sc.max(dim=1)
        t_prop = torch.tensor(task_list, dtype=torch.long)[best_col]
        taus = {}
        for t in task_list:
            cs = self.calib_scores[t]
            n_c = cs.numel()
            # Split-conformal lower quantile index (finite-sample guarantee <= q false-rejection!)
            k_idx = max(0, min(n_c - 1, int(math.floor(q * (n_c + 1))) - 1))
            taus[t] = float(cs[k_idx].item())
        tau_vec = torch.tensor([taus[int(t)] for t in t_prop.tolist()], dtype=torch.float32)
        activated = best_val >= tau_vec
        routed = torch.where(activated, t_prop, torch.full_like(t_prop, -1))
        return routed, activated

    def state_params(self, n_tasks: int, d: int) -> int:
        # r_s * d basis + 1 scalar tau per task
        return n_tasks * (self.r_s * d + 1)


class PPCAMahalanobisConformalRouter:
    """Drift-free, rehearsal-free per-task Low-Rank PPCA Mahalanobis router: strictly O(T r_s d)!
    Models Sigma_t = U_t diag(lam_t) U_t^T + sigma_t^2 I; uses exact Woodbury inverse (zero d x d matrix!)."""

    def __init__(self, r_s: int = 16):
        self.r_s = r_s
        self.params: Dict[int, dict] = {}
        self.calib_nll: Dict[int, torch.Tensor] = {}

    def _neg_log_density(self, h: torch.Tensor, p: dict) -> torch.Tensor:
        # Returns scaled Gaussian negative log-likelihood (lower = more in-distribution!)
        x = h.float() - p["mu"].to(h.device)  # (N, d)
        U = p["U"].to(h.device)  # (r_s, d)
        w = p["woodbury_w"].to(h.device)  # (r_s,) = lam / (lam + sig2)
        sig2 = p["sig2"]
        proj = x @ U.t()  # (N, r_s)
        quad = (x.pow(2).sum(dim=-1) - (proj.pow(2) * w).sum(dim=-1)) / sig2
        return (quad + p["logdet"]) / float(x.size(-1))

    def fit_task(self, task_id: int, train_h: torch.Tensor, calib_h: torch.Tensor):
        X = train_h.double()
        N, d = X.shape
        mu = X.mean(dim=0)
        Xc = X - mu.unsqueeze(0)
        _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
        eigs = (S ** 2) / max(N - 1, 1)
        top_eigs = eigs[: self.r_s]
        # Residual isotropic variance floor (shrinkage floor prevents singular collapse)
        rem_var = float(eigs[self.r_s :].mean().item()) if eigs.numel() > self.r_s else 1e-3
        sig2 = max(rem_var, 0.05 * float(eigs.mean().item()), 1e-4)
        lam = torch.clamp(top_eigs - sig2, min=0.0)
        woodbury_w = (lam / (lam + sig2)).float()
        logdet = float(torch.log(lam + sig2).sum().item() + (d - self.r_s) * math.log(sig2))
        self.params[task_id] = {
            "mu": mu.float(),
            "U": Vt[: self.r_s].float(),
            "woodbury_w": woodbury_w,
            "sig2": float(sig2),
            "logdet": logdet,
        }
        c_scores = self._neg_log_density(calib_h, self.params[task_id])
        self.calib_nll[task_id] = torch.sort(c_scores).values

    def nll_all(self, h: torch.Tensor, task_list: List[int]) -> torch.Tensor:
        return torch.stack([self._neg_log_density(h, self.params[t]) for t in task_list], dim=1)

    def predict(self, h: torch.Tensor, task_list: List[int]) -> torch.Tensor:
        idx = self.nll_all(h, task_list).argmin(dim=1)
        return torch.tensor(task_list, dtype=torch.long)[idx]

    def predict_with_conformal_gate(self, h: torch.Tensor, task_list: List[int], q: float) -> Tuple[torch.Tensor, torch.Tensor]:
        nlls = self.nll_all(h, task_list)
        best_val, best_col = nlls.min(dim=1)
        t_prop = torch.tensor(task_list, dtype=torch.long)[best_col]
        taus = {}
        for t in task_list:
            cs = self.calib_nll[t]
            n_c = cs.numel()
            k_idx = max(0, min(n_c - 1, int(math.ceil((1.0 - q) * (n_c + 1))) - 1))
            taus[t] = float(cs[k_idx].item())
        tau_vec = torch.tensor([taus[int(t)] for t in t_prop.tolist()], dtype=torch.float32)
        activated = best_val <= tau_vec
        routed = torch.where(activated, t_prop, torch.full_like(t_prop, -1))
        return routed, activated

    def state_params(self, n_tasks: int, d: int) -> int:
        # mu(d) + U(r_s*d) + woodbury_w(r_s) + sig2 + logdet + tau
        return n_tasks * (d + self.r_s * d + self.r_s + 3)


class PooledMahalanobisRouter:
    """Standard rehearsal-free Pooled Shrunk-Covariance Mahalanobis router (O(d^2) reference)."""

    def __init__(self, d: int, shrink: float = 0.1):
        self.d = d
        self.shrink = shrink
        self.means: Dict[int, torch.Tensor] = {}
        self.scatter = torch.zeros((d, d), dtype=torch.float64)
        self.n_total = 0

    def fit_task(self, task_id: int, train_h: torch.Tensor):
        X = train_h.double()
        mu = X.mean(dim=0)
        self.means[task_id] = mu
        Xc = X - mu.unsqueeze(0)
        self.scatter += Xc.t() @ Xc
        self.n_total += X.size(0)

    def predict(self, h: torch.Tensor, task_list: List[int]) -> torch.Tensor:
        cov = self.scatter / max(self.n_total - len(task_list), 1)
        tr_avg = torch.trace(cov) / self.d
        cov_reg = (1.0 - self.shrink) * cov + self.shrink * tr_avg * torch.eye(self.d, dtype=torch.float64)
        prec = torch.linalg.inv(cov_reg).float()
        X = h.float()
        dists = []
        for t in task_list:
            diff = X - self.means[t].float().unsqueeze(0)
            dists.append(((diff @ prec) * diff).sum(dim=-1))
        idx = torch.stack(dists, dim=1).argmin(dim=1)
        return torch.tensor(task_list, dtype=torch.long)[idx]

    def state_params(self, n_tasks: int) -> int:
        return n_tasks * self.d + self.d * self.d


# ==============================================================================
# 4. Open-Ended Generative Dataset Loader + Explicit Span EOS Masking
# ==============================================================================
def encode_generative_split(
    pairs: List[Tuple[str, str]],
    tok,
    max_prompt_len: int = 192,
    max_target_len: int = 64,
) -> dict:
    """Explicit span label masking: [-100]*prompt_len + target_ids + [eos_id] + [-100]*pad_len!
    NEVER uses labels[labels == pad_token_id] = -100 (which would silently kill EOS!)."""
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    max_total = max_prompt_len + max_target_len + 1
    N = len(pairs)

    input_ids = torch.full((N, max_total), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((N, max_total), dtype=torch.long)
    prompt_mask = torch.zeros((N, max_total), dtype=torch.bool)
    labels = torch.full((N, max_total), -100, dtype=torch.long)
    prompts_str, golds_str, target_lens = [], [], []

    for i, (inp_raw, tgt_raw) in enumerate(pairs):
        p_str = f"Input: {clean_single_line(inp_raw)}\nOutput:"
        t_str = " " + clean_single_line(tgt_raw)
        p_ids = tok.encode(p_str, add_special_tokens=False)
        if len(p_ids) > max_prompt_len:
            # Keep tail of prompt if truncated so question/Output: stays intact!
            p_ids = p_ids[: max_prompt_len - 12] + tok.encode("\nOutput:", add_special_tokens=False)
            p_ids = p_ids[:max_prompt_len]
        t_ids = tok.encode(t_str, add_special_tokens=False)[:max_target_len]
        if len(t_ids) == 0:
            t_ids = tok.encode(" none", add_special_tokens=False)[:1]
        target_lens.append(len(t_ids) + 1)

        seq = p_ids + t_ids + [eos_id]
        L = len(seq)
        P = len(p_ids)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
        prompt_mask[i, :P] = True
        labels[i, P:L] = torch.tensor(t_ids + [eos_id], dtype=torch.long)
        prompts_str.append(tok.decode(p_ids, skip_special_tokens=False))
        golds_str.append(clean_single_line(tgt_raw))

    # Mandatory Unit Test #2A: EXACT 1 unmasked EOS per example, 0 unmasked prompt tokens!
    for i in range(N):
        unmasked = labels[i][labels[i] != -100]
        assert unmasked.numel() >= 2 and int(unmasked[-1].item()) == eos_id, f"EOS missing at sample {i}"
        assert int((unmasked == eos_id).sum().item()) == 1, f"Multiple EOS in sample {i}"
        assert (labels[i][prompt_mask[i]] == -100).all(), f"Prompt token unmasked at sample {i}"

    return {
        "input_ids": input_ids,
        "attn_mask": attn_mask,
        "prompt_mask": prompt_mask,
        "labels": labels,
        "prompts": prompts_str,
        "golds": golds_str,
        "p95_target_toks": int(np.percentile(target_lens, 95)),
    }


def load_bench2_generative_datasets(tok, n_train: int = 1000, n_calib: int = 200, n_test: int = 200, seed: int = 42):
    from datasets import load_dataset

    rng = random.Random(seed)
    total_need = n_train + n_calib + n_test

    def split_pairs(items: List[Tuple[str, str]], s: int):
        r = random.Random(s)
        items = list(items)
        r.shuffle(items)
        assert len(items) >= total_need, f"Need {total_need}, got {len(items)}"
        return items[:n_train], items[n_train : n_train + n_calib], items[n_train + n_calib : total_need]

    print("[Bench2 Data] Loading 5 open-ended generative tasks...", flush=True)
    # T0: SciQ (STRICTLY question-only, NO support paragraph, NO distractors!)
    sciq = load_dataset("allenai/sciq", split="train")
    t0_all = [(r["question"], r["correct_answer"]) for r in sciq if r["question"] and r["correct_answer"]]
    t0_tr, t0_ca, t0_te = split_pairs(t0_all, seed + 1)

    # T1: SQuAD v1.1 (context capped at 130 words + question -> exact answer span)
    squad = load_dataset("rajpurkar/squad", split="train")
    t1_all = []
    for r in squad:
        ans = r["answers"]["text"][0] if r["answers"]["text"] else ""
        if ans and len(r["context"].split()) <= 150:
            t1_all.append((f"{r['context']} {r['question']}", ans))
        if len(t1_all) >= 4000:
            break
    t1_tr, t1_ca, t1_te = split_pairs(t1_all, seed + 2)

    # T2: DialogSum (dialogue -> concise summary)
    dsum = load_dataset("knkarthick/dialogsum", split="train")
    t2_all = [(r["dialogue"], r["summary"]) for r in dsum if len(r["dialogue"].split()) <= 140 and r["summary"]]
    t2_tr, t2_ca, t2_te = split_pairs(t2_all, seed + 3)

    # T3: SQL-Gen (b-mc2/sql-create-context)
    sql = load_dataset("b-mc2/sql-create-context", split="train")
    t3_all = [(f"{r['context']} {r['question']}", r["answer"]) for r in sql if r["context"] and r["answer"]][:5000]
    t3_tr, t3_ca, t3_te = split_pairs(t3_all, seed + 4)

    # T4: OPUS-100 De->En Translation
    opus = load_dataset("Helsinki-NLP/opus-100", "de-en", split="train")
    t4_all = []
    for r in opus:
        de = r["translation"]["de"].strip()
        en = r["translation"]["en"].strip()
        if 6 <= len(de.split()) <= 35 and 6 <= len(en.split()) <= 40:
            t4_all.append((de, en))
        if len(t4_all) >= 5000:
            break
    t4_tr, t4_ca, t4_te = split_pairs(t4_all, seed + 5)

    specs = [
        ("T0: SciQ (QA)", t0_tr, t0_ca, t0_te),
        ("T1: SQuAD (RC)", t1_tr, t1_ca, t1_te),
        ("T2: DialogSum (Sum)", t2_tr, t2_ca, t2_te),
        ("T3: SQL-Gen (Code)", t3_tr, t3_ca, t3_te),
        ("T4: De->En (MT)", t4_tr, t4_ca, t4_te),
    ]
    tasks = []
    for name, tr, ca, te in specs:
        enc_tr = encode_generative_split(tr, tok)
        enc_ca = encode_generative_split(ca, tok)
        enc_te = encode_generative_split(te, tok)
        print(f"  [Task] {name:20s} | p95 target toks={enc_te['p95_target_toks']} (EOS unit test PASS)", flush=True)
        tasks.append({"name": name, "train": enc_tr, "calib": enc_ca, "test": enc_te})

    # Held-out WikiText-2 (200 passages) for Blind H3
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_texts = [clean_single_line(r["text"]) for r in wt if len(r["text"].split()) >= 25][:200]

    # 500 Stratified MMLU (5 Science + 5 Non-Science, 50 each) for Blind H3 (Standard + Matched-Wrapper!)
    print("[Bench2 Data] Loading 500 Stratified MMLU (5 Science + 5 Non-Science)...", flush=True)
    sci_subs = ["high_school_biology", "high_school_chemistry", "high_school_physics", "astronomy", "conceptual_physics"]
    non_subs = ["world_religions", "high_school_european_history", "professional_law", "high_school_macroeconomics", "philosophy"]
    mmlu_items = []
    for grp, subs in [("science", sci_subs), ("non_science", non_subs)]:
        for sub in subs:
            ds = load_dataset("cais/mmlu", sub, split="test")
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for idx in idxs[:50]:
                r = ds[idx]
                q_str = clean_single_line(r["question"])
                ch = [clean_single_line(c) for c in r["choices"]]
                std_prompt = f"Question: {q_str}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
                wrap_prompt = f"Input: {q_str} A. {ch[0]} B. {ch[1]} C. {ch[2]} D. {ch[3]}\nOutput:"
                mmlu_items.append({
                    "group": grp,
                    "subject": sub,
                    "std_prompt": std_prompt,
                    "wrap_prompt": wrap_prompt,
                    "answer": int(r["answer"]),  # 0..3
                })
    print(f"  [MMLU] Loaded {len(mmlu_items)} questions (250 Science + 250 Non-Science)", flush=True)
    return tasks, wt_texts, mmlu_items


@torch.no_grad()
def extract_h19_cache(base_model, enc: dict, device: torch.device, start_layer: int = 20, bs: int = 16) -> dict:
    """Runs frozen layers 0..19 ONCE to cache h19_seq (CPU) and prompt-only mean-pooled h19_prompt (FP32)."""
    base_model.eval()
    N, L = enc["input_ids"].shape
    d = base_model.config.hidden_size
    dtype = base_model.dtype
    h19_seq = torch.empty((N, L, d), dtype=dtype, device="cpu")
    h19_prompt = torch.empty((N, d), dtype=torch.float32, device="cpu")
    for i in range(0, N, bs):
        j = min(i + bs, N)
        ids = enc["input_ids"][i:j].to(device)
        am = enc["attn_mask"][i:j].to(device)
        pm = enc["prompt_mask"][i:j].to(device)
        out = base_model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
        h19 = out.hidden_states[start_layer]  # output of layer 19 == input to layer 20!
        h19_seq[i:j] = h19.cpu()
        pm_f = pm.unsqueeze(-1).float()
        h19_prompt[i:j] = ((h19.float() * pm_f).sum(dim=1) / pm_f.sum(dim=1).clamp(min=1.0)).cpu()
    return {"h19_seq": h19_seq, "h19_prompt": h19_prompt}


@torch.no_grad()
def extract_h19_from_strings(base_model, tok, strings: List[str], device: torch.device, max_len: int = 192, start_layer: int = 20, bs: int = 16) -> torch.Tensor:
    """Extracts frozen Layer-19 mean-pooled prompt features for OOD strings (WikiText-2 / MMLU)."""
    base_model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "right"
    feats = []
    for i in range(0, len(strings), bs):
        batch_s = strings[i : i + bs]
        enc = tok(batch_s, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out = base_model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True, use_cache=False)
        h19 = out.hidden_states[start_layer].float()
        am_f = enc["attention_mask"].unsqueeze(-1).float()
        feats.append(((h19 * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)).cpu())
    tok.padding_side = prev_side
    return torch.cat(feats, dim=0)


# ==============================================================================
# 5. Training & True Left-Padded Batched model.generate() Engine
# ==============================================================================
def train_generative_task(
    model: Top8Qwen15BContinual,
    enc_tr: dict,
    cache_tr: dict,
    task_id: int,
    seen_tasks: List[int],
    lr: float,
    lambda_orth: float,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed + task_id * 41)
    model.set_active_task_grad(task_id)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    N = enc_tr["input_ids"].size(0)
    total_steps = epochs * ((N + batch_size - 1) // batch_size)
    warmup = max(1, int(0.1 * total_steps))

    def lr_fn(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    use_scaler = (device.type == "cuda" and model.base_model.dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    seen_prev = [x for x in seen_tasks if x != task_id]

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps = 0
    orth_vals = []

    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed + task_id * 100 + ep)
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, batch_size):
            ix = perm[i : i + batch_size]
            h19 = cache_tr["h19_seq"][ix].to(device)
            am = enc_tr["attn_mask"][ix].to(device)
            lbl = enc_tr["labels"][ix].to(device)

            opt.zero_grad(set_to_none=True)
            h_norm = model.forward_h_from_h19(h19, am, active_task=task_id, seen_tasks=seen_tasks)
            # Compute causal LM CE strictly on unmasked target+EOS tokens (shifted by 1, low VRAM!)
            shift_lbl = lbl[:, 1:]
            valid = shift_lbl != -100
            b_idx, p_idx = valid.nonzero(as_tuple=True)
            h_sel = h_norm[b_idx, p_idx]
            y_sel = shift_lbl[b_idx, p_idx]
            # Chunk lm_head projection if needed to keep peak VRAM < 8 GB on T4
            if h_sel.size(0) <= 512:
                loss = F.cross_entropy(model.base_model.lm_head(h_sel).float(), y_sel)
            else:
                losses = []
                for s in range(0, h_sel.size(0), 512):
                    e = min(s + 512, h_sel.size(0))
                    losses.append(F.cross_entropy(model.base_model.lm_head(h_sel[s:e]).float(), y_sel[s:e], reduction="sum"))
                loss = sum(losses) / float(h_sel.size(0))

            if model.method == "O-LoRA" and seen_prev:
                op = model.olora_penalty(seen_prev, task_id)
                orth_vals.append(float(op.item()))
                loss = loss + lambda_orth * op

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
    ms = (time.perf_counter() - t0) * 1000.0 / max(steps, 1)
    return {"train_ms_per_step": round(ms, 2), "mean_orth_loss": round(float(np.mean(orth_vals)), 4) if orth_vals else 0.0}


@torch.no_grad()
def generate_predictions_batched(
    model: Top8Qwen15BContinual,
    tok,
    prompts: List[str],
    active_task: Optional[int],
    seen_tasks: List[int],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 64,
) -> List[str]:
    """TRUE autoregressive left-padded batched model.generate() with Matrix-Free inference active!"""
    model.eval()
    model.active_task = active_task
    model.seen_tasks = seen_tasks
    prev_side = tok.padding_side
    tok.padding_side = "left"
    preds = []
    for i in range(0, len(prompts), batch_size):
        b_prompts = prompts[i : i + batch_size]
        enc = tok(b_prompts, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
        in_len = enc["input_ids"].size(1)
        out_ids = model.base_model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_only = out_ids[:, in_len:]
        for seq in gen_only:
            txt = tok.decode(seq, skip_special_tokens=True)
            preds.append(postprocess_generated(txt))
    tok.padding_side = prev_side
    return preds


@torch.no_grad()
def evaluate_routed_generation(
    model: Top8Qwen15BContinual,
    tok,
    task_enc: dict,
    task_id: int,
    routed_tids: torch.Tensor,
    seen_tasks: List[int],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    """Groups test samples by routed task_id (including -1 = Base LLM!) and runs batched generate()."""
    prompts = task_enc["prompts"]
    golds = task_enc["golds"]
    N = len(prompts)
    preds = [""] * N
    for tid_val in torch.unique(routed_tids).tolist():
        idxs = (routed_tids == tid_val).nonzero(as_tuple=True)[0].tolist()
        sub_prompts = [prompts[k] for k in idxs]
        act = None if tid_val < 0 else int(tid_val)
        sub_preds = generate_predictions_batched(model, tok, sub_prompts, act, seen_tasks, device, batch_size=batch_size, max_new_tokens=64)
        for k, p in zip(idxs, sub_preds):
            preds[k] = p
    sc = score_task_predictions(task_id, preds, golds)
    sc["routing_acc"] = round(float((routed_tids == task_id).float().mean().item()) * 100, 2)
    sc["base_reject_pct"] = round(float((routed_tids < 0).float().mean().item()) * 100, 2)
    return sc


@torch.no_grad()
def compute_wikitext_nll_per_sample(
    model: Top8Qwen15BContinual,
    tok,
    texts: List[str],
    active_task: Optional[int],
    seen_tasks: List[int],
    device: torch.device,
    bs: int = 16,
) -> torch.Tensor:
    """Computes exact FP32 per-passage causal LM NLL on held-out WikiText-2 passages."""
    model.eval()
    model.active_task = active_task
    model.seen_tasks = seen_tasks
    prev_side = tok.padding_side
    tok.padding_side = "right"
    out_nlls = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        ids, am = enc["input_ids"], enc["attention_mask"]
        h = model.base_model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        valid = am[:, 1:].bool()
        b_idx, p_idx = valid.nonzero(as_tuple=True)
        h_sel = h[b_idx, p_idx]
        y_sel = ids[b_idx, p_idx + 1]
        M = h_sel.size(0)
        nll_tok = torch.empty((M,), device=device, dtype=torch.float32)
        for s in range(0, M, 512):
            e = min(s + 512, M)
            nll_tok[s:e] = F.cross_entropy(model.base_model.lm_head(h_sel[s:e]).float(), y_sel[s:e], reduction="none")
        B = ids.size(0)
        sum_n = torch.zeros(B, device=device, dtype=torch.float32)
        cnt_n = torch.zeros(B, device=device, dtype=torch.float32)
        sum_n.index_add_(0, b_idx, nll_tok)
        cnt_n.index_add_(0, b_idx, torch.ones_like(nll_tok))
        out_nlls.append((sum_n / cnt_n.clamp(min=1.0)).cpu())
    tok.padding_side = prev_side
    return torch.cat(out_nlls, dim=0)


@torch.no_grad()
def compute_mmlu_preds_per_sample(
    model: Top8Qwen15BContinual,
    tok,
    prompts: List[str],
    choice_ids_t: torch.Tensor,
    active_task: Optional[int],
    seen_tasks: List[int],
    device: torch.device,
    bs: int = 32,
) -> torch.Tensor:
    """Single-forward-pass 4-choice log-likelihood (' A',' B',' C',' D') on 500 stratified MMLU questions."""
    model.eval()
    model.active_task = active_task
    model.seen_tasks = seen_tasks
    prev_side = tok.padding_side
    tok.padding_side = "right"
    preds = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i : i + bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
        ids, am = enc["input_ids"], enc["attention_mask"]
        last_pos = am.sum(dim=1) - 1
        h = model.base_model.model(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        h_last = h[torch.arange(ids.size(0), device=device), last_pos]
        l4 = F.linear(h_last, model.base_model.lm_head.weight[choice_ids_t]).float()
        preds.append(l4.argmax(dim=1).cpu())
    tok.padding_side = prev_side
    return torch.cat(preds, dim=0)


# ==============================================================================
# 6. 3-Stage WebSocket-Safe Execution (Stage 1 -> Stage 2 -> Stage 3)
# ==============================================================================
TASK_ORDERS = [
    [0, 1, 2, 3, 4],
    [4, 2, 0, 3, 1],
    [2, 4, 1, 0, 3],
]


def tune_on_t0_calib(base_model, tok, method: str, k_per_task: int, t0_data: dict, t0_cache_tr: dict, device: torch.device) -> dict:
    """Per-family (lr, alpha) tuning strictly on T0's 200-sample internal train-calib split (ZERO test leakage!)."""
    if method in ("SFM-PEFT", "Spatial-RandMask"):
        cands = [(3e-3, 10.0), (1e-2, 10.0), (2e-2, 20.0)]
    elif method == "FourierFT-Seq":
        cands = [(1e-3, 5.0), (3e-3, 5.0), (1e-2, 10.0)]
    else:  # Seq-LoRA, O-LoRA, LoRA-Bank
        cands = [(3e-4, 8.0), (1e-3, 16.0), (3e-3, 16.0)]

    best_lr, best_alpha, best_f1 = cands[1][0], cands[1][1], -1.0
    for lr, alpha in cands:
        mdl = Top8Qwen15BContinual(base_model, method, 5, k_per_task, alpha, seed=42)
        train_generative_task(mdl, t0_data["train"], t0_cache_tr, 0, [0], lr, 0.0, epochs=2, batch_size=32, seed=42, device=device)
        preds = generate_predictions_batched(mdl, tok, t0_data["calib"]["prompts"], 0, [0], device, batch_size=32, max_new_tokens=32)
        f1 = score_task_predictions(0, preds, t0_data["calib"]["golds"])["primary"]
        mdl.restore_base()
        if f1 > best_f1:
            best_f1, best_lr, best_alpha = f1, lr, alpha
    print(f"  [T0-Calib Tune] {method:18s} -> lr={best_lr}, alpha={best_alpha} (T0 calib F1={best_f1:.2f}%)", flush=True)
    return {"lr": best_lr, "alpha": best_alpha, "t0_calib_f1": round(best_f1, 2)}


def stage1_setup_and_seq_baselines() -> dict:
    out_dir = Path("/content/sfm_paper_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    major_cc = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    dtype = torch.bfloat16 if (device.type == "cuda" and major_cc >= 8) else (torch.float16 if device.type == "cuda" else torch.float32)
    print(f"=== Benchmark 2: Open-Ended Generative CL on Qwen2.5-1.5B ({gpu_name}, dtype={dtype}) ===", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False

    d_model = base_model.config.hidden_size  # 1536
    k_primary = 2 * d_model  # 3072 -> exact 1.000x Rank-1 LoRA = 245,760 params across 16 matrices x 5 tasks!
    expected_adapter_params = 16 * 5 * k_primary

    tasks, wt_texts, mmlu_items = load_bench2_generative_datasets(tok, n_train=1000, n_calib=200, n_test=200, seed=42)

    print("[Cache] Precomputing frozen Layer-19 caches (once for all runs)...", flush=True)
    t0 = time.perf_counter()
    caches_tr = [extract_h19_cache(base_model, tk["train"], device) for tk in tasks]
    caches_ca = [extract_h19_cache(base_model, tk["calib"], device) for tk in tasks]
    caches_te = [extract_h19_cache(base_model, tk["test"], device) for tk in tasks]
    print(f"  [Cache] Done in {time.perf_counter() - t0:.1f}s!", flush=True)

    # Mandatory Unit Tests #2B (Layer-19 cache exact equivalence) & #2C (wd=0.1 zero drift)
    print("=== Running Pre-Flight Unit Tests (#2B Layer-19 Cache & #2C Zero Drift) ===", flush=True)
    ids8 = tasks[0]["test"]["input_ids"][:8].to(device)
    am8 = tasks[0]["test"]["attn_mask"][:8].to(device)
    h19_8 = caches_te[0]["h19_seq"][:8].to(device)
    w0 = Top8Qwen15BContinual(base_model, "Zero-Shot", 5, k_primary, 1.0, 42)
    with torch.no_grad():
        out_f = base_model.model(input_ids=ids8, attention_mask=am8, output_hidden_states=True, use_cache=False)
        h_exact = w0.forward_h_from_h19(out_f.hidden_states[20], am8, None, [])
        h_cached = w0.forward_h_from_h19(h19_8, am8, None, [])
        v = am8.bool()
        diff_ex = float((out_f.last_hidden_state[v] - h_exact[v]).abs().max().item())
        cos_cb = float(F.cosine_similarity(out_f.last_hidden_state[v].float(), h_cached[v].float(), dim=-1).min().item())
    w0.restore_base()
    print(f"  [Unit Test #2B] Same-batch exact diff={diff_ex:.6f}, Cross-batch min cos={cos_cb:.6f}", flush=True)
    assert diff_ex < 1e-3 and cos_cb > 0.9995

    w_sfm = Top8Qwen15BContinual(base_model, "SFM-PEFT", 5, k_primary, 10.0, 42)
    assert w_sfm.exact_adapter_param_count() == expected_adapter_params
    with torch.no_grad():
        for ad in w_sfm.adapters:
            ad.coeffs[0].normal_(0.0, 0.01)
    b_w = [ad.coeffs[0].detach().clone() for ad in w_sfm.adapters]
    with torch.no_grad():
        b_h = w_sfm.forward_h_from_h19(h19_8, am8, 0, [0]).clone()
    w_sfm.set_active_task_grad(1)
    opt_u = torch.optim.AdamW(w_sfm.trainable_parameters(), lr=1e-2, weight_decay=0.1)
    for _ in range(3):
        opt_u.zero_grad()
        w_sfm.forward_h_from_h19(h19_8, am8, 1, [0, 1])[:, -1, :10].pow(2).mean().backward()
        opt_u.step()
    w_drift = max(float((ad.coeffs[0].detach() - b).abs().max().item()) for ad, b in zip(w_sfm.adapters, b_w))
    with torch.no_grad():
        h_drift = float((w_sfm.forward_h_from_h19(h19_8, am8, 0, [0, 1]) - b_h).abs().max().item())
    w_sfm.restore_base()
    print(f"  [Unit Test #2C] SFM-PEFT wd=0.1 drift: w={w_drift:.1e}, h={h_drift:.1e}", flush=True)
    assert w_drift == 0.0 and h_drift == 0.0

    unit_tests = {
        "eos_span_masking_exact_1_eos": True,
        "layer19_same_batch_max_diff": round(diff_ex, 6),
        "layer19_cross_batch_min_cos": round(cos_cb, 6),
        "sfm_wd01_max_w_drift": w_drift,
        "sfm_wd01_max_h_drift": h_drift,
        "iso_adapter_params_asserted": expected_adapter_params,
    }

    # Zero-Shot Baseline
    print("\n=== Evaluating Zero-Shot Qwen2.5-1.5B ===", flush=True)
    zs_m = Top8Qwen15BContinual(base_model, "Zero-Shot", 5, k_primary, 1.0, 42)
    zs_scores = []
    for i in range(5):
        pr = generate_predictions_batched(zs_m, tok, tasks[i]["test"]["prompts"], None, [], device, batch_size=32, max_new_tokens=64)
        sc = score_task_predictions(i, pr, tasks[i]["test"]["golds"])
        zs_scores.append(sc)
    zs_m.restore_base()
    zs_mean = round(float(np.mean([s["primary"] for s in zs_scores])), 2)
    print(f"  [Zero-Shot] Mean={zs_mean:.2f} | per_task={[s['primary'] for s in zs_scores]}", flush=True)

    # Per-Family Tuning Strictly on T0 Internal Train-Calib Split
    print("\n=== Per-Family (lr, alpha) Tuning on T0 Train-Calib Split ===", flush=True)
    tuned = {}
    for fam in ("Seq-LoRA", "O-LoRA", "FourierFT-Seq", "LoRA-Bank", "Spatial-RandMask", "SFM-PEFT"):
        tuned[fam] = tune_on_t0_calib(base_model, tok, fam, k_primary, tasks[0], caches_tr[0], device)

    # Run Sequential Baselines across ALL 3 Task Orders (Seq-LoRA, O-LoRA, FourierFT-Seq)
    print("\n=== Running Sequential Baselines across 3 Task Orders ===", flush=True)
    seq_results = {}
    h3_seq_records = {}
    choice_ids_t = torch.tensor([tok.encode(" " + c, add_special_tokens=False)[0] for c in ("A", "B", "C", "D")], device=device, dtype=torch.long)
    mmlu_std_prompts = [m["std_prompt"] for m in mmlu_items]
    mmlu_answers = torch.tensor([m["answer"] for m in mmlu_items], dtype=torch.long)

    # Frozen Base MMLU & WikiText-2 Reference
    base_w = Top8Qwen15BContinual(base_model, "Zero-Shot", 5, k_primary, 1.0, 42)
    base_wt_nlls = compute_wikitext_nll_per_sample(base_w, tok, wt_texts, None, [], device)
    base_mmlu_preds = compute_mmlu_preds_per_sample(base_w, tok, mmlu_std_prompts, choice_ids_t, None, [], device)
    base_w.restore_base()
    h3_seq_records["Frozen-Base-Qwen2.5-1.5B"] = {
        "wikitext_nll": round(float(base_wt_nlls.mean().item()), 4),
        "wikitext_ppl": round(math.exp(float(base_wt_nlls.mean().item())), 2),
        "mmlu_std_acc": round(float((base_mmlu_preds == mmlu_answers).float().mean().item()) * 100, 2),
        "ood_false_act_pct": 0.0,
    }
    print(f"  [Base H3 Ref] WikiText-2 PPL={h3_seq_records['Frozen-Base-Qwen2.5-1.5B']['wikitext_ppl']:.2f} | MMLU-500={h3_seq_records['Frozen-Base-Qwen2.5-1.5B']['mmlu_std_acc']:.2f}%", flush=True)

    param_ledger = {}
    for m_name in ("Seq-LoRA", "O-LoRA", "FourierFT-Seq"):
        cfg = tuned[m_name]
        order_runs = []
        for o_idx, order in enumerate(TASK_ORDERS):
            sd = 42 + o_idx * 100
            mdl = Top8Qwen15BContinual(base_model, m_name, 5, k_primary, cfg["alpha"], sd)
            assert mdl.exact_adapter_param_count() == expected_adapter_params
            param_ledger[m_name] = {"adapter_params": mdl.exact_adapter_param_count(), "router_params": 0, "total_persistent_params": mdl.exact_adapter_param_count()}
            seen = []
            peak_scores = {}
            ms_list, orth_list = [], []
            for t in order:
                seen.append(t)
                tr_info = train_generative_task(mdl, tasks[t]["train"], caches_tr[t], t, seen, cfg["lr"], 0.5, epochs=2, batch_size=32, seed=sd, device=device)
                ms_list.append(tr_info["train_ms_per_step"])
                if tr_info["mean_orth_loss"] > 0:
                    orth_list.append(tr_info["mean_orth_loss"])
                pr_cur = generate_predictions_batched(mdl, tok, tasks[t]["test"]["prompts"], t, seen, device, batch_size=32, max_new_tokens=64)
                peak_scores[t] = score_task_predictions(t, pr_cur, tasks[t]["test"]["golds"])["primary"]

            # Final evaluation on all 5 tasks after order finishes
            final_details = {}
            for i in range(5):
                pr_i = generate_predictions_batched(mdl, tok, tasks[i]["test"]["prompts"], order[-1], seen, device, batch_size=32, max_new_tokens=64)
                final_details[i] = score_task_predictions(i, pr_i, tasks[i]["test"]["golds"])
            final_vec = [final_details[i]["primary"] for i in range(5)]
            peak_vec = [peak_scores[i] for i in range(5)]
            acc = round(float(np.mean(final_vec)), 2)
            plast = round(float(np.mean(peak_vec)), 2)
            # BWT over first 4 tasks in this order
            bwt = round(float(np.mean([final_details[t]["primary"] - peak_scores[t] for t in order[:-1]])), 2)
            rec = {
                "order_idx": o_idx,
                "order": order,
                "ACC": acc,
                "Plasticity": plast,
                "BWT": bwt,
                "final_per_task": final_vec,
                "peak_per_task": peak_vec,
                "final_task_details": {str(i): final_details[i] for i in range(5)},
                "train_ms_per_step": round(float(np.mean(ms_list)), 2),
                "mean_orth_loss": round(float(np.mean(orth_list)), 4) if orth_list else 0.0,
            }
            order_runs.append(rec)
            print(f"  [{m_name:14s} O{o_idx+1}] Final={acc:5.2f} | Plast={plast:5.2f} | BWT={bwt:+6.2f} | per_task={final_vec}", flush=True)

            # Blind H3 on Order 1
            if o_idx == 0:
                wt_n = compute_wikitext_nll_per_sample(mdl, tok, wt_texts, order[-1], seen, device)
                mm_p = compute_mmlu_preds_per_sample(mdl, tok, mmlu_std_prompts, choice_ids_t, order[-1], seen, device)
                h3_seq_records[m_name] = {
                    "wikitext_nll": round(float(wt_n.mean().item()), 4),
                    "wikitext_ppl": round(math.exp(float(wt_n.mean().item())), 2),
                    "mmlu_std_acc": round(float((mm_p == mmlu_answers).float().mean().item()) * 100, 2),
                    "ood_false_act_pct": 100.0,
                }
            mdl.restore_base()
        seq_results[m_name] = order_runs

    print("\n[BENCH2 STAGE 1 COMPLETE]", flush=True)
    return {
        "out_dir": out_dir, "device": device, "gpu_name": gpu_name, "dtype": dtype,
        "model_id": model_id, "tok": tok, "base_model": base_model, "d_model": d_model,
        "k_primary": k_primary, "expected_adapter_params": expected_adapter_params,
        "tasks": tasks, "wt_texts": wt_texts, "mmlu_items": mmlu_items,
        "caches_tr": caches_tr, "caches_ca": caches_ca, "caches_te": caches_te,
        "unit_tests": unit_tests, "zs_scores": zs_scores, "zs_mean": zs_mean,
        "tuned": tuned, "seq_results": seq_results, "h3_records": h3_seq_records,
        "param_ledger": param_ledger, "choice_ids_t": choice_ids_t, "base_wt_nlls": base_wt_nlls,
        "base_mmlu_preds": base_mmlu_preds, "mmlu_answers": mmlu_answers,
    }


def stage2_disjoint_and_routed_generation(S: dict) -> dict:
    device, base_model, tok, d_model = S["device"], S["base_model"], S["tok"], S["d_model"]
    k_primary, expected_adapter_params = S["k_primary"], S["expected_adapter_params"]
    tasks, caches_tr, caches_ca, caches_te = S["tasks"], S["caches_tr"], S["caches_ca"], S["caches_te"]
    tuned, param_ledger = S["tuned"], S["param_ledger"]

    print("\n=== Stage 2: Rehearsal-Free Routers + Disjoint Order-Invariant Adapters (SFM-PEFT, Spatial, LoRA-Bank) ===", flush=True)
    # Fit all 3 rehearsal-free routers on frozen Layer-19 prompt features (strictly order-invariant!)
    r_sub = RawSubspaceConformalRouter(r_s=16)
    r_ppca = PPCAMahalanobisConformalRouter(r_s=16)
    r_pool = PooledMahalanobisRouter(d_model, shrink=0.1)
    for t in range(5):
        r_sub.fit_task(t, caches_tr[t]["h19_prompt"], caches_ca[t]["h19_prompt"])
        r_ppca.fit_task(t, caches_tr[t]["h19_prompt"], caches_ca[t]["h19_prompt"])
        r_pool.fit_task(t, caches_tr[t]["h19_prompt"])

    all5 = [0, 1, 2, 3, 4]
    routed_preds = {}
    routing_summary = {}
    for r_name, r_obj in [("Raw-Subspace", r_sub), ("PPCA-Mahalanobis", r_ppca), ("Pooled-Mahalanobis", r_pool)]:
        t_q = time.perf_counter()
        p_list = [r_obj.predict(caches_te[i]["h19_prompt"], all5) for i in range(5)]
        q_ms = (time.perf_counter() - t_q) * 1000.0 / 1000.0 * 32.0
        per_t = [round(float((p_list[i] == i).float().mean().item()) * 100, 2) for i in range(5)]
        conf = [[int((p_list[i] == k).sum().item()) for k in range(5)] for i in range(5)]
        routed_preds[r_name] = p_list
        routing_summary[r_name] = {"mean_routing_acc": round(float(np.mean(per_t)), 2), "per_task": per_t, "confusion": conf, "route_ms_per_32": round(q_ms, 3)}
        print(f"  [Router] {r_name:20s} -> Mean={np.mean(per_t):5.2f}% | per_task={per_t} | {q_ms:.3f}ms/32", flush=True)

    # Order-invariant disjoint training: train 3 independent adapter seeds (matching the 3 orders!)
    disjoint_results = {
        "LoRA-Bank + Raw-Subspace": [],
        "Spatial-RandMask + Raw-Subspace": [],
        "SFM-PEFT + Raw-Subspace": [],
        "SFM-PEFT + PPCA-Mahalanobis": [],
        "SFM-PEFT + Pooled-Mahalanobis": [],
        "SFM-PEFT + Oracle-TaskID": [],
    }
    sfm_seed0_state = None

    for fam in ("LoRA-Bank", "Spatial-RandMask", "SFM-PEFT"):
        cfg = tuned[fam]
        for o_idx, order in enumerate(TASK_ORDERS):
            sd = 42 + o_idx * 100
            mdl = Top8Qwen15BContinual(base_model, fam, 5, k_primary, cfg["alpha"], sd)
            assert mdl.exact_adapter_param_count() == expected_adapter_params
            ms_list = []
            for t in range(5):
                info = train_generative_task(mdl, tasks[t]["train"], caches_tr[t], t, [t], cfg["lr"], 0.0, epochs=2, batch_size=32, seed=sd, device=device)
                ms_list.append(info["train_ms_per_step"])
            avg_ms = round(float(np.mean(ms_list)), 2)

            # Evaluate with Raw-Subspace for all 3 families
            det_sub = [evaluate_routed_generation(mdl, tok, tasks[i]["test"], i, routed_preds["Raw-Subspace"][i], all5, device) for i in range(5)]
            acc_sub = round(float(np.mean([d["primary"] for d in det_sub])), 2)
            key_sub = f"{fam} + Raw-Subspace"
            param_ledger[key_sub] = {"adapter_params": expected_adapter_params, "router_params": r_sub.state_params(5, d_model), "total_persistent_params": expected_adapter_params + r_sub.state_params(5, d_model)}
            disjoint_results[key_sub].append({
                "order_idx": o_idx, "order": order, "seed": sd, "ACC": acc_sub, "Plasticity": acc_sub, "BWT": 0.0,
                "final_per_task": [d["primary"] for d in det_sub],
                "final_task_details": {str(i): det_sub[i] for i in range(5)},
                "train_ms_per_step": avg_ms,
            })
            print(f"  [{key_sub:32s} seed={sd}] Blind-Gen={acc_sub:5.2f} | per_task={[d['primary'] for d in det_sub]} | {avg_ms:.1f}ms/st", flush=True)

            if fam == "SFM-PEFT":
                # Also evaluate PPCA-Mahalanobis, Pooled-Mahalanobis, and Oracle-TaskID on identical SFM-PEFT weights!
                for r_name, k_out, r_p in [
                    ("PPCA-Mahalanobis", "SFM-PEFT + PPCA-Mahalanobis", r_ppca.state_params(5, d_model)),
                    ("Pooled-Mahalanobis", "SFM-PEFT + Pooled-Mahalanobis", r_pool.state_params(5)),
                ]:
                    det_r = [evaluate_routed_generation(mdl, tok, tasks[i]["test"], i, routed_preds[r_name][i], all5, device) for i in range(5)]
                    acc_r = round(float(np.mean([d["primary"] for d in det_r])), 2)
                    param_ledger[k_out] = {"adapter_params": expected_adapter_params, "router_params": r_p, "total_persistent_params": expected_adapter_params + r_p}
                    disjoint_results[k_out].append({
                        "order_idx": o_idx, "order": order, "seed": sd, "ACC": acc_r, "Plasticity": acc_r, "BWT": 0.0,
                        "final_per_task": [d["primary"] for d in det_r],
                        "final_task_details": {str(i): det_r[i] for i in range(5)},
                        "train_ms_per_step": avg_ms,
                    })
                    print(f"  [{k_out:32s} seed={sd}] Blind-Gen={acc_r:5.2f}", flush=True)

                det_or = [evaluate_routed_generation(mdl, tok, tasks[i]["test"], i, torch.full((len(tasks[i]["test"]["prompts"]),), i, dtype=torch.long), all5, device) for i in range(5)]
                acc_or = round(float(np.mean([d["primary"] for d in det_or])), 2)
                param_ledger["SFM-PEFT + Oracle-TaskID"] = {"adapter_params": expected_adapter_params, "router_params": 0, "total_persistent_params": expected_adapter_params}
                disjoint_results["SFM-PEFT + Oracle-TaskID"].append({
                    "order_idx": o_idx, "order": order, "seed": sd, "ACC": acc_or, "Plasticity": acc_or, "BWT": 0.0,
                    "final_per_task": [d["primary"] for d in det_or],
                    "final_task_details": {str(i): det_or[i] for i in range(5)},
                    "train_ms_per_step": avg_ms,
                })
                print(f"  [{'SFM-PEFT + Oracle-TaskID':32s} seed={sd}] Oracle-Gen={acc_or:5.2f}", flush=True)

                if o_idx == 0:
                    # Save CPU state of trained SFM-PEFT seed=42 for Stage 3 Blind H3 OOD Pareto sweep!
                    sfm_seed0_state = [[p.detach().cpu().clone() for p in ad.coeffs] for ad in mdl.adapters]
            mdl.restore_base()

    S["r_sub"] = r_sub
    S["r_ppca"] = r_ppca
    S["routing_summary"] = routing_summary
    S["disjoint_results"] = disjoint_results
    S["sfm_seed0_state"] = sfm_seed0_state
    print("\n[BENCH2 STAGE 2 COMPLETE]", flush=True)
    return S


def stage3_blind_h3_and_save(S: dict) -> dict:
    out_dir, device, base_model, tok = S["out_dir"], S["device"], S["base_model"], S["tok"]
    k_primary, tasks, wt_texts, mmlu_items = S["k_primary"], S["tasks"], S["wt_texts"], S["mmlu_items"]
    caches_te, r_sub, r_ppca = S["caches_te"], S["r_sub"], S["r_ppca"]
    choice_ids_t, base_wt_nlls, base_mmlu_preds, mmlu_answers = S["choice_ids_t"], S["base_wt_nlls"], S["base_mmlu_preds"], S["mmlu_answers"]
    tuned = S["tuned"]

    print("\n=== Stage 3: Blind H3 Split-Conformal OOD Pareto Sweep (WikiText-2 + 500 MMLU Standard & Matched-Wrapper) ===", flush=True)
    # Restore trained SFM-PEFT seed=42 weights
    mdl = Top8Qwen15BContinual(base_model, "SFM-PEFT", 5, k_primary, tuned["SFM-PEFT"]["alpha"], 42)
    with torch.no_grad():
        for ad, saved_list in zip(mdl.adapters, S["sfm_seed0_state"]):
            for p, sv in zip(ad.coeffs, saved_list):
                p.copy_(sv.to(p.device))

    # Extract frozen h_19 features for WikiText-2, Standard MMLU, AND Matched-Wrapper MMLU!
    wt_h19 = extract_h19_from_strings(base_model, tok, wt_texts, device)
    mmlu_std_prompts = [m["std_prompt"] for m in mmlu_items]
    mmlu_wrap_prompts = [m["wrap_prompt"] for m in mmlu_items]
    mmlu_std_h19 = extract_h19_from_strings(base_model, tok, mmlu_std_prompts, device)
    mmlu_wrap_h19 = extract_h19_from_strings(base_model, tok, mmlu_wrap_prompts, device)
    sci_mask = torch.tensor([m["group"] == "science" for m in mmlu_items], dtype=torch.bool)
    non_mask = ~sci_mask

    # Precompute per-band WikiText-2 NLL & per-band MMLU predictions ONCE (so sweeping all 5 q values is instant!)
    all5 = [0, 1, 2, 3, 4]
    wt_band_nlls = torch.stack([compute_wikitext_nll_per_sample(mdl, tok, wt_texts, k, all5, device) for k in all5], dim=1)  # (200, 5)
    mmlu_std_band_preds = torch.stack([compute_mmlu_preds_per_sample(mdl, tok, mmlu_std_prompts, choice_ids_t, k, all5, device) for k in all5], dim=1)
    mmlu_wrap_band_preds = torch.stack([compute_mmlu_preds_per_sample(mdl, tok, mmlu_wrap_prompts, choice_ids_t, k, all5, device) for k in all5], dim=1)
    base_wrap_preds = compute_mmlu_preds_per_sample(mdl, tok, mmlu_wrap_prompts, choice_ids_t, None, all5, device)

    # Also precompute per-band ID test scores for SFM-PEFT seed=42 (already known for oracle vs base zero-shot!)
    zs_per_task = [s["primary"] for s in S["zs_scores"]]
    sfm_per_task = S["disjoint_results"]["SFM-PEFT + Raw-Subspace"][0]["final_per_task"]

    conformal_pareto = {}
    q_grid = [0.01, 0.02, 0.05, 0.10, 0.20]
    for g_name, r_obj in [("Raw-Subspace Conformal Gate", r_sub), ("PPCA-Mahalanobis Conformal Gate", r_ppca)]:
        rows = []
        for q in q_grid:
            # 1) WikiText-2 Blind PPL
            wt_r, wt_act = r_obj.predict_with_conformal_gate(wt_h19, all5, q)
            wt_eff = torch.where(wt_act, wt_band_nlls[torch.arange(len(wt_texts)), wt_r.clamp(min=0)], base_wt_nlls)
            wt_ppl = round(math.exp(float(wt_eff.mean().item())), 2)
            wt_fa = round(float(wt_act.float().mean().item()) * 100, 2)

            # 2) Standard MMLU-500 (Science vs Non-Science breakdown!)
            ms_r, ms_act = r_obj.predict_with_conformal_gate(mmlu_std_h19, all5, q)
            ms_pred = torch.where(ms_act, mmlu_std_band_preds[torch.arange(len(mmlu_items)), ms_r.clamp(min=0)], base_mmlu_preds)
            ms_acc = round(float((ms_pred == mmlu_answers).float().mean().item()) * 100, 2)
            ms_fa_all = round(float(ms_act.float().mean().item()) * 100, 2)
            ms_fa_sci = round(float(ms_act[sci_mask].float().mean().item()) * 100, 2)
            ms_fa_non = round(float(ms_act[non_mask].float().mean().item()) * 100, 2)

            # 3) Matched-Wrapper MMLU-500 (Disarms wrapper-shortcut attack!)
            mw_r, mw_act = r_obj.predict_with_conformal_gate(mmlu_wrap_h19, all5, q)
            mw_pred = torch.where(mw_act, mmlu_wrap_band_preds[torch.arange(len(mmlu_items)), mw_r.clamp(min=0)], base_wrap_preds)
            mw_acc = round(float((mw_pred == mmlu_answers).float().mean().item()) * 100, 2)
            mw_fa_all = round(float(mw_act.float().mean().item()) * 100, 2)
            mw_fa_sci = round(float(mw_act[sci_mask].float().mean().item()) * 100, 2)
            mw_fa_non = round(float(mw_act[non_mask].float().mean().item()) * 100, 2)

            # 4) Exact In-Distribution False-Rejection Rate on T0..T4 test sets!
            id_rej = []
            for i in range(5):
                _, id_act = r_obj.predict_with_conformal_gate(caches_te[i]["h19_prompt"], all5, q)
                id_rej.append(round(float((~id_act).float().mean().item()) * 100, 2))

            row = {
                "q": q,
                "wikitext_blind_ppl": wt_ppl,
                "wikitext_false_act_pct": wt_fa,
                "mmlu_std_blind_acc": ms_acc,
                "mmlu_std_false_act_all_pct": ms_fa_all,
                "mmlu_std_false_act_sci_pct": ms_fa_sci,
                "mmlu_std_false_act_nonsci_pct": ms_fa_non,
                "mmlu_wrap_blind_acc": mw_acc,
                "mmlu_wrap_base_acc": round(float((base_wrap_preds == mmlu_answers).float().mean().item()) * 100, 2),
                "mmlu_wrap_false_act_all_pct": mw_fa_all,
                "mmlu_wrap_false_act_sci_pct": mw_fa_sci,
                "mmlu_wrap_false_act_nonsci_pct": mw_fa_non,
                "indist_false_reject_per_task_pct": id_rej,
                "indist_false_reject_mean_pct": round(float(np.mean(id_rej)), 2),
            }
            rows.append(row)
            print(f"  [{g_name:30s} q={q:.2f}] WT-PPL={wt_ppl:6.2f} (FA={wt_fa:4.1f}%) | MMLU-Std={ms_acc:5.2f}% (SciFA={ms_fa_sci:4.1f}%, NonFA={ms_fa_non:4.1f}%) | MMLU-Wrap={mw_acc:5.2f}% (FA={mw_fa_all:4.1f}%) | ID-Rej={np.mean(id_rej):4.1f}%", flush=True)
        conformal_pareto[g_name] = rows
    mdl.restore_base()

    # Aggregate ALL methods (ddof=1 unbiased sample std + paired two-sided t-tests vs SFM-PEFT + Raw-Subspace)
    all_methods = {
        "Zero-Shot Qwen2.5-1.5B": [{"order_idx": i, "ACC": S["zs_mean"], "Plasticity": S["zs_mean"], "BWT": 0.0, "final_per_task": zs_per_task} for i in range(3)],
        **S["seq_results"],
        **S["disjoint_results"],
    }
    agg = {}
    for m, runs in all_methods.items():
        accs = [r["ACC"] for r in runs]
        plasts = [r["Plasticity"] for r in runs]
        bwts = [r["BWT"] for r in runs]
        agg[m] = {
            "ACC_mean": round(float(np.mean(accs)), 2),
            "ACC_std_sample": round(float(np.std(accs, ddof=1)), 2) if len(accs) > 1 else 0.0,
            "Plasticity_mean": round(float(np.mean(plasts)), 2),
            "BWT_mean": round(float(np.mean(bwts)), 2),
            "per_order": runs,
        }

    ref_vals = np.array([r["ACC"] for r in all_methods["SFM-PEFT + Raw-Subspace"]], dtype=np.float64)
    ttests = {}
    for m, runs in all_methods.items():
        if m == "SFM-PEFT + Raw-Subspace":
            continue
        ov = np.array([r["ACC"] for r in runs], dtype=np.float64)
        diff = ref_vals - ov
        md, sd = float(np.mean(diff)), float(np.std(diff, ddof=1))
        if sd < 1e-12:
            tv, pv = (float("inf") if abs(md) > 1e-12 else 0.0), (0.0 if abs(md) > 1e-12 else 1.0)
        else:
            res = stats.ttest_rel(ref_vals, ov)
            tv, pv = float(res.statistic), float(res.pvalue)
        ttests[m] = {"diff_sfm_minus_other": round(md, 2), "paired_t": round(tv, 3) if math.isfinite(tv) else "inf", "p_value_two_sided": round(pv, 5), "significant_p05": bool(pv < 0.05)}

    payload = {
        "benchmark": "bench2_open_ended_generative_qwen25_15b",
        "backbone": S["model_id"],
        "gpu": S["gpu_name"],
        "dtype": str(S["dtype"]),
        "task_orders": TASK_ORDERS,
        "config": {"k_per_task": k_primary, "exact_adapter_params": S["expected_adapter_params"], "adapted_layers": "20..27 (q_proj, o_proj)", "n_train": 1000, "n_calib": 200, "n_test": 200, "max_new_tokens": 64, "epochs": 2, "batch_size": 32},
        "unit_tests": S["unit_tests"],
        "t0_calib_tuning": S["tuned"],
        "param_ledger": S["param_ledger"],
        "routing_summary": S["routing_summary"],
        "main_3order_results": agg,
        "paired_ttests_vs_sfm_raw_subspace": ttests,
        "h3_blind_baselines": S["h3_records"],
        "h3_split_conformal_pareto": conformal_pareto,
    }
    (out_dir / "bench2_generative_15b.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nBENCH2_GENERATIVE_15B_COMPLETE!", flush=True)
    return payload


def main():
    S = stage1_setup_and_seq_baselines()
    stage2_disjoint_and_routed_generation(S)
    stage3_blind_h3_and_save(S)


if __name__ == "__main__":
    main()
