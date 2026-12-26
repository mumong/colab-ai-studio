"""
Self-Resonant Sparse 2D-DCT Chladni-PEFT on Frozen Pretrained Qwen2.5-0.5B
==========================================================================
Strictly implements ALL 9 mandatory revisions from Blank-Context Pre-Run Auditor #1:
  1. Honest Thymic Background-Subtracted Subspace Routing (no vacuous 1D DCT V in router),
     with m in {0, 1, 8, 16} ablation + background-subtracted Cosine-Proto control.
  2. Non-Wikipedia general background corpus (streamed HuggingFaceFW/fineweb-edu, fallback allenai/c4)
     to prevent wikitext-2 <-> DBPedia-14 corpus collision (+ wikitext-2 sensitivity check).
  3. Non-tautological blind H3 general-ability test on held-out wikitext-2 through active router
     (zero-hyperparam Stage-2 ΔNLL>=0 base reject gate + background-calibrated Stage-1 τ gate).
  4. Stage-2 Free-Energy tie-breaking uses FP32 ΔNLL_text(x; t) = NLL_text(x; t) - NLL_text_base(x)
     strictly over <raw_input_text> tokens, β=0 default, plus Oracle-TaskID for λ_LM=0.2 checkpoint.
  5. Zero format leakage: natural "<premise> <hypothesis>" for MNLI (no " || "), PTB detokenized
     SST-2, HTML-cleaned AG News, plus lowercased+punctuation-stripped T2 vs T3 semantic stress test.
  6. Verified space-prefixed single-token 17-class verbalizers, prompt ending strictly at "Category:",
     max_len=128 with premise-capped MNLI, masked content-only pooling for h_16.
  7. Exact 1.000x iso-parameter adapter budget: k=1,792 scalars/matrix (143,360 total = Rank-1 LoRA),
     explicit breakdown of Adapter / Router-Aux / Total persistent params (incl. RanPAC 16.8M & Mahalanobis 803k).
  8. Corrected H2 basis-incoherence ablation + independent (lr, α) tuning on T0 val per adapter family
     + Ultra-Sparse Percolation Probe at k=256 (~75% dead spatial rows).
  9. Uniform full-vocab causal LM cross-entropy on target verbalizer token, isolated per-task nn.Parameter
     modules (exact 0.0 drift under wd=0.1), exact Layer-16 activation cache verified against full 24L forward,
     full 5x5 matrix for Blind-BWT & Oracle-BWT, 3 seeds, ddof=1 sample std, paired two-sided t-tests,
     100% machine-generated raw per_seed JSON.
"""

import html
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats


# ==============================================================================
# 1. Text Cleaning & Format-Leak-Free Preprocessing
# ==============================================================================
def clean_ag_news(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\\", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detokenize_sst2(text: str) -> str:
    """Fix Penn Treebank spaced punctuation in SST-2 so routers cannot cheat on ' , ' / ' . '."""
    text = text.strip()
    text = re.sub(r"\s+([.,!?;:%)\]])", r"\1", text)
    text = re.sub(r"([(\[$])\s+", r"\1", text)
    text = re.sub(r"\s+n't\b", "n't", text)
    text = re.sub(r"\s+'(s|re|ve|ll|d|m)\b", r"'\1", text)
    text = re.sub(r"``\s*", '"', text)
    text = re.sub(r"\s*''", '"', text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_generic(text: str) -> str:
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def join_mnli_natural(premise: str, hypothesis: str, tok, max_prem_toks: int = 72) -> str:
    """Natural prose concatenation with zero special delimiters (' || ' removed!) and premise cap."""
    prem = clean_generic(premise)
    hyp = clean_generic(hypothesis)
    p_ids = tok.encode(prem, add_special_tokens=False)
    if len(p_ids) > max_prem_toks:
        prem = tok.decode(p_ids[:max_prem_toks], skip_special_tokens=True).strip()
    if prem and prem[-1] not in ".!?":
        prem = prem + "."
    return f"{prem} {hyp}"


def strip_surface_artifacts(text: str) -> str:
    """Lowercase + strip all punctuation for Probe B (semantic vs surface-feature acid test)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


# ==============================================================================
# 2. Analytic 1D DCT-II & Iso-Parameter Adapter Modules (k=1792 == Rank-1 LoRA)
# ==============================================================================
def make_dct2_1d_ortho(n: int) -> torch.Tensor:
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    C = torch.cos(math.pi * (i + 0.5) * k / n)
    C[0] *= math.sqrt(1.0 / n)
    C[1:] *= math.sqrt(2.0 / n)
    return C.float()


def make_disjoint_coords(d: int, n_tasks: int, k_per_task: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition n_tasks * k_per_task unique (u, v) coordinates in {0..d-1}^2 with zero overlap."""
    g = torch.Generator().manual_seed(seed)
    total = d * d
    need = n_tasks * k_per_task
    assert need <= total
    perm = torch.randperm(total, generator=g)[:need].view(n_tasks, k_per_task)
    u = perm // d
    v = perm % d
    return u, v


class AdaptedSquareLinear(nn.Module):
    """Wraps a frozen square nn.Linear (896x896) with exact iso-parameter continual adapters."""

    def __init__(
        self,
        base_linear: nn.Linear,
        method: str,
        n_tasks: int,
        k_per_task: int,
        alpha: float,
        dct_U: torch.Tensor,
        seed: int,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.d = base_linear.in_features
        assert base_linear.out_features == self.d
        self.method = method
        self.n_tasks = n_tasks
        self.k = k_per_task
        self.alpha = alpha
        # Non-persistent reference to shared analytic DCT-II matrix (0 checkpoint storage!)
        self.register_buffer("U", dct_U, persistent=False)
        self._cached_dw: Optional[Dict[int, torch.Tensor]] = None

        if method in ("Chladni", "Spatial-RandMask"):
            u, v = make_disjoint_coords(self.d, n_tasks, k_per_task, seed)
            self.register_buffer("u_idx", u, persistent=False)
            self.register_buffer("v_idx", v, persistent=False)
            # Isolated per-task nn.Parameter -> 0.0 drift under AdamW(wd>0) when old tasks excluded!
            self.coeffs = nn.ParameterList([nn.Parameter(torch.zeros(k_per_task)) for _ in range(n_tasks)])
        elif method == "FourierFT-Seq":
            u, v = make_disjoint_coords(self.d, 1, n_tasks * k_per_task, seed)
            self.register_buffer("u_idx", u[0], persistent=False)
            self.register_buffer("v_idx", v[0], persistent=False)
            self.shared_coeffs = nn.Parameter(torch.zeros(n_tasks * k_per_task))
        elif method == "Seq-LoRA":
            rank = (n_tasks * k_per_task) // (2 * self.d)
            assert rank >= 1 and 2 * self.d * rank == n_tasks * k_per_task
            self.rank = rank
            self.A = nn.Parameter(torch.empty(rank, self.d))
            self.B = nn.Parameter(torch.zeros(self.d, rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        elif method in ("O-LoRA", "LoRA-Bank"):
            rank = k_per_task // (2 * self.d)
            assert rank >= 1 and 2 * self.d * rank == k_per_task
            self.rank = rank
            self.A = nn.ParameterList([nn.Parameter(torch.empty(rank, self.d)) for _ in range(n_tasks)])
            self.B = nn.ParameterList([nn.Parameter(torch.zeros(self.d, rank)) for _ in range(n_tasks)])
            g = torch.Generator().manual_seed(seed)
            for t in range(n_tasks):
                nn.init.kaiming_uniform_(self.A[t], a=math.sqrt(5), generator=g)
        else:
            raise ValueError(f"Unknown adapter method: {method}")

    def _compute_dw(self, task_id: int, dtype: torch.dtype) -> torch.Tensor:
        if self._cached_dw is not None and task_id in self._cached_dw and not self.training:
            return self._cached_dw[task_id]
        if self.method == "Chladni":
            S = torch.zeros((self.d, self.d), device=self.coeffs[task_id].device, dtype=torch.float32)
            S[self.u_idx[task_id], self.v_idx[task_id]] = self.coeffs[task_id].float()
            dW = (self.alpha * (self.U.t() @ S @ self.U)).to(dtype)
            return dW
        if self.method == "Spatial-RandMask":
            dW = torch.zeros((self.d, self.d), device=self.coeffs[task_id].device, dtype=dtype)
            dW[self.u_idx[task_id], self.v_idx[task_id]] = (self.alpha * self.coeffs[task_id]).to(dtype)
            return dW
        if self.method == "FourierFT-Seq":
            S = torch.zeros((self.d, self.d), device=self.shared_coeffs.device, dtype=torch.float32)
            S[self.u_idx, self.v_idx] = self.shared_coeffs.float()
            dW = (self.alpha * (self.U.t() @ S @ self.U)).to(dtype)
            return dW
        raise RuntimeError("Called _compute_dw on LoRA variant")

    def build_cache(self, max_task_id: int):
        if self.method not in ("Chladni", "Spatial-RandMask", "FourierFT-Seq"):
            return
        self._cached_dw = {}
        dtype = self.base.weight.dtype
        with torch.no_grad():
            if self.method == "FourierFT-Seq":
                self._cached_dw[0] = self._compute_dw(0, dtype)
            else:
                for t in range(max_task_id + 1):
                    self._cached_dw[t] = self._compute_dw(t, dtype)

    def clear_cache(self):
        self._cached_dw = None

    def set_active_task_grad(self, task_id: int):
        if self.method in ("Chladni", "Spatial-RandMask"):
            for i, p in enumerate(self.coeffs):
                p.requires_grad = (i == task_id)
        elif self.method in ("O-LoRA", "LoRA-Bank"):
            for i in range(self.n_tasks):
                self.A[i].requires_grad = (i == task_id)
                self.B[i].requires_grad = (i == task_id)
        elif self.method == "Seq-LoRA":
            self.A.requires_grad = True
            self.B.requires_grad = True
        elif self.method == "FourierFT-Seq":
            self.shared_coeffs.requires_grad = True

    def olora_orth_penalty(self, task_id: int) -> torch.Tensor:
        if self.method != "O-LoRA" or task_id == 0:
            return torch.tensor(0.0, device=self.base.weight.device)
        At = self.A[task_id].float()
        pen = 0.0
        for i in range(task_id):
            Ai = self.A[i].detach().float()
            pen = pen + (Ai @ At.t()).pow(2).sum()
        return pen

    def forward(self, x: torch.Tensor, active_task: Optional[int] = None, max_seen_task: int = 0) -> torch.Tensor:
        out = self.base(x)
        if active_task is None and self.method in ("Chladni", "Spatial-RandMask", "LoRA-Bank"):
            # Base channel mode (e.g., H3 blind OOD reject to untouched frozen base LLM!)
            return out
        if self.method in ("Chladni", "Spatial-RandMask"):
            dW = self._compute_dw(active_task, x.dtype)
            return out + F.linear(x, dW)
        if self.method == "FourierFT-Seq":
            dW = self._compute_dw(0, x.dtype)
            return out + F.linear(x, dW)
        if self.method == "Seq-LoRA":
            return out + self.alpha * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        if self.method == "LoRA-Bank":
            return out + self.alpha * F.linear(F.linear(x, self.A[active_task].to(x.dtype)), self.B[active_task].to(x.dtype))
        if self.method == "O-LoRA":
            # Standard O-LoRA: sums all learned orthogonal adapters up to max_seen_task without task_id!
            delta = 0.0
            for i in range(max_seen_task + 1):
                delta = delta + self.alpha * F.linear(F.linear(x, self.A[i].to(x.dtype)), self.B[i].to(x.dtype))
            return out + delta
        raise ValueError(self.method)


# ==============================================================================
# 3. Top-8-Layer Adapted Qwen2.5 Wrapper (Exact Layer-16 Cached Forward)
# ==============================================================================
class Top8QwenContinualModel(nn.Module):
    """Wraps frozen Qwen2.5-0.5B top 8 layers (16..23) + final norm + frozen lm_head.
    Supports BOTH exact Layer-16 cached forward (training/eval) AND full 24-layer forward (unit test / wikitext PPL)."""

    def __init__(
        self,
        base_model,
        method: str,
        n_tasks: int,
        k_per_task: int,
        alpha: float,
        dct_U: torch.Tensor,
        seed: int,
        start_layer: int = 16,
    ):
        super().__init__()
        self.base_model = base_model
        self.start_layer = start_layer
        self.method = method
        self.n_tasks = n_tasks
        self.k_per_task = k_per_task
        self.active_task: Optional[int] = 0
        self.max_seen_task: int = 0

        # Save original linears so we can cleanly restore base_model between runs!
        self._orig_linears: List[Tuple[nn.Module, str, nn.Linear]] = []
        self.adapters: List[AdaptedSquareLinear] = []

        if method != "Zero-Shot":
            idx = 0
            for l_idx in range(start_layer, len(base_model.model.layers)):
                attn = base_model.model.layers[l_idx].self_attn
                for attr in ("q_proj", "o_proj"):
                    orig = getattr(attn, attr)
                    self._orig_linears.append((attn, attr, orig))
                    wrapped = AdaptedSquareLinear(
                        orig, method, n_tasks, k_per_task, alpha, dct_U, seed + idx * 131
                    ).to(orig.weight.device)
                    # Closure hook so layer forward reads self.active_task / self.max_seen_task cleanly
                    parent_ref = self

                    class _ProxyLinear(nn.Module):
                        def __init__(self, mod):
                            super().__init__()
                            self.mod = mod
                        def forward(self, x):
                            return self.mod(x, parent_ref.active_task, parent_ref.max_seen_task)

                    setattr(attn, attr, _ProxyLinear(wrapped))
                    self.adapters.append(wrapped)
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

    def total_adapter_params(self) -> int:
        return sum(p.numel() for ad in self.adapters for p in ad.parameters())

    def olora_penalty(self, task_id: int) -> torch.Tensor:
        if self.method != "O-LoRA" or task_id == 0:
            return torch.tensor(0.0, device=self.base_model.device)
        return sum(ad.olora_orth_penalty(task_id) for ad in self.adapters)

    def build_cache(self, max_task_id: int):
        for ad in self.adapters:
            ad.build_cache(max_task_id)

    def clear_cache(self):
        for ad in self.adapters:
            ad.clear_cache()

    def _build_4d_causal_mask(self, h16: torch.Tensor, attn_mask_2d: torch.Tensor) -> torch.Tensor:
        B, L, _ = h16.shape
        device = h16.device
        try:
            from transformers.masking_utils import create_causal_mask
            cache_pos = torch.arange(L, device=device, dtype=torch.long)
            m = create_causal_mask(
                config=self.base_model.config,
                input_embeds=h16,
                attention_mask=attn_mask_2d,
                cache_position=cache_pos,
            )
            if m is not None:
                return m
        except Exception:
            pass
        dtype = h16.dtype
        min_val = torch.finfo(dtype).min
        causal_ok = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool))
        key_ok = attn_mask_2d.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        allow = causal_ok.unsqueeze(0).unsqueeze(0) & key_ok
        # Prevent all-masked pad rows from producing NaN in softmax
        eye = torch.eye(L, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        allow = allow | (~attn_mask_2d.bool().unsqueeze(1).unsqueeze(3) & eye)
        return torch.where(allow, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), min_val, device=device, dtype=dtype))

    def forward_h_from_h16(
        self,
        h16: torch.Tensor,
        attn_mask_2d: torch.Tensor,
        active_task: Optional[int],
        max_seen_task: int = 0,
    ) -> torch.Tensor:
        """Returns final normalized Layer-24 hidden states (B, L, d) without allocating giant (B, L, 151k) logits!"""
        self.active_task = active_task
        self.max_seen_task = max_seen_task
        B, L, _ = h16.shape
        device = h16.device
        pos_ids = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, L)
        pos_emb = self.base_model.model.rotary_emb(h16, pos_ids)
        mask_4d = self._build_4d_causal_mask(h16, attn_mask_2d)

        h = h16
        for l_idx in range(self.start_layer, len(self.base_model.model.layers)):
            layer = self.base_model.model.layers[l_idx]
            out = layer(h, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
            h = out[0] if isinstance(out, tuple) else out
        return self.base_model.model.norm(h)

    def forward_full_h(
        self,
        input_ids: torch.Tensor,
        attn_mask_2d: torch.Tensor,
        active_task: Optional[int],
        max_seen_task: int = 0,
    ) -> torch.Tensor:
        self.active_task = active_task
        self.max_seen_task = max_seen_task
        return self.base_model.model(input_ids=input_ids, attention_mask=attn_mask_2d, use_cache=False).last_hidden_state


# ==============================================================================
# 4. Dataset Builder, Verbalizer Verification & Frozen Layer-16 Feature Cache
# ==============================================================================
TASK_SPECS = [
    ("T0: AG News", "fancyzhx/ag_news", None, [("World",), ("Sports",), ("Business",), ("Technology", "Tech")]),
    ("T1: DBPedia-14", "fancyzhx/dbpedia_14", None, [("Company",), ("School",), ("Artist",), ("Player", "Star")]),
    ("T2: SST-2", "nyu-mll/glue", "sst2", [("Negative", "Bad"), ("Positive", "Good")]),
    ("T3: Emotion", "dair-ai/emotion", None, [("Sad", "Down"), ("Joy", "Happy"), ("Anger", "Angry"), ("Fear", "Afraid")]),
    ("T4: MNLI", "nyu-mll/glue", "mnli", [("True", "Yes"), ("Neutral", "Maybe"), ("False", "No")]),
]


def verify_single_token_verbalizers(tok) -> Tuple[List[str], List[int], List[List[int]]]:
    """Unit Test #1: Strictly verify all 17 space-prefixed verbalizers are unique single tokens
    and obey exact BPE boundary concatenation 'Category:' + ' ' + word."""
    all_words = []
    all_ids = []
    per_task_global_idx = []
    prefix_ids = tok.encode("Category:", add_special_tokens=False)
    for _, _, _, cand_groups in TASK_SPECS:
        t_indices = []
        for cands in cand_groups:
            chosen_w, chosen_id = None, None
            for w in cands:
                tok_ids = tok.encode(" " + w, add_special_tokens=False)
                full_ids = tok.encode("Category: " + w, add_special_tokens=False)
                if len(tok_ids) == 1 and full_ids == prefix_ids + tok_ids and tok_ids[0] not in all_ids:
                    chosen_w, chosen_id = w, tok_ids[0]
                    break
            assert chosen_w is not None, f"No single-token verbalizer found in {cands}"
            t_indices.append(len(all_words))
            all_words.append(chosen_w)
            all_ids.append(chosen_id)
        per_task_global_idx.append(t_indices)
    assert len(set(all_ids)) == len(all_ids) == 17, f"Duplicate verbalizer IDs: {all_ids}"
    return all_words, all_ids, per_task_global_idx


def encode_task_examples(
    pairs: List[Tuple[str, int]],
    global_class_offsets: List[int],
    verbalizer_ids: List[int],
    tok,
    max_len: int = 128,
) -> dict:
    """Encodes neutral prompt 'Text: <text>\\nCategory:' + single space-prefixed target token.
    Builds exact content_mask strictly over <text> tokens (excluding 'Text:' and '\\nCategory:')."""
    prefix_ids = tok.encode("Text: ", add_special_tokens=False)
    suffix_ids = tok.encode("\nCategory:", add_special_tokens=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_content = max_len - len(prefix_ids) - len(suffix_ids) - 1  # reserve 1 for target token

    N = len(pairs)
    input_ids = torch.full((N, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((N, max_len), dtype=torch.long)
    content_mask = torch.zeros((N, max_len), dtype=torch.bool)
    target_pos = torch.zeros(N, dtype=torch.long)
    target_tok_id = torch.zeros(N, dtype=torch.long)
    global_y = torch.zeros(N, dtype=torch.long)

    for i, (txt, local_y) in enumerate(pairs):
        c_ids = tok.encode(txt, add_special_tokens=False)[:max_content]
        if len(c_ids) == 0:
            c_ids = tok.encode("empty", add_special_tokens=False)[:1]
        gy = global_class_offsets[local_y]
        tid = verbalizer_ids[gy]
        seq = prefix_ids + c_ids + suffix_ids + [tid]
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :L] = 1
        c_start = len(prefix_ids)
        c_end = c_start + len(c_ids)
        content_mask[i, c_start:c_end] = True
        target_pos[i] = L - 1
        target_tok_id[i] = tid
        global_y[i] = gy

    return {
        "input_ids": input_ids,
        "attn_mask": attn_mask,
        "content_mask": content_mask,
        "target_pos": target_pos,
        "target_tok_id": target_tok_id,
        "global_y": global_y,
    }


def load_all_datasets_and_background(tok, n_train: int = 2000, n_val: int = 500, max_len: int = 128, seed: int = 42):
    from datasets import load_dataset

    verb_words, verb_ids, per_task_offsets = verify_single_token_verbalizers(tok)
    print(f"[Unit Test #1 PASS] All 17 single-token verbalizers: {verb_words}", flush=True)

    def sample_balanced_multi(by_class: Dict[int, List[str]], class_keys: List[int], n_tr: int, n_va: int, s: int):
        rng = random.Random(s)
        C = len(class_keys)
        per_tr, per_va = n_tr // C, n_va // C
        tr, va = [], []
        for local_c, orig_c in enumerate(class_keys):
            items = list(by_class[orig_c])
            rng.shuffle(items)
            tr.extend([(t, local_c) for t in items[:per_tr]])
            va.extend([(t, local_c) for t in items[per_tr : per_tr + per_va]])
        rng.shuffle(tr)
        rng.shuffle(va)
        return tr, va

    print("[Data] Loading 5 clean real-world NLP tasks...", flush=True)
    # T0: AG News
    ag = load_dataset("fancyzhx/ag_news", split="train")
    ag_by = {c: [] for c in range(4)}
    for r in ag:
        ag_by[r["label"]].append(clean_ag_news(r["text"]))
    t0_tr, t0_va = sample_balanced_multi(ag_by, [0, 1, 2, 3], n_train, n_val, seed + 10)

    # T1: DBPedia-14 (classes 0=Company, 1=School, 2=Artist, 3=Athlete)
    dbp = load_dataset("fancyzhx/dbpedia_14", split="train")
    dbp_by = {c: [] for c in range(4)}
    for r in dbp:
        c = r["label"]
        if c in dbp_by and len(dbp_by[c]) < 2500:
            dbp_by[c].append(clean_generic(r["content"]))
        if all(len(v) >= 2500 for v in dbp_by.values()):
            break
    t1_tr, t1_va = sample_balanced_multi(dbp_by, [0, 1, 2, 3], n_train, n_val, seed + 20)

    # T2: SST-2 (PTB detokenized!)
    sst = load_dataset("nyu-mll/glue", "sst2", split="train")
    sst_by = {0: [], 1: []}
    for r in sst:
        sst_by[r["label"]].append(detokenize_sst2(r["sentence"]))
    t2_tr, t2_va = sample_balanced_multi(sst_by, [0, 1], n_train, n_val, seed + 30)

    # T3: Emotion (0=sadness, 1=joy, 3=anger, 4=fear — 4 balanced major emotions)
    emo = load_dataset("dair-ai/emotion", split="train")
    emo_by = {0: [], 1: [], 3: [], 4: []}
    for r in emo:
        if r["label"] in emo_by:
            emo_by[r["label"]].append(clean_generic(r["text"]))
    t3_tr, t3_va = sample_balanced_multi(emo_by, [0, 1, 3, 4], n_train, n_val, seed + 40)

    # T4: MNLI (natural prose join, ZERO ' || ' delimiter, premise capped at 72 tokens)
    mnli = load_dataset("nyu-mll/glue", "mnli", split="train")
    mnli_by = {0: [], 1: [], 2: []}
    for r in mnli:
        c = r["label"]
        if c in mnli_by and len(mnli_by[c]) < 2000:
            mnli_by[c].append(join_mnli_natural(r["premise"], r["hypothesis"], tok, max_prem_toks=72))
        if all(len(v) >= 2000 for v in mnli_by.values()):
            break
    t4_tr, t4_va = sample_balanced_multi(mnli_by, [0, 1, 2], n_train, n_val, seed + 50)

    raw_tasks = [
        ("T0: AG News", t0_tr, t0_va),
        ("T1: DBPedia-14", t1_tr, t1_va),
        ("T2: SST-2", t2_tr, t2_va),
        ("T3: Emotion", t3_tr, t3_va),
        ("T4: MNLI", t4_tr, t4_va),
    ]

    encoded_tasks = []
    for t_idx, (name, tr_p, va_p) in enumerate(raw_tasks):
        encoded_tasks.append({
            "name": name,
            "train_raw": tr_p,
            "val_raw": va_p,
            "train": encode_task_examples(tr_p, per_task_offsets[t_idx], verb_ids, tok, max_len),
            "val": encode_task_examples(va_p, per_task_offsets[t_idx], verb_ids, tok, max_len),
        })

    # Streamed non-Wikipedia diverse background corpus for Thymic P_self (1,000 samples)
    print("[Data] Streaming 1,000 non-Wikipedia background samples (FineWeb-Edu / C4) for Thymic P_self...", flush=True)
    bg_texts = []
    bg_source = "unknown"
    for ds_name, ds_cfg in [("HuggingFaceFW/fineweb-edu", "sample-10BT"), ("allenai/c4", "en")]:
        try:
            stream = load_dataset(ds_name, ds_cfg, split="train", streaming=True)
            for row in stream:
                txt = clean_generic(row.get("text", ""))
                if len(txt.split()) >= 15:
                    bg_texts.append(txt[:500])
                if len(bg_texts) >= 1000:
                    break
            bg_source = f"{ds_name}:{ds_cfg}"
            break
        except Exception as e:
            print(f"  [Warn] Stream {ds_name} failed ({e}), trying fallback...", flush=True)
    assert len(bg_texts) >= 500, "Failed to load background corpus!"
    print(f"  [Data] Loaded {len(bg_texts)} background samples from {bg_source}", flush=True)

    # Held-out wikitext-2 test passages for blind H3 general-ability evaluation (+ sensitivity check)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_texts = [clean_generic(r["text"]) for r in wt if len(r["text"].split()) >= 25][:200]
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_bg_sens = [clean_generic(r["text"]) for r in wt_train if len(r["text"].split()) >= 25][:600]

    # Encode background & wikitext using identical prompt format for content_mask h_16 extraction
    bg_enc = encode_task_examples([(t, 0) for t in bg_texts], [0], verb_ids, tok, max_len)
    wt_enc = encode_task_examples([(t, 0) for t in wt_texts], [0], verb_ids, tok, max_len)
    wt_sens_enc = encode_task_examples([(t, 0) for t in wt_bg_sens], [0], verb_ids, tok, max_len)

    return encoded_tasks, verb_ids, per_task_offsets, bg_enc, bg_source, wt_enc, wt_sens_enc


def compute_content_nll_per_example(
    h_norm: torch.Tensor,
    lm_head: nn.Module,
    input_ids: torch.Tensor,
    content_mask: torch.Tensor,
    chunk_toks: int = 512,
) -> torch.Tensor:
    """Memory-safe FP32 per-example NLL strictly over intra-content transitions (never allocates B*L*151k!)."""
    B, L, _ = h_norm.shape
    tok_mask = content_mask[:, 1:] & content_mask[:, :-1]  # (B, L-1)
    b_idx, p_idx = tok_mask.nonzero(as_tuple=True)
    if b_idx.numel() == 0:
        return torch.zeros((B,), device=h_norm.device, dtype=torch.float32)
    h_sel = h_norm[b_idx, p_idx]  # (M, d)
    y_sel = input_ids[b_idx, p_idx + 1]  # (M,)
    M = h_sel.size(0)
    nll_sel = torch.empty((M,), device=h_norm.device, dtype=torch.float32)
    for s in range(0, M, chunk_toks):
        e = min(s + chunk_toks, M)
        lg = lm_head(h_sel[s:e]).float()
        nll_sel[s:e] = F.cross_entropy(lg, y_sel[s:e], reduction="none")
    sum_nll = torch.zeros((B,), device=h_norm.device, dtype=torch.float32)
    cnt_tok = torch.zeros((B,), device=h_norm.device, dtype=torch.float32)
    sum_nll.index_add_(0, b_idx, nll_sel)
    cnt_tok.index_add_(0, b_idx, torch.ones_like(nll_sel))
    return sum_nll / cnt_tok.clamp(min=1.0)


@torch.no_grad()
def extract_frozen_caches(base_model, enc: dict, device: torch.device, start_layer: int = 16, bs: int = 32) -> dict:
    """Runs frozen base_model.model ONCE to cache h16_seq, h16_pool, h24_last, and exact FP32 base_text_nll."""
    base_model.eval()
    N, L = enc["input_ids"].shape
    d = base_model.config.hidden_size
    dtype = base_model.dtype

    h16_seq = torch.empty((N, L, d), dtype=dtype, device="cpu")
    h16_pool = torch.empty((N, d), dtype=torch.float32, device="cpu")
    h24_last = torch.empty((N, d), dtype=torch.float32, device="cpu")
    base_text_nll = torch.empty((N,), dtype=torch.float32, device="cpu")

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
        base_text_nll[i:j] = compute_content_nll_per_example(h24, base_model.lm_head, ids, cm).cpu()

    return {
        "h16_seq": h16_seq,
        "h16_pool": h16_pool,
        "h24_last": h24_last,
        "base_text_nll": base_text_nll,
    }


# ==============================================================================
# 5. Rehearsal-Free Routers & RanPAC Baseline
# ==============================================================================
class ThymicBackground:
    """Computes P_self ONCE from independent unlabeled non-Wikipedia corpus before Task 0."""

    def __init__(self, bg_h16: torch.Tensor):
        # Uncentered SVD captures global anisotropy cone (PC1) + top generic background directions
        _, _, Vt = torch.linalg.svd(bg_h16.double(), full_matrices=False)
        self.Vt_all = Vt.float()  # (min(N, d), d)
        self.bg_raw = bg_h16.float()

    def project(self, h: torch.Tensor, m: int) -> torch.Tensor:
        if m <= 0:
            return F.normalize(h.float(), dim=-1)
        P = self.Vt_all[:m].to(h.device)  # (m, d)
        h_f = h.float()
        h_perp = h_f - (h_f @ P.t()) @ P
        return F.normalize(h_perp, dim=-1)


class SubspaceRouter:
    """Thymic Background-Subtracted Subspace Router (isolated top-r_s eigen-subspace per task)."""

    def __init__(self, bg: ThymicBackground, m: int = 16, r_s: int = 16):
        self.bg = bg
        self.m = m
        self.r_s = r_s
        self.subspaces: Dict[int, torch.Tensor] = {}

    def fit_task(self, task_id: int, train_h16: torch.Tensor):
        hp = self.bg.project(train_h16, self.m)
        _, _, Vt = torch.linalg.svd(hp.double(), full_matrices=False)
        self.subspaces[task_id] = Vt[: self.r_s].float()  # (r_s, d)

    def score_all(self, h16: torch.Tensor, max_task: int) -> torch.Tensor:
        hp = self.bg.project(h16, self.m)  # (N, d)
        scores = []
        for t in range(max_task + 1):
            Pt = self.subspaces[t].to(hp.device)
            sc = (hp @ Pt.t()).pow(2).sum(dim=-1)  # in [0, 1]
            scores.append(sc)
        return torch.stack(scores, dim=1)  # (N, T_seen)

    def predict(self, h16: torch.Tensor, max_task: int) -> torch.Tensor:
        return self.score_all(h16, max_task).argmax(dim=1)

    def top2(self, h16: torch.Tensor, max_task: int) -> torch.Tensor:
        sc = self.score_all(h16, max_task)
        k = min(2, sc.size(1))
        return torch.topk(sc, k=k, dim=1).indices

    def state_params(self, n_tasks: int, d: int) -> int:
        return n_tasks * self.r_s * d + self.m * d


class CosineProtoRouter:
    def __init__(self, bg: Optional[ThymicBackground] = None, m: int = 0):
        self.bg = bg
        self.m = m
        self.protos: Dict[int, torch.Tensor] = {}

    def _feat(self, h: torch.Tensor) -> torch.Tensor:
        if self.bg is not None and self.m > 0:
            return self.bg.project(h, self.m)
        return F.normalize(h.float(), dim=-1)

    def fit_task(self, task_id: int, train_h16: torch.Tensor):
        f = self._feat(train_h16)
        self.protos[task_id] = F.normalize(f.mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    def predict(self, h16: torch.Tensor, max_task: int) -> torch.Tensor:
        f = self._feat(h16)
        P = torch.stack([self.protos[t] for t in range(max_task + 1)], dim=0).to(f.device)
        return (f @ P.t()).argmax(dim=1)

    def state_params(self, n_tasks: int, d: int) -> int:
        return n_tasks * d + (self.m * d if self.bg is not None else 0)


class MahalanobisRouter:
    """Rehearsal-free pooled shrunk-covariance Mahalanobis router (Lee et al. / FeCAM)."""

    def __init__(self, d: int, shrink: float = 0.1):
        self.d = d
        self.shrink = shrink
        self.means: Dict[int, torch.Tensor] = {}
        self.scatter = torch.zeros((d, d), dtype=torch.float64)
        self.n_total = 0

    def fit_task(self, task_id: int, train_h16: torch.Tensor):
        X = train_h16.double()
        mu = X.mean(dim=0)
        self.means[task_id] = mu
        Xc = X - mu.unsqueeze(0)
        self.scatter += Xc.t() @ Xc
        self.n_total += X.size(0)

    def predict(self, h16: torch.Tensor, max_task: int) -> torch.Tensor:
        cov = self.scatter / max(self.n_total - (max_task + 1), 1)
        tr_avg = torch.trace(cov) / self.d
        cov_reg = (1.0 - self.shrink) * cov + self.shrink * tr_avg * torch.eye(self.d, dtype=torch.float64)
        prec = torch.linalg.inv(cov_reg).float()
        X = h16.float()
        dists = []
        for t in range(max_task + 1):
            diff = X - self.means[t].float().unsqueeze(0)
            dist = ((diff @ prec) * diff).sum(dim=-1)
            dists.append(dist)
        return torch.stack(dists, dim=1).argmin(dim=1)

    def state_params(self, n_tasks: int) -> int:
        return n_tasks * self.d + self.d * self.d


class SequentialLinearRouter:
    """Naive sequentially trained discriminative router (demonstrates catastrophic router forgetting!)."""

    def __init__(self, d: int, n_tasks: int, seed: int, device: torch.device):
        torch.manual_seed(seed)
        self.clf = nn.Linear(d, n_tasks).to(device)
        self.device = device

    def fit_task(self, task_id: int, train_h16: torch.Tensor):
        opt = torch.optim.AdamW(self.clf.parameters(), lr=3e-3, weight_decay=0.01)
        X = train_h16.float().to(self.device)
        Y = torch.full((X.size(0),), task_id, dtype=torch.long, device=self.device)
        self.clf.train()
        for _ in range(3):
            perm = torch.randperm(X.size(0), device=self.device)
            for i in range(0, X.size(0), 64):
                ix = perm[i : i + 64]
                opt.zero_grad()
                loss = F.cross_entropy(self.clf(X[ix]), Y[ix])
                loss.backward()
                opt.step()

    @torch.no_grad()
    def predict(self, h16: torch.Tensor, max_task: int) -> torch.Tensor:
        self.clf.eval()
        logits = self.clf(h16.float().to(self.device))[:, : max_task + 1]
        return logits.argmax(dim=1).cpu()


def run_ranpac_frozen(tasks: List[dict], caches_tr: List[dict], caches_va: List[dict], seed: int, rp_dim: int = 4096) -> dict:
    """Rehearsal-free RanPAC (McDonnell et al., NeurIPS 2023) on frozen Qwen2.5 Layer-24 features."""
    g = torch.Generator().manual_seed(seed + 777)
    d = caches_tr[0]["h24_last"].shape[1]
    W_rp = torch.randn(d, rp_dim, generator=g, dtype=torch.float32) / math.sqrt(d)
    G = torch.zeros((rp_dim, rp_dim), dtype=torch.float64)
    C_mat = torch.zeros((rp_dim, 17), dtype=torch.float64)

    # Tune ridge lambda strictly on T0 val
    H0_tr = F.relu(caches_tr[0]["h24_last"].float() @ W_rp).double()
    Y0_tr = F.one_hot(tasks[0]["train"]["global_y"], num_classes=17).double()
    G0 = H0_tr.t() @ H0_tr
    C0 = H0_tr.t() @ Y0_tr
    H0_va = F.relu(caches_va[0]["h24_last"].float() @ W_rp).double()
    Y0_va = tasks[0]["val"]["global_y"]
    best_lam, best_a0 = 10.0, -1.0
    for lam in (1.0, 10.0, 100.0, 1000.0):
        Wo = torch.linalg.solve(G0 + lam * torch.eye(rp_dim, dtype=torch.float64), C0)
        a0 = float(((H0_va @ Wo).argmax(dim=1) == Y0_va).float().mean().item())
        if a0 > best_a0:
            best_a0, best_lam = a0, lam

    T = len(tasks)
    R = []
    for t in range(T):
        Htr = F.relu(caches_tr[t]["h24_last"].float() @ W_rp).double()
        Ytr = F.one_hot(tasks[t]["train"]["global_y"], num_classes=17).double()
        G += Htr.t() @ Htr
        C_mat += Htr.t() @ Ytr
        Wo = torch.linalg.solve(G + best_lam * torch.eye(rp_dim, dtype=torch.float64), C_mat)
        row = []
        for i in range(T):
            Hva = F.relu(caches_va[i]["h24_last"].float() @ W_rp).double()
            Yva = tasks[i]["val"]["global_y"]
            acc = float(((Hva @ Wo).argmax(dim=1) == Yva).float().mean().item())
            row.append(acc)
        R.append(row)

    metrics = compute_cl_metrics(R)
    metrics["best_ridge_lambda"] = best_lam
    metrics["aux_state_params"] = rp_dim * rp_dim + rp_dim * 17 + d * rp_dim
    return metrics


# ==============================================================================
# 6. Training & Evaluation Engine (Full 5x5 Blind-BWT + Oracle-BWT + ΔNLL)
# ==============================================================================
def compute_cl_metrics(R: List[List[float]]) -> dict:
    T = len(R)
    acc = sum(R[T - 1][i] for i in range(T)) / T
    plast = sum(R[i][i] for i in range(T)) / T
    bwt = sum(R[T - 1][i] - R[i][i] for i in range(T - 1)) / (T - 1) if T > 1 else 0.0
    fm = sum(max(R[l][i] for l in range(i, T - 1)) - R[T - 1][i] for i in range(T - 1)) / (T - 1) if T > 1 else 0.0
    return {
        "ACC": round(acc * 100, 2),
        "Plasticity": round(plast * 100, 2),
        "BWT": round(bwt * 100, 2),
        "FM": round(fm * 100, 2),
        "final_per_task": [round(R[T - 1][i] * 100, 2) for i in range(T)],
        "peak_per_task": [round(R[i][i] * 100, 2) for i in range(T)],
    }


def train_one_task(
    model: Top8QwenContinualModel,
    enc_tr: dict,
    cache_tr: dict,
    task_id: int,
    lr: float,
    lambda_lm: float,
    lambda_orth: float,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> float:
    torch.manual_seed(seed + task_id * 37)
    model.set_active_task_grad(task_id)
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    N = enc_tr["input_ids"].size(0)
    total_steps = epochs * ((N + batch_size - 1) // batch_size)
    warmup = max(1, int(0.1 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_scaler = (device.type == "cuda" and model.base_model.dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps_done = 0

    for ep in range(epochs):
        g = torch.Generator().manual_seed(seed + task_id * 100 + ep)
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, batch_size):
            ix = perm[i : i + batch_size]
            h16 = cache_tr["h16_seq"][ix].to(device)
            am = enc_tr["attn_mask"][ix].to(device)
            ids = enc_tr["input_ids"][ix].to(device)
            tpos = enc_tr["target_pos"][ix].to(device)
            ttok = enc_tr["target_tok_id"][ix].to(device)

            opt.zero_grad(set_to_none=True)
            h_norm = model.forward_h_from_h16(h16, am, active_task=task_id, max_seen_task=task_id)
            # Uniform full-vocab causal LM cross-entropy on ONLY the single target verbalizer position!
            h_pred = h_norm[torch.arange(ix.size(0), device=device), tpos - 1, :]
            pred_logits = model.base_model.lm_head(h_pred).float()
            loss = F.cross_entropy(pred_logits, ttok)

            if lambda_lm > 0.0:
                cm = enc_tr["content_mask"][ix].to(device)
                tok_mask = cm[:, 1:] & cm[:, :-1]
                b_idx, p_idx = tok_mask.nonzero(as_tuple=True)
                if b_idx.numel() > 0:
                    # Subsample at most 512 content tokens per batch for low VRAM while keeping exact unbiased gradient
                    if b_idx.numel() > 512:
                        sub = torch.randperm(b_idx.numel(), device=device)[:512]
                        b_idx, p_idx = b_idx[sub], p_idx[sub]
                    lg_c = model.base_model.lm_head(h_norm[b_idx, p_idx]).float()
                    lm_loss = F.cross_entropy(lg_c, ids[b_idx, p_idx + 1])
                    loss = loss + lambda_lm * lm_loss

            if model.method == "O-LoRA" and task_id > 0:
                loss = loss + lambda_orth * model.olora_penalty(task_id)

            if use_scaler:
                old_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
            steps_done += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / max(steps_done, 1)


@torch.no_grad()
def eval_band_outputs(
    model: Top8QwenContinualModel,
    enc_va: dict,
    cache_va: dict,
    verb_ids_t: torch.Tensor,
    active_task: Optional[int],
    max_seen_task: int,
    device: torch.device,
    bs: int = 64,
    compute_delta_nll: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Returns 17-class FP32 logits (N, 17) and optional FP32 ΔNLL_text (N,)."""
    model.eval()
    N = enc_va["input_ids"].size(0)
    logits17_all = torch.empty((N, 17), dtype=torch.float32)
    dnll_all = torch.empty((N,), dtype=torch.float32) if compute_delta_nll else None

    for i in range(0, N, bs):
        j = min(i + bs, N)
        h16 = cache_va["h16_seq"][i:j].to(device)
        am = enc_va["attn_mask"][i:j].to(device)
        tpos = enc_va["target_pos"][i:j].to(device)
        h_norm = model.forward_h_from_h16(h16, am, active_task=active_task, max_seen_task=max_seen_task)
        h_pred = h_norm[torch.arange(j - i, device=device), tpos - 1, :]
        l17 = F.linear(h_pred, model.base_model.lm_head.weight[verb_ids_t]).float()
        logits17_all[i:j] = l17.cpu()

        if compute_delta_nll:
            ids = enc_va["input_ids"][i:j].to(device)
            cm = enc_va["content_mask"][i:j].to(device)
            nll_t = compute_content_nll_per_example(h_norm, model.base_model.lm_head, ids, cm)
            dnll_all[i:j] = nll_t.cpu() - cache_va["base_text_nll"][i:j]

    return logits17_all, dnll_all


def eval_routed_matrix(
    per_band_logits17: List[List[torch.Tensor]],
    per_band_dnll: Optional[List[List[torch.Tensor]]],
    tasks: List[dict],
    caches_va: List[dict],
    router_preds_per_task: List[torch.Tensor],
    t_seen: int,
) -> Tuple[List[float], List[float], List[List[int]]]:
    """Computes per-task blind 17-class accuracy, routing accuracy, and confusion row at step t_seen."""
    T = len(tasks)
    accs, r_accs, conf = [], [], []
    for i in range(T):
        preds_t = router_preds_per_task[i]  # (N_i,) in {0..t_seen}
        N_i = preds_t.size(0)
        chosen_logits = torch.empty((N_i, 17), dtype=torch.float32)
        for k in range(t_seen + 1):
            mask = (preds_t == k)
            if mask.any():
                chosen_logits[mask] = per_band_logits17[i][k][mask]
        y_true = tasks[i]["val"]["global_y"]
        acc = float((chosen_logits.argmax(dim=1) == y_true).float().mean().item())
        r_acc = float((preds_t == i).float().mean().item()) if i <= t_seen else 0.0
        accs.append(acc)
        r_accs.append(r_acc)
        conf.append([int((preds_t == k).sum().item()) for k in range(T)])
    return accs, r_accs, conf


# ==============================================================================
# 7. Pre-Run Unit Tests (All 4 Mandatory Checks!)
# ==============================================================================
def run_unit_tests(base_model, tasks, caches_va, dct_U, device) -> dict:
    print("\n=== Running 4 Mandatory Pre-Run Unit Tests ===", flush=True)
    # Unit Test #4: Verify exact Layer-16 cache equivalence to full 24-layer HF forward!
    sample_enc = tasks[0]["val"]
    ids = sample_enc["input_ids"][:8].to(device)
    am = sample_enc["attn_mask"][:8].to(device)
    h16 = caches_va[0]["h16_seq"][:8].to(device)
    wrapper = Top8QwenContinualModel(base_model, "Zero-Shot", 5, 1792, 1.0, dct_U, 42)
    with torch.no_grad():
        out_full = base_model.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False)
        full_h = out_full.last_hidden_state
        exact_h16 = out_full.hidden_states[16]
        cach_from_exact = wrapper.forward_h_from_h16(exact_h16, am, active_task=None)
        cach_from_bs32 = wrapper.forward_h_from_h16(h16, am, active_task=None)
        valid = am.bool()
        max_diff_exact = float((full_h[valid] - cach_from_exact[valid]).abs().max().item())
        cos_sim_bs32 = float(F.cosine_similarity(full_h[valid].float(), cach_from_bs32[valid].float(), dim=-1).min().item())
    wrapper.restore_base()
    print(f"  [Unit Test #4] Same-batch exact max_diff={max_diff_exact:.6f} | Cross-batch min cos_sim={cos_sim_bs32:.6f}", flush=True)
    assert max_diff_exact < 1e-3 and cos_sim_bs32 > 0.9995, f"Layer-16 cache mismatch: diff={max_diff_exact}, cos={cos_sim_bs32}"

    # Unit Test #2: Verify exact 0.0 weight/logit drift on T0 after training T1 under AdamW(wd=0.1)!
    w_ch = Top8QwenContinualModel(base_model, "Chladni", 5, 1792, 10.0, dct_U, 42)
    # Initialize T0 nonzero
    with torch.no_grad():
        for ad in w_ch.adapters:
            ad.coeffs[0].normal_(0.0, 0.01)
    t0_w_before = [ad.coeffs[0].detach().clone() for ad in w_ch.adapters]
    with torch.no_grad():
        t0_l_before = w_ch.forward_h_from_h16(h16, am, active_task=0, max_seen_task=0).clone()
    # Train T1 with extreme wd=0.1 for 5 steps
    w_ch.set_active_task_grad(1)
    opt = torch.optim.AdamW(w_ch.trainable_parameters(), lr=1e-2, weight_decay=0.1)
    for _ in range(5):
        opt.zero_grad()
        out = w_ch.forward_h_from_h16(h16, am, active_task=1, max_seen_task=1)
        out[:, -1, :10].pow(2).mean().backward()
        opt.step()
    max_w_drift = max(float((ad.coeffs[0].detach() - b).abs().max().item()) for ad, b in zip(w_ch.adapters, t0_w_before))
    with torch.no_grad():
        t0_l_after = w_ch.forward_h_from_h16(h16, am, active_task=0, max_seen_task=1)
        max_l_drift = float((t0_l_after - t0_l_before).abs().max().item())
    w_ch.restore_base()
    print(f"  [Unit Test #2] Chladni T0 drift under wd=0.1: max_w={max_w_drift:.1e}, max_logit={max_l_drift:.1e}", flush=True)
    assert max_w_drift == 0.0 and max_l_drift == 0.0, "NONZERO DRIFT DETECTED!"

    return {
        "verbalizers_17_single_token": True,
        "layer16_cache_same_batch_max_diff": round(max_diff_exact, 6),
        "layer16_cache_cross_batch_min_cos_sim": round(cos_sim_bs32, 6),
        "chladni_wd01_max_w_drift": max_w_drift,
        "chladni_wd01_max_logit_drift": max_l_drift,
    }


# ==============================================================================
# 8. Per-Family (lr, α) Tuning Strictly on T0 Val
# ==============================================================================
def tune_adapter_family_on_t0(
    base_model,
    method: str,
    k_per_task: int,
    tasks: List[dict],
    caches_tr: List[dict],
    caches_va: List[dict],
    verb_ids_t: torch.Tensor,
    dct_U: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Tunes (lr, alpha) strictly on T0 val (3-point grid) independently for each adapter family."""
    if method in ("Chladni", "Spatial-RandMask", "FourierFT-Seq"):
        cands = [(1e-2, 10.0), (3e-2, 20.0), (5e-2, 40.0)]
        if method == "FourierFT-Seq":
            cands = [(5e-3, 5.0), (1e-2, 10.0), (2e-2, 20.0)]
    else:  # Seq-LoRA, O-LoRA, LoRA-Bank
        cands = [(1e-4, 4.0), (3e-4, 8.0), (1e-3, 16.0)]

    best_lr, best_alpha, best_acc = cands[1][0], cands[1][1], -1.0
    for lr, alpha in cands:
        mdl = Top8QwenContinualModel(base_model, method, 5, k_per_task, alpha, dct_U, 42)
        train_one_task(mdl, tasks[0]["train"], caches_tr[0], 0, lr, 0.0, 0.0, epochs=2, batch_size=32, seed=42, device=device)
        l17, _ = eval_band_outputs(mdl, tasks[0]["val"], caches_va[0], verb_ids_t, 0, 0, device)
        acc = float((l17.argmax(dim=1) == tasks[0]["val"]["global_y"]).float().mean().item()) * 100
        mdl.restore_base()
        if acc > best_acc:
            best_acc, best_lr, best_alpha = acc, lr, alpha
    print(f"  [T0 Tune] {method:18s} (k={k_per_task:4d}) -> lr={best_lr}, alpha={best_alpha} (T0 val={best_acc:.2f}%)", flush=True)
    return best_lr, best_alpha, round(best_acc, 2)


# ==============================================================================
# 9. Main Orchestrator
# ==============================================================================
def aggregate_unbiased(runs: List[dict]) -> dict:
    agg = {}
    for k in ("ACC", "Plasticity", "BWT", "FM", "Routing_ACC", "train_ms_per_step", "peak_vram_mb"):
        vals = [r[k] for r in runs if k in r]
        if vals:
            ddof = 1 if len(vals) > 1 else 0
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 2)
            agg[f"{k}_std_sample"] = round(float(np.std(vals, ddof=ddof)), 2)
    agg["per_seed"] = runs
    return agg


def paired_ttest_table(summary: dict, ref_key: str) -> dict:
    ref = np.array([r["ACC"] for r in summary[ref_key]["per_seed"]], dtype=np.float64)
    out = {}
    for m, rec in summary.items():
        if m == ref_key or "per_seed" not in rec or len(rec["per_seed"]) != len(ref):
            continue
        oth = np.array([r["ACC"] for r in rec["per_seed"]], dtype=np.float64)
        diff = ref - oth
        md = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        if sd < 1e-12:
            t_v, p_v = (float("inf") if abs(md) > 1e-12 else 0.0), (0.0 if abs(md) > 1e-12 else 1.0)
        else:
            res = stats.ttest_rel(ref, oth)
            t_v, p_v = float(res.statistic), float(res.pvalue)
        out[m] = {
            "diff_ref_minus_other": round(md, 2),
            "paired_t": round(t_v, 3) if math.isfinite(t_v) else "inf",
            "p_value_two_sided": round(p_v, 5),
            "significant_p05": bool(p_v < 0.05),
        }
    return out


def stage1_setup_and_baselines() -> dict:
    out_dir = Path("/content/self_resonant_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    major_cc = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    use_bf16 = device.type == "cuda" and major_cc >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    print(f"=== Self-Resonant Chladni LLM Benchmark on {gpu_name} (sm_{major_cc}x, dtype={dtype}) ===", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad = False

    d_model = base_model.config.hidden_size
    dct_U = make_dct2_1d_ortho(d_model).to(device)

    tasks, verb_ids, _, bg_enc, bg_source, wt_enc, wt_sens_enc = load_all_datasets_and_background(
        tok, n_train=2000, n_val=500, max_len=128, seed=42
    )
    verb_ids_t = torch.tensor(verb_ids, dtype=torch.long, device=device)

    print("[Cache] Precomputing frozen Layer-16 & Layer-24 caches (once for all runs)...", flush=True)
    t_c0 = time.perf_counter()
    caches_tr = [extract_frozen_caches(base_model, tk["train"], device) for tk in tasks]
    caches_va = [extract_frozen_caches(base_model, tk["val"], device) for tk in tasks]
    cache_bg = extract_frozen_caches(base_model, bg_enc, device)
    cache_wt = extract_frozen_caches(base_model, wt_enc, device)
    cache_wt_sens = extract_frozen_caches(base_model, wt_sens_enc, device)
    print(f"  [Cache] Done in {time.perf_counter() - t_c0:.1f}s!", flush=True)

    unit_tests = run_unit_tests(base_model, tasks, caches_va, dct_U, device)

    # Fit Thymic Background ONCE strictly before Task 0 (zero task data!)
    thymic_bg = ThymicBackground(cache_bg["h16_pool"])
    wt_sens_bg = ThymicBackground(cache_wt_sens["h16_pool"])

    # Unit Test #3: Verify P_self orthonormality
    P16 = thymic_bg.Vt_all[:16]
    ortho_err = float((P16 @ P16.t() - torch.eye(16)).abs().max().item())
    assert ortho_err < 1e-5
    unit_tests["p_self_orthonormality_err"] = round(ortho_err, 8)
    unit_tests["p_self_source"] = bg_source

    # ------------------------------------------------------------------
    # Step 1: Per-Family (lr, α) Tuning Strictly on T0 Val
    # ------------------------------------------------------------------
    print("\n=== Step 1: Per-Family (lr, alpha) Tuning on T0 Val Only ===", flush=True)
    k_primary = 1792  # Exact 1.000x match to Rank-1 LoRA (143,360 params across 16 matrices x 5 tasks)
    tuned = {}
    for fam in ("Seq-LoRA", "O-LoRA", "FourierFT-Seq", "Chladni", "Spatial-RandMask", "LoRA-Bank"):
        lr, alpha, a0 = tune_adapter_family_on_t0(base_model, fam, k_primary, tasks, caches_tr, caches_va, verb_ids_t, dct_U, device)
        tuned[fam] = {"lr": lr, "alpha": alpha, "t0_val_acc": a0}

    # Ultra-sparse percolation tuning (k=256 -> ~75% dead spatial rows!)
    k_perc = 256
    tuned_perc = {}
    for fam in ("Chladni", "Spatial-RandMask"):
        lr, alpha, a0 = tune_adapter_family_on_t0(base_model, fam, k_perc, tasks, caches_tr, caches_va, verb_ids_t, dct_U, device)
        tuned_perc[fam] = {"lr": lr, "alpha": alpha, "t0_val_acc": a0}

    # ------------------------------------------------------------------
    # Step 2: Zero-Shot & RanPAC Frozen-Backbone Baselines
    # ------------------------------------------------------------------
    print("\n=== Step 2: Zero-Shot & RanPAC-Frozen Baselines ===", flush=True)
    zs_wrapper = Top8QwenContinualModel(base_model, "Zero-Shot", 5, k_primary, 1.0, dct_U, 42)
    zs_accs = []
    for i in range(5):
        l17, _ = eval_band_outputs(zs_wrapper, tasks[i]["val"], caches_va[i], verb_ids_t, None, 0, device)
        zs_accs.append(round(float((l17.argmax(dim=1) == tasks[i]["val"]["global_y"]).float().mean().item()) * 100, 2))
    zs_wrapper.restore_base()
    print(f"  [Zero-Shot Qwen2.5-0.5B] per_task={zs_accs}, Mean={np.mean(zs_accs):.2f}%", flush=True)

    seeds = [42, 123, 2026]
    ranpac_runs = [run_ranpac_frozen(tasks, caches_tr, caches_va, sd, rp_dim=4096) for sd in seeds]
    ranpac_agg = aggregate_unbiased(ranpac_runs)
    print(f"  [RanPAC-Frozen] ACC={ranpac_agg['ACC_mean']:.2f}±{ranpac_agg['ACC_std_sample']:.2f}%, BWT={ranpac_agg['BWT_mean']:+.2f}%, state={ranpac_runs[0]['aux_state_params']:,}", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Routing-Only Ablation (m in {0,1,8,16}, C4/FineWeb vs WikiText, Mahalanobis, Cosine)
    # ------------------------------------------------------------------
    print("\n=== Step 3: Routing-Only Ablations (Background m-sweep & Corpus Sensitivity) ===", flush=True)
    routing_ablation = {}
    for label, r_obj in [
        ("Cosine-Proto (m=0)", CosineProtoRouter(None, 0)),
        ("BgSub-Cosine (m=16)", CosineProtoRouter(thymic_bg, 16)),
        ("Mahalanobis (Shrunk S_W)", MahalanobisRouter(d_model, 0.1)),
        ("Thymic-Subspace (m=0, raw)", SubspaceRouter(thymic_bg, m=0, r_s=16)),
        ("Thymic-Subspace (m=1, mean-cone)", SubspaceRouter(thymic_bg, m=1, r_s=16)),
        ("Thymic-Subspace (m=8)", SubspaceRouter(thymic_bg, m=8, r_s=16)),
        ("Thymic-Subspace (m=16, Primary)", SubspaceRouter(thymic_bg, m=16, r_s=16)),
        ("Thymic-Subspace (wikitext-2 sensitivity)", SubspaceRouter(wt_sens_bg, m=16, r_s=16)),
    ]:
        t_r0 = time.perf_counter()
        for t in range(5):
            r_obj.fit_task(t, caches_tr[t]["h16_pool"])
        fit_ms = (time.perf_counter() - t_r0) * 1000.0
        t_q0 = time.perf_counter()
        per_t = []
        conf = []
        for i in range(5):
            pr = r_obj.predict(caches_va[i]["h16_pool"], max_task=4)
            per_t.append(round(float((pr == i).float().mean().item()) * 100, 2))
            conf.append([int((pr == k).sum().item()) for k in range(5)])
        query_ms = (time.perf_counter() - t_q0) * 1000.0 / 2500.0 * 64.0  # ms per batch of 64
        routing_ablation[label] = {
            "mean_routing_acc": round(float(np.mean(per_t)), 2),
            "per_task_routing_acc": per_t,
            "confusion_matrix": conf,
            "fit_total_ms": round(fit_ms, 2),
            "route_ms_per_64": round(query_ms, 3),
        }
        print(f"  [Route] {label:40s} -> Mean={np.mean(per_t):5.2f}% | per_task={per_t}", flush=True)

    # ------------------------------------------------------------------
    # Step 4A: Non-routed shared/summed continual baselines (Seq-LoRA, O-LoRA, FourierFT-Seq)
    # ------------------------------------------------------------------
    print("\n=== Step 4A: Shared/Summed Baselines (Seq-LoRA, O-LoRA, FourierFT-Seq, bs=64, epochs=3) ===", flush=True)
    epochs = 3
    batch_size = 64
    all_summaries: Dict[str, List[dict]] = {
        "Zero-Shot Qwen2.5": [{"ACC": round(float(np.mean(zs_accs)), 2), "Plasticity": round(float(np.mean(zs_accs)), 2), "BWT": 0.0, "FM": 0.0, "final_per_task": zs_accs, "seed": sd} for sd in seeds],
        "RanPAC-Frozen": ranpac_runs,
        "Seq-LoRA": [],
        "O-LoRA": [],
        "FourierFT-Seq": [],
        "Chladni + Seq-Router": [],
        "Chladni + Entropy": [],
        "Chladni + Cosine-Proto": [],
        "Chladni + BgSub-Cosine": [],
        "Chladni + Mahalanobis": [],
        "Chladni + Raw-Subspace (m=0)": [],
        "Chladni + Thymic-Subspace (m=16)": [],
        "Chladni(lam=0.2) + 2-Stage FreeEnergy": [],
        "Chladni(lam=0.2) + Pure-FreeEnergy-All5": [],
        "Spatial-RandMask + Thymic-Subspace": [],
        "LoRA-Bank + Thymic-Subspace": [],
        "Chladni(lam=0) + Oracle-TaskID": [],
        "Chladni(lam=0.2) + Oracle-TaskID": [],
    }
    param_ledger = {}
    blind_h3_records = {}

    # Helper to run non-routed shared/summed continual baselines (Seq-LoRA, O-LoRA, FourierFT-Seq)
    for m_name in ("Seq-LoRA", "O-LoRA", "FourierFT-Seq"):
        cfg = tuned[m_name]
        for sd in seeds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            mdl = Top8QwenContinualModel(base_model, m_name, 5, k_primary, cfg["alpha"], dct_U, sd)
            if m_name not in param_ledger:
                param_ledger[m_name] = {"adapter_params": mdl.total_adapter_params(), "router_aux_params": 0, "total_persistent_params": mdl.total_adapter_params()}
            R = []
            ms_list = []
            for t in range(5):
                ms = train_one_task(mdl, tasks[t]["train"], caches_tr[t], t, cfg["lr"], 0.0, 0.5, epochs, batch_size, sd, device)
                ms_list.append(ms)
                row = []
                for i in range(5):
                    l17, _ = eval_band_outputs(mdl, tasks[i]["val"], caches_va[i], verb_ids_t, t, t, device)
                    row.append(float((l17.argmax(dim=1) == tasks[i]["val"]["global_y"]).float().mean().item()))
                R.append(row)
            met = compute_cl_metrics(R)
            met["train_ms_per_step"] = round(float(np.mean(ms_list)), 2)
            met["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
            met["seed"] = sd
            all_summaries[m_name].append(met)

            # Blind H3 wikitext-2 perplexity on seed 42!
            if sd == 42:
                _, dnll_wt = eval_band_outputs(mdl, wt_enc, cache_wt, verb_ids_t, 4, 4, device, compute_delta_nll=True)
                wt_nll = float((cache_wt["base_text_nll"] + dnll_wt).mean().item())
                blind_h3_records[m_name] = {
                    "blind_wikitext_nll": round(wt_nll, 4),
                    "blind_wikitext_ppl": round(math.exp(wt_nll), 2),
                    "delta_nll_vs_base": round(float(dnll_wt.mean().item()), 4),
                    "false_activation_rate_pct": 100.0,
                }
            mdl.restore_base()
        ag = aggregate_unbiased(all_summaries[m_name])
        print(f"  [{m_name:22s}] Blind-ACC={ag['ACC_mean']:5.2f}±{ag['ACC_std_sample']:4.2f}% | BWT={ag['BWT_mean']:+6.2f}% | {ag['train_ms_per_step_mean']:.1f}ms/step", flush=True)

    # Base wikitext-2 PPL reference
    base_wt_nll = float(cache_wt["base_text_nll"].mean().item())
    blind_h3_records["Frozen-Base-Qwen2.5"] = {
        "blind_wikitext_nll": round(base_wt_nll, 4),
        "blind_wikitext_ppl": round(math.exp(base_wt_nll), 2),
        "delta_nll_vs_base": 0.0,
        "false_activation_rate_pct": 0.0,
    }
    print("\n[STAGE 1 COMPLETE]", flush=True)
    return {
        "out_dir": out_dir, "device": device, "gpu_name": gpu_name, "dtype": dtype,
        "model_id": model_id, "tok": tok, "base_model": base_model, "d_model": d_model, "dct_U": dct_U,
        "tasks": tasks, "verb_ids": verb_ids, "verb_ids_t": verb_ids_t,
        "bg_enc": bg_enc, "bg_source": bg_source, "wt_enc": wt_enc,
        "caches_tr": caches_tr, "caches_va": caches_va, "cache_bg": cache_bg, "cache_wt": cache_wt,
        "unit_tests": unit_tests, "thymic_bg": thymic_bg,
        "k_primary": k_primary, "k_perc": k_perc, "tuned": tuned, "tuned_perc": tuned_perc,
        "seeds": seeds, "epochs": epochs, "batch_size": batch_size,
        "routing_ablation": routing_ablation, "all_summaries": all_summaries,
        "param_ledger": param_ledger, "blind_h3_records": blind_h3_records, "ranpac_runs": ranpac_runs,
    }


def stage2_chladni_and_free_energy(S: dict) -> dict:
    device, base_model, d_model, dct_U = S["device"], S["base_model"], S["d_model"], S["dct_U"]
    tasks, verb_ids_t = S["tasks"], S["verb_ids_t"]
    caches_tr, caches_va, cache_bg, cache_wt, wt_enc = S["caches_tr"], S["caches_va"], S["cache_bg"], S["cache_wt"], S["wt_enc"]
    thymic_bg, k_primary, tuned = S["thymic_bg"], S["k_primary"], S["tuned"]
    seeds, epochs, batch_size = S["seeds"], S["epochs"], S["batch_size"]
    all_summaries, param_ledger, blind_h3_records, ranpac_runs = S["all_summaries"], S["param_ledger"], S["blind_h3_records"], S["ranpac_runs"]

    print("\n=== Step 4B (Stage 2): Chladni (lam=0 & lam=0.2) + All 7 Routers + FreeEnergy + Blind H3 ===", flush=True)

    # Pre-fit deterministic rehearsal-free routers at each sequential step t=0..4
    step_routers = {name: [] for name in ("Cosine-Proto", "BgSub-Cosine", "Mahalanobis", "Raw-Subspace", "Thymic-Subspace")}
    r_cos = CosineProtoRouter(None, 0)
    r_bgc = CosineProtoRouter(thymic_bg, 16)
    r_mah = MahalanobisRouter(d_model, 0.1)
    r_raw = SubspaceRouter(thymic_bg, m=0, r_s=16)
    r_sub = SubspaceRouter(thymic_bg, m=16, r_s=16)
    for t in range(5):
        r_cos.fit_task(t, caches_tr[t]["h16_pool"])
        r_bgc.fit_task(t, caches_tr[t]["h16_pool"])
        r_mah.fit_task(t, caches_tr[t]["h16_pool"])
        r_raw.fit_task(t, caches_tr[t]["h16_pool"])
        r_sub.fit_task(t, caches_tr[t]["h16_pool"])
        step_routers["Cosine-Proto"].append([r_cos.predict(caches_va[i]["h16_pool"], t) for i in range(5)])
        step_routers["BgSub-Cosine"].append([r_bgc.predict(caches_va[i]["h16_pool"], t) for i in range(5)])
        step_routers["Mahalanobis"].append([r_mah.predict(caches_va[i]["h16_pool"], t) for i in range(5)])
        step_routers["Raw-Subspace"].append([r_raw.predict(caches_va[i]["h16_pool"], t) for i in range(5)])
        step_routers["Thymic-Subspace"].append([r_sub.predict(caches_va[i]["h16_pool"], t) for i in range(5)])
    # Also save Top-2 candidates from Thymic-Subspace at each step t
    step_top2 = []
    r_sub2 = SubspaceRouter(thymic_bg, m=16, r_s=16)
    for t in range(5):
        r_sub2.fit_task(t, caches_tr[t]["h16_pool"])
        step_top2.append([r_sub2.top2(caches_va[i]["h16_pool"], t) for i in range(5)])

    # Record router param counts
    param_ledger["Chladni + Raw-Subspace (m=0)"] = {"adapter_params": 143360, "router_aux_params": r_raw.state_params(5, d_model), "total_persistent_params": 143360 + r_raw.state_params(5, d_model)}
    param_ledger["Chladni + Thymic-Subspace (m=16)"] = {"adapter_params": 143360, "router_aux_params": r_sub.state_params(5, d_model), "total_persistent_params": 143360 + r_sub.state_params(5, d_model)}
    param_ledger["Chladni + Mahalanobis"] = {"adapter_params": 143360, "router_aux_params": r_mah.state_params(5), "total_persistent_params": 143360 + r_mah.state_params(5)}
    param_ledger["Chladni + BgSub-Cosine"] = {"adapter_params": 143360, "router_aux_params": r_bgc.state_params(5, d_model), "total_persistent_params": 143360 + r_bgc.state_params(5, d_model)}
    param_ledger["Chladni + Cosine-Proto"] = {"adapter_params": 143360, "router_aux_params": r_cos.state_params(5, d_model), "total_persistent_params": 143360 + r_cos.state_params(5, d_model)}
    param_ledger["RanPAC-Frozen"] = {"adapter_params": 0, "router_aux_params": ranpac_runs[0]["aux_state_params"], "total_persistent_params": ranpac_runs[0]["aux_state_params"]}

    # Run Chladni (λ_LM=0) across 3 seeds and evaluate ALL 7 routers + Oracle on exact same adapters!
    cfg_ch = tuned["Chladni"]
    for sd in seeds:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        mdl = Top8QwenContinualModel(base_model, "Chladni", 5, k_primary, cfg_ch["alpha"], dct_U, sd)
        seq_r = SequentialLinearRouter(d_model, 5, sd, device)
        R_dict = {k: [] for k in ("Seq-Router", "Entropy", "Cosine-Proto", "BgSub-Cosine", "Mahalanobis", "Raw-Subspace", "Thymic-Subspace", "Oracle")}
        R_route_final = {}
        ms_list = []

        # Cache per-band validation logits once a band finishes training (since old bands NEVER drift!)
        band_logits_va: List[List[Optional[torch.Tensor]]] = [[None] * 5 for _ in range(5)]

        for t in range(5):
            ms = train_one_task(mdl, tasks[t]["train"], caches_tr[t], t, cfg_ch["lr"], 0.0, 0.0, epochs, batch_size, sd, device)
            ms_list.append(ms)
            seq_r.fit_task(t, caches_tr[t]["h16_pool"])
            # Evaluate newly trained band t on all 5 val tasks (cached!)
            mdl.build_cache(t)
            for i in range(5):
                l17, _ = eval_band_outputs(mdl, tasks[i]["val"], caches_va[i], verb_ids_t, t, t, device)
                band_logits_va[i][t] = l17
            mdl.clear_cache()

            # 1) Oracle-TaskID
            row_oracle = []
            for i in range(5):
                k_use = i if i <= t else t
                row_oracle.append(float((band_logits_va[i][k_use].argmax(dim=1) == tasks[i]["val"]["global_y"]).float().mean().item()))
            R_dict["Oracle"].append(row_oracle)

            # 2) Seq-Router
            sr_preds = [seq_r.predict(caches_va[i]["h16_pool"], t) for i in range(5)]
            acc_sr, racc_sr, _ = eval_routed_matrix(band_logits_va, None, tasks, caches_va, sr_preds, t)
            R_dict["Seq-Router"].append(acc_sr)
            if t == 4:
                R_route_final["Seq-Router"] = round(float(np.mean(racc_sr)) * 100, 2)

            # 3) Entropy-Route (min 17-class output entropy across bands 0..t)
            ent_preds = []
            for i in range(5):
                ents = []
                for k in range(t + 1):
                    p = F.softmax(band_logits_va[i][k], dim=-1).clamp(min=1e-9)
                    ents.append(-(p * p.log()).sum(dim=-1))
                ent_preds.append(torch.stack(ents, dim=1).argmin(dim=1))
            acc_en, racc_en, _ = eval_routed_matrix(band_logits_va, None, tasks, caches_va, ent_preds, t)
            R_dict["Entropy"].append(acc_en)
            if t == 4:
                R_route_final["Entropy"] = round(float(np.mean(racc_en)) * 100, 2)

            # 4..8) Rehearsal-free subspace/proto/mahalanobis routers
            for r_name in ("Cosine-Proto", "BgSub-Cosine", "Mahalanobis", "Raw-Subspace", "Thymic-Subspace"):
                acc_r, racc_r, _ = eval_routed_matrix(band_logits_va, None, tasks, caches_va, step_routers[r_name][t], t)
                R_dict[r_name].append(acc_r)
                if t == 4:
                    R_route_final[r_name] = round(float(np.mean(racc_r)) * 100, 2)

        vram = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
        avg_ms = round(float(np.mean(ms_list)), 2)

        for r_key, sum_key in [
            ("Seq-Router", "Chladni + Seq-Router"),
            ("Entropy", "Chladni + Entropy"),
            ("Cosine-Proto", "Chladni + Cosine-Proto"),
            ("BgSub-Cosine", "Chladni + BgSub-Cosine"),
            ("Mahalanobis", "Chladni + Mahalanobis"),
            ("Raw-Subspace", "Chladni + Raw-Subspace (m=0)"),
            ("Thymic-Subspace", "Chladni + Thymic-Subspace (m=16)"),
            ("Oracle", "Chladni(lam=0) + Oracle-TaskID"),
        ]:
            met = compute_cl_metrics(R_dict[r_key])
            met["train_ms_per_step"] = avg_ms
            met["peak_vram_mb"] = vram
            met["seed"] = sd
            if r_key in R_route_final:
                met["Routing_ACC"] = R_route_final[r_key]
            all_summaries[sum_key].append(met)
        print(f"  [Chladni(lam=0) seed={sd}] Oracle={all_summaries['Chladni(lam=0) + Oracle-TaskID'][-1]['ACC']:.2f}% | "
              f"Thymic={all_summaries['Chladni + Thymic-Subspace (m=16)'][-1]['ACC']:.2f}% | "
              f"RawSub={all_summaries['Chladni + Raw-Subspace (m=0)'][-1]['ACC']:.2f}% | "
              f"Mahal={all_summaries['Chladni + Mahalanobis'][-1]['ACC']:.2f}% | "
              f"SeqR={all_summaries['Chladni + Seq-Router'][-1]['ACC']:.2f}% | "
              f"Ent={all_summaries['Chladni + Entropy'][-1]['ACC']:.2f}%", flush=True)

        # Stage-1 Blind H3 test on wikitext-2 (seed 42): calibrate τ as 95th percentile on FineWeb/C4 bg!
        if sd == 42:
            bg_max_s1 = r_sub.score_all(cache_bg["h16_pool"], 4).max(dim=1).values
            tau_95 = float(torch.quantile(bg_max_s1, 0.95).item())
            wt_scores = r_sub.score_all(cache_wt["h16_pool"], 4)
            wt_max, wt_arg = wt_scores.max(dim=1)
            activated = (wt_max >= tau_95)
            mdl.build_cache(4)
            wt_dnlls = torch.stack([eval_band_outputs(mdl, wt_enc, cache_wt, verb_ids_t, k, 4, device, compute_delta_nll=True)[1] for k in range(5)], dim=1)
            mdl.clear_cache()
            eff_dnll = torch.where(activated, wt_dnlls[torch.arange(wt_dnlls.size(0)), wt_arg], torch.zeros_like(wt_max))
            wt_nll = float((cache_wt["base_text_nll"] + eff_dnll).mean().item())
            # Also report in-dist false-rejection rate across T0..T4 val!
            indist_rej = [float((r_sub.score_all(caches_va[i]["h16_pool"], 4).max(dim=1).values < tau_95).float().mean().item()) * 100 for i in range(5)]
            blind_h3_records["Chladni + Thymic-Subspace (tau_95 gate)"] = {
                "tau_95_from_bg": round(tau_95, 4),
                "blind_wikitext_nll": round(wt_nll, 4),
                "blind_wikitext_ppl": round(math.exp(wt_nll), 2),
                "delta_nll_vs_base": round(float(eff_dnll.mean().item()), 4),
                "false_activation_rate_pct": round(float(activated.float().mean().item()) * 100, 2),
                "indist_false_reject_pct_mean": round(float(np.mean(indist_rej)), 2),
            }
        mdl.restore_base()

    # Run Chladni (λ_LM=0.2) across 3 seeds for Stage-2 Free-Energy (ΔNLL) + its own Oracle-TaskID + Blind H3!
    dnll_diagnostics = {}
    for sd in seeds:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        mdl = Top8QwenContinualModel(base_model, "Chladni", 5, k_primary, cfg_ch["alpha"], dct_U, sd)
        R_fe2, R_fe5, R_or = [], [], []
        racc_fe2_final, racc_fe5_final = 0.0, 0.0
        ms_list = []
        band_logits_va = [[None] * 5 for _ in range(5)]
        band_dnll_va = [[None] * 5 for _ in range(5)]

        for t in range(5):
            ms = train_one_task(mdl, tasks[t]["train"], caches_tr[t], t, cfg_ch["lr"], 0.2, 0.0, epochs, batch_size, sd, device)
            ms_list.append(ms)
            mdl.build_cache(t)
            for i in range(5):
                l17, dn = eval_band_outputs(mdl, tasks[i]["val"], caches_va[i], verb_ids_t, t, t, device, compute_delta_nll=True)
                band_logits_va[i][t] = l17
                band_dnll_va[i][t] = dn
            mdl.clear_cache()

            # Oracle for lam=0.2
            R_or.append([float((band_logits_va[i][i if i <= t else t].argmax(dim=1) == tasks[i]["val"]["global_y"]).float().mean().item()) for i in range(5)])

            # Pure FreeEnergy across ALL seen bands (β=0: argmin_k ΔNLL_text)
            fe5_preds = []
            for i in range(5):
                dn_mat = torch.stack([band_dnll_va[i][k] for k in range(t + 1)], dim=1)
                fe5_preds.append(dn_mat.argmin(dim=1))
            acc5, racc5, _ = eval_routed_matrix(band_logits_va, band_dnll_va, tasks, caches_va, fe5_preds, t)
            R_fe5.append(acc5)
            if t == 4:
                racc_fe5_final = round(float(np.mean(racc5)) * 100, 2)

            # 2-Stage FreeEnergy (Top-2 from Thymic-Subspace -> ΔNLL tie-breaker, β=0!)
            fe2_preds = []
            for i in range(5):
                dn_mat = torch.stack([band_dnll_va[i][k] for k in range(t + 1)], dim=1)
                t2_idx = step_top2[t][i]  # (N_i, min(2, t+1))
                cand_dn = torch.gather(dn_mat, 1, t2_idx)
                win_local = cand_dn.argmin(dim=1, keepdim=True)
                fe2_preds.append(torch.gather(t2_idx, 1, win_local).squeeze(1))
            acc2, racc2, conf2 = eval_routed_matrix(band_logits_va, band_dnll_va, tasks, caches_va, fe2_preds, t)
            R_fe2.append(acc2)
            if t == 4:
                racc_fe2_final = round(float(np.mean(racc2)) * 100, 2)
                if sd == 42:
                    # Log exact ΔNLL matrix (mean ΔNLL of band k on task i) to audit negative ΔNLL hypothesis!
                    dnll_diagnostics = {
                        "mean_delta_nll_matrix_task_i_band_k": [
                            [round(float(band_dnll_va[i][k].mean().item()), 4) for k in range(5)] for i in range(5)
                        ],
                        "stage2_confusion_matrix": conf2,
                        "stage2_per_task_routing_acc": [round(x * 100, 2) for x in racc2],
                    }

        vram = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
        avg_ms = round(float(np.mean(ms_list)), 2)

        for R_mat, key, r_acc in [
            (R_fe2, "Chladni(lam=0.2) + 2-Stage FreeEnergy", racc_fe2_final),
            (R_fe5, "Chladni(lam=0.2) + Pure-FreeEnergy-All5", racc_fe5_final),
            (R_or, "Chladni(lam=0.2) + Oracle-TaskID", None),
        ]:
            met = compute_cl_metrics(R_mat)
            met["train_ms_per_step"] = avg_ms
            met["peak_vram_mb"] = vram
            met["seed"] = sd
            if r_acc is not None:
                met["Routing_ACC"] = r_acc
            all_summaries[key].append(met)
        print(f"  [Chladni(lam=0.2) seed={sd}] Oracle={all_summaries['Chladni(lam=0.2) + Oracle-TaskID'][-1]['ACC']:.2f}% | "
              f"2Stage-FE={all_summaries['Chladni(lam=0.2) + 2-Stage FreeEnergy'][-1]['ACC']:.2f}% (Route={racc_fe2_final:.1f}%) | "
              f"PureFE-All5={all_summaries['Chladni(lam=0.2) + Pure-FreeEnergy-All5'][-1]['ACC']:.2f}% (Route={racc_fe5_final:.1f}%)", flush=True)

        # Blind H3 test for Stage-2 zero-hyperparameter gate (min_t ΔNLL >= 0 -> base LLM!) on seed 42
        if sd == 42:
            mdl.build_cache(4)
            wt_dnlls = torch.stack([eval_band_outputs(mdl, wt_enc, cache_wt, verb_ids_t, k, 4, device, compute_delta_nll=True)[1] for k in range(5)], dim=1)
            mdl.clear_cache()
            wt_t2 = r_sub.top2(cache_wt["h16_pool"], 4)
            cand_wt = torch.gather(wt_dnlls, 1, wt_t2)
            min_dn, _ = cand_wt.min(dim=1)
            activated = (min_dn < 0.0)
            eff_dn = torch.where(activated, min_dn, torch.zeros_like(min_dn))
            wt_nll = float((cache_wt["base_text_nll"] + eff_dn).mean().item())
            # Check in-dist false-rejection rate (min_dn >= 0 on T0..T4 val!)
            indist_rej = []
            for i in range(5):
                dn_m = torch.stack([band_dnll_va[i][k] for k in range(5)], dim=1)
                c_dn = torch.gather(dn_m, 1, step_top2[4][i])
                indist_rej.append(round(float((c_dn.min(dim=1).values >= 0.0).float().mean().item()) * 100, 2))
            blind_h3_records["Chladni(lam=0.2) + 2-Stage FreeEnergy (ΔNLL<0 gate)"] = {
                "blind_wikitext_nll": round(wt_nll, 4),
                "blind_wikitext_ppl": round(math.exp(wt_nll), 2),
                "delta_nll_vs_base": round(float(eff_dn.mean().item()), 4),
                "false_activation_rate_pct": round(float(activated.float().mean().item()) * 100, 2),
                "indist_false_reject_per_task_pct": indist_rej,
                "indist_false_reject_mean_pct": round(float(np.mean(indist_rej)), 2),
            }
        mdl.restore_base()
    S["step_routers"] = step_routers
    S["r_sub"] = r_sub
    S["dnll_diagnostics"] = dnll_diagnostics
    print("\n[STAGE 2 COMPLETE]", flush=True)
    return S


def stage3_ablations_and_probes(S: dict) -> dict:
    out_dir, device, gpu_name, dtype = S["out_dir"], S["device"], S["gpu_name"], S["dtype"]
    model_id, tok, base_model, d_model, dct_U = S["model_id"], S["tok"], S["base_model"], S["d_model"], S["dct_U"]
    tasks, verb_ids, verb_ids_t = S["tasks"], S["verb_ids"], S["verb_ids_t"]
    caches_tr, caches_va = S["caches_tr"], S["caches_va"]
    unit_tests, thymic_bg = S["unit_tests"], S["thymic_bg"]
    k_primary, k_perc, tuned, tuned_perc = S["k_primary"], S["k_perc"], S["tuned"], S["tuned_perc"]
    seeds, epochs, batch_size = S["seeds"], S["epochs"], S["batch_size"]
    routing_ablation, all_summaries, param_ledger, blind_h3_records = S["routing_ablation"], S["all_summaries"], S["param_ledger"], S["blind_h3_records"]
    step_routers, r_sub, dnll_diagnostics = S["step_routers"], S["r_sub"], S["dnll_diagnostics"]

    print("\n=== Step 4C (Stage 3): Spatial-RandMask, LoRA-Bank, Probe A (k=256), Probe B (Stripped) ===", flush=True)
    # Run Controlled Iso-Parameter Adapter Ablations with SAME Thymic-Subspace Router: Spatial-RandMask & LoRA-Bank
    for fam, sum_key in [
        ("Spatial-RandMask", "Spatial-RandMask + Thymic-Subspace"),
        ("LoRA-Bank", "LoRA-Bank + Thymic-Subspace"),
    ]:
        cfg = tuned[fam]
        for sd in seeds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            mdl = Top8QwenContinualModel(base_model, fam, 5, k_primary, cfg["alpha"], dct_U, sd)
            if sum_key not in param_ledger:
                param_ledger[sum_key] = {"adapter_params": mdl.total_adapter_params(), "router_aux_params": r_sub.state_params(5, d_model), "total_persistent_params": mdl.total_adapter_params() + r_sub.state_params(5, d_model)}
            R_blind, R_or = [], []
            ms_list = []
            band_logits_va = [[None] * 5 for _ in range(5)]
            for t in range(5):
                ms = train_one_task(mdl, tasks[t]["train"], caches_tr[t], t, cfg["lr"], 0.0, 0.0, epochs, batch_size, sd, device)
                ms_list.append(ms)
                mdl.build_cache(t)
                for i in range(5):
                    l17, _ = eval_band_outputs(mdl, tasks[i]["val"], caches_va[i], verb_ids_t, t, t, device)
                    band_logits_va[i][t] = l17
                mdl.clear_cache()
                acc_r, _, _ = eval_routed_matrix(band_logits_va, None, tasks, caches_va, step_routers["Thymic-Subspace"][t], t)
                R_blind.append(acc_r)
                R_or.append([float((band_logits_va[i][i if i <= t else t].argmax(dim=1) == tasks[i]["val"]["global_y"]).float().mean().item()) for i in range(5)])
            met = compute_cl_metrics(R_blind)
            met["oracle_ACC"] = compute_cl_metrics(R_or)["ACC"]
            met["train_ms_per_step"] = round(float(np.mean(ms_list)), 2)
            met["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
            met["seed"] = sd
            all_summaries[sum_key].append(met)
            print(f"  [{sum_key} seed={sd}] Blind-ACC={met['ACC']:.2f}% | Oracle-ACC={met['oracle_ACC']:.2f}%", flush=True)
            mdl.restore_base()

    # Print full Step 4 summary table
    agg_main = {k: aggregate_unbiased(v) for k, v in all_summaries.items()}
    print("\n=== MAIN 3-SEED RESULTS SUMMARY (Task-Agnostic 17-Class Blind-ACC) ===", flush=True)
    for k, ag in agg_main.items():
        r_str = f" | Route={ag['Routing_ACC_mean']:5.1f}%" if "Routing_ACC_mean" in ag else ""
        print(f"  {k:40s} | ACC={ag['ACC_mean']:5.2f}±{ag['ACC_std_sample']:4.2f}% | BWT={ag['BWT_mean']:+6.2f}%{r_str}", flush=True)

    ttests_primary = paired_ttest_table(agg_main, "Chladni + Thymic-Subspace (m=16)")
    ttests_2stage = paired_ttest_table(agg_main, "Chladni(lam=0.2) + 2-Stage FreeEnergy")

    # ------------------------------------------------------------------
    # Probe A: Ultra-Sparse Percolation Probe (k=256 -> ~75% dead spatial rows, 3 seeds!)
    # ------------------------------------------------------------------
    print("\n=== Probe A: Ultra-Sparse Percolation Test (k=256 = 0.032% density, ~75% dead rows, 3 Seeds) ===", flush=True)
    perc_runs = {"Chladni (k=256)": [], "Spatial-RandMask (k=256)": []}
    for fam, p_key in [("Chladni", "Chladni (k=256)"), ("Spatial-RandMask", "Spatial-RandMask (k=256)")]:
        cfg = tuned_perc[fam]
        for sd in seeds:
            mdl = Top8QwenContinualModel(base_model, fam, 5, k_perc, cfg["alpha"], dct_U, sd)
            R_or = []
            band_l = [[None] * 5 for _ in range(5)]
            for t in range(5):
                train_one_task(mdl, tasks[t]["train"], caches_tr[t], t, cfg["lr"], 0.0, 0.0, epochs, batch_size, sd, device)
                for i in range(5):
                    band_l[i][t], _ = eval_band_outputs(mdl, tasks[i]["val"], caches_va[i], verb_ids_t, t, t, device)
                R_or.append([float((band_l[i][i if i <= t else t].argmax(dim=1) == tasks[i]["val"]["global_y"]).float().mean().item()) for i in range(5)])
            met = compute_cl_metrics(R_or)
            met["seed"] = sd
            perc_runs[p_key].append(met)
            mdl.restore_base()
        agp = aggregate_unbiased(perc_runs[p_key])
        print(f"  [Probe A] {p_key:26s} | Oracle-ACC={agp['ACC_mean']:5.2f}±{agp['ACC_std_sample']:4.2f}%", flush=True)
    perc_agg = {k: aggregate_unbiased(v) for k, v in perc_runs.items()}
    perc_ttest = paired_ttest_table(perc_agg, "Chladni (k=256)")
    print(f"  [Probe A Paired t-test] Chladni vs Spatial-RandMask (k=256): {perc_ttest}", flush=True)

    # ------------------------------------------------------------------
    # Probe B: Surface-Stripped Semantic Acid Test (Lowercased + No Punctuation: T2 SST-2 vs T3 Emotion)
    # ------------------------------------------------------------------
    print("\n=== Probe B: Surface-Stripped Semantic Acid Test (Lowercased + No-Punct T2 vs T3) ===", flush=True)
    _, _, per_task_offsets = verify_single_token_verbalizers(tok)
    s2_tr_strip = [(strip_surface_artifacts(t), y) for t, y in tasks[2]["train_raw"]]
    s2_va_strip = [(strip_surface_artifacts(t), y) for t, y in tasks[2]["val_raw"]]
    s3_tr_strip = [(strip_surface_artifacts(t), y) for t, y in tasks[3]["train_raw"]]
    s3_va_strip = [(strip_surface_artifacts(t), y) for t, y in tasks[3]["val_raw"]]
    c2_tr = extract_frozen_caches(base_model, encode_task_examples(s2_tr_strip, per_task_offsets[2], verb_ids, tok, 128), device)["h16_pool"]
    c2_va = extract_frozen_caches(base_model, encode_task_examples(s2_va_strip, per_task_offsets[2], verb_ids, tok, 128), device)["h16_pool"]
    c3_tr = extract_frozen_caches(base_model, encode_task_examples(s3_tr_strip, per_task_offsets[3], verb_ids, tok, 128), device)["h16_pool"]
    c3_va = extract_frozen_caches(base_model, encode_task_examples(s3_va_strip, per_task_offsets[3], verb_ids, tok, 128), device)["h16_pool"]

    probe_b = {}
    for name, robj in [
        ("Cosine-Proto (m=0)", CosineProtoRouter(None, 0)),
        ("BgSub-Cosine (m=16)", CosineProtoRouter(thymic_bg, 16)),
        ("Mahalanobis (Shrunk S_W)", MahalanobisRouter(d_model, 0.1)),
        ("Thymic-Subspace (m=16)", SubspaceRouter(thymic_bg, m=16, r_s=16)),
    ]:
        robj.fit_task(0, c2_tr)
        robj.fit_task(1, c3_tr)
        a2 = float((robj.predict(c2_va, 1) == 0).float().mean().item()) * 100
        a3 = float((robj.predict(c3_va, 1) == 1).float().mean().item()) * 100
        probe_b[name] = {"T2_sst2_stripped_acc": round(a2, 2), "T3_emotion_stripped_acc": round(a3, 2), "mean_acc": round((a2 + a3) / 2, 2)}
        print(f"  [Probe B Stripped T2 vs T3] {name:26s} -> Mean={(a2+a3)/2:5.2f}% (SST2={a2:.1f}%, Emo={a3:.1f}%)", flush=True)

    # Save 100% machine-generated full raw JSON
    final_payload = {
        "version": "self_resonant_llm_v2_audited",
        "backbone": model_id,
        "gpu": gpu_name,
        "dtype": str(dtype),
        "seeds": seeds,
        "config": {"k_primary": k_primary, "k_percolation": k_perc, "epochs": epochs, "batch_size": batch_size, "max_len": 128, "n_train": 2000, "n_val": 500, "adapted_layers": "16..23 (q_proj, o_proj)"},
        "unit_tests": unit_tests,
        "t0_hyperparam_tuning": {"primary_k1792": tuned, "percolation_k256": tuned_perc},
        "param_ledger": param_ledger,
        "routing_only_ablations": routing_ablation,
        "main_3seed_results": agg_main,
        "paired_ttests_vs_thymic_subspace": ttests_primary,
        "paired_ttests_vs_2stage_free_energy": ttests_2stage,
        "stage2_dnll_diagnostics_seed42": dnll_diagnostics,
        "probe_a_percolation_k256": {"methods": perc_agg, "paired_ttest": perc_ttest},
        "probe_b_surface_stripped_t2_vs_t3": probe_b,
        "probe_c_blind_h3_wikitext2": blind_h3_records,
    }
    (out_dir / "self_resonant_llm_results.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print("\nSELF_RESONANT_LLM_BENCHMARK_COMPLETE!", flush=True)
    return final_payload


def main():
    S = stage1_setup_and_baselines()
    stage2_chladni_and_free_energy(S)
    stage3_ablations_and_probes(S)


if __name__ == "__main__":
    main()
