"""Modern Mini-LLM Full-Lifecycle Lab (From Scratch to Alignment)
==============================================================
Implements the EXACT architecture and 4-stage training pipeline of modern LLMs
(LLaMA-3 / Qwen-3 / DeepSeek style), scaled to ~18M parameters so the entire
lifecycle converges visibly in ~5 minutes on a single Colab GPU!

Architecture (Modern Pre-Norm Decoder-Only Transformer):
  - RMSNorm (Pre-Norm)
  - RoPE (Rotary Position Embeddings)
  - GQA (Grouped-Query Attention) + Flash/SDPA Causal Attention
  - SwiGLU Feed-Forward Network
  - Weight Tying (Token Embedding <-> LM Head)

4 Training Stages Executed End-to-End:
  Stage 0: BPE Tokenizer Training (4,096 vocab on TinyStories)
  Stage 1: Pre-Training (Next-Token Prediction, AdamW, Cosine LR + Warmup, AMP)
  Stage 2: SFT (Supervised Fine-Tuning with Assistant-Only Loss Masking = -100)
  Stage 3: DPO (Direct Preference Optimization: Chosen vs Rejected Reward Margin)
"""

import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


# ==============================================================================
# 1. Model Configuration (~18M params — identical anatomy to LLaMA-3 / Qwen-3)
# ==============================================================================
@dataclass
class MiniLLMConfig:
    vocab_size: int = 4096
    max_seq_len: int = 256
    dim: int = 384            # Hidden dimension (d_model)
    n_layers: int = 8         # Transformer blocks
    n_heads: int = 6          # Query attention heads (head_dim = 64)
    n_kv_heads: int = 2       # Key/Value heads (GQA 3:1 ratio!)
    ffn_hidden_dim: int = 1024  # SwiGLU hidden size (~2.67 * dim)
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.0


# ==============================================================================
# 2. Modern Transformer Building Blocks (Pure PyTorch, Transparent Math)
# ==============================================================================
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in LLaMA / Qwen / DeepSeek)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_normed = x.float() * torch.rsqrt(norm + self.eps)
        return x_normed.type_as(x) * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0, device=None):
    """Precompute cos/sin rotary frequency tables for RoPE."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)  # (T, head_dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Position Embedding to Q or K tensor of shape (B, n_heads, T, head_dim)."""
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    # Interleave cos/sin to match pairs
    cos_full = torch.repeat_interleave(cos, 2, dim=-1)
    sin_full = torch.repeat_interleave(sin, 2, dim=-1)
    return (x * cos_full) + (rotated * sin_full)


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE and Flash/SDPA causal masking."""

    def __init__(self, cfg: MiniLLMConfig):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Inject relative position via RoPE on Q and K
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Repeat KV heads to match Q heads (GQA)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Hardware-accelerated Flash/Memory-Efficient Causal Attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU MLP: down(SiLU(gate(x)) * up(x)) — standard in LLaMA-3 / Qwen-3."""

    def __init__(self, cfg: MiniLLMConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.dim, cfg.ffn_hidden_dim, bias=False)
        self.w_up = nn.Linear(cfg.dim, cfg.ffn_hidden_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-Norm Residual Transformer Layer."""

    def __init__(self, cfg: MiniLLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = SwiGLUFeedForward(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniLLM(nn.Module):
    """Complete Decoder-Only Modern LLM."""

    def __init__(self, cfg: MiniLLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        # Weight Tying: share input embedding & output projection matrix
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor = None):
        x = self.tok_emb(input_ids)
        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 80, temperature: float = 0.75, top_k: int = 40, eos_id: int = None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_id is not None and int(next_id.item()) == eos_id:
                break
        return idx


# ==============================================================================
# 3. Stage 0: Train BPE Tokenizer From Scratch
# ==============================================================================
SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]


def train_bpe_tokenizer(texts: List[str], vocab_size: int, save_path: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<|pad|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, min_frequency=2)
    tok.train_from_iterator(texts, trainer=trainer)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(save_path))
    return tok


def sample_text(model: MiniLLM, tok: Tokenizer, prompt: str, device, max_new_tokens: int = 90) -> str:
    eos_id = tok.token_to_id("<|eos|>")
    ids = tok.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40, eos_id=eos_id)
    return tok.decode(out[0].tolist(), skip_special_tokens=False)


# ==============================================================================
# 4. Stage 1: Pre-Training (Next-Token Prediction)
# ==============================================================================
def build_token_stream(texts: List[str], tok: Tokenizer) -> torch.Tensor:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    all_ids: List[int] = []
    for t in texts:
        t = t.strip()
        if not t:
            continue
        all_ids.append(bos_id)
        all_ids.extend(tok.encode(t).ids)
        all_ids.append(eos_id)
    return torch.tensor(all_ids, dtype=torch.long)


def get_pretrain_batch(stream: torch.Tensor, batch_size: int, seq_len: int, device):
    ix = torch.randint(0, len(stream) - seq_len - 1, (batch_size,))
    x = torch.stack([stream[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([stream[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total_steps - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ==============================================================================
# 5. Stage 2: SFT (Supervised Fine-Tuning with Assistant-Only Loss Masking)
# ==============================================================================
def build_sft_dataset(stories: List[str], tok: Tokenizer, max_len: int) -> List[Tuple[List[int], List[int]]]:
    """Build instruction-following (prompt -> story/ending) pairs with -100 masking on user prompt."""
    eos_id = tok.token_to_id("<|eos|>")
    pairs = []
    for st in stories:
        st = st.strip()
        sents = [s.strip() for s in st.split(".") if len(s.strip()) > 15]
        if len(sents) < 3:
            continue
        first_sent = sents[0] + "."
        rest = ". ".join(sents[1:4]) + "."
        prompt_str = f"<|user|> Continue this short story warmly: {first_sent}\n<|assistant|> "
        prompt_ids = tok.encode(prompt_str).ids
        answer_ids = tok.encode(rest).ids + [eos_id]
        full = (prompt_ids + answer_ids)[: max_len + 1]
        if len(full) < 16:
            continue
        x = full[:-1]
        y = full[1:]
        # CRITICAL SFT MECHANISM: mask user prompt tokens with -100 so loss ONLY trains the assistant's reply!
        mask_len = min(len(prompt_ids) - 1, len(y))
        y_masked = [-100] * mask_len + y[mask_len:]
        pairs.append((x, y_masked))
    return pairs


def collate_padded(batch: List[Tuple[List[int], List[int]]], pad_id: int, device):
    max_t = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        pad_n = max_t - len(x)
        xs.append(x + [pad_id] * pad_n)
        ys.append(y + [-100] * pad_n)
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


# ==============================================================================
# 6. Stage 3: DPO (Direct Preference Optimization — Modern LLM Alignment!)
# ==============================================================================
def sequence_logprob(model: MiniLLM, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute sum of log-probabilities over non-masked (-100) answer tokens for each item in batch."""
    logits, _ = model(input_ids)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    mask = labels != -100
    safe_labels = labels.clamp(min=0)
    token_lp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * mask).sum(dim=-1)


def build_dpo_pairs(stories: List[str], tok: Tokenizer, max_len: int):
    """Build (prompt, chosen=warm complete ending, rejected=abrupt dull ending) preference triplets."""
    eos_id = tok.token_to_id("<|eos|>")
    bad_endings = [
        "Nothing happened after that. It was boring and everyone went away.",
        "Then it ended suddenly. Nobody cared at all.",
        "That is all. No one smiled and nothing mattered.",
        "It stopped right there. Everything stayed dark and empty.",
    ]
    triplets = []
    for i, st in enumerate(stories):
        sents = [s.strip() for s in st.strip().split(".") if len(s.strip()) > 15]
        if len(sents) < 3:
            continue
        prompt_str = f"<|user|> Continue this short story warmly: {sents[0]}.\n<|assistant|> "
        chosen_str = ". ".join(sents[1:4]) + " They smiled warmly and felt very happy together."
        rejected_str = bad_endings[i % len(bad_endings)]

        p_ids = tok.encode(prompt_str).ids
        c_full = (p_ids + tok.encode(chosen_str).ids + [eos_id])[: max_len + 1]
        r_full = (p_ids + tok.encode(rejected_str).ids + [eos_id])[: max_len + 1]

        def make_xy(full_ids):
            x = full_ids[:-1]
            y = full_ids[1:]
            m = min(len(p_ids) - 1, len(y))
            return x, [-100] * m + y[m:]

        triplets.append((make_xy(c_full), make_xy(r_full)))
    return triplets


# ==============================================================================
# 7. Main Execution: Run All 4 Stages, Log Metrics, Plot Curves, Save Artifacts
# ==============================================================================
def main():
    torch.manual_seed(42)
    random.seed(42)
    out_dir = Path("/content/llm_lab_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    # Native BF16 on Ampere+ (sm_80+: A100/L4/H100); native FP16 Tensor Cores on Turing (T4 sm_75)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Lab] Device: {gpu_name} | AMP dtype: {amp_dtype}", flush=True)

    # ------------------------------------------------------------------
    # Load Real Public Dataset (TinyStories from HuggingFace)
    # ------------------------------------------------------------------
    t0 = time.time()
    print("\n[Dataset] Loading roneneldan/TinyStories (25,000 train + 1,000 val stories)...", flush=True)
    ds_train = load_dataset("roneneldan/TinyStories", split="train[:25000]")
    ds_val = load_dataset("roneneldan/TinyStories", split="validation[:1000]")
    train_texts = [x["text"] for x in ds_train]
    val_texts = [x["text"] for x in ds_val]
    print(f"[Dataset] Loaded in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 0: Train BPE Tokenizer From Scratch
    # ------------------------------------------------------------------
    print("\n=== STAGE 0: Training 4,096-vocab BPE Tokenizer from scratch ===", flush=True)
    cfg = MiniLLMConfig()
    tok = train_bpe_tokenizer(train_texts[:15000], cfg.vocab_size, out_dir / "bpe_tokenizer.json")
    demo_enc = tok.encode("Once upon a time, a little silver wolf lived on a cliff.")
    print(f"[Tokenizer] Vocab={tok.get_vocab_size()} | Sample tokens={demo_enc.tokens[:12]}", flush=True)

    train_stream = build_token_stream(train_texts, tok)
    val_stream = build_token_stream(val_texts, tok)
    print(f"[Tokens] Train tokens: {len(train_stream):,} | Val tokens: {len(val_stream):,}", flush=True)

    # ------------------------------------------------------------------
    # Initialize Modern Transformer Model
    # ------------------------------------------------------------------
    model = MiniLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Model] MiniLLM initialized: {n_params / 1e6:.2f}M parameters (RoPE + GQA + SwiGLU + RMSNorm)", flush=True)

    samples_log: Dict[str, str] = {}
    test_pretrain_prompt = "<|bos|>Once upon a time, there was a little girl named Lily who"
    test_chat_prompt = "<|user|> Continue this short story warmly: Once upon a time, a little fox found a shiny blue stone in the forest.\n<|assistant|> "

    samples_log["0_untrained"] = sample_text(model, tok, test_pretrain_prompt, device)
    print(f"\n[Sample @ Step 0 (Untrained)]\n  {samples_log['0_untrained'][:260]}", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Pre-Training (Next-Token Prediction)
    # ------------------------------------------------------------------
    print("\n=== STAGE 1: Pre-Training (Next-Token Prediction) ===", flush=True)
    pretrain_steps = 1200
    batch_size = 32
    max_lr, min_lr, warmup = 1.2e-3, 1.2e-4, 80
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

    pretrain_history = {"step": [], "train_loss": [], "val_loss": [], "val_ppl": [], "lr": []}
    t_pre = time.time()

    for step in range(pretrain_steps):
        model.train()
        lr = cosine_lr(step, pretrain_steps, max_lr, min_lr, warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        xb, yb = get_pretrain_batch(train_stream, batch_size, cfg.max_seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            _, loss = model(xb, yb)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 100 == 0 or step == pretrain_steps - 1:
            model.eval()
            with torch.no_grad():
                v_losses = []
                for _ in range(10):
                    vx, vy = get_pretrain_batch(val_stream, batch_size, cfg.max_seq_len, device)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        _, vl = model(vx, vy)
                    v_losses.append(vl.item())
                v_loss = sum(v_losses) / len(v_losses)
                v_ppl = math.exp(min(v_loss, 20.0))
            pretrain_history["step"].append(step)
            pretrain_history["train_loss"].append(round(loss.item(), 4))
            pretrain_history["val_loss"].append(round(v_loss, 4))
            pretrain_history["val_ppl"].append(round(v_ppl, 2))
            pretrain_history["lr"].append(round(lr, 6))
            print(
                f"  [Pretrain] step {step:4d}/{pretrain_steps} | train_loss={loss.item():.4f} | "
                f"val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f} | lr={lr:.5f} | {time.time()-t_pre:.1f}s",
                flush=True,
            )
            if step == 300:
                samples_log["1_pretrain_step300"] = sample_text(model, tok, test_pretrain_prompt, device)

    samples_log["2_pretrain_final"] = sample_text(model, tok, test_pretrain_prompt, device)
    samples_log["2b_pretrain_on_chat_prompt"] = sample_text(model, tok, test_chat_prompt, device)
    print(f"\n[Sample @ Pretrain Final]\n  {samples_log['2_pretrain_final'][:300]}", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: SFT (Supervised Fine-Tuning with Assistant-Only Masking)
    # ------------------------------------------------------------------
    print("\n=== STAGE 2: SFT (Instruction Fine-Tuning + Loss Masking) ===", flush=True)
    sft_data = build_sft_dataset(train_texts[:3000], tok, cfg.max_seq_len)
    pad_id = tok.token_to_id("<|pad|>")
    sft_steps = 250
    sft_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)
    sft_history = {"step": [], "loss": []}
    t_sft = time.time()

    for step in range(sft_steps):
        model.train()
        batch = random.sample(sft_data, min(24, len(sft_data)))
        xb, yb = collate_padded(batch, pad_id, device)
        sft_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            _, loss = model(xb, yb)
        scaler.scale(loss).backward()
        scaler.unscale_(sft_opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(sft_opt)
        scaler.update()

        if step % 50 == 0 or step == sft_steps - 1:
            sft_history["step"].append(step)
            sft_history["loss"].append(round(loss.item(), 4))
            print(f"  [SFT] step {step:3d}/{sft_steps} | assistant_only_loss={loss.item():.4f} | {time.time()-t_sft:.1f}s", flush=True)

    samples_log["3_after_sft"] = sample_text(model, tok, test_chat_prompt, device)
    print(f"\n[Sample @ After SFT]\n  {samples_log['3_after_sft'][:300]}", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: DPO Alignment (Direct Preference Optimization)
    # ------------------------------------------------------------------
    print("\n=== STAGE 3: DPO Alignment (Chosen vs Rejected Preference Optimization) ===", flush=True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    dpo_pairs = build_dpo_pairs(train_texts[3000:4500], tok, cfg.max_seq_len)
    dpo_steps = 120
    beta = 0.1
    dpo_opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    dpo_history = {"step": [], "loss": [], "reward_margin": []}
    t_dpo = time.time()

    for step in range(dpo_steps):
        model.train()
        batch = random.sample(dpo_pairs, min(12, len(dpo_pairs)))
        c_x, c_y = collate_padded([b[0] for b in batch], pad_id, device)
        r_x, r_y = collate_padded([b[1] for b in batch], pad_id, device)

        dpo_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            pi_c = sequence_logprob(model, c_x, c_y)
            pi_r = sequence_logprob(model, r_x, r_y)
            with torch.no_grad():
                ref_c = sequence_logprob(ref_model, c_x, c_y)
                ref_r = sequence_logprob(ref_model, r_x, r_y)

            chosen_reward = beta * (pi_c - ref_c)
            rejected_reward = beta * (pi_r - ref_r)
            margin = (chosen_reward - rejected_reward).mean()
            dpo_loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()

        scaler.scale(dpo_loss).backward()
        scaler.unscale_(dpo_opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(dpo_opt)
        scaler.update()

        if step % 20 == 0 or step == dpo_steps - 1:
            dpo_history["step"].append(step)
            dpo_history["loss"].append(round(dpo_loss.item(), 4))
            dpo_history["reward_margin"].append(round(margin.item(), 4))
            print(
                f"  [DPO] step {step:3d}/{dpo_steps} | dpo_loss={dpo_loss.item():.4f} | "
                f"reward_margin(chosen-rejected)={margin.item():+.4f} | {time.time()-t_dpo:.1f}s",
                flush=True,
            )

    samples_log["4_after_dpo"] = sample_text(model, tok, test_chat_prompt, device)
    print(f"\n[Sample @ After DPO]\n  {samples_log['4_after_dpo'][:300]}", flush=True)

    # ------------------------------------------------------------------
    # Save Checkpoint, Metrics JSON & Publication-Quality Training Curves
    # ------------------------------------------------------------------
    ckpt_path = out_dir / "mini_llm_final.pt"
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict()}, ckpt_path)

    report = {
        "gpu": gpu_name,
        "params_millions": round(n_params / 1e6, 2),
        "config": asdict(cfg),
        "tokens_trained_pretrain": pretrain_steps * batch_size * cfg.max_seq_len,
        "pretrain_history": pretrain_history,
        "sft_history": sft_history,
        "dpo_history": dpo_history,
        "samples": samples_log,
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Plot 3-panel training curve dashboard
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")

    # Panel 1: Pretraining Loss
    axes[0].plot(pretrain_history["step"], pretrain_history["train_loss"], color="#38bdf8", lw=2, label="Train Loss")
    axes[0].plot(pretrain_history["step"], pretrain_history["val_loss"], color="#f59e0b", lw=2.2, marker="o", ms=4, label="Val Loss")
    axes[0].set_title("Stage 1: Pre-Training (Next-Token CE)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 2: SFT Assistant-Only Loss
    axes[1].plot(sft_history["step"], sft_history["loss"], color="#34d399", lw=2.2, marker="o", ms=5, label="Assistant-Only Loss")
    axes[1].set_title("Stage 2: SFT (Loss Masking = -100)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Masked CE Loss")
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 3: DPO Reward Margin
    axes[2].plot(dpo_history["step"], dpo_history["reward_margin"], color="#c084fc", lw=2.2, marker="s", ms=5, label="Reward Margin (Chosen - Rejected)")
    axes[2].axhline(0, color="#64748b", lw=1, linestyle=":")
    axes[2].set_title("Stage 3: DPO Alignment (Preference Margin)")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Implicit Reward Margin")
    axes[2].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.suptitle(
        f"Modern Mini-LLM ({n_params/1e6:.1f}M: RoPE + GQA + SwiGLU + RMSNorm) — Full 4-Stage Training on {gpu_name}",
        color="#f8fafc", fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\nALL_4_STAGES_COMPLETE! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
