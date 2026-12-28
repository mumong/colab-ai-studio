#!/usr/bin/env python3
"""
Suite 1 (v2): Exact FP32 Unit Tests + Fair GPU Systems Scaling (d = 896 -> 12,288)
==================================================================================
Compares on real NVIDIA Tesla T4 GPU (FP16 activations):
  1. CR-SFM (k=256, 16x16 Sub-Rank-1): Tensor-Core Critical-Band + irfft + Recomputed Backward
  2. CR-SFM (k=2d, Rank-1 Parity): M = 2d/256 blocks of 16x16
  3. Materialized-FourierFT-FFT (REAL O(d^2 log d) 2D-DCT via separable irfft — NO O(d^3) strawman!)
  4. Legacy CSR SFM-PEFT (v1, k=2d): quantifies exact speedup & VRAM savings of v2
  5. VeRA-Bank (ICLR'24, k=256 shared frozen random projections + per-task scaling vector)
  6. LoRA-XS-Bank (r=16 -> 256 trainable params + per-layer frozen 2*16*d SVD basis)
  7. Fair Batched-Einsum LoRA-Bank (r=1, k=2d)

Benchmarks 3 realistic regimes across d in {896, 2048, 4096, 8192, 12288}:
  - 1A: Homogeneous Training Fwd+Bwd (B=16, L=128)
  - 1B: Heterogeneous Mixed-Batch Decode (B=32, L=1, 8 distinct tasks)
  - 1C: Heterogeneous Mixed-Batch Prefill (B=16, L=128, 8 distinct tasks)
"""

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/content")
import cochlear_sfm_core as csfm
import sfm_core as legacy_v1


class MaterializedFourierFTFFT(nn.Module):
    """FAIR algorithmic O(d^2 log d) materialized 2D-DCT FourierFT baseline (zero O(d^3) GEMM!)."""

    def __init__(self, d: int, k: int, n_tasks: int, alpha: float = 10.0, seed: int = 42):
        super().__init__()
        self.d, self.k, self.alpha = d, k, alpha
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(d * d, generator=g)[: n_tasks * k].view(n_tasks, k)
        self.register_buffer("u_all", perm // d, persistent=False)
        self.register_buffer("v_all", perm % d, persistent=False)
        self.coeffs = nn.ParameterList([nn.Parameter(torch.randn(k) * 0.01) for _ in range(n_tasks)])

    def forward_homo(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        S = torch.zeros((self.d, self.d), device=x.device, dtype=torch.float32)
        S[self.u_all[task_id], self.v_all[task_id]] = self.coeffs[task_id].float()
        # Real O(d^2 log d) separable 2D-iDCT via irfft!
        dW = (self.alpha * csfm.dct2d_ortho_fft(S)).to(x.dtype)
        return F.linear(x, dW)

    def forward_mixed(self, x: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for tid in torch.unique(task_ids).tolist():
            if tid < 0:
                continue
            m = (task_ids == tid)
            out[m] = self.forward_homo(x[m], tid)
        return out


class FairBatchedLoRABank(nn.Module):
    """Fair vectorized einsum Batched LoRA-Bank (r=1, k=2d)."""

    def __init__(self, d: int, n_tasks: int, rank: int = 1, alpha: float = 16.0):
        super().__init__()
        self.scale = alpha / float(rank)
        self.A = nn.Parameter(torch.randn(n_tasks, rank, d) * (1.0 / math.sqrt(d)))
        self.B = nn.Parameter(torch.randn(n_tasks, d, rank) * 0.01)

    def forward_homo(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.scale * F.linear(F.linear(x, self.A[task_id].to(x.dtype)), self.B[task_id].to(x.dtype))

    def forward_mixed(self, x: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        A_b = self.A[task_ids].to(x.dtype)
        B_b = self.B[task_ids].to(x.dtype)
        h = torch.einsum("bld,brd->blr", x, A_b)
        return self.scale * torch.einsum("blr,bdr->bld", h, B_b)


class VeRABank(nn.Module):
    """ICLR 2024 VeRA-d Bank at exact Sub-Rank-1 k=256 trainable params per task (frozen buffers in native dtype!)."""

    def __init__(self, d: int, n_tasks: int, rank: int = 256, alpha: float = 10.0, seed: int = 17, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.scale = alpha
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("A_frozen", (torch.randn(rank, d, generator=g) / math.sqrt(d)).to(dtype), persistent=False)
        self.register_buffer("B_frozen", (torch.randn(d, rank, generator=g) / math.sqrt(rank)).to(dtype), persistent=False)
        self.d_vecs = nn.Parameter(torch.ones(n_tasks, rank) * 0.01)

    def forward_homo(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        h = F.linear(x, self.A_frozen)
        h = h * self.d_vecs[task_id].to(x.dtype)
        return self.scale * F.linear(h, self.B_frozen)

    def forward_mixed(self, x: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.A_frozen)
        h = h * self.d_vecs[task_ids].to(x.dtype).unsqueeze(1)
        return self.scale * F.linear(h, self.B_frozen)


class LoRAXSBank(nn.Module):
    """LoRA-XS Bank (r=16 -> 256 trainable core params + per-layer frozen U_16, V_16 SVD basis in native dtype!)."""

    def __init__(self, d: int, n_tasks: int, rank: int = 16, alpha: float = 10.0, seed: int = 23, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.scale = alpha / float(rank)
        g = torch.Generator().manual_seed(seed)
        U = (torch.randn(d, rank, generator=g) / math.sqrt(d)).to(dtype)
        V = (torch.randn(rank, d, generator=g) / math.sqrt(d)).to(dtype)
        self.register_buffer("U_frozen", U, persistent=False)
        self.register_buffer("V_frozen", V, persistent=False)
        self.R = nn.Parameter(torch.randn(n_tasks, rank, rank) * 0.01)

    def forward_homo(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        h = F.linear(x, self.V_frozen)
        h = F.linear(h, self.R[task_id].to(x.dtype))
        return self.scale * F.linear(h, self.U_frozen)

    def forward_mixed(self, x: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.V_frozen)
        R_b = self.R[task_ids].to(x.dtype)
        h = torch.einsum("blr,bor->blo", h, R_b)
        return self.scale * F.linear(h, self.U_frozen)


def bench_gpu(fn, warmup: int = 3, iters: int = 10) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_extra_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2))
        return {"status": "OK", "latency_ms": round(ms, 3), "peak_extra_vram_mb": round(peak_extra_mb, 2)}
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"status": "OOM", "latency_ms": None, "peak_extra_vram_mb": None}


def run_suite1() -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Suite 1 requires CUDA GPU!"
    gpu_name = torch.cuda.get_device_name(0)
    major_cc = torch.cuda.get_device_capability(0)[0]
    dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
    print(f"=== Suite 1 (v2): Systems Scaling vs O(d^2 log d) 2D-FFT on {gpu_name} ({dtype}) ===", flush=True)

    # Exact FP32 unit tests before any timing!
    ut_896 = csfm.verify_cochlear_sfm_equivalence(d=896, b=16, M=4, device=device)
    ut_1536 = csfm.verify_cochlear_sfm_equivalence(d=1536, b=16, M=4, device=device)
    print(f"  [Unit Test d=896 ] PASS: fwd={ut_896['fwd_max_abs_err']}, idct_irfft={ut_896['idct1d_irfft_max_abs_err']}, odd513={ut_896['idct1d_odd513_max_abs_err']}, probe_rel={ut_896['probe_energy_rel_err']}", flush=True)
    print(f"  [Unit Test d=1536] PASS: fwd={ut_1536['fwd_max_abs_err']}, sym={ut_1536['sympathetic_max_abs_err']}, wd_drift={ut_1536['adamw_wd01_frozen_drift']}", flush=True)

    dims = [896, 2048, 4096, 8192, 12288]
    n_tasks = 8
    results = {}

    for d in dims:
        k_r1 = 2 * d
        M_r1 = k_r1 // 256  # exact integer for ALL d in {896, 2048, 4096, 8192, 12288}!
        assert M_r1 * 256 == k_r1
        print(f"\n--- d = {d} (Sub-Rank-1 k=256 [1x16x16], Rank-1 k={k_r1} [{M_r1}x16x16]) ---", flush=True)

        x_tr = torch.randn(16, 128, d, device=device, dtype=dtype)
        x_dec = torch.randn(32, 1, d, device=device, dtype=dtype)
        tids_dec = torch.arange(32, device=device) % n_tasks
        x_pre = torch.randn(16, 128, d, device=device, dtype=dtype)
        tids_pre = torch.arange(16, device=device) % n_tasks

        dummy = nn.Linear(d, d, bias=False).to(device=device, dtype=dtype)
        for p in dummy.parameters():
            p.requires_grad = False

        dim_rec = {
            "d": d, "k_subrank1": 256, "k_rank1": k_r1,
            "dense_dW_fp32_mb": round(d * d * 4 / (1024 ** 2), 2),
            "lora_xs_frozen_svd_per_layer_mb": round(2 * 16 * d * 2 / (1024 ** 2), 3),
            "vera_shared_basis_mb": round(2 * 256 * d * 2 / (1024 ** 2), 3),
            "train_B16_L128": {}, "decode_B32_L1_8tasks": {}, "prefill_B16_L128_8tasks": {},
        }

        def _measure_all(name: str, builder, is_v1: bool = False):
            mod = builder()
            # 1A: Train
            def f_tr():
                mod.zero_grad(set_to_none=True)
                x = x_tr.detach().clone().requires_grad_(True)
                if hasattr(mod, "delta_forward_homogeneous"):
                    y = mod.delta_forward_homogeneous(x, 0)
                else:
                    y = mod.forward_homo(x, 0)
                y.sum().backward()
            r_tr = bench_gpu(f_tr, warmup=2, iters=6 if d >= 8192 else 10)
            dim_rec["train_B16_L128"][name] = r_tr

            # 1B: Decode
            def f_dec():
                with torch.no_grad():
                    if hasattr(mod, "delta_forward_mixed_batch"):
                        mod.delta_forward_mixed_batch(x_dec, tids_dec)
                    else:
                        mod.forward_mixed(x_dec, tids_dec)
            r_dec = bench_gpu(f_dec, warmup=3, iters=10 if d >= 8192 else 20)
            dim_rec["decode_B32_L1_8tasks"][name] = r_dec

            # 1C: Prefill
            def f_pre():
                with torch.no_grad():
                    if hasattr(mod, "delta_forward_mixed_batch"):
                        mod.delta_forward_mixed_batch(x_pre, tids_pre)
                    else:
                        mod.forward_mixed(x_pre, tids_pre)
            r_pre = bench_gpu(f_pre, warmup=2, iters=6 if d >= 8192 else 10)
            dim_rec["prefill_B16_L128_8tasks"][name] = r_pre

            print(f"  {name:34s} | Tr: {str(r_tr['latency_ms']):>8s}ms/{str(r_tr['peak_extra_vram_mb']):>6s}MB | Dec: {str(r_dec['latency_ms']):>8s}ms/{str(r_dec['peak_extra_vram_mb']):>6s}MB | Pre: {str(r_pre['latency_ms']):>8s}ms/{str(r_pre['peak_extra_vram_mb']):>6s}MB", flush=True)
            del mod
            gc.collect()
            torch.cuda.empty_cache()

        _measure_all("CT-SFM Hair-Cell (k=256)", lambda: csfm.TonotopicHairCellLayer(dummy, n_tasks, 256, 10.0, 42, True, False).to(device))
        _measure_all("CT-SFM Hair-Cell (k=2d, R1)", lambda: csfm.TonotopicHairCellLayer(dummy, n_tasks, k_r1, 10.0, 42, True, False).to(device))
        _measure_all("CR-SFM Block (k=256, 16x16)", lambda: csfm.CochlearSFMLayer(dummy, n_tasks, 16, 1, 10.0, 42, True, False).to(device))
        _measure_all("Legacy CSR SFM-PEFT (v1, k=2d)", lambda: legacy_v1.MatrixFreeSFMLayer(dummy, n_tasks, k_r1, 10.0, 42, True).to(device), is_v1=True)
        _measure_all("Materialized-FourierFT-FFT (O(d^2logd))", lambda: MaterializedFourierFTFFT(d, 256, n_tasks, 10.0, 42).to(device))
        _measure_all("LoRA-XS-Bank (r=16, k=256)", lambda: LoRAXSBank(d, n_tasks, 16, 10.0, 23, dtype=dtype).to(device))
        _measure_all("VeRA-Bank (r=256, k=256)", lambda: VeRABank(d, n_tasks, 256, 10.0, 17, dtype=dtype).to(device))
        _measure_all("Batched-Einsum LoRA-Bank (r=1)", lambda: FairBatchedLoRABank(d, n_tasks, 1, 16.0).to(device))

        results[str(d)] = dim_rec

    out_dir = Path("/content/cochlear_sfm_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": "suite1_systems_v2_vs_fft2d",
        "gpu": gpu_name, "dtype": str(dtype),
        "unit_tests": {"d896": ut_896, "d1536": ut_1536},
        "scaling_by_dim": results,
    }
    (out_dir / "suite1_systems_v2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSUITE1_SYSTEMS_V2_COMPLETE!", flush=True)
    return payload


if __name__ == "__main__":
    run_suite1()
