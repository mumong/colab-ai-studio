"""
Benchmark 1: Systems Scaling & Exact Equivalence (d = 896 -> 12,288, 0.5B to 600B Dimensions)
=============================================================================================
Measures real GPU peak extra VRAM (MB) and wall-clock latency (ms) across hidden sizes
d in {896, 2048, 4096, 8192, 12288} (k = 2d = exact Rank-1 LoRA iso-parameter budget):
  1A. Homogeneous Training Step (Fwd + Bwd, B=16, L=128):
      Materialized-FourierFT (U^T S U) vs Matrix-Free SFM-PEFT (CSR+Makhoul) vs LoRA (r=1) vs Spatial-RandMask (CSR)
  1B. Heterogeneous Mixed-Batch Decode (B=32, L=1, 8 distinct tasks in 1 batch) & Prefill (B=16, L=128, 8 tasks):
      Materialized-FourierFT vs Matrix-Free SFM-PEFT vs FAIR Batched-Einsum LoRA-Bank (S-LoRA style)!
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

sys.path.insert(0, "/content")
import sfm_core as core


class MaterializedFourierFTDelta(nn.Module):
    """Baseline FourierFT (ICML 2024): materializes dense d x d ΔW = alpha * U^T S U every step."""

    def __init__(self, d: int, n_tasks: int, k: int, alpha: float, device: torch.device):
        super().__init__()
        self.d = d
        self.alpha = alpha
        self.register_buffer("U", core.make_dct2_1d_ortho_dense(d, device=device))
        g = torch.Generator().manual_seed(42)
        perm = torch.randperm(d * d, generator=g)[: n_tasks * k].view(n_tasks, k)
        self.register_buffer("u_all", (perm // d).to(device))
        self.register_buffer("v_all", (perm % d).to(device))
        self.coeffs = nn.ParameterList([nn.Parameter(torch.randn(k, device=device) * 0.01) for _ in range(n_tasks)])

    def forward_homo(self, x: torch.Tensor, tid: int) -> torch.Tensor:
        S = torch.zeros((self.d, self.d), device=x.device, dtype=torch.float32)
        S[self.u_all[tid], self.v_all[tid]] = self.coeffs[tid].float()
        dW = (self.alpha * (self.U.t() @ S @ self.U)).to(x.dtype)
        return F.linear(x, dW)

    def forward_mixed(self, x: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        # Must materialize each unique task's dense d x d matrix and apply to matching batch rows
        out = torch.zeros_like(x)
        for tid in torch.unique(task_ids).tolist():
            m = (task_ids == tid)
            out[m] = self.forward_homo(x[m], tid)
        return out


class FairBatchedLoRABankDelta(nn.Module):
    """Fair S-LoRA/Punica-style Rank-1 LoRA-Bank using batched einsum (O(BL d) FLOPs, zero strawman!)."""

    def __init__(self, d: int, n_tasks: int, alpha: float, device: torch.device):
        super().__init__()
        self.d = d
        self.alpha = alpha
        self.A = nn.Parameter(torch.randn(n_tasks, d, device=device) * (1.0 / math.sqrt(d)))
        self.B = nn.Parameter(torch.randn(n_tasks, d, device=device) * 0.01)

    def forward_homo(self, x: torch.Tensor, tid: int) -> torch.Tensor:
        a = self.A[tid].to(x.dtype)
        b = self.B[tid].to(x.dtype)
        return self.alpha * torch.einsum("bld,d,e->ble", x, a, b)

    def forward_mixed(self, x: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        # Fair batched einsum across heterogeneous tasks in 1 fused kernel!
        a_b = self.A[task_ids].to(x.dtype)  # (B, d)
        b_b = self.B[task_ids].to(x.dtype)  # (B, d)
        proj = torch.einsum("bld,bd->bl", x, a_b)  # (B, L)
        return self.alpha * torch.einsum("bl,bd->bld", proj, b_b)


def measure_op(fn, device: torch.device, warmup: int = 3, iters: int = 10) -> dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
    else:
        base_mem = 0
    try:
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_extra_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 ** 2)
        else:
            peak_extra_mb = 0.0
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        return {"status": "OK", "latency_ms": round(ms, 3), "peak_extra_vram_mb": round(max(peak_extra_mb, 0.0), 2)}
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"status": "OOM", "latency_ms": None, "peak_extra_vram_mb": None}


def main():
    out_dir = Path("/content/sfm_paper_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    major_cc = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    dtype = torch.bfloat16 if (device.type == "cuda" and major_cc >= 8) else (torch.float16 if device.type == "cuda" else torch.float32)
    print(f"=== Benchmark 1: Systems Scaling on {gpu_name} (dtype={dtype}) ===", flush=True)

    # Mandatory Exact Numerical Equivalence Unit Tests (both d=896 and d=1536!)
    ut_896 = core.verify_matrix_free_equivalence(d=896, k=1792, device=device)
    ut_1536 = core.verify_matrix_free_equivalence(d=1536, k=3072, device=device)
    print(f"  [Unit Test d=896 PASS]  fwd={ut_896['matrix_free_vs_dense_fwd_max_err']:.2e}, gx={ut_896['matrix_free_vs_dense_grad_x_max_err']:.2e}, gc={ut_896['matrix_free_vs_dense_grad_c_max_err']:.2e}", flush=True)
    print(f"  [Unit Test d=1536 PASS] fwd={ut_1536['matrix_free_vs_dense_fwd_max_err']:.2e}, gx={ut_1536['matrix_free_vs_dense_grad_x_max_err']:.2e}, gc={ut_1536['matrix_free_vs_dense_grad_c_max_err']:.2e}", flush=True)

    dims = [896, 2048, 4096, 8192, 12288]
    n_tasks = 8
    scaling_results = {}

    for d in dims:
        k = 2 * d  # Exact Rank-1 LoRA iso-parameter match at every hidden dimension!
        print(f"\n--- Dimension d={d} (k={k} = Rank-1 LoRA) ---", flush=True)
        d_rec = {"d": d, "k": k, "dense_matrix_fp32_mb": round(d * d * 4 / (1024 ** 2), 2), "adapter_params_per_task_kb": round(k * 4 / 1024, 2)}

        # Allocate tiny dummy base linear? No — measure pure adapter delta cost cleanly so base d x d doesn't hide adapter OOM!
        dummy_base = nn.Linear(1, 1, bias=False)
        # Construct Matrix-Free SFM-PEFT & Spatial-RandMask directly without giant base linear
        sfm_dct = core.MatrixFreeSFMLayer(nn.Linear(d, d, bias=False), n_tasks, k, 10.0, seed=42, use_dct=True)
        sfm_dct.base = nn.Identity()  # free dummy base!
        sfm_dct = sfm_dct.to(device)
        with torch.no_grad():
            for t in range(n_tasks):
                sfm_dct.coeffs[t].normal_(0.0, 0.01)

        sfm_sp = core.MatrixFreeSFMLayer(nn.Linear(d, d, bias=False), n_tasks, k, 10.0, seed=42, use_dct=False)
        sfm_sp.base = nn.Identity()
        sfm_sp = sfm_sp.to(device)
        with torch.no_grad():
            for t in range(n_tasks):
                sfm_sp.coeffs[t].normal_(0.0, 0.01)

        lora = FairBatchedLoRABankDelta(d, n_tasks, 10.0, device)

        # Build Materialized-FourierFT carefully (may OOM at d=12288 on 16GB T4!)
        try:
            mat_ft = MaterializedFourierFTDelta(d, n_tasks, k, 10.0, device)
            mat_init_mb = (d * d * 4) / (1024 ** 2)  # persistent U buffer
        except torch.cuda.OutOfMemoryError:
            mat_ft = None
            mat_init_mb = None
            gc.collect()
            torch.cuda.empty_cache()

        # 1A: Homogeneous Training (Fwd + Bwd, B=16, L=128)
        x_tr = torch.randn(16, 128, d, device=device, dtype=dtype, requires_grad=True)
        g_tr = torch.randn(16, 128, d, device=device, dtype=dtype)

        def run_train(fn_fwd, params):
            x_tr.grad = None
            for p in params:
                p.grad = None
            y = fn_fwd(x_tr)
            (y * g_tr).sum().backward()

        d_rec["train_homo_B16_L128"] = {
            "Matrix-Free SFM-PEFT (CSR+DCT)": measure_op(lambda: run_train(lambda z: sfm_dct.delta_forward_homogeneous(z, 0), [sfm_dct.coeffs[0]]), device),
            "Spatial-RandMask (CSR)": measure_op(lambda: run_train(lambda z: sfm_sp.delta_forward_homogeneous(z, 0), [sfm_sp.coeffs[0]]), device),
            "LoRA (r=1)": measure_op(lambda: run_train(lambda z: lora.forward_homo(z, 0), [lora.A, lora.B]), device),
            "Materialized-FourierFT (U^T S U)": (
                measure_op(lambda: run_train(lambda z: mat_ft.forward_homo(z, 0), [mat_ft.coeffs[0]]), device)
                if mat_ft is not None else {"status": "OOM_INIT", "latency_ms": None, "peak_extra_vram_mb": None}
            ),
        }
        if mat_ft is not None and d_rec["train_homo_B16_L128"]["Materialized-FourierFT (U^T S U)"]["status"] == "OK":
            # Add persistent U matrix memory (d^2 FP32) to materialized extra VRAM!
            d_rec["train_homo_B16_L128"]["Materialized-FourierFT (U^T S U)"]["persistent_U_vram_mb"] = round(mat_init_mb, 2)

        # 1B: Heterogeneous Mixed-Batch Autoregressive Decode (B=32, L=1, 8 distinct tasks!)
        x_dec = torch.randn(32, 1, d, device=device, dtype=dtype)
        tids_dec = torch.arange(32, device=device, dtype=torch.long) % n_tasks
        with torch.no_grad():
            d_rec["infer_mixed_decode_B32_L1_8tasks"] = {
                "Matrix-Free SFM-PEFT (Mixed-Batch)": measure_op(lambda: sfm_dct.delta_forward_mixed_batch(x_dec, tids_dec), device),
                "Fair Batched-Einsum LoRA-Bank (r=1)": measure_op(lambda: lora.forward_mixed(x_dec, tids_dec), device),
                "Materialized-FourierFT (8-Task Loop)": (
                    measure_op(lambda: mat_ft.forward_mixed(x_dec, tids_dec), device)
                    if mat_ft is not None else {"status": "OOM_INIT", "latency_ms": None, "peak_extra_vram_mb": None}
                ),
            }

        # 1C: Heterogeneous Mixed-Batch Prefill (B=16, L=128, 8 distinct tasks!)
        x_pre = torch.randn(16, 128, d, device=device, dtype=dtype)
        tids_pre = torch.arange(16, device=device, dtype=torch.long) % n_tasks
        with torch.no_grad():
            d_rec["infer_mixed_prefill_B16_L128_8tasks"] = {
                "Matrix-Free SFM-PEFT (Mixed-Batch)": measure_op(lambda: sfm_dct.delta_forward_mixed_batch(x_pre, tids_pre), device),
                "Fair Batched-Einsum LoRA-Bank (r=1)": measure_op(lambda: lora.forward_mixed(x_pre, tids_pre), device),
                "Materialized-FourierFT (8-Task Loop)": (
                    measure_op(lambda: mat_ft.forward_mixed(x_pre, tids_pre), device)
                    if mat_ft is not None else {"status": "OOM_INIT", "latency_ms": None, "peak_extra_vram_mb": None}
                ),
            }

        for section in ("train_homo_B16_L128", "infer_mixed_decode_B32_L1_8tasks", "infer_mixed_prefill_B16_L128_8tasks"):
            row = " | ".join(
                f"{k_m.split()[0]}={v['latency_ms']}ms/{v['peak_extra_vram_mb']}MB"
                for k_m, v in d_rec[section].items()
            )
            print(f"  [{section:34s}] {row}", flush=True)

        scaling_results[str(d)] = d_rec
        del sfm_dct, sfm_sp, lora, mat_ft, x_tr, g_tr, x_dec, x_pre
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "benchmark": "bench1_systems_scaling",
        "gpu": gpu_name,
        "dtype": str(dtype),
        "unit_tests": {"d896": ut_896, "d1536": ut_1536},
        "scaling_by_dim": scaling_results,
    }
    (out_dir / "bench1_systems.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nBENCH1_SYSTEMS_COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
