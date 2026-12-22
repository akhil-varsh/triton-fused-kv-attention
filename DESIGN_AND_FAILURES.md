# Design Decisions, Profiling Diagnostics & Failure Post-Mortems

This document logs the **actual hardware bottlenecks, regressions, and architectural fixes** encountered while engineering `triton-fused-kv-attention` across two architectures:

* **NVIDIA Tesla T4 (`sm_75`)**: 40 SMs, 320 GB/s HBM, 65 TFLOPS FP16 Tensor Cores (PyTorch `2.11.0+cu130`, Triton `3.6.0`)

* **NVIDIA L40S (`sm_89`, AWS `g6e.xlarge`)**: 142 SMs, 864 GB/s HBM, 362 TFLOPS FP16 / 733 TFLOPS FP8 Tensor Cores (PyTorch `2.14.1+cu130`, Triton `3.8.0`)

## Failure #1: Naive 1-Row-Per-Block Fused RMSNorm+RoPE Left 76% of T4 Bandwidth Unused

### Symptom

Our first Triton kernel (`fused_qk_rmsnorm_rope_kernel` v1) beat PyTorch Eager by **5.95×–6.98×**, yet lost to `torch.compile` by **3.3×** (`3.621 ms` vs. `1.097 ms` at `S=4096`), achieving only **74.1 GB/s (23.2% of T4 peak)**.

### Root Cause

1. **Warp Underutilization:** Each thread block processed a single head vector (`HALF_D = 64` elements) using Triton's default `num_warps=4` (128 threads), leaving **50% of threads idle** on every load/compute/store instruction.

2. **Grid Launch & Transaction Overhead:** Launching `B * S * H = 4 * 4096 * 32 = 524,288` tiny blocks (256 bytes each) saturated the block scheduler rather than the GDDR6 memory controllers.

### Fix & Measured Impact

Refactored to **2D row-tiling** (`ROWS_PER_BLOCK` autotuned across `{8, 16, 32}` and `num_warps` across `{4, 8}`), streaming 4–8 KB of coalesced FP16 data per block:

* Latency at `S=4096`: **`3.621 ms → 1.134 ms` (3.19× kernel speedup, 19.0× vs. Eager)**

* HBM Bandwidth: **`74.1 GB/s (23.2%) → 236.7 GB/s (74.0% of T4 peak)`**, within **2–3%** of `torch.compile`.

## Failure #2: Un-Grouped GQA Decode Caused 4× Redundant HBM Traffic (`0.78×` vs. SDPA)

### Symptom

Our first INT4 Flash-Decoding kernel (`flash_decode_int4_stage1` v1) passed exact numerical parity (`0.000061` max abs error), but ran **slower than PyTorch FP16 SDPA** across all sequence lengths (`5.697 ms` vs. `4.422 ms` at `S=16384`, **0.78×**).

### Root Cause

1. **4× Redundant KV Reads:** Parallelizing over `(B * H_q, NUM_SPLITS)` forced all `GQA_RATIO = 4` query heads sharing a single KV head to independently load the exact same `K_packed` and `V_packed` tiles from HBM four separate times.

2. **Scattered Scale/Zero Loads:** Indexing scales via `grp_offs = offs_h // 16` issued 16× redundant scattered FP16 loads instead of a single coalesced `[BLOCK_N, 4]` load.

3. **Scalar CUDA Core Math:** Computing `QK^T` and `P @ V` via FP32 `tl.sum` bypassed T4's 65 TFLOPS FP16 Tensor Cores.

### Fix & Measured Impact

In **v2 (`flash_decode_int4_gqa_v2_stage1`)**:

* Changed grid to `(B * H_kv, NUM_SPLITS)`—loading all 4 GQA query heads once into registers (`[16, 64]` padded for Tensor Core alignment) and reading each `K`/`V` tile **once** per KV head.

* Loaded `[BLOCK_N, 4]` scales coalesced and broadcast in registers via `[BLOCK_N, 4, 16]` reshaping.

* Replaced scalar `tl.sum` with Tensor Core `tl.dot` (`hmma`).

* Result: Flipped from **`0.78×` (slower)** to **`1.14×` faster at 2K (`0.520 ms` vs. `0.593 ms`) and `1.11×` faster at 16K (`4.062 ms` vs. `4.509 ms`)** while using **3.20× less KV-cache VRAM**.

## Failure #3: Over-Splitting (`num_splits=32`, `BLOCK_N=16`) Regressed `v3` Below `v2` on T4

### Symptom

Attempting to reduce register pressure in **v3** by doubling `num_splits` from `16 → 32` and allowing `BLOCK_N=16` improved short-context `S=1024` (`0.494 ms → 0.385 ms`, **1.10×** vs. SDPA), but **regressed long contexts** (`4.062 ms → 5.771 ms` at `S=16384`).

### Root Cause

1. **Stage-2 Reduction Overhead:** Doubling `NUM_SPLITS` doubled intermediate SRAM/HBM traffic written to `Mid_even`, `Mid_odd`, and `Lse`, and doubled the Stage-2 reduction workload.

2. **Broken Software Pipelining:** At `BLOCK_N=16` with `num_stages=1`, the inner loop could no longer overlap HBM tile prefetches with Tensor Core math.

## Roofline Proof: Turing `sm_75` Software INT4 vs. Ada `sm_89` Native FP8

Plotting `v2`/`v3` on the T4 Roofline (`320 GB/s | 65 TFLOPS`) revealed that software-unpacked INT4 stalled at **20.7 GB/s (6.5% of T4 peak)** due to Turing instruction-issue overhead (3D `tl.reshape`, `uint8` shifts `& 0x0F` / `>> 4`, and 4× `tl.dot` calls per tile).

We hypothesized that moving to **Ada Lovelace (`sm_89`, AWS `g6e.xlarge` L40S)** with native `float8_e4m3fn` would eliminate every bit-unpacking instruction and cut `tl.dot` calls in half, pushing execution straight toward the hardware HBM roofline.

### Empirically Verified Roofline Jump (T4 INT4 vs. L40S Native FP8)

| Architecture & Kernel | Max Context Tested | Effective HBM BW | % of Hardware Peak | Speedup vs. PyTorch FP16 SDPA | 
| ----- | ----- | ----- | ----- | ----- | 
| T4 `sm_75` Software INT4 (`v2`) | 16,384 | 20.7 GB/s | 6.5% (of 320 GB/s) | 1.04× – 1.14× | 
| **L40S `sm_89` Native FP8** | **32,768** | **572.3 GB/s** | **66.2% (of 864 GB/s)** | **4.99× – 6.39×** | 

Removing software bit-unpacking lifted achieved HBM bandwidth by **27.6×** (`20.7 GB/s → 572.3 GB/s`) and raised decode speedups from `1.11×` to **`6.39×`** (`0.074 ms` vs. `0.474 ms` at `S=4096`; `0.484 ms` vs. `2.965 ms` at `S=32768`), confirming our Roofline diagnosis.

## Cloud Infrastructure Post-Mortem: AWS DLAMI NVML Driver/Library Mismatch

### Symptom

First execution on `g6e.xlarge` failed during PyTorch CUDA allocator initialization with `RuntimeError: NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED at PeerToPeerAccess.cpp:83`, and `nvidia-smi` reported `Failed to initialize NVML: Driver/library version mismatch (NVML library version: 620.70)`.

### Fix

Unattended package updates had upgraded the userspace NVML library ahead of the loaded kernel module; a single `sudo reboot` reloaded the matching kernel driver and resolved the crash immediately.

## Numerical Precision & Safety Verification

| Check | Hardware | Reference | Measured Max Abs Error | Status | 
| ----- | ----- | ----- | ----- | ----- | 
| Fused QK-RMSNorm + RoPE (v1 & v2) | T4 (`sm_75`) | PyTorch FP32 reference cast to FP16 | `0.003906` | PASS | 
| INT4 KV Quantizer (`G=32`) | T4 (`sm_75`) | Original FP16 K/V tensor | `22.13 dB` SNR (`0.06476` MAE) | PASS | 
| GQA INT4 Flash-Decode (v1, v2, v3) | T4 (`sm_75`) | Dequantized PyTorch SDPA | `0.000061` | PASS | 
| Paged INT4 Attention (`PAGE_SIZE=16`, shuffled) | T4 (`sm_75`) | Contiguous INT4 Flash-Decode | `0.000061` | PASS | 
| **GQA Native FP8 Flash-Decode** | **L40S (`sm_89`)** | **Dequantized PyTorch SDPA** | **`0.000122`** | **PASS** | 
