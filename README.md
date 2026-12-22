# Custom Triton Fused INT4/FP8 KV-Cache Attention Kernels

[[https://img.shields.io/badge/Kaggle-Run%20T4%20Notebook-20BEFF?logo=kaggle&logoColor=white]](https://www.kaggle.com/code/akhilvarsh/triton-fused-kv-attention)
[[https://img.shields.io/badge/GPU-L40S%20(sm__89]%20%7C%20T4%20(sm__75)-76B900?logo=nvidia&logoColor=white)](#key-results-summary)
[[https://img.shields.io/badge/OpenAI%20Triton-3.6%20%2F%203.8-blue]](#detailed-benchmarks)

Custom **OpenAI Triton** GPU kernels for bandwidth-bound LLM inference primitives—implementing **Fused QK-RMSNorm + RoPE**, **Asymmetric Group-Wise INT4 & FP8 KV-Cache Quantization**, **2-Stage Split-K GQA Flash-Decoding**, and **PagedAttention `block_tables` Indirection**—benchmarked and roofline-profiled across **NVIDIA L40S (`sm_89`)** and **NVIDIA Tesla T4 (`sm_75`)**.

> **Interactive Notebook:** Explore and reproduce the full Tesla T4 (`sm_75`) kernel ladder, parity tests, and Roofline plot on **[Kaggle — `triton-fused-kv-attention`](https://www.kaggle.com/code/akhilvarsh/triton-fused-kv-attention)**.

---

## Key Results Summary

| Kernel / Module | Hardware | Baseline | Custom Triton | Gain / Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Native FP8 GQA Flash-Decode** (`bench_fp8_sm89.py`) | **NVIDIA L40S (`sm_89`)** | GQA-native FP16 SDPA (`enable_gqa=True`) | Native `tl.float8e4nv` `tl.dot` (per-tensor scale) | **1.70×–1.93× speedup** · **522.5 GB/s** · **4.18 TFLOPS** |
| **Dynamic FP8 GQA Flash-Decode** (`bench_l40s_fp8.py`) | **NVIDIA L40S (`sm_89`)** | Pre-expanded FP16 SDPA (`repeat_interleave`) | Per-token FP8 (`float8_e4m3fn` → FP16 `tl.dot`) | **4.99×–6.39× speedup** · **572.3 GB/s (66.2% peak at 32K)** · `0.000122` max err |
| **Fused QK-RMSNorm + RoPE (v2)** | NVIDIA Tesla T4 (`sm_75`) | `21.553 ms` (Eager) / `1.097 ms` (`torch.compile`) | **`1.134 ms`** (`S=4096, B=4, H=32, D=128`) | **19.0× vs. Eager** · **236.7 GB/s (74.0% peak)** · `0.003906` max err |
| **Group-Wise INT4 KV Packer** | NVIDIA Tesla T4 (`sm_75`) | `33.55 MB` (FP16 KV, `S=4096`) | **`10.49 MB`** (packed `uint8` + scale/zero, `G=32`) | **3.20× VRAM compression** · `22.13 dB` SNR |
| **GQA INT4 Flash-Decode (v2)** | NVIDIA Tesla T4 (`sm_75`) | `0.593 ms` (2K) / `4.509 ms` (16K) FP16 SDPA | **`0.520 ms` (2K) / `4.062 ms` (16K)** | **1.14× (2K) / 1.11× (16K)** · `0.000061` max err |
| **Paged INT4 Attention** | NVIDIA Tesla T4 (`sm_75`) | Contiguous INT4 Flash-Decode (`PAGE_SIZE=16`) | Randomized `block_tables` indirection | **`0.000061` max abs error** (exact parity) |

---

## Why Both L40S FP8 Baselines Are Reported

On a memory-bandwidth-bound decode kernel, **FP8 cuts KV-cache bytes by 2× vs. FP16**, so the theoretical speedup ceiling against an optimal GQA-native FP16 baseline is **~2.0×**. Reporting both baselines isolates exactly where every millisecond comes from:

1. **Fair Hardware-Limit Baseline (`bench/bench_fp8_sm89.py`):** Compares a true native **`tl.float8e4nv` Tensor Core `tl.dot`** kernel (zero FP16 cast in the inner loop, static per-tensor scales) directly against **`F.scaled_dot_product_attention(..., enable_gqa=True)`**, which avoids materializing expanded KV heads in HBM. Result: **1.70×–1.93× speedup** (**522.5 GB/s**, **4.18 TFLOPS**) — right near the ~2.0× theoretical ceiling.
2. **Materialized-KV Baseline (`bench/bench_l40s_fp8.py`):** Compares a **per-token dynamically scaled** FP8 kernel (`float8_e4m3fn` → FP16 before `tl.dot`, folding V-scales into softmax weights `p`) against pre-expanded FP16 SDPA (`repeat_interleave(4)`). Because expanding KV heads multiplies memory traffic by the GQA ratio (4×) on top of FP16 vs. FP8, speedups reach **4.99×–6.39×** (**572.3 GB/s**, **66.2% of L40S 864 GB/s peak** at 32K).

---

## Architecture & Engineering Highlights

1. **Native Hardware FP8 GQA Flash-Decoding (`bench/bench_fp8_sm89.py` & `kernels/fused_fp8_flash_decode.py`)**
   - Uses 2-stage Split-K parallelization over `(B * H_kv, NUM_SPLITS)` so all `GQA_RATIO=4` query heads share one HBM load of `K` and `V` (`2.0×` KV VRAM reduction).
   - `bench_fp8_sm89.py` executes `tl.dot(q_fp8, k_fp8, out_dtype=tl.float32)` and `tl.dot(p_fp8, v_fp8, out_dtype=tl.float32)` natively on Ada Lovelace (`sm_89`) FP8 Tensor Cores; `bench_l40s_fp8.py` adds dynamic per-token scaling (`amax / 448.0`) up to 32K context.

2. **Fused QK-RMSNorm + Half-Split RoPE (`kernels/fused_rmsnorm_rope.py`)**
   - Eliminates intermediate HBM write-backs between per-head RMSNorm and RoPE rotation by keeping normalized vectors in FP32 registers before a single coalesced FP16 store.
   - 2D row-tiling (`ROWS_PER_BLOCK` autotuned over `{8, 16, 32}`) lifted effective HBM bandwidth from **74.1 GB/s (23.2%) → 236.7 GB/s (74.0% of T4 320 GB/s peak)**.

3. **Asymmetric Group-Wise INT4 KV-Cache Quantization & GQA Split-K Decode (`kernels/kv_quant.py`, `kernels/fused_int4_flash_decode.py`)**
   - Packs two adjacent 4-bit integers (`even` low nibble, `odd` high nibble) into `uint8` with per-group (`G=32`) FP16 scales/zeros, reducing KV-cache VRAM by **3.20×** (`22.13 dB` SNR).

4. **PagedAttention `block_tables` Indirection (`kernels/paged_kv_attention.py`)**
   - Translates logical sequence pages to shuffled physical KV pool blocks on the fly, matching vLLM's non-contiguous memory management with `0.000061` numerical parity.

---

## Detailed Benchmarks

### 1. Dynamic Per-Token FP8 Flash-Decoding on NVIDIA L40S (`sm_89`, `bench/bench_l40s_fp8.py`)
*Baseline: pre-expanded FP16 SDPA (`repeat_interleave(4)`) · PyTorch `2.14.1+cu130`, Triton `3.8.0` · Max err: `0.000122`*

| SeqLen | PyTorch FP16 SDPA | Triton FP8 (L40S) | Speedup vs. SDPA | Effective FP8 HBM BW (% of 864 GB/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.135 ms | **0.027 ms** | **4.99×** | 320.0 GB/s (37.0%) |
| 2048 | 0.259 ms | **0.043 ms** | **5.97×** | 399.0 GB/s (46.2%) |
| 4096 | 0.474 ms | **0.074 ms** | **6.39×** | 466.2 GB/s (54.0%) |
| 8192 | 0.831 ms | **0.139 ms** | **5.99×** | 498.9 GB/s (57.7%) |
| 16384 | 1.543 ms | **0.265 ms** | **5.82×** | 522.1 GB/s (60.4%) |
| 32768 | 2.965 ms | **0.484 ms** | **6.13×** | **572.3 GB/s (66.2%)** |

*(For the GQA-native `enable_gqa=True` baseline using native `tl.float8e4nv` `tl.dot`, run `python bench/bench_fp8_sm89.py` — recorded summary: **1.70×–1.93× speedup**, **522.5 GB/s**, **4.18 TFLOPS**.)*

### 2. Fused QK-RMSNorm + RoPE on Tesla T4 (`sm_75`, PyTorch `2.11.0+cu130`, Triton `3.6.0`)

| SeqLen | PyTorch Eager | `torch.compile` | Triton v1 (1 row/blk) | Triton v2 (2D-tiled) | v2 Speedup vs. Eager | v2 HBM BW (% of 320 GB/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2.869 ms | 0.145 ms | 0.412 ms | **0.148 ms** | **19.4×** | 226.5 GB/s (70.8%) |
| 1024 | 5.439 ms | 0.283 ms | 0.779 ms | **0.289 ms** | **18.8×** | 231.9 GB/s (72.5%) |
| 2048 | 10.819 ms | 0.557 ms | 1.714 ms | **0.574 ms** | **18.8×** | 233.7 GB/s (73.0%) |
| 4096 | 21.553 ms | 1.097 ms | 3.621 ms | **1.134 ms** | **19.0×** | 236.7 GB/s (74.0%) |

### 3. GQA INT4 Flash-Decoding vs. PyTorch FP16 SDPA on Tesla T4 (`sm_75`)

| SeqLen | PyTorch FP16 SDPA | Triton INT4 v1 (Un-grouped) | Triton INT4 v2 (GQA + `tl.dot`, `BLOCK_N=64`) | Triton INT4 v3 (`num_splits=32`) | Best Speedup vs. SDPA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.414 ms | 0.795 ms | 0.494 ms | **0.385 ms** | **1.10×** (v3) |
| 2048 | 0.593 ms | 0.727 ms | **0.520 ms** | 0.753 ms | **1.14×** (v2) |
| 4096 | 1.080 ms | 1.440 ms | **1.040 ms** | 1.471 ms | **1.04×** (v2) |
| 8192 | 2.212 ms | 2.833 ms | **2.058 ms** | 2.906 ms | **1.07×** (v2) |
| 16384 | 4.509 ms | 5.697 ms | **4.062 ms** | 5.771 ms | **1.11×** (v2) |

*(See [`DESIGN_AND_FAILURES.md`](./DESIGN_AND_FAILURES.md) for the full Roofline comparison showing why removing Turing `sm_75` software bit-unpacking yielded a **27.6× effective HBM bandwidth jump** from `20.7 → 572.3 GB/s` on Ada `sm_89`.)*

---

## Repository Layout

```text
triton-fused-kv-attention/
├── kernels/
│   ├── fused_rmsnorm_rope.py        # v1 (1-row) & v2 (2D-tiled autotuned) QK-RMSNorm + RoPE
│   ├── kv_quant.py                  # Group-wise INT4 (uint8) & per-token FP8 quantizers
│   ├── fused_int4_flash_decode.py   # T4 GQA Split-K INT4 Flash-Decoding kernels (v1–v3)
│   ├── fused_fp8_flash_decode.py    # L40S per-token FP8 GQA Split-K Flash-Decoding
│   └── paged_kv_attention.py        # PagedAttention block_tables INT4 decode kernel
├── tests/
│   └── test_correctness.py          # PyTorch FP32/FP16 parity & shuffled page pool tests
├── bench/
│   ├── bench_fp8_sm89.py            # Native tl.float8e4nv vs. enable_gqa=True SDPA (1.70x–1.93x)
│   ├── bench_l40s_fp8.py            # Per-token FP8 vs. repeat_interleave SDPA + Roofline PNG
│   └── bench_t4_int4.py             # T4 INT4 & RMSNorm+RoPE benchmark + Roofline PNG
├── notebooks/
│   └── triton-fused-kv-attention.ipynb  # Runnable T4 notebook (also live on Kaggle)
├── assets/
│   ├── l40s_fp8_roofline.png        # L40S latency & Roofline plot (572.3 GB/s · 6.39x)
│   └── triton_kv_roofline.png       # T4 latency & Roofline diagnostic plot
└── DESIGN_AND_FAILURES.md           # Hardware failure post-mortems & kernel optimization log