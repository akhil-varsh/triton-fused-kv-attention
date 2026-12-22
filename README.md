# Custom Triton Fused INT4/FP8 KV-Cache Attention Kernels

Custom **OpenAI Triton** GPU kernels for bandwidth-bound LLM inference primitives—implementing **Fused QK-RMSNorm + RoPE**, **Asymmetric Group-Wise INT4 & Dynamic Per-Token FP8 KV-Cache Quantization**, **2-Stage Split-K GQA Flash-Decoding with Register Dequantization**, and **PagedAttention `block_tables` Indirection**—benchmarked and roofline-profiled across **NVIDIA Tesla T4 (`sm_75`)** and **NVIDIA L40S (`sm_89`)**.

---

## Key Results Summary

| Kernel / Module | Hardware | Key Metric | Baseline | Custom Triton | Gain / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GQA Native FP8 Flash-Decode** | **NVIDIA L40S (`sm_89`)** | Decode Latency (`B=4, GQA 32:8, S=4K–32K`) | `0.474 ms` (4K) / `2.965 ms` (32K) FP16 SDPA | **`0.074 ms` (4K) / `0.484 ms` (32K)** | **6.39× (4K) / 6.13× (32K)** · **572.3 GB/s (66.2% peak)** · `0.000122` max err |
| **Fused QK-RMSNorm + RoPE (v2)** | NVIDIA Tesla T4 (`sm_75`) | Latency & HBM BW (`S=4096, B=4, H=32, D=128`) | `21.553 ms` (Eager) / `1.097 ms` (`torch.compile`) | **`1.134 ms`** (**236.7 GB/s · 74.0% peak**) | **19.0× vs. Eager** · 0.97× `torch.compile` · `0.003906` max err |
| **Group-Wise INT4 KV Packer** | NVIDIA Tesla T4 (`sm_75`) | KV-Cache VRAM (`B=4, H_kv=8, S=4096, G=32`) | `33.55 MB` (FP16) | **`10.49 MB`** (packed `uint8` + scale/zero) | **3.20× VRAM compression** · `22.13 dB` SNR |
| **GQA INT4 Flash-Decode (v2)** | NVIDIA Tesla T4 (`sm_75`) | Decode Latency (`B=4, GQA 32:8, S=2K–16K`) | `0.593 ms` (2K) / `4.509 ms` (16K) FP16 SDPA | **`0.520 ms` (2K) / `4.062 ms` (16K)** | **1.14× (2K) / 1.11× (16K)** · `0.000061` max err |
| **Paged INT4 Attention** | NVIDIA Tesla T4 (`sm_75`) | Shuffled Non-Contiguous Pool (`PAGE_SIZE=16`) | Contiguous INT4 Flash-Decode | **`0.000061` max abs error** | **Exact parity** across randomized `block_tables` |

---

## Architecture & Engineering Highlights

1. **Native Per-Token FP8 GQA Flash-Decoding (`bench_l40s_fp8.py` on Ada Lovelace `sm_89`)**
   - Eliminates software bit-unpacking by storing `K` and `V` in `float8_e4m3fn` (**2.0× VRAM reduction**) with per-token dynamic scales (`amax / 448.0`), folding V-scale normalization directly into softmax weights `p` before a single Tensor Core `tl.dot`.
   - Scales cleanly from **320.0 GB/s at 1K → 572.3 GB/s (66.2% of L40S 864 GB/s HBM peak)** at **32K context**, achieving **4.99×–6.39× speedups** over PyTorch FP16 SDPA.

2. **Fused QK-RMSNorm + Half-Split RoPE (`kernels/fused_rmsnorm_rope.py`)**
   - Eliminates intermediate HBM write-backs between per-head RMSNorm and RoPE rotation by keeping normalized vectors in FP32 registers before a single coalesced FP16 store.
   - 2D row-tiling (`ROWS_PER_BLOCK` autotuned over `{8, 16, 32}`) lifted effective HBM bandwidth from **74.1 GB/s (23.2%) → 236.7 GB/s (74.0% of T4 320 GB/s peak)**.

3. **Asymmetric Group-Wise INT4 KV-Cache Quantization & GQA Split-K Decode**
   - Packs two adjacent 4-bit integers (`even` low nibble, `odd` high nibble) into `uint8` with per-group (`G=32`) FP16 scales/zeros, and launches `(B * H_kv, NUM_SPLITS)` blocks so all `GQA_RATIO=4` query heads share one HBM load (**4× traffic reduction**).

4. **PagedAttention `block_tables` Indirection (`kernels/paged_kv_attention.py`)**
   - Translates logical sequence pages to shuffled physical KV pool blocks on the fly, matching vLLM's non-contiguous memory management with `0.000061` numerical parity.

---

## Detailed Benchmarks

### 1. Native FP8 Flash-Decoding on NVIDIA L40S (`sm_89`, PyTorch 2.14.1+cu130, Triton 3.8.0)

| SeqLen | PyTorch FP16 SDPA | Triton Native FP8 (L40S) | Speedup vs. SDPA | Effective FP8 HBM BW (% of 864 GB/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.135 ms | **0.027 ms** | **4.99×** | 320.0 GB/s (37.0%) |
| 2048 | 0.259 ms | **0.043 ms** | **5.97×** | 399.0 GB/s (46.2%) |
| 4096 | 0.474 ms | **0.074 ms** | **6.39×** | 466.2 GB/s (54.0%) |
| 8192 | 0.831 ms | **0.139 ms** | **5.99×** | 498.9 GB/s (57.7%) |
| 16384 | 1.543 ms | **0.265 ms** | **5.82×** | 522.1 GB/s (60.4%) |
| 32768 | 2.965 ms | **0.484 ms** | **6.13×** | **572.3 GB/s (66.2%)** |

### 2. Fused QK-RMSNorm + RoPE on Tesla T4 (`sm_75`, PyTorch 2.11.0+cu130, Triton 3.6.0)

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

*(See [`DESIGN_AND_FAILURES.md`](./DESIGN_AND_FAILURES.md) for the full Roofline comparison between Turing `sm_75` INT4 and Ada `sm_89` Native FP8.)*

---

## Repository Layout

```text
triton-fused-kv-attention/
├── kernels/
│   ├── fused_rmsnorm_rope.py        # v1 (1-row) & v2 (2D-tiled autotuned) QK-RMSNorm + RoPE
│   ├── kv_quant.py                  # Group-wise INT4 (uint8) & per-token FP8 quantizers
│   ├── fused_int4_flash_decode.py   # T4 GQA Split-K INT4 Flash-Decoding kernels (v1–v3)
│   ├── fused_fp8_flash_decode.py    # L40S Native FP8 GQA Split-K Flash-Decoding (4.99x–6.39x)
│   └── paged_kv_attention.py        # PagedAttention block_tables INT4 decode kernel
├── tests/
│   └── test_correctness.py          # PyTorch FP32/FP16 parity & shuffled page pool tests
├── bench/
│   ├── bench_l40s_fp8.py            # L40S Native FP8 1k–32k benchmark + Roofline plotter
│   └── bench_t4_int4.py             # T4 INT4 & RMSNorm+RoPE benchmark + Roofline plotter
├── assets/
│   ├── l40s_fp8_roofline.png        # L40S latency & Roofline plot (572.3 GB/s · 6.39x)
│   └── triton_kv_roofline.png       # T4 latency & Roofline diagnostic plot
└── DESIGN_AND_FAILURES.md           # Hardware failure post-mortems & kernel optimization log
```
