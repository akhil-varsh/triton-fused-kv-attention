import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernels import (
    torch_ref_rmsnorm_rope,
    triton_fused_rmsnorm_rope,
    triton_fused_rmsnorm_rope_v2,
    quantize_kv_int4,
    triton_int4_flash_decode_v2,
    triton_int4_flash_decode_v3,
)

T4_PEAK_GBS = 320.0
T4_PEAK_TFLOPS = 65.0


def bench_rmsnorm_rope():
    D = 128
    w = torch.randn(D, device="cuda", dtype=torch.float16)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    compiled_ref = torch.compile(torch_ref_rmsnorm_rope)

    print(f"{'SeqLen':>7} | {'Eager (ms)':>10} | {'Compile (ms)':>12} | {'v1 (ms)':>8} | {'v2 (ms)':>8} | {'v2 GB/s (% Peak)':>20}")
    print("-" * 80)
    for sl in [512, 1024, 2048, 4096]:
        xb = torch.randn(4, sl, 32, D, device="cuda", dtype=torch.float16)
        fb = torch.outer(torch.arange(sl, device="cuda").float(), inv_freq)
        cb, sb = fb.cos().half().contiguous(), fb.sin().half().contiguous()
        _ = compiled_ref(xb, w, cb, sb)
        ms_e = triton.testing.do_bench(lambda: torch_ref_rmsnorm_rope(xb, w, cb, sb))
        ms_c = triton.testing.do_bench(lambda: compiled_ref(xb, w, cb, sb))
        ms_1 = triton.testing.do_bench(lambda: triton_fused_rmsnorm_rope(xb, w, cb, sb))
        ms_2 = triton.testing.do_bench(lambda: triton_fused_rmsnorm_rope_v2(xb, w, cb, sb))
        gbs = (2 * xb.numel() * xb.element_size() / (ms_2 * 1e-3)) / 1e9
        print(f"{sl:>7} | {ms_e:>10.3f} | {ms_c:>12.3f} | {ms_1:>8.3f} | {ms_2:>8.3f} | {gbs:>6.1f} GB/s ({gbs/T4_PEAK_GBS*100:>4.1f}%)")


def bench_int4_decode(out_png="assets/triton_kv_roofline.png"):
    seq_lens = [1024, 2048, 4096, 8192, 16384]
    ms_sdpa_l, ms_v2_l, ms_v3_l, ai_l = [], [], [], []
    print(f"\n{'SeqLen':>7} | {'FP16 SDPA':>10} | {'INT4 v2':>10} | {'INT4 v3':>10} | {'v2 Speedup':>10}")
    print("-" * 60)
    for sl in seq_lens:
        qb = torch.randn(4, 32, 128, device="cuda", dtype=torch.float16)
        kb = torch.randn(4, 8, sl, 128, device="cuda", dtype=torch.float16)
        vb = torch.randn(4, 8, sl, 128, device="cuda", dtype=torch.float16)
        kp, ks, kz = quantize_kv_int4(kb, 32)
        vp, vs, vz = quantize_kv_int4(vb, 32)
        kb_exp = kb.repeat_interleave(4, dim=1).contiguous()
        vb_exp = vb.repeat_interleave(4, dim=1).contiguous()

        ms_sdpa = triton.testing.do_bench(lambda: F.scaled_dot_product_attention(qb.unsqueeze(2), kb_exp, vb_exp))
        ms_v2 = triton.testing.do_bench(lambda: triton_int4_flash_decode_v2(qb, kp, ks, kz, vp, vs, vz, 32, 16))
        ms_v3 = triton.testing.do_bench(lambda: triton_int4_flash_decode_v3(qb, kp, ks, kz, vp, vs, vz, 32, 32))
        bytes_int4 = 2 * (kp.numel() + ks.numel() * 2 + kz.numel() * 2)
        ai_l.append((4 * 4 * 32 * sl * 128) / bytes_int4)
        ms_sdpa_l.append(ms_sdpa); ms_v2_l.append(ms_v2); ms_v3_l.append(ms_v3)
        print(f"{sl:>7} | {ms_sdpa:>7.3f} ms | {ms_v2:>7.3f} ms | {ms_v3:>7.3f} ms | {ms_sdpa/ms_v2:>9.2f}x")

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(seq_lens, ms_sdpa_l, "o-", label="PyTorch FP16 SDPA", lw=2)
    ax1.plot(seq_lens, ms_v2_l, "s-", label="Triton INT4 v2 (BLOCK_N=64, 16 splits)", lw=2)
    ax1.plot(seq_lens, ms_v3_l, "^--", label="Triton INT4 v3 (32 splits)", lw=1.5)
    ax1.set_title("T4 Decode Latency (B=4, GQA 32:8)")
    ax1.set_xlabel("Context Length (Tokens)"); ax1.set_ylabel("Latency (ms)"); ax1.grid(True, alpha=0.3); ax1.legend()

    ai_grid = np.logspace(-0.5, 2.5, 200)
    ax2.loglog(ai_grid, np.minimum(T4_PEAK_GBS * ai_grid / 1000.0, T4_PEAK_TFLOPS), "k--", label="T4 Roofline (320 GB/s | 65 TFLOPS)")
    tf_v2 = [(4 * 4 * 32 * s * 128) / (ms * 1e-3) / 1e12 for s, ms in zip(seq_lens, ms_v2_l)]
    ax2.scatter(ai_l, tf_v2, color="#10B981", s=70, zorder=5, label="Triton INT4 v2 (1k-16k)")
    ax2.set_title("NVIDIA T4 Roofline Plot"); ax2.set_xlabel("Arithmetic Intensity (FLOP/Byte)"); ax2.set_ylabel("Achieved TFLOPS"); ax2.grid(True, which="both", alpha=0.3); ax2.legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=180)
    print(f"\nSaved {out_png}")


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0), "| CC:", torch.cuda.get_device_capability(0))
    bench_rmsnorm_rope()
    bench_int4_decode()
