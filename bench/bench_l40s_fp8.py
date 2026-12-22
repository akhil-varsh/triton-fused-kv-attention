import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernels import quantize_kv_fp8, triton_fp8_flash_decode

L40S_PEAK_GBS = 864.0
L40S_PEAK_TFLOPS = 362.0


def main(out_png="assets/l40s_fp8_roofline.png"):
    print("PyTorch:", torch.__version__, "| Triton:", triton.__version__)
    print("GPU:", torch.cuda.get_device_name(0), "| CC:", torch.cuda.get_device_capability(0))

    torch.manual_seed(0)
    B, H_q, H_kv, S, D = 4, 32, 8, 4096, 128
    q = torch.randn(B, H_q, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    k_fp8, k_sc = quantize_kv_fp8(k)
    v_fp8, v_sc = quantize_kv_fp8(v)

    k_deq = (k_fp8.float() * k_sc.unsqueeze(-1)).half().repeat_interleave(4, dim=1)
    v_deq = (v_fp8.float() * v_sc.unsqueeze(-1)).half().repeat_interleave(4, dim=1)
    ref = F.scaled_dot_product_attention(q.unsqueeze(2), k_deq, v_deq).squeeze(2)
    tri = triton_fp8_flash_decode(q, k_fp8, k_sc, v_fp8, v_sc, num_splits=16)
    print(f"FP8 max abs err vs dequantized SDPA: {(ref - tri).abs().max().item():.6f}")
    assert torch.allclose(ref, tri, atol=1e-2, rtol=1e-2), "FP8 parity failed!"
    print("L40S NATIVE FP8 PARITY PASSED\n")

    seq_lens = [1024, 2048, 4096, 8192, 16384, 32768]
    ms_sdpa_l, ms_fp8_l = [], []
    print(f"{'SeqLen':>7} | {'PyTorch FP16 SDPA':>17} | {'Triton FP8 (L40S)':>17} | {'Speedup':>8} | {'FP8 HBM BW (% L40S)':>22}")
    print("-" * 85)
    for sl in seq_lens:
        qb = torch.randn(4, 32, 128, device="cuda", dtype=torch.float16)
        kb = torch.randn(4, 8, sl, 128, device="cuda", dtype=torch.float16)
        vb = torch.randn(4, 8, sl, 128, device="cuda", dtype=torch.float16)
        kf, ks = quantize_kv_fp8(kb)
        vf, vs = quantize_kv_fp8(vb)
        kb_exp = kb.repeat_interleave(4, dim=1).contiguous()
        vb_exp = vb.repeat_interleave(4, dim=1).contiguous()

        ms_sdpa = triton.testing.do_bench(lambda: F.scaled_dot_product_attention(qb.unsqueeze(2), kb_exp, vb_exp))
        ms_fp8 = triton.testing.do_bench(lambda: triton_fp8_flash_decode(qb, kf, ks, vf, vs, num_splits=32 if sl >= 8192 else 16))
        bytes_fp8 = 2 * (kf.numel() + ks.numel() * 4)
        gbs = (bytes_fp8 / (ms_fp8 * 1e-3)) / 1e9
        ms_sdpa_l.append(ms_sdpa); ms_fp8_l.append(ms_fp8)
        print(f"{sl:>7} | {ms_sdpa:>14.3f} ms | {ms_fp8:>14.3f} ms | {ms_sdpa/ms_fp8:>7.2f}x | {gbs:>6.1f} GB/s ({gbs/L40S_PEAK_GBS*100:>5.1f}%)")

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(seq_lens, ms_sdpa_l, "o-", label="PyTorch FP16 SDPA", lw=2)
    ax1.plot(seq_lens, ms_fp8_l, "s-", label="Triton Native FP8 (L40S)", lw=2)
    ax1.set_title("L40S Decode Latency (B=4, GQA 32:8, 1k-32k)")
    ax1.set_xlabel("Context Length"); ax1.set_ylabel("Latency (ms)"); ax1.grid(True, alpha=0.3); ax1.legend()

    ai_grid = np.logspace(-0.5, 2.8, 200)
    ax2.loglog(ai_grid, np.minimum(L40S_PEAK_GBS * ai_grid / 1000.0, L40S_PEAK_TFLOPS), "k--", label="L40S Roofline (864 GB/s | 362 TFLOPS)")
    ai_pts = [(4 * 4 * 32 * sl * 128) / (2 * (4 * 8 * sl * 128 + 4 * 8 * sl * 4)) for sl in seq_lens]
    tf_pts = [(4 * 4 * 32 * sl * 128) / (ms * 1e-3) / 1e12 for sl, ms in zip(seq_lens, ms_fp8_l)]
    ax2.scatter(ai_pts, tf_pts, color="#4338CA", s=70, zorder=5, label="Triton FP8 (1k-32k)")
    ax2.set_title("NVIDIA L40S Roofline Plot"); ax2.set_xlabel("Arithmetic Intensity (FLOP/Byte)"); ax2.set_ylabel("Achieved TFLOPS"); ax2.grid(True, which="both", alpha=0.3); ax2.legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=180)
    print(f"\nSaved {out_png}")


if __name__ == "__main__":
    main()
