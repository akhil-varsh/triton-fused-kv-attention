import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernels import (
    triton_fused_rmsnorm_rope,
    triton_fused_rmsnorm_rope_v2,
    torch_ref_rmsnorm_rope,
    quantize_kv_int4,
    dequantize_kv_int4_ref,
    quantize_kv_fp8,
    triton_int4_flash_decode,
    triton_int4_flash_decode_v2,
    triton_int4_flash_decode_v3,
    triton_fp8_flash_decode,
    triton_paged_int4_decode,
)


def _setup_rope(B=4, S=2048, H=32, D=128):
    torch.manual_seed(0)
    x = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
    w = torch.randn(D, device="cuda", dtype=torch.float16)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    freqs = torch.outer(torch.arange(S, device="cuda").float(), inv_freq)
    return x, w, freqs.cos().half().contiguous(), freqs.sin().half().contiguous()


def test_rmsnorm_rope_parity():
    x, w, cos, sin = _setup_rope()
    y_ref = torch_ref_rmsnorm_rope(x, w, cos, sin)
    for name, fn in [("v1", triton_fused_rmsnorm_rope), ("v2", triton_fused_rmsnorm_rope_v2)]:
        y_tri = fn(x, w, cos, sin)
        err = (y_ref - y_tri).abs().max().item()
        print(f"RMSNorm+RoPE {name} max abs err: {err:.6f}")
        assert torch.allclose(y_ref, y_tri, atol=1e-2, rtol=1e-2)


def test_int4_quant_and_flash_decode_parity():
    torch.manual_seed(42)
    B, H_q, H_kv, S, D = 4, 32, 8, 4096, 128
    q = torch.randn(B, H_q, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)

    kp, ks, kz = quantize_kv_int4(k, group_size=32)
    vp, vs, vz = quantize_kv_int4(v, group_size=32)
    k_deq = dequantize_kv_int4_ref(kp, ks, kz, 32).repeat_interleave(H_q // H_kv, dim=1)
    v_deq = dequantize_kv_int4_ref(vp, vs, vz, 32).repeat_interleave(H_q // H_kv, dim=1)
    ref = F.scaled_dot_product_attention(q.unsqueeze(2), k_deq, v_deq).squeeze(2)

    for name, fn, splits in [
        ("v1", triton_int4_flash_decode, 16),
        ("v2", triton_int4_flash_decode_v2, 16),
        ("v3", triton_int4_flash_decode_v3, 32),
    ]:
        out = fn(q, kp, ks, kz, vp, vs, vz, group_size=32, num_splits=splits)
        err = (ref - out).abs().max().item()
        print(f"INT4 Flash-Decode {name} max abs err: {err:.6f}")
        assert torch.allclose(ref, out, atol=1e-2, rtol=1e-2)


def test_paged_int4_parity():
    PAGE_SIZE = 16
    B, H_q, H_kv, S, D = 4, 32, 8, 2048, 128
    num_pages_per_seq = S // PAGE_SIZE
    total_pages = B * num_pages_per_seq

    torch.manual_seed(7)
    q = torch.randn(B, H_q, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    kp, ks, kz = quantize_kv_int4(k, 32)
    vp, vs, vz = quantize_kv_int4(v, 32)

    perm = torch.randperm(total_pages, device="cuda", dtype=torch.int32)
    block_tables = perm.view(B, num_pages_per_seq).contiguous()
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(total_pages, device="cuda", dtype=torch.int32)

    def to_paged(t):
        t_pages = t.view(B, H_kv, num_pages_per_seq, PAGE_SIZE, -1).permute(0, 2, 1, 3, 4).reshape(total_pages, H_kv, PAGE_SIZE, -1)
        return t_pages[inv_perm].contiguous()

    out_paged = triton_paged_int4_decode(
        q,
        to_paged(kp), to_paged(ks), to_paged(kz),
        to_paged(vp), to_paged(vs), to_paged(vz),
        block_tables,
        torch.full((B,), S, device="cuda", dtype=torch.int32),
        group_size=32, page_size=PAGE_SIZE,
    )
    ref = triton_int4_flash_decode_v2(q, kp, ks, kz, vp, vs, vz, 32, 16)
    err = (ref - out_paged).abs().max().item()
    print(f"Paged INT4 max abs err vs contiguous: {err:.6f}")
    assert torch.allclose(ref, out_paged, atol=1e-2, rtol=1e-2)


def test_fp8_flash_decode_parity():
    if torch.cuda.get_device_capability(0)[0] < 9 and torch.cuda.get_device_capability(0) < (8, 9):
        print("Skipping native FP8 test (requires sm_89+)")
        return
    torch.manual_seed(0)
    B, H_q, H_kv, S, D = 4, 32, 8, 4096, 128
    q = torch.randn(B, H_q, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.float16)
    kf, ks = quantize_kv_fp8(k)
    vf, vs = quantize_kv_fp8(v)
    k_deq = (kf.float() * ks.unsqueeze(-1)).half().repeat_interleave(4, dim=1)
    v_deq = (vf.float() * vs.unsqueeze(-1)).half().repeat_interleave(4, dim=1)
    ref = F.scaled_dot_product_attention(q.unsqueeze(2), k_deq, v_deq).squeeze(2)
    out = triton_fp8_flash_decode(q, kf, ks, vf, vs, num_splits=16)
    err = (ref - out).abs().max().item()
    print(f"FP8 Flash-Decode max abs err: {err:.6f}")
    assert torch.allclose(ref, out, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    test_rmsnorm_rope_parity()
    test_int4_quant_and_flash_decode_parity()
    test_paged_int4_parity()
    test_fp8_flash_decode_parity()
    print("ALL TESTS PASSED")
