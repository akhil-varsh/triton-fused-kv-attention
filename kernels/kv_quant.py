import torch


def quantize_kv_int4(kv: torch.Tensor, group_size: int = 32):
    """
    Packs FP16 KV tensor [B, H_kv, S, D] into uint8 INT4 (2 values/byte)
    plus FP16 per-group scales and zero-points.
    """
    B, H, S, D = kv.shape
    assert D % group_size == 0 and group_size % 2 == 0
    num_groups = D // group_size
    x = kv.float().view(B, H, S, num_groups, group_size)

    vmin = x.amin(dim=-1, keepdim=True)
    vmax = x.amax(dim=-1, keepdim=True)
    scale = ((vmax - vmin) / 15.0).clamp(min=1e-5)

    q = torch.round((x - vmin) / scale).clamp(0, 15).to(torch.uint8)
    # Pack pairs of 4-bit integers into uint8: low nibble = even idx, high nibble = odd idx
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous().view(B, H, S, D // 2)
    scales = scale.squeeze(-1).half().contiguous()   # [B, H, S, num_groups]
    zeros  = vmin.squeeze(-1).half().contiguous()    # [B, H, S, num_groups]
    return packed, scales, zeros


def dequantize_kv_int4_ref(packed, scales, zeros, group_size: int = 32):
    B, H, S, half_D = packed.shape
    D = half_D * 2
    num_groups = D // group_size
    low  = (packed & 0x0F).to(torch.float32)
    high = ((packed >> 4) & 0x0F).to(torch.float32)
    q = torch.stack([low, high], dim=-1).view(B, H, S, num_groups, group_size)
    return (q * scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)).view(B, H, S, D).half()



def quantize_kv_fp8(kv: torch.Tensor):
    """Per-token dynamic FP8 e4m3fn scaling (2.0x VRAM compression vs FP16)."""
    amax = kv.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale = (amax / 448.0).float()
    kv_fp8 = (kv.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return kv_fp8, scale.squeeze(-1).contiguous()
