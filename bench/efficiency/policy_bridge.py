"""Batch-one all-sealed 2.48-bit tcal_refresh policy for the packed serving benchmark."""
import torch
from cot_kvguard.cot_kvguard import build_k_level_map
from cot_kvguard.presets import sealed_248
from cot_kvguard.quant_ops import fake_quant_last_dim


def calibration_pages(prompt_len):
    """Number of complete pages when the K map is committed."""
    return (max(prompt_len - 32, 0) + 512) // 128


def prompt_abs_q(query, h):
    """Match online_paged_quant's GQA reduction order and 1024-token chunks."""
    b, nq, t, d = query.shape
    assert b == 1 and nq % h == 0 and t > 0
    total = torch.zeros(h, d, device=query.device, dtype=torch.float32)
    for part in query.split(1024, dim=2):
        total.add_(part.float().abs().reshape(h, nq // h, -1, d).mean(1).sum(1))
    return total / t


def levels_from_cache(q_abs, keys, prior, alpha=1.0):
    """Pass keys up to the exact refresh boundary, including the 32 sink tokens."""
    n, h, t, d = keys.shape
    assert t > 32 and (t - 32) % 128 == 0 and q_abs.shape == (n, h, d)
    pages = (t - 32) // 128
    kr = torch.zeros_like(q_abs, device=keys.device, dtype=torch.float32)
    for chunk in keys[:, :, 32:].split(16 * 128, dim=2):
        x = chunk.unflatten(2, (-1, 128))
        ranges = x.amax(3).float() - x.amin(3).float()
        for page in ranges.unbind(2):
            kr.add_(page)
    return build_k_level_map(q_abs, kr / pages, kh_mode="offline_prior",
                             offline_head_prior=prior, target_k_bits=sealed_248().k_target_bits,
                             k_int8_frac=sealed_248().k_int8_frac, normalize_channels=alpha)


def quantize_values(v, norms, blocks):
    """Return decoded V for complete pages before K refresh. Exclude sink and tail."""
    n, h, t, d = v.shape
    assert t % 128 == 0 and d == 128
    order, inverse, weights = [a.to(v.device) for a in blocks]
    norms = norms.to(v.device)
    out = torch.empty_like(v)
    for start in range(0, t, 1024):
        x = v[:, :, start:start + 1024].unflatten(2, (-1, 128))
        idx = order[:, :, None, None, :].expand_as(x)
        y = x.gather(-1, idx)
        tiles = y.view(n, h, -1, 4, 32, 4, 32)
        spread = tiles.amax((4, 6)).float() - tiles.amin((4, 6)).float()
        pay = (x.float() * norms[:, :, None, None, :]).norm(dim=-1)
        pay = pay.unflatten(-1, (4, 32)).square().mean(-1).sqrt()
        pay = pay / (pay.mean(-1, keepdim=True) + 1e-8)
        scores = pay[..., None] * weights[:, :, None, None, :] * (
            0.25 + 0.75 * spread / (spread.mean((3, 4), keepdim=True) + 1e-8))
        scores = scores.flatten(-2)
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, scores.topk(4).indices, True)
        if v.is_cuda and v.dtype == torch.bfloat16:
            from cot_kvguard.kernels.fused_quant import value_selected
            perm = order[:, :, None, :].expand(n, h, x.size(2), d)
            z = value_selected(x.reshape(1, -1, 128, d).contiguous(),
                               perm.reshape(-1, d).contiguous(), mask.reshape(-1, 16))
            result = z.view_as(x)
        else:
            select = mask.view(n, h, -1, 4, 1, 4, 1)
            z = torch.where(select, fake_quant_last_dim(tiles, 4), fake_quant_last_dim(tiles, 2))
            result = z.view_as(x).gather(-1, inverse[:, :, None, None, :].expand_as(x))
        out[:, :, start:start + 1024].copy_(result.flatten(2, 3))
    return out
