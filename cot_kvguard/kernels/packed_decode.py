"""Fused packed INT2/INT4 attention with parallel token splits."""
def fused_decode(q, key_page, value_page):
    supported = (q.is_cuda and q.ndim == 4 and q.shape[-2:] == (1,128)
                 and q.stride(-1) == 1 and key_page.bits in (2,4)
                 and key_page.bits == value_page.bits
                 and key_page.group_size == value_page.group_size == 32
                 and key_page.shape == value_page.shape
                 and key_page.shape[0] == q.shape[0] and key_page.shape[-1] == 128
                 and q.shape[1] % key_page.shape[1] == 0)
    if supported:
        try:
            from .split_decode import split_decode
        except ImportError:
            from ..packed_cache import packed_sdpa
            return packed_sdpa(q, key_page, value_page).squeeze(-2)
        return split_decode(q, None, None, key_page=key_page, value_page=value_page).squeeze(-2)
    from ..packed_cache import packed_sdpa
    return packed_sdpa(q, key_page, value_page).squeeze(-2)
