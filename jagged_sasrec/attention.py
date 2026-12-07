"""Causal self-attention over jagged sequences.

Three interchangeable backends compute the same thing — per-sequence causal
softmax attention with no cross-sequence leakage:

* ``flash_attn``   – Tri Dao's FlashAttention varlen kernels
  (``flash_attn_varlen_func``). Uses the jagged ``offsets`` directly as
  ``cu_seqlens``: zero padding, zero wasted FLOPs. Uses FlashAttention-3
  (``flash_attn_interface``, Hopper) when installed and dropout is off,
  otherwise FlashAttention-2.
* ``torch_nested`` – PyTorch nested-jagged tensors (NJT) + ``scaled_dot_product_attention``.
  On CUDA this dispatches to PyTorch's built-in flash / memory-efficient
  kernels, so you get varlen flash attention without the extra dependency.
* ``padded``       – Reference implementation: pad to ``[B, L]``, run SDPA with a
  causal + key-padding mask, un-pad. Works everywhere (CPU included) and is
  what the tests compare the fast paths against.

``auto`` picks ``flash_attn`` > ``torch_nested`` on CUDA and ``padded`` on CPU.
"""

from __future__ import annotations

import enum

import torch
import torch.nn.functional as F

from .jagged import jagged_to_padded, offsets_to_lengths, padded_to_jagged

try:  # FlashAttention-2
    from flash_attn import flash_attn_varlen_func as _fa2_varlen

    HAS_FLASH_ATTN_2 = True
except Exception:  # pragma: no cover - depends on environment
    _fa2_varlen = None
    HAS_FLASH_ATTN_2 = False

try:  # FlashAttention-3 (Hopper)
    from flash_attn_interface import flash_attn_varlen_func as _fa3_varlen

    HAS_FLASH_ATTN_3 = True
except Exception:  # pragma: no cover - depends on environment
    _fa3_varlen = None
    HAS_FLASH_ATTN_3 = False

HAS_FLASH_ATTN = HAS_FLASH_ATTN_2 or HAS_FLASH_ATTN_3

_FLASH_DTYPES = (torch.float16, torch.bfloat16)


class AttentionBackend(str, enum.Enum):
    AUTO = "auto"
    FLASH_ATTN = "flash_attn"
    TORCH_NESTED = "torch_nested"
    PADDED = "padded"


def resolve_backend(backend: str | AttentionBackend, device: torch.device) -> AttentionBackend:
    backend = AttentionBackend(backend)
    if backend != AttentionBackend.AUTO:
        if backend == AttentionBackend.FLASH_ATTN and not HAS_FLASH_ATTN:
            raise RuntimeError("attention_backend='flash_attn' but the flash-attn package is not installed")
        if backend in (AttentionBackend.FLASH_ATTN, AttentionBackend.TORCH_NESTED) and device.type != "cuda":
            raise RuntimeError(f"attention_backend='{backend.value}' requires CUDA tensors")
        return backend
    if device.type == "cuda":
        return AttentionBackend.FLASH_ATTN if HAS_FLASH_ATTN else AttentionBackend.TORCH_NESTED
    return AttentionBackend.PADDED


def _flash_attn(q, k, v, offsets, max_seqlen, dropout_p, scale):
    orig_dtype = q.dtype
    if orig_dtype not in _FLASH_DTYPES:  # flash kernels only take fp16 / bf16
        q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))
    cu = offsets.to(torch.int32)
    if HAS_FLASH_ATTN_3 and (dropout_p == 0.0 or not HAS_FLASH_ATTN_2):
        out = _fa3_varlen(q, k, v, cu, cu, max_seqlen, max_seqlen, softmax_scale=scale, causal=True)
        if isinstance(out, tuple):  # some FA3 versions also return the LSE
            out = out[0]
    else:
        out = _fa2_varlen(
            q, k, v, cu, cu, max_seqlen, max_seqlen, dropout_p=dropout_p, softmax_scale=scale, causal=True
        )
    return out.to(orig_dtype)


def _torch_nested(q, k, v, offsets, max_seqlen, dropout_p, scale):
    def nest(t):  # [T, H, D] -> NJT [B, j, H, D] -> [B, H, j, D]
        return torch.nested.nested_tensor_from_jagged(t, offsets, max_seqlen=max_seqlen).transpose(1, 2)

    out = F.scaled_dot_product_attention(nest(q), nest(k), nest(v), dropout_p=dropout_p, is_causal=True, scale=scale)
    return out.transpose(1, 2).values()


def _padded(q, k, v, offsets, max_seqlen, dropout_p, scale):
    total = q.shape[0]
    qp, kp, vp = (jagged_to_padded(t, offsets, max_seqlen).transpose(1, 2) for t in (q, k, v))  # [B, H, L, D]
    lengths = offsets_to_lengths(offsets)
    idx = torch.arange(max_seqlen, device=q.device)
    key_valid = idx[None, :] < lengths[:, None]  # [B, L]
    causal = idx[None, :] <= idx[:, None]  # [L, L]
    mask = causal[None, None] & key_valid[:, None, None, :]  # [B, 1, L, L]
    out = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=mask, dropout_p=dropout_p, scale=scale)
    return padded_to_jagged(out.transpose(1, 2), offsets, total)


_IMPLS = {
    AttentionBackend.FLASH_ATTN: _flash_attn,
    AttentionBackend.TORCH_NESTED: _torch_nested,
    AttentionBackend.PADDED: _padded,
}


def jagged_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    backend: str | AttentionBackend = AttentionBackend.AUTO,
    scale: float | None = None,
) -> torch.Tensor:
    """Causal multi-head attention within each jagged sequence.

    Args:
        q, k, v: ``[T, H, D]`` jagged projections (T = total tokens in batch).
        offsets: ``[B + 1]`` sequence boundaries (``cu_seqlens``).
        max_seqlen: length of the longest sequence (host int).
        dropout_p: attention dropout probability (pass 0.0 in eval).
        backend: one of :class:`AttentionBackend`.
        scale: softmax scale, defaults to ``1 / sqrt(D)``.

    Returns:
        ``[T, H, D]`` attention output in the same jagged layout.
    """
    impl = _IMPLS[resolve_backend(backend, q.device)]
    return impl(q, k, v, offsets, max_seqlen, dropout_p, scale)
