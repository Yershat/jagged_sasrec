"""Causal self-attention over jagged sequences.

Four interchangeable backends compute the same thing — per-sequence causal
softmax attention with no cross-sequence leakage:

* ``flash_attn``   – Tri Dao's FlashAttention varlen kernels
  (``flash_attn_varlen_func``). Uses the jagged ``offsets`` directly as
  ``cu_seqlens``: zero padding, zero wasted FLOPs. Uses FlashAttention-3
  (``flash_attn_interface``, Hopper) when installed and dropout is off,
  otherwise FlashAttention-2.
* ``torch_varlen`` – PyTorch's own varlen kernels called directly on the jagged
  tensors: ``aten._flash_attention_forward`` on Ampere+ (fp16/bf16) and
  ``aten._efficient_attention_forward`` (memory-efficient / xFormers kernel)
  elsewhere, e.g. Kaggle T4 / P100 / V100. Same zero-padding computation as
  ``torch_nested`` but without the nested-tensor Python dispatch overhead.
* ``torch_nested`` – PyTorch nested-jagged tensors (NJT) + ``scaled_dot_product_attention``.
  On CUDA this dispatches to PyTorch's built-in flash / memory-efficient
  kernels, so you get varlen flash attention without the extra dependency.
* ``padded``       – Reference implementation: pad to ``[B, L]``, run SDPA with a
  causal + key-padding mask, un-pad. Works everywhere (CPU included) and is
  what the tests compare the fast paths against.

``auto`` picks ``flash_attn`` (if installed and the GPU is Ampere or newer,
which FlashAttention-2 requires) > ``torch_varlen`` > ``torch_nested`` on CUDA
and ``padded`` on CPU. If the chosen fast path fails at runtime (e.g. an old GPU or PyTorch
without NJT support for this case), ``auto`` warns once and falls back to the
next backend, so the model always runs. :func:`effective_backend` reports what
actually ran.
"""

from __future__ import annotations

import enum
import warnings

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
    TORCH_VARLEN = "torch_varlen"
    TORCH_NESTED = "torch_nested"
    PADDED = "padded"


def flash_attn_supported(device: torch.device) -> bool:
    """FlashAttention-2/3 is installed and the GPU is sm80+ (Ampere, Ada, Hopper, ...)."""
    if not HAS_FLASH_ATTN or device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8


# backends that failed at runtime under ``auto`` (per device type), skipped afterwards
_AUTO_DISABLED: set[AttentionBackend] = set()


def _auto_candidates(device: torch.device) -> list[AttentionBackend]:
    if device.type != "cuda":
        return [AttentionBackend.PADDED]
    cands = [AttentionBackend.TORCH_VARLEN, AttentionBackend.TORCH_NESTED, AttentionBackend.PADDED]
    if flash_attn_supported(device):
        cands.insert(0, AttentionBackend.FLASH_ATTN)
    return [c for c in cands if c not in _AUTO_DISABLED]


def effective_backend(backend: str | AttentionBackend, device: torch.device | str) -> AttentionBackend:
    """The backend that will actually run for ``backend`` on ``device`` right now."""
    device = torch.device(device)
    if AttentionBackend(backend) == AttentionBackend.AUTO:
        return _auto_candidates(device)[0]
    return resolve_backend(backend, device)


def resolve_backend(backend: str | AttentionBackend, device: torch.device) -> AttentionBackend:
    backend = AttentionBackend(backend)
    if backend != AttentionBackend.AUTO:
        if backend == AttentionBackend.FLASH_ATTN and not HAS_FLASH_ATTN:
            raise RuntimeError("attention_backend='flash_attn' but the flash-attn package is not installed")
        if backend != AttentionBackend.PADDED and device.type != "cuda":
            raise RuntimeError(f"attention_backend='{backend.value}' requires CUDA tensors")
        return backend
    return _auto_candidates(device)[0]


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


def _torch_varlen(q, k, v, offsets, max_seqlen, dropout_p, scale):
    """Call PyTorch's varlen flash / memory-efficient kernels directly (both are differentiable)."""
    orig_dtype = q.dtype
    ampere = torch.cuda.get_device_capability(q.device)[0] >= 8
    head_dim = q.shape[-1]
    cu = offsets.to(torch.int32)
    q, k, v = (t.contiguous() for t in (q, k, v))
    if ampere and orig_dtype in _FLASH_DTYPES and head_dim % 8 == 0 and head_dim <= 256:
        out = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, max_seqlen, max_seqlen, dropout_p, True, False, scale=scale
        )[0]
        return out
    if orig_dtype == torch.bfloat16 and not ampere:  # no bf16 kernel before sm80
        q, k, v = (t.to(torch.float16) for t in (q, k, v))
    need_lse = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    out = torch.ops.aten._efficient_attention_forward(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        None,
        cu,
        cu,
        max_seqlen,
        max_seqlen,
        dropout_p,
        1,  # custom_mask_type 1 = causal (top-left aligned)
        need_lse,
        scale=scale,
    )[0]
    return out.squeeze(0).to(orig_dtype)


def _torch_nested(q, k, v, offsets, max_seqlen, dropout_p, scale):
    orig_dtype = q.dtype
    if orig_dtype == torch.bfloat16 and torch.cuda.get_device_capability(q.device)[0] < 8:
        # Pre-Ampere GPUs (T4, P100, V100) have no bf16 SDPA kernel for nested tensors; fp16 works.
        q, k, v = (t.to(torch.float16) for t in (q, k, v))
    return _torch_nested_impl(q, k, v, offsets, max_seqlen, dropout_p, scale).to(orig_dtype)


def _torch_nested_impl(q, k, v, offsets, max_seqlen, dropout_p, scale):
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
    AttentionBackend.TORCH_VARLEN: _torch_varlen,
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
    head_dim = q.shape[-1]
    if head_dim % 8 != 0:
        # Fused kernels need head_dim % 8 == 0 (e.g. d_model=50, 1 head as in the SASRec papers).
        # Zero-padding q/k/v leaves q.k and the softmax unchanged; the extra v columns are dropped.
        pad = 8 - head_dim % 8
        q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
        scale = scale if scale is not None else head_dim**-0.5
        return jagged_causal_attention(q, k, v, offsets, max_seqlen, dropout_p, backend, scale)[..., :head_dim]
    if AttentionBackend(backend) != AttentionBackend.AUTO:
        return _IMPLS[resolve_backend(backend, q.device)](q, k, v, offsets, max_seqlen, dropout_p, scale)
    cands = _auto_candidates(q.device)
    for i, be in enumerate(cands):
        if i == len(cands) - 1:
            return _IMPLS[be](q, k, v, offsets, max_seqlen, dropout_p, scale)
        try:
            return _IMPLS[be](q, k, v, offsets, max_seqlen, dropout_p, scale)
        except (RuntimeError, NotImplementedError) as e:
            _AUTO_DISABLED.add(be)
            warnings.warn(
                f"attention backend '{be.value}' failed ({e}); falling back to '{cands[i + 1].value}'", stacklevel=2
            )
    raise AssertionError("unreachable")
