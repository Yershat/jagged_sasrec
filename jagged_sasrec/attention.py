"""Causal self-attention over jagged sequences.

Five interchangeable backends compute the same thing — per-sequence causal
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
* ``triton``       – our own FlashAttention-2-style varlen kernels in Triton
  (:mod:`jagged_sasrec.triton_attention`) with attention dropout done right:
  the keep-mask is regenerated from a Philox counter in the backward pass. Used
  for training with attention dropout on GPUs without FlashAttention-2 (T4,
  V100), where PyTorch's memory-efficient kernel fails the dropout self-check.
* ``torch_nested`` – PyTorch nested-jagged tensors (NJT) + ``scaled_dot_product_attention``.
  On CUDA this dispatches to PyTorch's built-in flash / memory-efficient
  kernels, so you get varlen flash attention without the extra dependency.
* ``padded``       – Reference implementation: pad to ``[B, L]``, run SDPA with a
  causal + key-padding mask, un-pad. Works everywhere (CPU included) and is
  what the tests compare the fast paths against.

``auto`` picks ``flash_attn`` (if installed and the GPU is Ampere or newer,
which FlashAttention-2 requires) > ``torch_varlen`` > ``triton`` > ``torch_nested``
on CUDA and ``padded`` on CPU. :func:`self_check` verifies each of them on the
current GPU (forward, backward and dropout) and drops the ones that fail. If the chosen fast path fails at runtime (e.g. an old GPU or PyTorch
without NJT support for this case), ``auto`` warns once and falls back to the
next backend, so the model always runs. :func:`effective_backend` reports what
actually ran.
"""

from __future__ import annotations

import enum
import math
import warnings

import torch
import torch.nn.functional as F

from .jagged import jagged_to_padded, offsets_to_lengths, padded_to_jagged
from .triton_attention import HAS_TRITON, triton_jagged_attention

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
    TRITON = "triton"
    TORCH_NESTED = "torch_nested"
    PADDED = "padded"


def flash_attn_supported(device: torch.device) -> bool:
    """FlashAttention-2/3 is installed and the GPU is sm80+ (Ampere, Ada, Hopper, ...)."""
    if not HAS_FLASH_ATTN or device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8


# backends that failed at runtime under ``auto`` (per device type), skipped afterwards
_AUTO_DISABLED: set[AttentionBackend] = set()
# backends whose in-kernel attention dropout failed the self-check: skipped by ``auto`` only when dropout_p > 0
_AUTO_DROPOUT_DISABLED: set[AttentionBackend] = set()


def _auto_candidates(device: torch.device, dropout: bool = False) -> list[AttentionBackend]:
    if device.type != "cuda":
        return [AttentionBackend.PADDED]
    cands = [AttentionBackend.TORCH_VARLEN, AttentionBackend.TORCH_NESTED, AttentionBackend.PADDED]
    if HAS_TRITON:
        cands.insert(1, AttentionBackend.TRITON)
    if flash_attn_supported(device):
        cands.insert(0, AttentionBackend.FLASH_ATTN)
    skip = _AUTO_DISABLED | (_AUTO_DROPOUT_DISABLED if dropout else set())
    return [c for c in cands if c not in skip]


def effective_backend(
    backend: str | AttentionBackend, device: torch.device | str, dropout: bool = False
) -> AttentionBackend:
    """The backend that will actually run for ``backend`` on ``device`` right now
    (``dropout=True``: for a call with attention dropout, i.e. training)."""
    device = torch.device(device)
    if AttentionBackend(backend) == AttentionBackend.AUTO:
        return _auto_candidates(device, dropout)[0]
    return resolve_backend(backend, device)


def resolve_backend(backend: str | AttentionBackend, device: torch.device) -> AttentionBackend:
    backend = AttentionBackend(backend)
    if backend != AttentionBackend.AUTO:
        if backend == AttentionBackend.TRITON and not HAS_TRITON:
            raise RuntimeError("attention_backend='triton' but triton is not installed")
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
    AttentionBackend.TRITON: triton_jagged_attention,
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
    cands = _auto_candidates(q.device, dropout=dropout_p > 0)
    for i, be in enumerate(cands):
        if i == len(cands) - 1:
            return _IMPLS[be](q, k, v, offsets, max_seqlen, dropout_p, scale)
        try:
            return _IMPLS[be](q, k, v, offsets, max_seqlen, dropout_p, scale)
        except Exception as e:  # noqa: BLE001 - any kernel failure (incl. Triton OutOfResources)
            _AUTO_DISABLED.add(be)
            warnings.warn(
                f"attention backend '{be.value}' failed ({e}); falling back to '{cands[i + 1].value}'", stacklevel=2
            )
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- numerical self-check


def check_backend(
    backend: str | AttentionBackend,
    device: torch.device | str,
    dtype: torch.dtype = torch.float16,
    dropout_p: float = 0.2,
    seed: int = 0,
) -> tuple[bool, str]:
    """Check a fused backend against the padded reference on this device / dtype.

    Three tests, each forward *and* backward:

    1. ``dropout_p = 0``: output and q/k/v gradients equal the padded reference.
    2. dropout mask consistency: with one-hot values the output exposes the dropped
       attention matrix, so ``dV`` must equal ``P_dropᵀ · dO`` exactly. A kernel whose
       backward uses a different dropout mask than its forward fails here.
    3. dropout is unbiased and drops about ``dropout_p`` of the causal entries.

    Returns ``(ok, message)``.
    """
    device = torch.device(device)
    backend = AttentionBackend(backend)
    impl = _IMPLS[backend]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lengths = [5, 17, 1, 40, 23, 2]
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device)
    total, max_len, heads, dim = sum(lengths), max(lengths), 2, 64
    tol = 3e-2 if dtype in _FLASH_DTYPES else 1e-4

    def rand(*shape):
        return (torch.randn(*shape, generator=gen) * 0.5).to(device=device, dtype=dtype)

    def close(a, b):
        return (a.float() - b.float()).abs().max().item() <= tol * (1 + b.float().abs().max().item())

    try:
        # 1. exact match without dropout -------------------------------------------------
        q, k, v, g = (rand(total, heads, dim) for _ in range(4))
        outs = []
        for fn in (impl, _padded):
            qq, kk, vv = (t.detach().float().clone().requires_grad_() for t in (q, k, v))
            if fn is impl:
                qq, kk, vv = (t.detach().clone().requires_grad_() for t in (q, k, v))
            o = fn(qq, kk, vv, offsets, max_len, 0.0, None)
            o.float().backward(g.float())
            outs.append((o, qq.grad, kk.grad, vv.grad))
        for name, a, b in zip(("out", "dq", "dk", "dv"), outs[0], outs[1], strict=True):
            if not close(a, b):
                return False, f"no-dropout {name} differs from the padded reference"
        if dropout_p == 0.0:
            return True, "ok"

        # 2. dropout mask used in backward == mask used in forward -----------------------
        seg = torch.repeat_interleave(torch.arange(len(lengths), device=device), torch.tensor(lengths, device=device))
        pos = torch.arange(total, device=device) - offsets[:-1][seg]
        onehot = F.one_hot(pos, dim).to(dtype)[:, None, :].expand(total, heads, dim).contiguous()
        q2, k2 = (t.detach().clone().requires_grad_() for t in (q, k))
        v2 = onehot.clone().requires_grad_()
        o = impl(q2, k2, v2, offsets, max_len, dropout_p, None)  # o[t, h, j] = P_drop[t, j]
        o.float().backward(g.float())
        same_seq = seg[:, None] == seg[None, :]
        p_drop = o.detach().float()[:, :, pos].permute(1, 0, 2) * same_seq  # [H, T(query), T(key)]
        expected_dv = torch.einsum("hts,thd->shd", p_drop, g.float())
        if not close(v2.grad, expected_dv):
            return (
                False,
                "dropout: gradients do not match the dropped attention the forward pass used (wrong gradients)",
            )

        # 3. unbiased and drops ~dropout_p ------------------------------------------------
        with torch.no_grad():
            ref = _padded(q.float(), k.float(), onehot.float(), offsets, max_len, 0.0, None)
            acc = torch.zeros_like(ref)
            zeros = kept = 0
            causal = (pos[None, :] <= pos[:, None]) & same_seq  # [T(query), T(key)]
            runs = 200
            for _ in range(runs):
                o = impl(q, k, onehot, offsets, max_len, dropout_p, None).float()
                acc += o
                entries = o[:, :, pos].permute(1, 0, 2)[:, causal]
                zeros += (entries == 0).sum().item()
                kept += entries.numel()
            rate = zeros / kept
            if abs(rate - dropout_p) > 0.05:
                return False, f"dropout: dropped {rate:.3f} of entries, expected {dropout_p}"
            # each entry P·keep/(1-p) has std P·sqrt(p/(1-p)): allow 6 standard errors of the mean
            std_err = ref * math.sqrt(dropout_p / (1 - dropout_p)) / math.sqrt(runs)
            if ((acc / runs - ref).abs() > 6 * std_err + 1e-2).any():
                return False, "dropout: output is biased (E[out] != no-dropout out)"
        return True, "ok"
    except Exception as e:  # noqa: BLE001 - e.g. Triton OutOfResources
        return False, f"failed to run: {e}"


def self_check(
    device: torch.device | str, dtype: torch.dtype = torch.float16, dropout_p: float = 0.2
) -> dict[str, str]:
    """Run :func:`check_backend` on every fused backend ``auto`` could pick on ``device``.

    Backends that fail are removed from ``auto`` (so models built with
    ``attention_backend="auto"`` fall back to the next correct one). Returns
    ``{backend: "ok" | reason}``.
    """
    device = torch.device(device)
    report = {}
    for be in _auto_candidates(device):
        if be == AttentionBackend.PADDED:
            continue
        ok, msg = check_backend(be, device, dtype, 0.0)
        if not ok:
            _AUTO_DISABLED.add(be)
            report[be.value] = msg
            warnings.warn(f"attention backend '{be.value}' failed the self-check ({msg}); not using it", stacklevel=2)
            continue
        ok, msg = check_backend(be, device, dtype, dropout_p) if dropout_p > 0 else (True, "ok")
        report[be.value] = msg
        if not ok:
            _AUTO_DROPOUT_DISABLED.add(be)
            report[be.value] = f"{msg} -> used only without dropout (eval / inference)"
            warnings.warn(
                f"attention backend '{be.value}' failed the dropout self-check ({msg}); "
                "training with attention dropout falls back to the next backend",
                stacklevel=2,
            )
    return report
