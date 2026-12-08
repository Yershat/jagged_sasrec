# ruff: noqa: E741
"""Causal varlen (jagged) attention with dropout, written in Triton.

FlashAttention-2 style: one program per (query block, sequence, head) in the
forward pass, one per (key block, sequence, head) in the backward pass, online
softmax, nothing of size ``L x L`` ever materialised. Sequences are addressed
through the jagged ``offsets`` (``cu_seqlens``), so padding is never computed.

Why it exists: on GPUs without FlashAttention-2 (T4, V100, P100) the only fused
varlen kernel PyTorch exposes is the memory-efficient one, and its attention
dropout fails our forward/backward consistency self-check there. Attention
dropout is part of the SASRec recipe (RePlay uses it), so this kernel
implements it itself: the keep-mask is a counter-based Philox stream
(``tl.rand(seed, offset)``) indexed by (head, query token, key position), so the
backward pass regenerates exactly the mask the forward pass used.

Works on any GPU Triton supports (T4 and newer), fp16 / bf16 (bf16 needs sm80) / fp32,
any head dim up to 256 (padded internally to a power of two).
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - depends on environment
    HAS_TRITON = False

LOG2E = 1.4426950408889634


if HAS_TRITON:

    @triton.jit
    def _dropout_keep(seed, h, tok, n, max_seqlen, total, p_drop):
        # one Philox draw per (head, query token, key position): unique, and the same in fwd and bwd
        rng_off = (h * total + tok[:, None]) * max_seqlen + n[None, :]
        return tl.rand(seed, rng_off) >= p_drop

    # Triton specialises int arguments on "== 1" and "divisible by 16" and compiles a new kernel for each
    # combination. total / max_seqlen / seed change every batch, which caused ~8 compiles per kernel;
    # do_not_specialize keeps it to one. HEAD_DIM is a runtime value too, so the kernels the GPU
    # self-check compiles (head dim 64) are reused for any head dim <= 64 (e.g. 50).
    @triton.jit(do_not_specialize=["total", "max_seqlen", "seed", "HEAD_DIM"])
    def _fwd_kernel(
        Q, K, V, O, LSE, OFFSETS,
        stride_t, stride_h, o_stride_t, o_stride_h,
        total, max_seqlen, sm_scale_log2, p_drop, seed,
        HEAD_DIM, BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, DROPOUT: tl.constexpr,
    ):  # fmt: skip
        pid_m = tl.program_id(0)
        b = tl.program_id(1)
        h = tl.program_id(2)
        start = tl.load(OFFSETS + b)
        seqlen = tl.load(OFFSETS + b + 1) - start
        if pid_m * BLOCK_M >= seqlen:
            return
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_valid = offs_m < seqlen
        d_valid = offs_d < HEAD_DIM
        q = tl.load(
            Q + (start + offs_m)[:, None] * stride_t + h * stride_h + offs_d[None, :],
            mask=m_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        end_n = tl.minimum((pid_m + 1) * BLOCK_M, seqlen)
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < seqlen
            kv_off = (start + offs_n)[:, None] * stride_t + h * stride_h + offs_d[None, :]
            kv_mask = n_valid[:, None] & d_valid[None, :]
            k = tl.load(K + kv_off, mask=kv_mask, other=0.0)
            v = tl.load(V + kv_off, mask=kv_mask, other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale_log2  # log2 domain
            allowed = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :]
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)  # normaliser uses the un-dropped probabilities
            if DROPOUT:
                keep = _dropout_keep(seed, h, start + offs_m, offs_n, max_seqlen, total, p_drop)
                p = tl.where(keep, p / (1.0 - p_drop), 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        acc = acc / l_i[:, None]
        tl.store(
            O + (start + offs_m)[:, None] * o_stride_t + h * o_stride_h + offs_d[None, :],
            acc.to(O.dtype.element_ty),
            mask=m_valid[:, None] & d_valid[None, :],
        )
        tl.store(LSE + h * total + start + offs_m, m_i + tl.log2(l_i), mask=m_valid)

    @triton.jit(do_not_specialize=["total", "HEAD_DIM"])
    def _bwd_preprocess(O, DO, DELTA, stride_t, stride_h, total, HEAD_DIM, BLOCK_D: tl.constexpr):
        tok = tl.program_id(0)
        h = tl.program_id(1)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < HEAD_DIM
        o = tl.load(O + tok * stride_t + h * stride_h + offs_d, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO + tok * stride_t + h * stride_h + offs_d, mask=mask, other=0.0).to(tl.float32)
        tl.store(DELTA + h * total + tok, tl.sum(o * do, 0))

    @triton.jit(do_not_specialize=["total", "max_seqlen", "seed", "HEAD_DIM"])
    def _bwd_kernel(
        Q, K, V, DO, DQ, DK, DV, LSE, DELTA, OFFSETS,
        stride_t, stride_h, dq_stride_t, dq_stride_h,
        total, max_seqlen, sm_scale, p_drop, seed,
        HEAD_DIM, BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, DROPOUT: tl.constexpr,
    ):  # fmt: skip
        pid_n = tl.program_id(0)
        b = tl.program_id(1)
        h = tl.program_id(2)
        start = tl.load(OFFSETS + b)
        seqlen = tl.load(OFFSETS + b + 1) - start
        if pid_n * BLOCK_N >= seqlen:
            return
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        n_valid = offs_n < seqlen
        d_valid = offs_d < HEAD_DIM
        kv_off = (start + offs_n)[:, None] * stride_t + h * stride_h + offs_d[None, :]
        kv_mask = n_valid[:, None] & d_valid[None, :]
        k = tl.load(K + kv_off, mask=kv_mask, other=0.0)
        v = tl.load(V + kv_off, mask=kv_mask, other=0.0)
        dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        sm_scale_log2 = sm_scale * 1.4426950408889634
        # causal: only query rows >= the first key of this block see it
        lo = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
        for start_m in range(lo, seqlen, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_valid = offs_m < seqlen
            q_off = (start + offs_m)[:, None] * stride_t + h * stride_h + offs_d[None, :]
            q_mask = m_valid[:, None] & d_valid[None, :]
            q = tl.load(Q + q_off, mask=q_mask, other=0.0)
            do = tl.load(DO + q_off, mask=q_mask, other=0.0)
            lse = tl.load(LSE + h * total + start + offs_m, mask=m_valid, other=0.0)
            delta = tl.load(DELTA + h * total + start + offs_m, mask=m_valid, other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale_log2
            allowed = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :] & m_valid[:, None]
            p = tl.where(allowed, tl.exp2(s - lse[:, None]), 0.0)  # [M, N] un-dropped probabilities
            dp = tl.dot(do, tl.trans(v))  # dL / d(dropped P)
            if DROPOUT:
                keep = _dropout_keep(seed, h, start + offs_m, offs_n, max_seqlen, total, p_drop)
                scale_keep = tl.where(keep, 1.0 / (1.0 - p_drop), 0.0)
                p_used = p * scale_keep
                dp = dp * scale_keep
            else:
                p_used = p
            dv += tl.dot(tl.trans(p_used.to(do.dtype)), do)
            ds = p * (dp - delta[:, None])  # [M, N]
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
            dq = tl.dot(ds.to(k.dtype), k) * sm_scale
            tl.atomic_add(
                DQ + (start + offs_m)[:, None] * dq_stride_t + h * dq_stride_h + offs_d[None, :],
                dq,
                mask=q_mask,
            )
        tl.store(DK + kv_off, (dk * sm_scale).to(DK.dtype.element_ty), mask=kv_mask)
        tl.store(DV + kv_off, dv.to(DV.dtype.element_ty), mask=kv_mask)


# (BLOCK_M, BLOCK_N) candidates, largest first. The first one that fits the GPU's shared memory
# (T4: 64 KiB per block) is cached per (kernel, head dim, dtype, device).
# The backward pass holds ~2x the tiles of the forward pass, so it starts smaller: on a T4 the 64x64
# backward needs 96 KiB of shared memory (limit 64 KiB) and every failed size costs a compile.
_LADDER = ((64, 64), (64, 32), (32, 32), (32, 16), (16, 16))
_BWD_LADDER = ((32, 32), (32, 16), (16, 16))
_CHOSEN: dict[tuple, tuple[int, int]] = {}


def _launch(kind, kernel, grid_fn, args, key, **meta):
    """Launch ``kernel`` with the largest block sizes that fit; remember what worked."""
    cached = _CHOSEN.get((kind, *key))
    ladder = (cached,) if cached else _LADDER
    for i, (bm, bn) in enumerate(ladder):
        try:
            kernel[grid_fn(bm, bn)](*args, BLOCK_M=bm, BLOCK_N=bn, **meta)
            _CHOSEN[(kind, *key)] = (bm, bn)
            return
        except Exception as e:  # triton.runtime.errors.OutOfResources is not a RuntimeError
            if "out of resource" not in str(e).lower() or i == len(ladder) - 1:
                raise


class _TritonJaggedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, offsets, max_seqlen, dropout_p, scale):
        total, heads, head_dim = q.shape
        q, k, v = (t.contiguous() for t in (q, k, v))
        batch = offsets.numel() - 1
        block_d = max(16, triton.next_power_of_2(head_dim))
        o = torch.empty_like(q)
        lse = torch.empty((heads, total), device=q.device, dtype=torch.float32)
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if dropout_p > 0 else 0
        offsets = offsets.to(torch.int32).contiguous()
        key = (block_d, q.dtype, q.device.index, dropout_p > 0)
        _launch(
            "fwd",
            _fwd_kernel,
            lambda bm, bn: (triton.cdiv(max_seqlen, bm), batch, heads),
            (q, k, v, o, lse, offsets, q.stride(0), q.stride(1), o.stride(0), o.stride(1),
             total, max_seqlen, scale * LOG2E, float(dropout_p), seed),
            key,
            HEAD_DIM=head_dim, BLOCK_D=block_d, DROPOUT=dropout_p > 0, num_warps=4, num_stages=1,
        )  # fmt: skip
        ctx.save_for_backward(q, k, v, o, lse, offsets)
        ctx.meta = (max_seqlen, float(dropout_p), scale, seed, block_d)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, offsets = ctx.saved_tensors
        max_seqlen, dropout_p, scale, seed, block_d = ctx.meta
        total, heads, head_dim = q.shape
        batch = offsets.numel() - 1
        do = do.contiguous()
        delta = torch.empty_like(lse)
        _bwd_preprocess[(total, heads)](
            o, do, delta, o.stride(0), o.stride(1), total, HEAD_DIM=head_dim, BLOCK_D=block_d
        )
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        key = (block_d, q.dtype, q.device.index, dropout_p > 0)
        dq_holder = []

        def args():
            # dq is accumulated with atomics: re-zero it for every launch attempt
            dq = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
            dq_holder[:] = [dq]
            return dq

        dq = args()
        launch_args = [q, k, v, do, dq, dk, dv, lse, delta, offsets, q.stride(0), q.stride(1),
                       dq.stride(0), dq.stride(1), total, max_seqlen, scale, dropout_p, seed]  # fmt: skip
        cached = _CHOSEN.get(("bwd", *key))
        ladder = (cached,) if cached else _BWD_LADDER
        for i, (bm, bn) in enumerate(ladder):
            try:
                _bwd_kernel[(triton.cdiv(max_seqlen, bn), batch, heads)](
                    *launch_args, HEAD_DIM=head_dim, BLOCK_D=block_d, BLOCK_M=bm, BLOCK_N=bn,
                    DROPOUT=dropout_p > 0, num_warps=4, num_stages=1,
                )  # fmt: skip
                _CHOSEN[("bwd", *key)] = (bm, bn)
                break
            except Exception as e:
                if "out of resource" not in str(e).lower() or i == len(ladder) - 1:
                    raise
                launch_args[4] = args()
        return dq_holder[0].to(q.dtype), dk, dv, None, None, None, None


def triton_jagged_attention(q, k, v, offsets, max_seqlen, dropout_p=0.0, scale=None):
    """``[T, H, D]`` jagged q/k/v -> ``[T, H, D]`` causal attention output (Triton kernels)."""
    if not HAS_TRITON:
        raise RuntimeError("triton is not installed")
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    orig = q.dtype
    if q.is_cuda and orig == torch.bfloat16 and torch.cuda.get_device_capability(q.device)[0] < 8:
        q, k, v = (t.to(torch.float16) for t in (q, k, v))  # no bf16 tensor cores before sm80
    return _TritonJaggedAttention.apply(q, k, v, offsets, int(max_seqlen), float(dropout_p), float(scale)).to(orig)
