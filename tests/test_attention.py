import math

import pytest
import torch

from jagged_sasrec.attention import HAS_FLASH_ATTN, AttentionBackend, jagged_causal_attention, resolve_backend
from tests.conftest import random_offsets

LENGTHS = [5, 1, 17, 9, 32]


def reference_attention(q, k, v, offsets):
    """Independent loop-over-sequences causal attention in float64."""
    out = torch.empty_like(q, dtype=torch.float64)
    for b in range(offsets.numel() - 1):
        s, e = offsets[b].item(), offsets[b + 1].item()
        qb, kb, vb = (t[s:e].double().transpose(0, 1) for t in (q, k, v))  # [H, L, D]
        att = qb @ kb.transpose(-1, -2) / math.sqrt(q.shape[-1])
        L = e - s
        att = att.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), -torch.inf)
        out[s:e] = (att.softmax(-1) @ vb).transpose(0, 1)
    return out


def make_qkv(device="cpu", dtype=torch.float32, heads=2, dim=16):
    offsets = random_offsets(LENGTHS).to(device)
    t = offsets[-1].item()
    q, k, v = (torch.randn(t, heads, dim, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    return q, k, v, offsets, max(LENGTHS)


def test_padded_matches_reference():
    q, k, v, offsets, max_len = make_qkv()
    out = jagged_causal_attention(q, k, v, offsets, max_len, backend="padded")
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, offsets), atol=1e-5, rtol=1e-5)


def test_padded_gradients_match_reference():
    q, k, v, offsets, max_len = make_qkv()
    g = torch.randn(q.shape)
    jagged_causal_attention(q, k, v, offsets, max_len, backend="padded").backward(g)
    grads = [t.grad.clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    reference_attention(q, k, v, offsets).backward(g.double())
    for a, t in zip(grads, (q, k, v), strict=True):
        torch.testing.assert_close(a, t.grad, atol=1e-5, rtol=1e-5)


def test_no_leakage_across_sequences():
    q, k, v, offsets, max_len = make_qkv()
    base = jagged_causal_attention(q, k, v, offsets, max_len, backend="padded").detach()
    v2 = v.detach().clone()
    v2[offsets[2] : offsets[3]] += 100.0  # perturb sequence 2 only
    out = jagged_causal_attention(q, k, v2, offsets, max_len, backend="padded")
    mask = torch.ones(q.shape[0], dtype=torch.bool)
    mask[offsets[2] : offsets[3]] = False
    torch.testing.assert_close(out[mask], base[mask])


def test_auto_is_padded_on_cpu():
    assert resolve_backend("auto", torch.device("cpu")) == AttentionBackend.PADDED
    with pytest.raises(RuntimeError):
        resolve_backend("torch_nested", torch.device("cpu"))


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize(
    "backend",
    [
        "torch_nested",
        pytest.param("flash_attn", marks=pytest.mark.skipif(not HAS_FLASH_ATTN, reason="flash-attn not installed")),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_backends_match_reference(backend, dtype):
    q, k, v, offsets, max_len = make_qkv("cuda", dtype, heads=4, dim=64)
    out = jagged_causal_attention(q, k, v, offsets, max_len, backend=backend)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, offsets), atol=2e-2, rtol=2e-2)
    out.float().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


@cuda
@pytest.mark.parametrize("backend", ["torch_varlen", "torch_nested"])
def test_cuda_backends_dropout_and_fp32_run(backend):
    q, k, v, offsets, max_len = make_qkv("cuda", torch.float32, heads=2, dim=32)
    out = jagged_causal_attention(q, k, v, offsets, max_len, backend=backend)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, offsets), atol=2e-2, rtol=2e-2)
    out = jagged_causal_attention(q, k, v, offsets, max_len, dropout_p=0.1, backend=backend)
    out.sum().backward()
    assert torch.isfinite(q.grad).all()


def test_odd_head_dim_is_padded_correctly():
    offsets = random_offsets(LENGTHS)
    t = offsets[-1].item()
    q, k, v = (torch.randn(t, 1, 50) for _ in range(3))
    out = jagged_causal_attention(q, k, v, offsets, max(LENGTHS), backend="padded")
    assert out.shape == (t, 1, 50)
    torch.testing.assert_close(out.double(), reference_attention(q, k, v, offsets), atol=1e-5, rtol=1e-5)


def test_check_backend_passes_reference_and_catches_bad_dropout(monkeypatch):
    import torch.nn.functional as F

    import jagged_sasrec.attention as att

    assert att.check_backend("padded", "cpu", torch.float32) == (True, "ok")

    def wrong_dropout(q, k, v, offsets, max_seqlen, dropout_p, scale):  # drops outputs, not attention probs
        return F.dropout(att._padded(q, k, v, offsets, max_seqlen, 0.0, scale), dropout_p)

    monkeypatch.setitem(att._IMPLS, AttentionBackend.TORCH_NESTED, wrong_dropout)
    ok, msg = att.check_backend("torch_nested", "cpu", torch.float32)
    assert not ok and "dropout" in msg
    ok, _ = att.check_backend("torch_nested", "cpu", torch.float32, dropout_p=0.0)
    assert ok


TRITON_CHECK = """
import os, sys
os.environ["TRITON_INTERPRET"] = "1"  # run the Triton kernels on CPU
import torch
from jagged_sasrec.attention import check_backend
ok, msg = check_backend("triton", "cpu", torch.float32, dropout_p=0.2)
print(msg)
sys.exit(0 if ok else 1)
"""


def test_triton_kernels_match_reference_in_interpreter():
    """fwd/bwd vs padded reference, dropout mask consistency and unbiasedness (Triton CPU interpreter)."""
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("triton")
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "-c", TRITON_CHECK],
        capture_output=True,
        text=True,
        cwd=root,
        env={**__import__("os").environ, "PYTHONPATH": str(root)},
        timeout=600,
    )
    assert r.returncode == 0, r.stdout + r.stderr
