"""Compare jagged attention backends (and a full SASRec forward/backward) on GPU.

    python benchmarks/bench_attention.py --batch-size 256 --max-len 200 --dist zipf

The ``padded`` row is what a classic SASRec does: pad every sequence to the
longest one and mask. ``flash_attn`` / ``torch_nested`` run on the jagged
tokens only, so their advantage grows with how skewed the lengths are.
"""

from __future__ import annotations

import argparse

import torch

from jagged_sasrec import HAS_FLASH_ATTN, SasRec, SasRecConfig, jagged_causal_attention, lengths_to_offsets


def sample_lengths(n: int, max_len: int, dist: str, gen: torch.Generator) -> torch.Tensor:
    if dist == "uniform":
        return torch.randint(1, max_len + 1, (n,), generator=gen)
    if dist == "full":
        return torch.full((n,), max_len)
    # zipf-ish: most users short, a few long (typical of real interaction logs)
    u = torch.rand(n, generator=gen)
    return (max_len**u).long().clamp(1, max_len)


def bench(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--dist", choices=("zipf", "uniform", "full"), default="zipf")
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    args = p.parse_args()
    assert torch.cuda.is_available(), "this benchmark needs a GPU"

    gen = torch.Generator().manual_seed(0)
    lengths = sample_lengths(args.batch_size, args.max_len, args.dist, gen)
    offsets = lengths_to_offsets(lengths).cuda()
    max_len = int(lengths.max())
    total = int(lengths.sum())
    print(
        f"B={args.batch_size}  tokens={total}  padded tokens={args.batch_size * max_len}  "
        f"fill={total / (args.batch_size * max_len):.1%}  GPU={torch.cuda.get_device_name()}"
    )

    backends = ["padded", "torch_nested"] + (["flash_attn"] if HAS_FLASH_ATTN else [])
    hd = args.d_model // args.heads

    print("\nattention fwd+bwd (bf16)")
    for be in backends:
        q, k, v = (
            torch.randn(total, args.heads, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(3)
        )

        def step(q=q, k=k, v=v, be=be):
            jagged_causal_attention(q, k, v, offsets, max_len, backend=be).sum().backward()

        print(f"  {be:13s} {bench(step):8.3f} ms")

    print("\nSASRec fwd+bwd (bf16 autocast)")
    values = torch.randint(1, 10_000, (total,), device="cuda")
    for be in backends:
        cfg = SasRecConfig(
            num_items=10_000,
            max_seq_len=args.max_len,
            d_model=args.d_model,
            num_heads=args.heads,
            num_layers=args.layers,
            attention_backend=be,
        )
        model = SasRec(cfg).cuda()

        def step(model=model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(values, offsets, max_len).float().sum().backward()

        ms = bench(step)
        print(f"  {be:13s} {ms:8.3f} ms   {total / ms * 1e3:,.0f} tok/s")


if __name__ == "__main__":
    main()
