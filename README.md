# jagged-sasrec

**SASRec on HSTU-style jagged tensors, with varlen Flash Attention.** No padding, no wasted FLOPs.

Classic SASRec implementations left-pad every user history to `max_len` and mask. With real interaction logs (most users short, a few very long) most of the batch is padding, and it still gets embedded, projected, attended to and pushed through the FFN.

This repo is a from-scratch SASRec where every tensor is **jagged**, the same layout used by [HSTU / generative-recommenders](https://github.com/facebookresearch/generative-recommenders), FBGEMM and TorchRec:

```
values  = [ a1 a2 a3 | b1 | c1 c2 c3 c4 c5 ]    # [T] all tokens back to back
offsets = [ 0,        3,   4,              9 ]   # [B + 1] sequence boundaries
```

`offsets` is exactly FlashAttention's `cu_seqlens`, so attention runs through `flash_attn_varlen_func` with `causal=True` directly on the packed tokens. Compute scales with the **number of real interactions**, not `batch_size × max_len`.

## Features

- **Jagged end to end.** Embeddings, QKV projections, attention, FFN, LayerNorm and losses all operate on `[T, d]`.
- **Three attention backends, same result:**
  | backend | where | what |
  |---|---|---|
  | `flash_attn` | CUDA | FlashAttention-2 `flash_attn_varlen_func`, or FlashAttention-3 (`flash_attn_interface`) on Hopper when installed and dropout is off |
  | `torch_nested` | CUDA | PyTorch nested-jagged tensors + `scaled_dot_product_attention` (PyTorch's built-in flash / mem-efficient kernels, no extra dependency) |
  | `padded` | anywhere | Reference: pad, mask, SDPA, un-pad. Used on CPU and as the ground truth in tests |
  
  `auto` (default) picks `flash_attn` → `torch_nested` on GPU and `padded` on CPU.
- **Losses:** original SASRec `bce` (1 negative / position), HSTU-style `sampled_softmax` (shared negatives, accidental-hit masking, cosine similarity + temperature), and `full_softmax`.
- **Token-budget batching** (`--max-tokens`): pack batches by total tokens instead of number of users, so step cost stays flat however skewed lengths are.
- **Full-catalog evaluation:** leave-one-out HR@K, NDCG@K and MRR ranked against every item (no sampled-negative metrics).
- **Data:** MovieLens-1M downloader, generic CSV loader (`user_id,item_id,timestamp`), and a learnable synthetic dataset.
- bf16/fp16 autocast, optional `torch.compile`, pure-PyTorch jagged ops (no FBGEMM needed).

## Install

```bash
git clone https://github.com/Yershat/jagged-sasrec && cd jagged-sasrec
pip install -e .
pip install flash-attn --no-build-isolation   # optional, CUDA only
```

## Train

```bash
# MovieLens-1M, GPU, Flash Attention if available
python -m jagged_sasrec.train --dataset ml-1m --epochs 200 --max-tokens 32768

# Your own log
python -m jagged_sasrec.train --dataset csv --csv-path interactions.csv

# Quick CPU sanity run (~10 s)
python -m jagged_sasrec.train --dataset synthetic --device cpu --epochs 6 --eval-every 3 \
    --max-seq-len 50 --d-model 32 --num-workers 0 --max-tokens 4096
```

Useful flags: `--loss {sampled_softmax,bce,full_softmax}`, `--attention-backend {auto,flash_attn,torch_nested,padded}`, `--num-layers`, `--num-heads`, `--d-model`, `--exclude-history`, `--amp {bf16,fp16,none}`, `--compile`. The best checkpoint (by validation NDCG@10) and `results.json` go to `--out-dir`.

## Use as a library

```python
import torch
from jagged_sasrec import SasRec, SasRecConfig, collate_jagged, next_item_loss

model = SasRec(SasRecConfig(num_items=3706, max_seq_len=200, d_model=64, num_heads=2)).cuda()

batch = collate_jagged([(0, [5, 17, 3], 0), (1, [42], 0), (2, [8, 8, 9, 1, 30], 0)]).to("cuda")
#   batch.values  -> tensor([ 5, 17,  3, 42,  8,  8,  9,  1, 30])
#   batch.offsets -> tensor([0, 3, 4, 9]);  batch.max_seqlen -> 5

with torch.autocast("cuda", dtype=torch.bfloat16):
    h = model(batch.values, batch.offsets, batch.max_seqlen)       # [9, 64] one state per token
loss = next_item_loss(h.float(), batch.values, batch.offsets, model.item_embeddings, loss="full_softmax")

top10 = model.recommend(batch, k=10)                                # [3, 10] item ids
```

The attention op is usable on its own:

```python
from jagged_sasrec import jagged_causal_attention
out = jagged_causal_attention(q, k, v, offsets, max_seqlen)  # q, k, v: [T, heads, head_dim]
```

## Layout

```
jagged_sasrec/
  jagged.py      offsets <-> lengths, segment / position ids, jagged <-> padded, next-item targets, JaggedBatch
  attention.py   jagged causal attention: flash_attn | torch_nested | padded
  model.py       SasRec (pre-LN transformer blocks on [T, d])
  losses.py      bce | sampled_softmax | full_softmax
  data.py        ML-1M / CSV / synthetic loaders, leave-one-out split, jagged collate, token-budget sampler
  metrics.py     full-ranking HR@K / NDCG@K / MRR
  train.py       CLI training loop
benchmarks/bench_attention.py   padded vs jagged backends on GPU
tests/                          correctness tests
```

## Correctness

`pytest` checks that:

- the `padded` backend matches an independent float64 per-sequence reference (outputs and gradients);
- `flash_attn` and `torch_nested` match the same reference in bf16 / fp16 (CUDA only, skipped otherwise);
- tokens of one sequence never influence another (no cross-sequence leakage);
- a sequence produces identical states whether it is alone or packed with others;
- the model is causal (changing a future item leaves earlier states unchanged);
- training on the synthetic task reaches HR@10 > 0.3 in a few CPU epochs (random is ~0.02).

## Benchmarks

```bash
python benchmarks/bench_attention.py --batch-size 256 --max-len 200 --dist zipf
```

prints the fill ratio of the batch (real tokens / padded tokens) and fwd+bwd time for attention alone and for a full SASRec step, per backend. The speed-up over `padded` grows as the fill ratio drops. GPU numbers and MovieLens-1M quality results are not published here yet. PRs with numbers are welcome.

## Design notes

- **Positions** count from the oldest kept item (`0..L-1` inside each sequence), which keeps the model strictly causal. Inputs are truncated to the most recent `max_seq_len` items.
- **`max_seqlen` is carried on the host** in `JaggedBatch`, so the varlen kernels never need a `.item()` sync.
- **Flash kernels take fp16/bf16 only.** Under autocast that is automatic; fp32 inputs are cast to bf16 and back.
- FA3 has no dropout, so with `--attn-dropout > 0` the FA2 kernel is used when available.

## References

- Kang & McAuley, *Self-Attentive Sequential Recommendation* (ICDM 2018)
- Zhai et al., *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* (HSTU, ICML 2024)
- Dao, *FlashAttention-2* (2023); Shah et al., *FlashAttention-3* (2024)

## License

MIT
