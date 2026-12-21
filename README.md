# jagged-sasrec

<p align="center">
  <img src="docs/images/jacked-sasrec-v3.png" alt="SASRec vs Jacked SASRec" width="720">
</p>

**SASRec on jagged tensors with varlen Flash Attention: no padding, no wasted FLOPs.** It is the same network as [RePlay](https://github.com/sb-ai-lab/RePlay)'s SasRec (tested: identical outputs, scores and training loss for the same weights). The only differences are the batch layout and the attention kernel.

Padded SASRec pads every history to `max_len`, and that padding is embedded, attended to and pushed through the FFN. Here every tensor is jagged, in the [HSTU](https://github.com/facebookresearch/generative-recommenders) / FBGEMM layout:

```
values  = [ a1 a2 a3 | b1 | c1 c2 c3 c4 c5 ]    # [T] all tokens back to back
offsets = [ 0,        3,   4,              9 ]   # [B + 1] = FlashAttention's cu_seqlens
```

So compute scales with the number of real interactions, not `batch_size × max_len`.

## Results

RePlay SasRec vs jagged SasRec: same network, loss, split and optimizer. The RePlay recipe is d=50, 2 layers, `max_len` 200, sampled CE with 128 negatives. NDCG@10 is measured over the full catalog (a 30k-user sample for ML-20M and Amazon).

**Kaggle T4, 3 seeds**

| dataset | padding in RePlay | NDCG@10 RePlay | NDCG@10 jagged | train speed-up | train MiB (RePlay / jagged) | inference speed-up |
|---|---|---|---|---|---|---|
| ML-1M | 1.85x | 0.0808 ± 0.0031 | 0.0783 ± 0.0051 | 1.25x | 311 / 111 | 2.84x |
| ML-20M | 2.19x | 0.0268 ± 0.0014 | 0.0247 ± 0.0006 | 1.51x | 357 / 145 | 2.95x |
| Yambda likes | 2.70x | 0.0038 ± 0.0016 | 0.0049 ± 0.0018 | 1.66x | 371 / 176 | 3.37x |
| Amazon 2023 Beauty | 28.82x | 0.0095 ± 0.0005 | 0.0094 ± 0.0008 | 1.93x | 552 / 630 | 2.43x |

**H200, training step time vs sequence length** (ms per fwd+bwd step, batch 128; small = RePlay recipe, big = d=256, 4 layers)

| model | attention | L=50 | 200 | 800 | 1600 | 3200 |
|---|---|---|---|---|---|---|
| small | jagged | 7.6 | 8.0 | 8.0 | 8.0 | 8.7 |
| small | dense, padded | 12.6 | 13.7 | 15.4 | 23.9 | 72.9 |
| big | jagged | 12.9 | 13.3 | 13.8 | 13.5 | 18.5 |
| big | dense, padded | 23.0 | 25.9 | 42.7 | 93.0 | OOM |

**Conclusions**

- **Quality is the same.** The differences go both ways and fall within seed noise. Jagged is slightly behind on ML-20M on the T4 and ahead in all 12 small-model cells on the H200 (partial grid, 1–2 seeds). Yambda is near MostPop for both models, so it only counts for speed.
- **Always faster.** On a T4, training is 1.25–1.93x faster and inference 2.4–3.4x faster, with at most ±0.03x spread across seeds. The training gain grows with padding waste.
- **The longer the histories, the bigger the win.** Jagged step time is almost flat from L=50 to 3200, while padded attention grows ~6x and runs out of memory. On the H200 the big model trains 1.8–3.1x faster than RePlay, with 2.2–3.8x less memory and 2.6–6.2x less energy.
- **Activation memory is 2–2.8x lower**, but not embedding memory. The higher peak for jagged on Amazon (630 vs 552 MiB) is a measurement artifact: ~80 MiB stay allocated in the process after the RePlay run that precedes it. Measured on its own, the training-step peak on Amazon is ~1.8x lower for jagged; the overall peak is set by validation (scoring 208k items), which is about the same for both.
- **The small model is overhead-bound on fast GPUs.** On the H200 it gains only 1.24–1.46x: per-step overhead (kernel launches, Python), not compute, dominates there.

## Install

```bash
git clone https://github.com/Yershat/jagged_sasrec && cd jagged_sasrec
pip install -e ".[bench]"                      # benchmark extras: matplotlib, nvidia-ml-py
pip install "replay-rec[torch]"                # only to compare with RePlay
pip install flash-attn --no-build-isolation    # optional (Ampere+); not needed on recent PyTorch
```

## Usage

```python
import torch
from jagged_sasrec import SasRec, SasRecConfig, collate_jagged, item_loss, split_next_token

model = SasRec(SasRecConfig(num_items=3706, max_seq_len=200, d_model=64, num_heads=2)).cuda()
batch = collate_jagged([(0, [5, 17, 3], [0]), (1, [42, 7], [0]), (2, [8, 8, 9, 1, 30], [0])]).to("cuda")

# training: input s[:-1], targets s[1:] (as RePlay)
inputs, offsets, max_len, targets = split_next_token(batch.values, batch.offsets, batch.max_seqlen)
with torch.autocast("cuda", dtype=torch.bfloat16):
    h = model(inputs, offsets, max_len)                        # [T, d], one state per token
loss = item_loss(h.float(), targets, model.item_embeddings, loss="sampled_softmax", num_negatives=128)

top10 = model.recommend(batch, k=10)                           # [B, 10] item ids
```

Load a trained RePlay model with `jagged_sasrec.replay_compat.from_replay(replay_model)`. The attention op works on its own as well: `jagged_causal_attention(q, k, v, offsets, max_seqlen)`.

**Train from the command line:**

```bash
python -m jagged_sasrec.train --dataset ml-1m --epochs 101 --similarity dot --temperature 1 \
    --d-model 50 --num-heads 1 --ffn-mult 1 --activation relu      # the RePlay recipe
python -m jagged_sasrec.train --dataset csv --csv-path interactions.csv   # your own log
```

**Benchmark against RePlay:**

```bash
python benchmarks/kaggle_benchmark.py --dataset ml-1m --variants replay,jagged --epochs 101 \
    --d-model 50 --num-heads 1 --ffn-mult 1 --activation relu --similarity dot --temperature 1 --out-dir results
```

Datasets: `ml-1m`, `ml-20m`, `amazon-beauty`, `yambda-likes`, `yambda-listens`, `retailrocket`, `csv`, `synthetic`. Useful flags: `--sweep` (step time vs length), `--profile-steps N`, `--fused-adam`. Results go to `results.json` and `summary.md`, and plots to `--out-dir`.

Notebooks: [`kaggle_position_fix`](notebooks/kaggle_position_fix.ipynb) (T4, 3 seeds), [`kaggle_speedup`](notebooks/kaggle_speedup.ipynb) (profile, fused AdamW), [`server_h100`](notebooks/server_h100.ipynb) and [`server_speedup`](notebooks/server_speedup.ipynb) (own H100/H200 server), [`colab_h100`](notebooks/colab_h100.ipynb).

## Inside RePlay: drop-in encoder

`JaggedSasRecTransformerLayer` has the same constructor, `forward(feature_tensors, input_embeddings, padding_mask, attention_mask)` and parameter names as RePlay's `SasRecTransformerLayer`, so it plugs into RePlay's `SasRecBody` and keeps RePlay's schema, embedder, transforms, losses and trainer. Inside, it packs the real tokens of the left-padded batch and runs varlen attention on them only.

```python
from replay.nn.sequential import SasRecBody
from jagged_sasrec.replay_layer import JaggedSasRecTransformerLayer, NoAttentionMask

body = SasRecBody(
    embedder=..., embedding_aggregator=..., output_normalization=...,   # unchanged
    attn_mask_builder=NoAttentionMask(),   # the dense [B*H, L, L] mask is not needed
    encoder=JaggedSasRecTransformerLayer(embedding_dim=64, num_heads=2, num_blocks=2, dropout=0.2),
)
# or swap the encoder of an existing (trained) RePlay model, same weights:
model.body.encoder = JaggedSasRecTransformerLayer.from_replay(model.body.encoder)
```

With the same weights it gives RePlay's hidden states on real tokens, training loss (including RePlay's target on the position before the first item), gradients and scores (`tests/test_replay_layer.py`).

**Inside RePlay vs RePlay's own padding optimisations** (H200, bf16). `replay` = default `SasRec`; best opt = the fastest `TargetAwareAdaptiveTrimTransform` + `LengthBucketedQueryEncoder` setting (bucket 32–512); jagged = this encoder + `NoAttentionMask`. Small = RePlay recipe (3 seeds at L=200, 2 at L=1000), big = d=256, 4 layers, batch 512 (2 seeds).

| setting | NDCG@10 replay / jagged | epoch s replay / best opt / jagged | train step MiB replay / best opt / jagged | inference users/s replay / jagged |
|---|---|---|---|---|
| small, ML-1M, L=200 | 0.0752 / 0.0766 | 1.1 / 1.5 / 1.4 | 290 / 322 / 115 | 53k / 49k |
| small, ML-20M, L=200 | 0.0219 / 0.0219 | 17.7 / 23.9 / 21.1 | 313 / 354 / 140 | 55k / 51k |
| small, Amazon, L=200 | 0.0088 / 0.0083 | 94.3 / 144.9 / 125.5 | 489 / 597 / 363 | 27k / 20k |
| small, ML-1M, L=1000 | 0.0720 / 0.0747 | 1.6 / 1.9 / 1.5 | 4222 / 4762 / 234 | 11k / 41k |
| small, ML-20M, L=1000 | 0.0210 / 0.0189 | 30.7 / 32.9 / 21.6 | 4246 / 4795 / 253 | 11k / 41k |
| big, Amazon, L=200 | speed only | 80.6 / 65.8 / 39.6 | 6995 / 7929 / 2198 | 17k / 17k |
| big, ML-20M, L=200 | speed only | 15.7 / 17.0 / 10.6 | 6110 / 6698 / 3109 | 31k / 34k |

- **Same quality** within seed noise (ML-20M at L=1000 has only 2 seeds).
- **Faster than every RePlay padding optimisation:** 1.08–1.14x at L=200, 1.27–1.52x at L=1000, up to 1.65x for the big model. Plain `replay` is still the fastest on the small L=200 recipe; jagged wins over it on long sequences (1.07–1.43x) and big models (up to 2.03x).
- **Training memory 2.2–2.5x lower at L=200 and 17–18x lower at L=1000; long-sequence inference 3.8x faster** with 10–18x less memory.
- **Scales to L=3200:** 17.6 ms and 646 MiB per step, where plain `replay` runs out of memory from L=1600 and bucket size 8 needs 197 ms and 9 GB. RePlay's dense `[B·H, L, L]` mask alone costs ~8 GB at L=3200 (8959 vs 646 MiB), hence `NoAttentionMask`.
- RePlay's `LengthBucketedQueryEncoder` fails under autocast (fp32 output buffer, bf16 bucket outputs); the benchmark casts each bucket's output back.

Benchmark variants: `replay`, `replay_opt_b<N>` (bucket size N), `replay_jagged` (`replay_jagged_mask` keeps the dense mask). Notebooks: [`server_full`](notebooks/server_full.ipynb) (H100/H200, the table above), [`kaggle_full`](notebooks/kaggle_full.ipynb) (T4, 3 datasets × 3 seeds), [`kaggle_buckets`](notebooks/kaggle_buckets.ipynb) (bucket sizes 8–128).

## Attention backends

| backend | where | notes |
|---|---|---|
| `torch_varlen` | CUDA | PyTorch's built-in varlen flash / memory-efficient kernels, no extra dependency |
| `flash_attn` | CUDA, Ampere+ | FlashAttention-2 `flash_attn_varlen_func` (FA3 on Hopper without dropout) |
| `triton` | CUDA sm75+ | Our FA2-style kernel with correct attention dropout; used on T4 / V100, where PyTorch's kernel fails the dropout check |
| `torch_nested` | CUDA | nested-jagged tensors + SDPA |
| `padded` | anywhere | reference implementation (CPU, tests) |

`auto` self-checks every fused kernel on your GPU (forward, backward and dropout, against the reference) and uses the best one that passes. It picks `torch_varlen` on Hopper and `triton` for training on a T4.

## Tests

`pytest` covers the backends against a float64 reference (outputs and gradients), no leakage across sequences, causality, the ranking metrics, and exact parity with RePlay's SasRec and of the drop-in encoder with RePlay's layer (hidden states, scores, training loss and gradients; needs `replay-rec`).

## References

- Kang & McAuley, *Self-Attentive Sequential Recommendation* (ICDM 2018)
- Zhai et al., *Actions Speak Louder than Words* (HSTU, ICML 2024)
- Dao, *FlashAttention-2* (2023)

MIT license. Issues and PRs (especially GPU benchmark results) are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
