<img width="1202" height="178" alt="image" src="https://github.com/user-attachments/assets/c0ffc7b8-141d-4567-a1d0-ff824ce06a61" /><img width="1204" height="340" alt="image" src="https://github.com/user-attachments/assets/b8727397-5b0b-4861-a16a-7ed67708726d" /># jagged-sasrec

<p align="center">
  <img src="docs/images/jacked-sasrec-v3.png" alt="SASRec vs Jacked SASRec" width="720">
</p>

**SASRec on HSTU-style jagged tensors, with varlen Flash Attention.** No padding, no wasted FLOPs. Includes a classic padded SASRec baseline and a Kaggle-ready benchmark for comparing the two.

Classic SASRec implementations left-pad every user history to `max_len` and mask it. Real interaction logs have many short users and a few very long ones, so most of each batch is padding. That padding still gets embedded, projected, attended to and pushed through the FFN.

This repo is a from-scratch SASRec where every tensor is **jagged**. It uses the same layout as [HSTU / generative-recommenders](https://github.com/facebookresearch/generative-recommenders), FBGEMM and TorchRec:

```
values  = [ a1 a2 a3 | b1 | c1 c2 c3 c4 c5 ]    # [T] all tokens back to back
offsets = [ 0,        3,   4,              9 ]   # [B + 1] sequence boundaries
```

`offsets` is exactly FlashAttention's `cu_seqlens`, so attention runs through `flash_attn_varlen_func` with `causal=True` directly on the packed tokens. Compute scales with the **number of real interactions**, not `batch_size × max_len`.

## Features

- **Jagged end to end.** Embeddings, QKV projections, attention, FFN, LayerNorm and losses all operate on `[T, d]`.
- **Four attention backends that give the same result:**

  | backend | where | what |
  |---|---|---|
  | `flash_attn` | CUDA, Ampere+ | FlashAttention-2 `flash_attn_varlen_func`, or FlashAttention-3 (`flash_attn_interface`) on Hopper when installed and dropout is off |
  | `torch_varlen` | CUDA | PyTorch's built-in varlen kernels called directly on the jagged tensors: flash on Ampere+, memory-efficient elsewhere (T4, P100, V100). No extra dependency and no nested-tensor overhead |
  | `torch_nested` | CUDA | PyTorch nested-jagged tensors + `scaled_dot_product_attention` (PyTorch's built-in flash / memory-efficient kernels, no extra dependency) |
  | `padded` | anywhere | Reference: pad, mask, SDPA, un-pad. Used on CPU and as the ground truth in tests |

  `auto` (default) picks `flash_attn` → `torch_varlen` → `torch_nested` → `padded`. It checks GPU capability (FlashAttention-2 needs sm80+). If a fast path fails at runtime, it warns once and falls back to the next one.
- **RePlay-compatible SASRec** (`arch="sasrec"`): the original SASRec block exactly as in [RePlay](https://github.com/sb-ai-lab/RePlay)'s `SasRec`. `jagged_sasrec.replay_compat.from_replay(model)` loads a trained RePlay SasRec and reproduces its outputs and scores (tested), served on jagged tensors without padding.
- **Vanilla baseline** (`VanillaSasRec`): the same architecture and parameter names, executed the classic padded way. Given the same weights, it produces the same outputs as the jagged model, which the tests check.
- **Losses:** original SASRec `bce` (one negative per position), HSTU-style `sampled_softmax` (shared negatives, accidental-hit masking, cosine similarity + temperature), and `full_softmax`.
- **Token-budget batching** (`--max-tokens`): batches are packed by total tokens instead of number of users. Step cost stays flat however skewed the lengths are.
- **Full-catalog evaluation** (no sampled-negative metrics): HR, Recall, Precision, F1, NDCG and MAP @K, plus MRR, AUC and catalog coverage. Supports leave-one-out or leave-*n*-out.
- **Data loaders:** MovieLens-1M (downloaded, or a local `ratings.dat`), a generic CSV loader (`user_id,item_id,timestamp`), and a learnable synthetic dataset.
- bf16/fp16 autocast (`auto` picks fp16 on T4/P100), optional `torch.compile`, and pure-PyTorch jagged ops (no FBGEMM needed).

## Install

```bash
git clone https://github.com/Yershat/jagged_sasrec && cd jagged_sasrec
pip install -e ".[bench]"                      # + matplotlib, nvidia-ml-py for the benchmark
pip install flash-attn --no-build-isolation    # optional: CUDA, Ampere or newer
```

## Benchmark: vanilla vs jagged (Kaggle or any GPU)

For MovieLens-20M with the HSTU paper's SASRec settings (d=256, 4 layers, 4 heads, 101 epochs), use [`notebooks/kaggle_ml20m.ipynb`](notebooks/kaggle_ml20m.ipynb). For MovieLens-1M, the easiest route is to open [`notebooks/kaggle_benchmark.ipynb`](notebooks/kaggle_benchmark.ipynb) on Kaggle. Set *Accelerator → GPU* and *Internet → On*, then *Run all*. The notebook does the following:

1. runs the test suite on the GPU;
2. runs the main leave-one-out benchmark on MovieLens-1M, plus a sequence-length scaling sweep;
3. runs a leave-5-out benchmark, so that Recall@K and Precision@K are meaningful;
4. optionally runs a token-budget batching comparison;
5. zips all results to `/kaggle/working/results.zip`.

Or run the script directly:

```bash
python benchmarks/kaggle_benchmark.py --dataset ml-1m --variants vanilla,vanilla_dynamic,jagged \
    --epochs 50 --sweep --out-dir results
```

| variant | what it is |
|---|---|
| `vanilla` | original SASRec: left-pad every batch to `max_seq_len` |
| `vanilla_dynamic` | padded SASRec, padding only to the longest sequence in the batch (a stronger baseline) |
| `jagged` | this repo, attention backend `auto` |
| `jagged_nested` / `jagged_flash` | jagged with a forced backend (skipped when unsupported) |
| `replay` | [RePlay](https://github.com/sb-ai-lab/RePlay)'s SasRec, unmodified model and loss (`pip install "replay-rec[torch]"`), see [`benchmarks/replay_sasrec.py`](benchmarks/replay_sasrec.py) |

Every variant starts from **identical initial weights** with the same seed, data order, hyper-parameters, loss and number of epochs. With `--dropout 0`, all variants give identical quality metrics, because they compute the same function. With dropout on, small quality differences come from the random dropout masks only.

**What gets measured**

| group | metrics |
|---|---|
| training compute | wall time, median epoch time, real tokens/s, sequences/s, speed-up vs `vanilla`, step latency p50/p95, computed vs real tokens (padding overhead), time to best validation epoch |
| resources | peak GPU memory allocated / reserved (PyTorch), mean GPU utilisation, peak device memory, mean power and energy in kJ (NVML) |
| inference | full-catalog top-K latency per batch p50/p95, users/s, peak memory |
| quality (test set, best-validation checkpoint) | HR@K, Recall@K, Precision@K, F1@K, NDCG@K, MAP@K, MRR, AUC, Coverage@K for K in `--ks` (default 1,5,10,20,50) |
| scaling sweep (`--sweep`) | fwd+bwd step time and peak memory vs max sequence length, OOMs recorded |

The script writes `summary.md` (ready-to-paste tables), `efficiency.csv`, `quality.csv`, `history.csv` (per-epoch loss, validation metrics and time), `sweep.csv`, `results.json` (everything, plus environment info), and the plots `efficiency.png`, `convergence.png` and `sweep.png` to `--out-dir`.

**Metric definitions** (with *n* held-out items per user, top-K list):

- **HR@K**: 1 if any held-out item is in the top K.
- **Recall@K**: number of held-out items in the top K, divided by *n*.
- **Precision@K**: number of held-out items in the top K, divided by K.
- **NDCG@K**: DCG of the hits divided by the ideal DCG.
- **MAP@K**: average precision at the hit ranks, divided by min(*n*, K).
- **MRR**: 1 / rank of the best-ranked held-out item.
- **AUC**: share of other items ranked below a held-out item.
- **Coverage@K**: share of the catalog that appears in any user's top K.

With leave-one-out (`--holdout 1`, the SASRec standard), Recall@K = HR@K and Precision@K = HR@K / K. Use `--holdout 5` to evaluate several items per user.

**Kaggle notes.** Kaggle's T4 (sm75) and P100 (sm60) cannot run FlashAttention-2. There, `jagged` uses PyTorch's nested-tensor SDPA (memory-efficient kernel) in fp16. To measure the `flash_attn` path, use an Ampere-or-newer GPU (A100, L4, A10, H100) and install `flash-attn`.

### Results


All runs used one **Kaggle NVIDIA T4** GPU (sm75), fp16 autocast and MovieLens-1M. Settings: 50 epochs, `d_model=64`, 2 layers, 2 heads, `max_seq_len=200`, batch 128, sampled-softmax loss. All variants start from identical weights and see the same data. The T4 cannot run FlashAttention, so `jagged` uses PyTorch's nested-tensor SDPA (`torch_nested`).

#### TL;DR

- **Long sequences: jagged wins on speed and memory.** In the scaling sweep, a step costs about **30 ms at every length**. Padded SASRec grows from 8 ms to 216 ms. At `max_len=1600`, jagged is **6.7× faster** and uses **10× less memory**. The break-even point is about `max_len≈400`.
- **ML-1M at `max_len=200`, short sequences: padded is about 2× faster on a T4.** Padding there is only 1.85×. The jagged path is overhead-bound: GPU utilisation is 32% vs 75%, and step time stays flat at about 30 ms whatever the length. The fixed cost of building nested tensors and launching many small kernels outweighs the FLOPs it saves.
- **Jagged always uses less memory:** 27% less for training and 38% less for inference on ML-1M, and up to 10× less on long sequences.
- **Quality is the same.** Given the same weights, both models compute the same function (this is unit-tested). The gaps below come from random dropout masks in a single-seed run, and they go in both directions.

#### Scaling with sequence length (fwd + bwd, batch 128, Zipf-like lengths)

![Step time and peak memory vs max sequence length](docs/images/sweep.png)

| max len | fill | vanilla ms | jagged ms | speed-up | vanilla MiB | jagged MiB | memory saving |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.23 | 7.89 | 29.92 | 0.26× | 68 | 32 | 2.1× |
| 100 | 0.19 | 8.97 | 28.68 | 0.31× | 111 | 40 | 2.8× |
| 200 | 0.20 | 15.04 | 28.88 | 0.52× | 203 | 62 | 3.3× |
| 400 | 0.18 | 30.45 | 29.76 | **1.02×** | 430 | 96 | 4.5× |
| 800 | 0.17 | 73.78 | 31.19 | **2.37×** | 1,027 | 162 | 6.3× |
| 1600 | 0.16 | 216.37 | 32.27 | **6.70×** | 2,804 | 280 | **10.0×** |

*fill* is the share of the padded batch that holds real items. `vanilla_dynamic` (padding only to the longest sequence in the batch) is within a few percent of `vanilla` at every length.

#### Compute efficiency on MovieLens-1M (leave-one-out, 50 epochs)

![Training throughput, epoch time, peak memory and inference throughput](docs/images/efficiency.png)

| variant | train tok/s | speed-up | epoch s | step ms p50 | computed / real tokens | peak train MiB | GPU util % | power W | energy kJ | infer users/s | peak infer MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 688,271 | 1.00 | 0.93 | 17.18 | 1.85 | 255 | 74.8 | 63.9 | 3.3 | 28,145 | 130 |
| vanilla_dynamic | 678,079 | 0.99 | 0.96 | 17.93 | 1.85 | 256 | 78.1 | 64.7 | 3.3 | 26,922 | 130 |
| jagged | 329,723 | 0.48 | 1.97 | 38.51 | **1.00** | **187** | 32.4 | 39.6 | 4.2 | 18,205 | **81** |

`vanilla_dynamic` gives no gain here. Many ML-1M users have 200+ ratings, so almost every batch already reaches the 200 cap.

#### Recommendation quality on MovieLens-1M (test set, full-catalog ranking)

![Validation NDCG@10 vs training time, and training loss](docs/images/convergence.png)

Leave-one-out (the standard SASRec protocol; with one held-out item, Recall@K = HR@K):

| variant | HR@10 | NDCG@10 | MAP@10 | HR@20 | NDCG@20 | MAP@20 |
|---|---:|---:|---:|---:|---:|---:|
| vanilla | 0.1225 | 0.0579 | 0.0386 | 0.2146 | 0.0810 | 0.0449 |
| vanilla_dynamic | 0.1225 | 0.0579 | 0.0386 | 0.2146 | 0.0810 | 0.0449 |
| jagged | 0.1396 | 0.0660 | 0.0441 | 0.2257 | 0.0876 | 0.0499 |

Leave-5-out (`--holdout 5`, so Recall and Precision are measured over 5 items per user):

| variant | HR@10 | Recall@10 | Precision@10 | F1@10 | NDCG@10 | MAP@10 | Recall@20 | Precision@20 | NDCG@20 | MRR | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 0.3700 | 0.1042 | 0.0521 | 0.0695 | 0.0822 | 0.0381 | 0.1835 | 0.0459 | 0.1159 | 0.1528 | 0.906 |
| jagged | 0.3500 | 0.0981 | 0.0491 | 0.0654 | 0.0784 | 0.0365 | 0.1733 | 0.0433 | 0.1104 | 0.1496 | 0.902 |

The training-loss curves overlap, and the winner flips between the two protocols. This is what we expect from two implementations of the same function that differ only in dropout randomness. Quality has not converged after 50 epochs: validation NDCG is still rising. Use more epochs and several seeds before drawing quality conclusions.

#### Takeaways

- Jagged SASRec's benefit grows with the amount of padding. It pays off for long or highly skewed histories (`max_len ≥ 400` on a T4) and whenever memory is the limit.
- For short sequences on pre-Ampere GPUs, the padded model is faster, because the nested-tensor path is launch-overhead-bound.
- Not measured yet: FlashAttention varlen on an Ampere/Hopper GPU, larger models, `torch.compile` / CUDA graphs to remove the fixed overhead, and multi-seed quality runs.

Reproduce: `python benchmarks/kaggle_benchmark.py --dataset ml-1m --variants vanilla,vanilla_dynamic,jagged --epochs 50 --sweep` (see `notebooks/kaggle_benchmark.ipynb`).


## Train

```bash
# MovieLens-1M, GPU
python -m jagged_sasrec.train --dataset ml-1m --epochs 200 --max-tokens 32768

# The vanilla padded baseline, same script
python -m jagged_sasrec.train --dataset ml-1m --epochs 200 --model vanilla

# Your own log
python -m jagged_sasrec.train --dataset csv --csv-path interactions.csv --holdout 3

# Quick CPU sanity run (~10 s)
python -m jagged_sasrec.train --dataset synthetic --device cpu --epochs 6 --eval-every 3 \
    --max-seq-len 50 --d-model 32 --num-workers 0 --max-tokens 4096
```

Useful flags:

- `--model {jagged,vanilla}`
- `--loss {sampled_softmax,bce,full_softmax}`
- `--attention-backend {auto,flash_attn,torch_nested,padded}`
- `--position-mode {right_aligned,left_aligned}`
- `--holdout N`
- `--exclude-history`
- `--amp {auto,bf16,fp16,none}`
- `--compile`

The best checkpoint (by validation NDCG@10) and `results.json` go to `--out-dir`.

## Use as a library

```python
import torch
from jagged_sasrec import SasRec, SasRecConfig, collate_jagged, next_item_loss

model = SasRec(SasRecConfig(num_items=3706, max_seq_len=200, d_model=64, num_heads=2)).cuda()

batch = collate_jagged([(0, [5, 17, 3], [0]), (1, [42], [0]), (2, [8, 8, 9, 1, 30], [0])]).to("cuda")
#   batch.values  -> tensor([ 5, 17,  3, 42,  8,  8,  9,  1, 30])
#   batch.offsets -> tensor([0, 3, 4, 9]);  batch.max_seqlen -> 5

with torch.autocast("cuda", dtype=torch.bfloat16):
    h = model(batch.values, batch.offsets, batch.max_seqlen)  # [9, 64] one state per token
loss = next_item_loss(h.float(), batch.values, batch.offsets, model.item_embeddings, loss="full_softmax")

top10 = model.recommend(batch, k=10)  # [3, 10] item ids
```

The attention op can also be used on its own:

```python
from jagged_sasrec import jagged_causal_attention

out = jagged_causal_attention(q, k, v, offsets, max_seqlen)  # q, k, v: [T, heads, head_dim]
```

## Layout

```
jagged_sasrec/
  jagged.py      offsets <-> lengths, segment / position ids, jagged <-> padded, next-item targets, JaggedBatch
  attention.py   jagged causal attention: flash_attn | torch_nested | padded, auto selection + fallback
  model.py       SasRec (pre-LN transformer blocks on [T, d])
  vanilla.py     VanillaSasRec: the same model executed on left-padded [B, L] tensors
  losses.py      bce | sampled_softmax | full_softmax
  data.py        ML-1M / CSV / synthetic loaders, leave-n-out split, jagged collate, token-budget sampler
  metrics.py     full-ranking HR / Recall / Precision / F1 / NDCG / MAP / MRR / AUC / coverage
  train.py       CLI training loop
benchmarks/
  kaggle_benchmark.py   vanilla vs jagged: quality + compute + resources + scaling sweep
  bench_attention.py    attention-only micro-benchmark
notebooks/
  kaggle_benchmark.ipynb
tests/
```

## Correctness

`pytest` checks that:

- the `padded` backend matches an independent float64 per-sequence reference, for both outputs and gradients;
- `flash_attn` and `torch_nested` match the same reference in bf16 / fp16 (CUDA only, skipped otherwise);
- **the jagged model and the vanilla padded model produce the same outputs given the same weights**, for both padding modes and both position modes;
- tokens of one sequence never influence another (no cross-sequence leakage), and a sequence gives identical states whether it runs alone or packed with others;
- both models are causal;
- the ranking metrics are correct on hand-computed cases, including multiple held-out items;
- training on the synthetic task reaches HR@10 > 0.3 in a few CPU epochs (random guessing gives about 0.02).

## Design notes

- **Positions.** The default `right_aligned` mode reproduces the original SASRec: the most recent item always gets position `max_seq_len - 1`, which is what left-padding gives you. `left_aligned` counts from the oldest kept item instead. Inputs are truncated to the most recent `max_seq_len` items.
- **`max_seqlen` is carried on the host** in `JaggedBatch`, so the varlen kernels never need a `.item()` sync.
- **Flash kernels take fp16/bf16 only.** Under autocast this is automatic. fp32 inputs are cast to bf16 and back.
- FA3 has no dropout, so with `--attn-dropout > 0` the FA2 kernel is used when it is available.

## References

- Kang & McAuley, *Self-Attentive Sequential Recommendation* (ICDM 2018)
- Zhai et al., *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations* (HSTU, ICML 2024)
- Dao, *FlashAttention-2* (2023); Shah et al., *FlashAttention-3* (2024)

## Contributing

Issues and PRs are welcome, especially GPU benchmark results. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
