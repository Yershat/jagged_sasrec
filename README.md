# jagged-sasrec

<p align="center">
  <img src="docs/images/jacked-sasrec-v3.png" alt="SASRec vs Jacked SASRec" width="720">
</p>

**SASRec on HSTU-style jagged tensors, with varlen Flash Attention.** No padding, no wasted FLOPs. Same network as [RePlay](https://github.com/sb-ai-lab/RePlay)'s SasRec, with a Kaggle-ready benchmark against it.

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
  | `triton` | CUDA (sm75+) | Our own FlashAttention-2-style varlen kernels in Triton with correct attention dropout (the mask is regenerated from a Philox counter in backward). Trains the RePlay recipe (attention dropout 0.2) on T4 / V100, where PyTorch's memory-efficient kernel fails the dropout self-check |
  | `torch_nested` | CUDA | PyTorch nested-jagged tensors + `scaled_dot_product_attention` (PyTorch's built-in flash / memory-efficient kernels, no extra dependency) |
  | `padded` | anywhere | Reference: pad, mask, SDPA, un-pad. Used on CPU and as the ground truth in tests |

  `auto` (default) picks `flash_attn` → `torch_varlen` → `triton` → `torch_nested` → `padded`. It checks GPU capability (FlashAttention-2 needs sm80+), and `self_check(device)` (run automatically by the trainer and the benchmark) tests every fused kernel on your GPU against the reference, forward, backward and dropout, and skips the ones that fail. If a fast path fails at runtime, it warns once and falls back to the next one.
- **RePlay-compatible SASRec** (the only architecture): the original SASRec block exactly as in [RePlay](https://github.com/sb-ai-lab/RePlay)'s `SasRec`. `jagged_sasrec.replay_compat.from_replay(model)` loads a trained RePlay SasRec and reproduces its outputs and scores (tested), served on jagged tensors without padding.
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

## Benchmark: jagged vs RePlay (Kaggle or any GPU)

To compare on several datasets in one background run (ML-1M, Yambda likes, Amazon Reviews 2023 Beauty, ML-20M, and optionally RetailRocket), use [`notebooks/kaggle_multi_dataset.ipynb`](notebooks/kaggle_multi_dataset.ipynb) with *Save & Run All (Commit)*. It writes one result folder per dataset, skips datasets that are already done, and ends with a cross-dataset table. For MovieLens-20M with the HSTU paper's SASRec settings (d=256, 4 layers, 4 heads, 101 epochs), use [`notebooks/kaggle_ml20m.ipynb`](notebooks/kaggle_ml20m.ipynb). For MovieLens-1M, the easiest route is to open [`notebooks/kaggle_benchmark.ipynb`](notebooks/kaggle_benchmark.ipynb) on Kaggle. Set *Accelerator → GPU* and *Internet → On*, then *Run all*. The notebook does the following:

1. runs the test suite on the GPU;
2. runs RePlay's SasRec and the jagged SasRec on MovieLens-1M (leave-one-out), plus a sequence-length scaling sweep;
3. runs a leave-5-out benchmark, so that Recall@K and Precision@K are meaningful;
4. zips all results for download.

Or run the script directly:

```bash
python benchmarks/kaggle_benchmark.py --dataset ml-1m --variants replay,jagged \
    --arch sasrec --similarity dot --temperature 1 --epochs 101 --sweep --out-dir results
```

| variant | what it is |
|---|---|
| `jagged` | this repo, attention backend `auto` |
| `jagged_padded` | the same jagged model with dense reference attention (correctness baseline) |
| `jagged_varlen` / `jagged_triton` / `jagged_nested` / `jagged_flash` | jagged with a forced backend (skipped when unsupported) |
| `replay` | [RePlay](https://github.com/sb-ai-lab/RePlay)'s SasRec, unmodified model and loss (`pip install "replay-rec[torch]"`), see [`benchmarks/replay_sasrec.py`](benchmarks/replay_sasrec.py) |

Every variant uses the same seed, data split and order, hyper-parameters, optimizer and number of epochs. With `--arch sasrec --similarity dot --temperature 1`, `jagged` is the same network and loss as RePlay's SasRec (checked in `tests/test_replay_compat.py`), so any quality difference comes from random initialisation and dropout, and the compute difference comes from removing padding.

**What gets measured**

| group | metrics |
|---|---|
| training compute | wall time, median epoch time, real tokens/s, sequences/s, speed-up vs `replay`, step latency p50/p95, computed vs real tokens (padding overhead), time to best validation epoch |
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

**Kaggle notes.** Kaggle's T4 (sm75) and P100 (sm60) cannot run FlashAttention-2. Before training, the benchmark self-checks every fused kernel on the GPU. On a T4, PyTorch's memory-efficient varlen kernel computes wrong gradients when attention dropout is on, so `jagged` trains with our Triton kernel and uses PyTorch's kernel only for inference. To measure the `flash_attn` path, use an Ampere-or-newer GPU (A100, L4, A10, H100) and install `flash-attn`.

### Results

MovieLens-1M, leave-one-out, Kaggle **T4** (fp16 AMP), 101 epochs with early stopping on validation NDCG@10, one seed, before the position fix (for 3-seed results after the fix, see [Results on four datasets](#results-on-four-datasets-3-seeds)). All variants use the same network as RePlay's SasRec (d=50, 2 layers, 1 head, max_len 200, dropout 0.2, sampled CE with 128 negatives, Adam lr 1e-3, batch 128).

**Recommendation quality** (test set, full-catalog ranking, best-validation checkpoint)

| variant | HR@10 | NDCG@10 | MAP@10 | HR@20 | NDCG@20 | MAP@20 |
|---|---|---|---|---|---|---|
| replay | **0.1566** | 0.0711 | 0.0455 | **0.2563** | **0.0961** | 0.0523 |
| jagged | 0.1508 | 0.0698 | 0.0456 | 0.2465 | 0.0939 | 0.0521 |
| jagged_padded | 0.1523 | **0.0714** | **0.0473** | 0.2482 | 0.0955 | **0.0538** |

**Compute and resources**

| variant | attention | train tok/s | speed-up | epoch s | step ms p50 | computed / real tokens | peak train MiB | GPU util % | energy kJ | infer ms p50 | infer users/s | peak infer MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replay | `nn.MultiheadAttention` + dense mask | 455,381 | 1.00 | 1.43 | 26.7 | 1.85 | 322 | 78.7 | 10.3 | 26.1 | 9,786 | 312 |
| jagged | triton (train) / torch_varlen (eval) | 521,843 | 1.15 | 1.19 | 21.6 | **1.00** | **112** | 70.1 | 8.5 | **8.9** | **28,669** | **66** |
| jagged_padded | padded | **559,969** | **1.23** | **1.16** | **20.7** | **1.00** | 147 | 47.5 | **8.2** | 13.0 | 19,616 | 110 |

![Efficiency](docs/images/results-efficiency.png)

![Quality vs. time and training loss](docs/images/results-convergence.png)

**Scaling with sequence length** (one fwd+bwd step, synthetic batches)

![Step time and peak memory vs. max sequence length](docs/images/results-sweep.png)

**Takeaways**

- **Quality matches RePlay.** NDCG@10 is 0.0698–0.0714 vs 0.0711 in this single-seed run, and the training loss curves overlap (3 seeds: 0.0783 ± 0.0051 vs 0.0808 ± 0.0031, see below). The jagged model is the same network as RePlay's SasRec; only the batch layout and the attention kernel differ.
- **Memory: 2.9x less in training, 4.7x less in inference.** Peak memory is 112 vs 322 MiB in training and 66 vs 312 MiB in inference. No padding is ever stored: RePlay processes 1.85 tokens per real token, while jagged processes 1.00.
- **Inference: 2.9x faster.** 28.7k vs 9.8k users/s.
- **Training: 1.15x faster and 17% less energy** (8.5 vs 10.3 kJ). The model reaches its best validation checkpoint in 113 s, vs 145 s for RePlay.
- **Long sequences: the gap grows with length.** At length 1600, one step takes about 25 ms vs 560 ms for RePlay (22x faster), and peak memory is about 0.2 GB vs 10.4 GB (40x less).
- At length 200 on a T4, dense attention on the jagged model (`jagged_padded`, 1.23x) still trains slightly faster than the Triton kernel. Beyond about 200 tokens, the Triton kernel wins clearly (see the sweep), and on Ampere+ GPUs `flash_attn` handles dropout natively.


### Results on four datasets (3 seeds)

Same comparison (RePlay's SasRec vs jagged SasRec, same network, loss, split and optimizer) on datasets from small to production-like. Kaggle **T4**, fp16 AMP, `max_seq_len` 200, seeds 0, 1, 2 (mean ± std), run with [`notebooks/kaggle_position_fix.ipynb`](notebooks/kaggle_position_fix.ipynb) after the position fix (training on `s[:-1] -> s[1:]`, as RePlay does). Quality is measured on the full catalog; for ML-20M and Amazon it's measured on a fixed sample of 30k users. Every run also reports a MostPop baseline.

| dataset | users | items | mean history | padding in RePlay | NDCG@10 RePlay | NDCG@10 jagged | NDCG@10 MostPop | train speed-up | peak train MiB (RePlay / jagged) | inference speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| ML-1M | 6,040 | 3,706 | 108.0 | 1.85x | 0.0808 ± 0.0031 | 0.0783 ± 0.0051 | 0.0079 | 1.25 ± 0.02x | 311 / 111 | 2.84 ± 0.02x |
| Yambda likes (50M) | 6,657 | 34,355 | 74.1 | 2.70x | 0.0038 ± 0.0016 | 0.0049 ± 0.0018 | 0.0055 | 1.66 ± 0.02x | 371 / 176 | 3.37 ± 0.01x |
| ML-20M | 138,493 | 26,744 | 91.5 | 2.19x | 0.0268 ± 0.0014 | 0.0247 ± 0.0006 | 0.0127 | 1.51 ± 0.00x | 357 / 145 | 2.95 ± 0.02x |
| Amazon 2023 Beauty | 729,576 | 207,649 | 6.9 | 28.82x | 0.0095 ± 0.0005 | 0.0094 ± 0.0008 | 0.0049 | 1.93 ± 0.03x | 552 / 630 | 2.43 ± 0.01x |

**Conclusions**

1. **Faster on every dataset, with very stable numbers.** Training is 1.25–1.93x faster and inference 2.4–3.4x faster; the spread over seeds is at most ±0.03x. The model is the same, so this comes only from not computing on padding.
2. **The training gain grows with padding waste.** The more uneven the history lengths, the more RePlay computes on padding, and the bigger the jagged advantage: 1.85x padding gives 1.25x (ML-1M), 2.19x gives 1.51x (ML-20M), 2.70x gives 1.66x (Yambda), 28.8x gives 1.93x (Amazon). Real logs, with many users with short histories, look like Amazon rather than ML-1M.
3. **Quality is the same on ML-1M and Amazon; ML-20M is slightly lower.** On ML-1M (0.0783 vs 0.0808) and Amazon (0.0094 vs 0.0095) the difference is within one standard deviation over seeds. On ML-20M, jagged is 0.0021 lower (0.0247 vs 0.0268), which is larger than the seed spread, so it is probably not pure noise. One known remaining difference: for histories shorter than `max_seq_len`, RePlay also trains its first padding position to predict the first item (its target mask ignores input padding), so it gets one extra target per short user. Whether that explains the ML-20M gap is not verified yet.
4. **Yambda says nothing about quality.** Both models are at or below MostPop (0.0038 and 0.0049 vs 0.0055), so the training budget or setup does not fit this dataset; only its speed numbers are meaningful.
5. **2–2.8x less training memory, except where the item table dominates.** Peak training memory is 2.1–2.8x lower on ML-1M, ML-20M and Yambda. On Amazon (208k items, 7-click histories), jagged uses 14% more (630 vs 552 MiB), even though RePlay pads 28.8x. With 7-item histories the activations are tiny in both models, so the peak is set by the item embedding table, its gradient and Adam state (the same for both) and by full-catalog validation scoring over 208k items, which the two adapters implement differently. The exact source of the extra ~80 MiB is not pinned down yet. Jagged saves activation memory, not embedding memory.
6. **The training speed-up is below the padding ratio.** On Amazon, padding is 28.8x but the speed-up is 1.9x: with 128 short sequences per step the per-step cost is dominated by fixed overhead (kernel launches and the dense Adam update of the whole item table). Batching by token count, sparse embedding updates and fewer kernel launches are the next steps to turn more of the padding ratio into speed.

### Results on an H200 (partial grid)

The same comparison on one **NVIDIA H200** (Hopper, sm90; bf16 AMP, torch 2.15), run with [`notebooks/server_h100.ipynb`](notebooks/server_h100.ipynb). On this GPU every fused kernel passes the self-check, and `auto` trains and evaluates with PyTorch's built-in varlen flash kernel (`torch_varlen`, attention dropout included); no `flash-attn` install is needed.

The grid is not complete yet: most cells have 1–2 seeds. On ML-1M and Amazon, RePlay has one seed (seed 0 ran before RePlay was installed and kept only the jagged result), so treat their quality numbers as single runs. `small` is the RePlay recipe (d=50, 2 layers, 1 head, batch 128); `big` is d=256, 4 layers, 4 heads, FFN 4x, batch 512.

**Training step vs sequence length** (synthetic Zipf-like lengths, batch 128, one fwd+bwd step, ms; peak MiB in brackets). `jagged_padded` is the same model with dense padded attention; RePlay itself was not in this sweep.

| model | variant | L=50 | 100 | 200 | 400 | 800 | 1600 | 3200 |
|---|---|---|---|---|---|---|---|---|
| small | jagged (`torch_varlen`) | 7.6 (41) | 7.7 (47) | 8.0 (64) | 8.1 (89) | 8.0 (138) | 8.0 (229) | 8.7 (368) |
| small | jagged_triton | 8.4 (41) | 8.5 (47) | 8.9 (64) | 8.9 (89) | 8.9 (138) | 9.0 (229) | 13.3 (368) |
| small | jagged_padded | 12.6 (47) | 12.6 (61) | 13.7 (104) | 14.0 (206) | 15.4 (679) | 23.9 (2087) | 72.9 (9129) |
| big | jagged (`torch_varlen`) | 12.9 (127) | 12.9 (171) | 13.3 (306) | 13.5 (497) | 13.8 (886) | 13.5 (1607) | 18.5 (2717) |
| big | jagged_triton | 14.8 (127) | 14.6 (171) | 15.1 (306) | 15.2 (497) | 15.6 (886) | 21.6 (1609) | 50.2 (2717) |
| big | jagged_padded | 23.0 (171) | 23.1 (270) | 25.9 (519) | 29.1 (1034) | 42.7 (2310) | 93.0 (5338) | OOM |

**Full training runs** (RePlay vs jagged; NDCG@10 on the full catalog, 30k-user sample for ML-20M and Amazon)

| model | dataset | L | seeds (RePlay / jagged) | padding | NDCG@10 RePlay | NDCG@10 jagged | MostPop | train speed-up | epoch s (RePlay / jagged) | train MiB (RePlay / jagged) | inference speed-up | energy kJ (RePlay / jagged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | ML-1M | 50 | 1 / 2 | 1.13x | 0.0763 | 0.0816 ± 0.0008 | 0.0098 | 1.26x | 1.0 / 0.8 | 76 / 65 | 1.67x | 14 / 11 |
| small | ML-1M | 100 | 1 / 2 | 1.37x | 0.0776 | 0.0803 ± 0.0012 | 0.0092 | 1.27x | 1.1 / 0.8 | 131 / 87 | 1.62x | 15 / 12 |
| small | ML-1M | 200 | 1 / 2 | 1.85x | 0.0737 | 0.0813 ± 0.0020 | 0.0079 | 1.24x | 1.0 / 0.8 | 305 / 116 | 1.68x | 17 / 12 |
| small | ML-20M | 50 | 2 / 2 | 1.19x | 0.0271 ± 0.0034 | 0.0281 ± 0.0015 | 0.0136 | 1.39x | 17.9 / 12.8 | 122 / 124 | 1.68x | 45 / 33 |
| small | ML-20M | 100 | 2 / 2 | 1.53x | 0.0247 ± 0.0010 | 0.0260 ± 0.0011 | 0.0128 | 1.38x | 17.8 / 12.9 | 177 / 125 | 1.65x | 48 / 34 |
| small | ML-20M | 200 | 2 / 2 | 2.19x | 0.0201 ± 0.0008 | 0.0253 ± 0.0002 | 0.0129 | 1.42x | 18.0 / 12.7 | 351 / 135 | 1.70x | 58 / 35 |
| small | Yambda likes | 50 | 2 / 2 | 1.41x | 0.0091 ± 0.0005 | 0.0098 ± 0.0001 | 0.0060 | 1.29x | 1.2 / 0.9 | 145 / 158 | 1.60x | 5 / 4 |
| small | Yambda likes | 100 | 2 / 2 | 1.83x | 0.0062 ± 0.0000 | 0.0085 ± 0.0012 | 0.0059 | 1.27x | 1.1 / 0.9 | 192 / 158 | 1.61x | 5 / 4 |
| small | Yambda likes | 200 | 2 / 2 | 2.70x | 0.0051 ± 0.0014 | 0.0063 ± 0.0024 | 0.0055 | 1.31x | 1.1 / 0.9 | 362 / 159 | 1.70x | 6 / 4 |
| small | Amazon Beauty | 50 | 1 / 1 | 7.56x | 0.0089 | 0.0093 | 0.0045 | 1.44x | 92.8 / 64.5 | 534 / 612 | 1.45x | 123 / 83 |
| small | Amazon Beauty | 100 | 1 / 1 | 14.71x | 0.0095 | 0.0098 | 0.0045 | 1.43x | 92.7 / 65.1 | 534 / 612 | 1.49x | 130 / 84 |
| small | Amazon Beauty | 200 | 1 / 1 | 28.82x | 0.0090 | 0.0096 | 0.0045 | 1.46x | 95.5 / 65.0 | 535 / 613 | 1.50x | 153 / 84 |
| big | ML-1M | 200 | 1 / 2 | 1.85x | 0.0105 | 0.0111 ± 0.0024 | 0.0079 | 1.78x | 1.0 / 0.6 | 5997 / 2345 | 1.87x | 39 / 15 |
| big | ML-20M | 200 | 2 / 2 | 2.19x | 0.0062 ± 0.0011 | 0.0086 ± 0.0016 | 0.0129 | 2.63x | 15.7 / 6.0 | 6111 / 2772 | 1.88x | 152 / 41 |
| big | Yambda likes | 200 | 2 / 2 | 2.70x | 0.0027 ± 0.0001 | 0.0023 ± 0.0008 | 0.0055 | 1.86x | 1.1 / 0.6 | 6147 / 2317 | 1.79x | 13 / 4 |
| big | Amazon Beauty | 200 | 1 / 1 | 28.82x | 0.0034 | 0.0020 | 0.0045 | 3.07x | 81.9 / 26.6 | 6995 / 1839 | 1.50x | 305 / 49 |

**Conclusions (H200)**

1. **Jagged step time does not depend on the padded length.** In the sweep, a jagged training step takes 7.6–8.7 ms (small) and 12.9–18.5 ms (big) from L=50 to L=3200, and memory grows only with the real tokens. With dense padded attention the same model goes from 12.6 to 72.9 ms and from 47 MiB to 9.1 GB (small), and the big model runs out of memory at L=3200. So the longer the histories you allow, the bigger the advantage.
2. **On Hopper, PyTorch's varlen kernel beats our Triton kernel.** `torch_varlen` is 10–15% faster than `jagged_triton` up to L=800 and 1.5x (small) to 2.7x (big) faster at L=3200. `auto` already picks it, so nothing needs to change; the Triton kernel is only needed on T4 / V100, where PyTorch's kernel fails the dropout self-check.
3. **A bigger model gains more.** The big model trains 1.8–3.1x faster than RePlay, with 2.2–3.8x less peak memory (Amazon: 1.8 vs 7.0 GB) and 2.6–6.2x less energy (Amazon: 49 vs 305 kJ). The small RePlay recipe is too small to keep an H200 busy: it trains only 1.24–1.46x faster, and inference is 1.5–1.7x faster (vs 2.4–3.4x on a T4).
4. **The small model is overhead-bound on this GPU.** On Amazon, the epoch time barely changes with L for either model (RePlay 93–96 s, jagged 65 s) although padding grows from 7.6x to 28.8x: on an H200 the dense work on padding is cheap, and the fixed per-step costs (kernel launches, the dense Adam update of the 208k-item table) dominate. Turning the padding ratio into speed here needs token-budget batches, sparse embedding updates and fewer kernel launches (e.g. CUDA graphs).
5. **Quality: no sign that jagged is worse.** With the small recipe, jagged NDCG@10 is equal to or higher than RePlay's in all 12 cells, though most cells have 1–2 seeds and RePlay is a single run on ML-1M and Amazon. Together with the T4 runs (where RePlay was ahead on ML-20M), the differences go both ways and look like seed noise rather than a systematic gap.
6. **Big-model quality is not meaningful.** With the same learning rate and budget as the small recipe, the big model is at or below MostPop on ML-20M, Yambda and Amazon, for both RePlay and jagged; it would need its own tuning. Its rows are only for speed, memory and energy.
7. **Small-model memory on Amazon is higher for jagged on this GPU too** (612 vs 534 MiB at every L), and at L=50, where there is almost no padding, jagged is also slightly above RePlay on Yambda (158 vs 145 MiB). This points to a fixed extra cost in the jagged training path, not to attention; it is not pinned down yet.

## Train

```bash
# MovieLens-1M, GPU
python -m jagged_sasrec.train --dataset ml-1m --epochs 200 --max-tokens 32768

# The same network and loss as RePlay's SasRec
python -m jagged_sasrec.train --dataset ml-1m --epochs 101 --arch sasrec --similarity dot --temperature 1 \
    --d-model 50 --num-heads 1 --ffn-mult 1 --activation relu

# Your own log
python -m jagged_sasrec.train --dataset csv --csv-path interactions.csv --holdout 3

# Quick CPU sanity run (~10 s)
python -m jagged_sasrec.train --dataset synthetic --device cpu --epochs 6 --eval-every 3 \
    --max-seq-len 50 --d-model 32 --num-workers 0 --max-tokens 4096
```

Useful flags:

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
  replay_compat.py   from_replay(): load a trained RePlay SasRec into the jagged model
  losses.py      bce | sampled_softmax | full_softmax
  data.py        ML-1M / CSV / synthetic loaders, leave-n-out split, jagged collate, token-budget sampler
  metrics.py     full-ranking HR / Recall / Precision / F1 / NDCG / MAP / MRR / AUC / coverage
  train.py       CLI training loop
benchmarks/
  kaggle_benchmark.py   jagged vs RePlay: quality + compute + resources + scaling sweep
  replay_sasrec.py      RePlay's SasRec (unmodified) wrapped for the benchmark
  bench_attention.py    attention-only micro-benchmark
notebooks/
  kaggle_benchmark.ipynb
tests/
```

## Correctness

`pytest` checks that:

- the `padded` backend matches an independent float64 per-sequence reference, for both outputs and gradients;
- `flash_attn` and `torch_nested` match the same reference in bf16 / fp16 (CUDA only, skipped otherwise);
- **the jagged model reproduces RePlay's SasRec exactly**: loaded with RePlay's weights, hidden states and full-catalog scores match (`tests/test_replay_compat.py`, needs `replay-rec`);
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
