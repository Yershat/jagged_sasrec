"""Jagged SASRec vs RePlay's SasRec: quality *and* compute, in one run.

Designed for a single Kaggle GPU (T4 / P100) but runs on any CUDA GPU, and on
CPU for a smoke test. Every variant is trained with the same data, seed,
hyper-parameters, loss and number of epochs; only the execution differs.

Variants (``--variants``):

* ``jagged``           jagged SASRec, attention backend ``auto`` (flash_attn if installed on Ampere+, else torch_varlen)
* ``jagged_varlen``    jagged SASRec forced onto PyTorch's varlen kernels called directly
* ``jagged_nested``    jagged SASRec forced onto PyTorch nested-tensor SDPA
* ``jagged_flash``     jagged SASRec forced onto FlashAttention varlen (skipped if unsupported)
* ``replay``           RePlay's SasRec (sb-ai-lab/RePlay, unmodified model + loss, padded to max_len);
* ``replay_opt``       the same + RePlay's own padding optimisations (TargetAwareAdaptiveTrimTransform /
                       AdaptiveTrimTransform + LengthBucketedQueryEncoder, ``--replay-bucket-size``);
* ``replay_opt_b<N>``  replay_opt with bucket size N (e.g. replay_opt_b128);
* ``replay_jagged``    the same RePlay pipeline with JaggedSasRecTransformerLayer as the encoder
                       (and NoAttentionMask: RePlay's dense [B*H, L, L] mask is not built);
* ``replay_jagged_mask`` the same, but SasRecBody still builds the dense mask (unused);
* ``replay_jagged_padded`` replay_jagged with the reference (dense) attention instead of a fused kernel;
* ``replay_jagged_triton`` replay_jagged with the Triton kernel for evaluation too (isolates the eval kernel);
* ``replay_pr``        the encoder exactly as proposed in the RePlay PR, imported from RePlay
                       (put the PR branch of RePlay first on PYTHONPATH);
                       needs ``pip install "replay-rec[torch]"``, see benchmarks/replay_sasrec.py

Measured per variant:

* quality on the test split with the best-validation checkpoint:
  HR, Recall, Precision, F1, NDCG, MAP @ K, MRR, AUC, catalog coverage @ K
* training: wall time, median epoch time, tokens/s (real tokens), sequences/s,
  step latency p50 / p95, computed vs real tokens (padding waste),
  peak GPU memory (allocated / reserved), GPU utilisation, power and energy (NVML)
* inference: latency per batch p50 / p95 and users/s for full-catalog top-K, peak memory
* optional ``--sweep``: fwd+bwd step time and peak memory vs. max sequence length
* optional ``--profile-steps N``: torch.profiler over N training steps per variant (after training):
  wall vs GPU time per step, data-loading wait, kernel launches per step, top ops
* time to target: training time until validation NDCG@10 first reaches ``--target-frac`` of RePlay's best

Example (Kaggle, internet on)::

    python benchmarks/kaggle_benchmark.py --dataset ml-1m --epochs 50 --out-dir /kaggle/working/results

Results: ``results.json``, ``summary.md``, ``efficiency.csv``, ``quality.csv``,
``history.csv``, ``sweep.csv`` and PNG plots in ``--out-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
import threading
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jagged_sasrec import (  # noqa: E402
    HAS_FLASH_ATTN,
    JaggedBatch,
    SasRec,
    SasRecConfig,
    SequenceDataset,
    TokenBudgetBatchSampler,
    collate_jagged,
    effective_backend,
    evaluate,
    flash_attn_supported,
    item_loss,
    lengths_to_offsets,
    self_check,
    split_next_token,
)
from jagged_sasrec.jagged import segment_ids  # noqa: E402
from jagged_sasrec.train import DATASETS, load_sequences, pick_amp_dtype  # noqa: E402

VARIANTS = (
    "replay",
    "replay_opt",
    "replay_jagged",
    "replay_jagged_mask",
    "replay_jagged_padded",
    "replay_jagged_triton",
    "replay_pr",
    "jagged",
    "jagged_varlen",
    "jagged_nested",
    "jagged_flash",
    "jagged_padded",
    "jagged_triton",
)
REPLAY_ARGS: dict = {}  # filled in main() from the CLI
QUALITY_KEYS = ("hr", "recall", "precision", "f1", "ndcg", "map")


# --------------------------------------------------------------------------- GPU monitor


class GpuMonitor:
    """Samples GPU utilisation, memory and power with NVML in a background thread."""

    def __init__(self, device: torch.device, interval: float = 0.2):
        self.interval = interval
        self.samples: list[tuple[float, float, float]] = []  # (util %, mem MiB, power W)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.handle = None
        if device.type != "cuda":
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            index = device.index if device.index is not None else torch.cuda.current_device()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.nvml = pynvml
        except Exception as e:  # noqa: BLE001 - monitoring is best effort
            print(f"[monitor] NVML unavailable ({e}); GPU util / power will be missing. `pip install nvidia-ml-py`")

    def _run(self) -> None:
        nv = self.nvml
        while not self._stop.is_set():
            try:
                util = nv.nvmlDeviceGetUtilizationRates(self.handle).gpu
                mem = nv.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20
                power = nv.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                self.samples.append((util, mem, power))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval)

    def __enter__(self) -> GpuMonitor:
        self.samples.clear()
        self._stop.clear()
        if self.handle is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def summary(self) -> dict[str, float | None]:
        if not self.samples:
            return {"gpu_util_mean_pct": None, "gpu_mem_used_peak_mib": None, "power_mean_w": None, "energy_kj": None}
        util, mem, power = zip(*self.samples, strict=True)
        mean_power = statistics.fmean(power)
        return {
            "gpu_util_mean_pct": statistics.fmean(util),
            "gpu_mem_used_peak_mib": max(mem),
            "power_mean_w": mean_power,
            "energy_kj": mean_power * self.elapsed / 1000.0,
        }


# --------------------------------------------------------------------------- helpers


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem(device: torch.device) -> dict[str, float | None]:
    if device.type != "cuda":
        return {"peak_alloc_mib": None, "peak_reserved_mib": None}
    return {
        "peak_alloc_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def _peak_alloc(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0


def _reset_peak_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))]


REPLAY_ENCODERS = {
    "replay": "default",
    "replay_opt": "bucketed",
    "replay_jagged": "jagged",
    "replay_jagged_mask": "jagged_mask",
    "replay_jagged_triton": "jagged",
    "replay_pr": "pr",  # the encoder as proposed in the RePlay PR (imported from RePlay)
    "replay_jagged_padded": "jagged",  # reference (dense) attention inside the jagged encoder: isolates the kernel
}
REPLAY_BACKENDS = {"replay_jagged_padded": "padded", "replay_jagged_triton": "triton"}


def _replay_variant(name: str) -> tuple[str, int | None] | None:
    """``replay_opt_b64`` -> ("bucketed", 64); ``replay_jagged`` -> ("jagged", None); other names -> None."""
    if name.startswith("replay_opt_b") and name[len("replay_opt_b") :].isdigit():
        return "bucketed", int(name[len("replay_opt_b") :])
    return (REPLAY_ENCODERS[name], None) if name in REPLAY_ENCODERS else None


def build_variant(name: str, cfg: SasRecConfig, device: torch.device) -> SasRec | None:
    if _replay_variant(name) is not None:
        encoder, bucket = _replay_variant(name)
        from replay_sasrec import HAS_REPLAY, ReplaySasRec

        if not HAS_REPLAY:
            print('RePlay not installed: pip install "replay-rec[torch]"')
            return None
        return ReplaySasRec(
            num_items=cfg.num_items,
            max_seq_len=cfg.max_seq_len,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            ffn_hidden=cfg.ffn_mult * cfg.d_model,
            dropout=cfg.dropout,
            activation=cfg.ffn_activation,
            encoder=encoder,
            attention_backend=REPLAY_BACKENDS.get(name, cfg.attention_backend),
            **(REPLAY_ARGS | ({"bucket_size": bucket} if bucket else {})),
        )
    if name == "jagged":
        return SasRec(cfg)
    if name == "jagged_varlen":
        if device.type != "cuda":
            return None
        return SasRec(_with(cfg, "torch_varlen"))
    if name == "jagged_nested":
        if device.type != "cuda":
            return None
        return SasRec(_with(cfg, "torch_nested"))
    if name == "jagged_triton":
        if device.type != "cuda":
            return None
        return SasRec(_with(cfg, "triton"))
    if name == "jagged_padded":  # dense reference attention on the jagged model (correctness baseline)
        return SasRec(_with(cfg, "padded"))
    if name == "jagged_flash":
        if not flash_attn_supported(device):
            return None
        return SasRec(_with(cfg, "flash_attn"))
    raise ValueError(name)


class MostPop(torch.nn.Module):
    """Non-personalised baseline: every user gets the most popular training items."""

    def __init__(self, train_ds, num_items: int):
        super().__init__()
        counts = torch.zeros(num_items + 1)
        for _, seq, _ in train_ds.items:
            counts += torch.bincount(torch.tensor(seq), minlength=num_items + 1)
        counts[0] = -1.0
        self.register_buffer("counts", counts)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    @property
    def item_embeddings(self) -> torch.Tensor:
        return self.counts[:, None]

    def scores_and_targets(self, batch):
        return self.counts.expand(batch.batch_size, -1).clone(), batch.targets, 0

    def history_ids(self, batch):
        return segment_ids(batch.offsets, batch.num_tokens), batch.values


def _with(cfg: SasRecConfig, backend: str) -> SasRecConfig:
    d = cfg.to_dict()
    d["attention_backend"] = backend
    return SasRecConfig(**d)


def describe_backend(name: str, model: SasRec, device: torch.device) -> str:
    if getattr(model, "is_replay", False):
        if model.encoder_kind == "pr":
            if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
                from replay.nn.sequential.sasrec import jagged_transformer as jt

                train = "flash" if getattr(jt, "_has_flash_op", lambda: False)() else "nested"
                att = f"{train} (train) / " + ("varlen_attn" if jt._varlen_attn() is not None else "nested") + " (eval)"
            else:
                att = "padded"
            return f"RePlay PR: JaggedSasRecTransformerLayer + NoAttentionMask, {att} (loss={model.loss_kind})"
        if model.encoder_kind.startswith("jagged"):
            infer = effective_backend(model.attention_backend, device).value
            train = effective_backend(model.attention_backend, device, dropout=model.dropout > 0).value
            att = infer if train == infer else f"{train} (train) / {infer} (eval)"
            mask = "dense mask built, unused" if model.encoder_kind == "jagged_mask" else "no mask"
            return f"RePlay SasRec + JaggedSasRecTransformerLayer, {att}, {mask} (loss={model.loss_kind})"
        if model.encoder_kind == "bucketed":
            return (
                f"RePlay SasRec + adaptive trim + LengthBucketedQueryEncoder(bucket={model.bucket_size}),"
                f" dense mask (loss={model.loss_kind})"
            )
        return f"RePlay SasRec, nn.MultiheadAttention + dense mask (loss={model.loss_kind})"
    infer = effective_backend(model.cfg.attention_backend, device).value
    dropout = model.cfg.dropout > 0
    train = effective_backend(model.cfg.attention_backend, device, dropout=dropout).value
    return infer if train == infer else f"{train} (train) / {infer} (eval)"


def computed_tokens(model: SasRec, batch) -> int:
    """Tokens the transformer actually processes (incl. padding) for this batch."""
    if getattr(model, "is_replay", False):
        return model.computed_tokens(batch) if hasattr(batch, "item_id") else batch.batch_size * model.max_seq_len
    return batch.num_tokens


# --------------------------------------------------------------------------- train / eval one variant


def make_optimizer(model, lr: float, args, device: torch.device) -> torch.optim.Optimizer:
    """AdamW as in RePlay; ``--fused-adam`` runs the whole update as one CUDA kernel (same math)."""
    kw = {"fused": True} if args.fused_adam and device.type == "cuda" else {}
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay, betas=(0.9, 0.98), **kw)


def run_variant(name, model, loaders, args, device, amp_dtype, temperature) -> dict:
    train_dl, valid_dl, test_dl = loaders
    torch.manual_seed(args.seed)
    model = model.to(device)
    lr, epochs, patience = args.lr, args.epochs, args.patience
    opt = make_optimizer(model, lr, args, device)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    def train_step(batch) -> torch.Tensor:
        if getattr(model, "is_replay", False):  # RePlay's own loss on RePlay's batch layout
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model.training_loss(batch)
        else:
            # input s[:-1], targets s[1:] (as RePlay's NextTokenTransform)
            inputs, input_offsets, input_max, targets = split_next_token(batch.values, batch.offsets, batch.max_seqlen)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                h = model(inputs, input_offsets, input_max)
            loss = item_loss(
                model.score_space(h.float()),
                targets,
                model.score_space(model.item_embeddings.float()),
                loss=args.loss,
                num_negatives=args.num_negatives,
                temperature=temperature,
            )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss

    eval_kw = {"device": device, "autocast_dtype": amp_dtype, "ks": args.ks, "exclude_history": args.exclude_history}

    history = []
    step_times: list[float] = []
    epoch_times: list[float] = []
    real_tok = comp_tok = seqs = 0
    best, best_epoch, best_state, bad = -1.0, 0, None, 0
    reset_peak(device)
    monitor = GpuMonitor(device)
    train_time = 0.0
    total_steps = 0
    step_peak = eval_peak = 0.0  # peak memory of training steps vs of validation (both inside train_mem)
    with monitor:
        for epoch in range(1, epochs + 1):
            if hasattr(train_dl.batch_sampler, "set_epoch"):
                train_dl.batch_sampler.set_epoch(epoch)
            model.train()
            sync(device)
            t_epoch = time.perf_counter()
            loss_sum = torch.zeros((), device=device)
            steps = 0
            for batch in train_dl:
                batch = batch.to(device, non_blocking=True)
                t0 = time.perf_counter()
                loss = train_step(batch)
                if args.sync_steps:
                    sync(device)
                    step_times.append((time.perf_counter() - t0) * 1000)
                loss_sum += loss.detach()
                steps += 1
                real_tok += batch.num_tokens
                comp_tok += computed_tokens(model, batch)
                seqs += batch.batch_size
                total_steps += 1
            sync(device)
            dt = time.perf_counter() - t_epoch
            train_time += dt
            epoch_times.append(dt)
            row = {
                "variant": name,
                "epoch": epoch,
                "loss": (loss_sum / max(steps, 1)).item(),
                "epoch_s": dt,
                "train_time_s": train_time,
            }
            if epoch % args.eval_every == 0 or epoch == epochs:
                step_peak = max(step_peak, _peak_alloc(device))
                _reset_peak_stats(device)
                val = evaluate(model, valid_dl, **eval_kw)
                eval_peak = max(eval_peak, _peak_alloc(device))
                _reset_peak_stats(device)
                row |= {f"val_{k}": v for k, v in val.items() if k in ("ndcg@10", "hr@10", "recall@10")}
                if val["ndcg@10"] > best:
                    best, best_epoch, bad = val["ndcg@10"], epoch, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
            history.append(row)
            print(
                f"  [{name}] epoch {epoch:3d} loss {row['loss']:.4f} {dt:6.2f}s"
                + (f"  val ndcg@10 {row['val_ndcg@10']:.4f}" if "val_ndcg@10" in row else ""),
                flush=True,
            )
            if patience and bad >= patience:
                print(f"  [{name}] early stop at epoch {epoch}")
                break
    step_peak = max(step_peak, _peak_alloc(device))
    train_mem = {
        "peak_alloc_mib": max(step_peak, eval_peak) if device.type == "cuda" else None,
        "peak_reserved_mib": peak_mem(device)["peak_reserved_mib"],
    }
    gpu = monitor.summary()
    n_epochs = len(epoch_times)
    steady = epoch_times[1:] or epoch_times

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate(model, test_dl, **eval_kw)
    infer = benchmark_inference(model, test_dl, device, amp_dtype, args)
    profile = profile_training(name, model, train_step, train_dl, args, device) if args.profile_steps > 0 else None

    eff = {
        "variant": name,
        "params": sum(p.numel() for p in model.parameters()),
        "epochs_run": n_epochs,
        "best_epoch": best_epoch,
        "train_time_s": train_time,
        "time_to_best_s": sum(epoch_times[:best_epoch]),
        "epoch_time_median_s": statistics.median(steady),
        "train_tokens_per_s": real_tok / train_time,
        "train_seqs_per_s": seqs / train_time,
        "steps_per_epoch": total_steps / max(n_epochs, 1),
        "tokens_per_step": real_tok / max(total_steps, 1),
        "step_ms_p50": pct(step_times, 50) if step_times else None,
        "step_ms_p95": pct(step_times, 95) if step_times else None,
        "real_tokens": real_tok,
        "computed_tokens": comp_tok,
        "padding_overhead_x": comp_tok / max(real_tok, 1),
        "train_" + "peak_alloc_mib": train_mem["peak_alloc_mib"],
        "train_" + "peak_reserved_mib": train_mem["peak_reserved_mib"],
        "train_step_peak_alloc_mib": step_peak if device.type == "cuda" else None,
        "val_eval_peak_alloc_mib": eval_peak if device.type == "cuda" else None,
        **gpu,
        **infer,
    }
    if profile is not None:
        eff |= {f"prof_{k}": v for k, v in profile.items() if k != "top_ops"}
    return {"efficiency": eff, "quality": test, "history": history, "best_val_ndcg@10": best, "profile": profile}


def profile_training(name, model, train_step, train_dl, args, device) -> dict:
    """Where does a training step go? Runs after training (the steps change the weights, which no longer matters).

    Per step: wall time, time spent waiting for the data loader, GPU kernel time, CPU-side op time and the
    number of kernel launches. ``gpu_busy_pct`` far below 100 means the step is bound by launches / Python /
    data, not by GPU compute. The top ops by GPU time go to ``profile_<variant>.txt``.
    """
    from torch.profiler import ProfilerActivity, profile

    model.train()
    warmup, n = 5, args.profile_steps
    batches = iter(train_dl)

    def next_batch():
        nonlocal batches
        try:
            return next(batches)
        except StopIteration:
            batches = iter(train_dl)
            return next(batches)

    for _ in range(warmup):
        train_step(next_batch().to(device, non_blocking=True))
    sync(device)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    data_s = 0.0
    with profile(activities=activities) as prof:
        t0 = time.perf_counter()
        for _ in range(n):
            td = time.perf_counter()
            batch = next_batch()
            data_s += time.perf_counter() - td
            train_step(batch.to(device, non_blocking=True))
        sync(device)
        wall_s = time.perf_counter() - t0
    events = prof.key_averages()

    def dev_us(e):
        return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0

    # only device-side events (kernels, memcpy/memset): CPU ops also report the device time of the kernels
    # they launched, so summing over all events would count every kernel twice
    dev_events = [e for e in events if "CUDA" in str(getattr(e, "device_type", ""))]
    gpu_us = sum(dev_us(e) for e in dev_events)
    kernels = sum(e.count for e in dev_events)
    cpu_us = sum(e.self_cpu_time_total for e in events)
    sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    try:
        table = events.table(sort_by=sort_key, row_limit=25)
    except Exception:  # noqa: BLE001 - older/newer profiler column names
        table = events.table(sort_by="self_cpu_time_total", row_limit=25)
    out = Path(args.out_dir)
    (out / f"profile_{name}.txt").write_text(table)
    res = {
        "steps": n,
        "step_ms": wall_s / n * 1000,
        "data_wait_ms": data_s / n * 1000,
        "gpu_kernel_ms": gpu_us / n / 1000,
        "cpu_op_ms": cpu_us / n / 1000,
        "kernels_per_step": kernels / n,
        "gpu_busy_pct": 100 * gpu_us / 1e6 / wall_s if wall_s > 0 else None,
    }
    print(
        f"  [{name}] profile: step {res['step_ms']:.2f} ms, data wait {res['data_wait_ms']:.2f} ms, "
        f"GPU kernels {res['gpu_kernel_ms']:.2f} ms ({res['gpu_busy_pct'] or 0:.0f}% busy), "
        f"{res['kernels_per_step']:.0f} kernels/step -> {out / f'profile_{name}.txt'}",
        flush=True,
    )
    return res


@torch.no_grad()
def benchmark_inference(model, test_dl, device, amp_dtype, args) -> dict:
    """Full-catalog top-K serving latency: encode history + score all items + top-K."""
    model.eval()
    batches = [b.to(device) for b in test_dl]
    k = max(args.ks)

    def step(b):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            if hasattr(model, "scores_and_targets"):  # RePlay's own inference path
                return model.scores_and_targets(b)[0].topk(k, dim=1).indices
            user = model.user_embeddings(b)
        return model.score_all(user.float()).topk(k, dim=1).indices

    for b in batches[: min(3, len(batches))]:  # warm-up
        step(b)
    reset_peak(device)
    lat, users = [], 0
    sync(device)
    t_all = time.perf_counter()
    for _ in range(args.infer_repeats):
        for b in batches:
            t0 = time.perf_counter()
            step(b)
            sync(device)
            lat.append((time.perf_counter() - t0) * 1000)
            users += b.batch_size
    total = time.perf_counter() - t_all
    mem = peak_mem(device)
    return {
        "infer_batch_ms_p50": pct(lat, 50),
        "infer_batch_ms_p95": pct(lat, 95),
        "infer_users_per_s": users / total,
        "infer_peak_alloc_mib": mem["peak_alloc_mib"],
    }


# --------------------------------------------------------------------------- scaling sweep


def run_sweep(args, num_items, device, amp_dtype) -> list[dict]:
    """fwd+bwd step time and peak memory vs. max sequence length, Zipf-like lengths."""
    rows = []
    gen = torch.Generator().manual_seed(0)
    for max_len in args.sweep_lens:
        u = torch.rand(args.sweep_batch, generator=gen)
        lengths = (max_len**u).long().clamp(2, max_len)
        offsets = lengths_to_offsets(lengths).to(device)
        values = torch.randint(1, num_items + 1, (int(lengths.sum()),), device=device)
        cfg = SasRecConfig(
            num_items=num_items,
            max_seq_len=max_len,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
        for name in args.variants:
            model = build_variant(name, cfg, device)
            if model is None:
                continue
            model = model.to(device).train()
            row = {
                "variant": name,
                "max_len": max_len,
                "batch": args.sweep_batch,
                "real_tokens": int(lengths.sum()),
                "fill": float(lengths.sum()) / (args.sweep_batch * max_len),
            }
            try:

                def step(model=model, values=values, offsets=offsets, lengths=lengths):
                    if getattr(model, "is_replay", False):
                        jb = JaggedBatch(values=values, offsets=offsets, max_seqlen=int(lengths.max()))
                        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                            model.training_loss(jb).backward()
                        return
                    inputs, input_offsets, input_max, targets = split_next_token(values, offsets, int(lengths.max()))
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        h = model(inputs, input_offsets, input_max)
                    item_loss(
                        h.float(),
                        targets,
                        model.item_embeddings.float(),
                        loss="sampled_softmax",
                        num_negatives=128,
                    ).backward()

                for _ in range(3):
                    step()
                sync(device)
                reset_peak(device)
                times = []
                for _ in range(args.sweep_iters):
                    t0 = time.perf_counter()
                    step()
                    sync(device)
                    times.append((time.perf_counter() - t0) * 1000)
                row |= {"step_ms": statistics.median(times), **peak_mem(device), "status": "ok"}
            except torch.OutOfMemoryError:
                row |= {"step_ms": None, "peak_alloc_mib": None, "peak_reserved_mib": None, "status": "OOM"}
            del model
            reset_peak(device)
            rows.append(row)
            print(
                f"  [sweep] {name:16s} L={max_len:5d} "
                + (
                    f"{row['step_ms']:8.2f} ms  {row['peak_alloc_mib'] or 0:8.0f} MiB"
                    if row["status"] == "ok"
                    else "OOM"
                ),
                flush=True,
            )
    return rows


# --------------------------------------------------------------------------- reporting


def fmt(v, digits=4):
    if v is None:
        return "–"
    if isinstance(v, float):
        if math.isnan(v):
            return "–"
        return f"{v:,.{digits}f}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def md_table(rows: list[dict], cols: list[tuple[str, str, int]]) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "".join("| " + " | ".join(fmt(r.get(c[0]), c[2]) for c in cols) + " |\n" for r in rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def make_plots(out: Path, results: dict, sweep: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return
    names = list(results)
    eff = [results[n]["efficiency"] for n in names]

    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, key, title in zip(
        axes,
        ("train_tokens_per_s", "epoch_time_median_s", "train_peak_alloc_mib", "infer_users_per_s"),
        (
            "train tokens / s (higher is better)",
            "median epoch time, s",
            "peak train memory, MiB",
            "inference users / s",
        ),
        strict=True,
    ):
        vals = [e.get(key) or 0 for e in eff]
        ax.bar(names, vals, color="#4C72B0")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "efficiency.png", dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for n in names:
        hist = [h for h in results[n]["history"] if "val_ndcg@10" in h]
        axes[0].plot([h["train_time_s"] for h in hist], [h["val_ndcg@10"] for h in hist], marker="o", label=n)
        axes[1].plot([h["epoch"] for h in results[n]["history"]], [h["loss"] for h in results[n]["history"]], label=n)
    axes[0].set(xlabel="training wall time, s", ylabel="val NDCG@10", title="quality vs. time")
    axes[1].set(xlabel="epoch", ylabel="train loss", title="training loss")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=120)

    if sweep:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for n in dict.fromkeys(r["variant"] for r in sweep):
            rs = [r for r in sweep if r["variant"] == n and r["status"] == "ok"]
            axes[0].plot([r["max_len"] for r in rs], [r["step_ms"] for r in rs], marker="o", label=n)
            mem = [r for r in rs if r.get("peak_alloc_mib")]
            axes[1].plot([r["max_len"] for r in mem], [r["peak_alloc_mib"] for r in mem], marker="o", label=n)
        axes[0].set(xlabel="max sequence length", ylabel="fwd+bwd ms", title="step time", xscale="log", yscale="log")
        axes[1].set(xlabel="max sequence length", ylabel="peak MiB", title="peak memory (GPU only)")
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "sweep.png", dpi=120)
    plt.close("all")


def environment(device: torch.device, amp_dtype) -> dict:
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(device)))
        if device.type == "cuda"
        else None,
        "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_dtype else "fp32",
        "flash_attn_installed": HAS_FLASH_ATTN,
        "flash_attn_usable": flash_attn_supported(device),
    }
    try:
        import flash_attn

        env["flash_attn_version"] = flash_attn.__version__
    except ImportError:
        pass
    return env


# --------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=DATASETS, default="ml-1m")
    p.add_argument("--data-dir", default="data")
    p.add_argument(
        "--ratings-path",
        help="existing data file (ratings.dat, ratings.csv, Amazon csv, Yambda parquet, RetailRocket events.csv)",
    )
    p.add_argument("--max-users", type=int, default=None, help="random subset of users (before k-core filtering)")
    p.add_argument(
        "--eval-users",
        type=int,
        default=None,
        help="evaluate validation / test on a fixed random subset of users (full-catalog ranking for "
        "hundreds of thousands of users is slow); default: all",
    )
    p.add_argument("--csv-path")
    p.add_argument("--variants", default="replay,jagged", help=f"comma-separated subset of {','.join(VARIANTS)}")
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--holdout", type=int, default=1, help="held-out items per user (1 = leave-one-out)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=0, help="token-budget batches for ALL variants (0 = off)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--ffn-mult", type=int, default=4, help="FFN hidden = ffn_mult * d_model (paper: 1)")
    p.add_argument("--activation", choices=("gelu", "relu"), default="gelu")
    p.add_argument(
        "--arch",
        choices=("sasrec",),
        default="sasrec",
        help="only the original SASRec / RePlay block; kept so old commands keep working",
    )
    p.add_argument(
        "--similarity",
        choices=("dot", "cosine"),
        default=None,
        help="default: cosine for sampled_softmax, else dot. RePlay uses dot.",
    )
    p.add_argument("--temperature", type=float, default=None, help="default: 0.05 for cosine, 1.0 for dot")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--position-mode", choices=("right_aligned", "left_aligned"), default="right_aligned")
    p.add_argument("--loss", choices=("sampled_softmax", "bce", "full_softmax"), default="sampled_softmax")
    p.add_argument("--num-negatives", type=int, default=256)
    p.add_argument(
        "--replay-loss",
        choices=("ce_sampled", "ce"),
        default="ce_sampled",
        help="loss for the RePlay variant: sampled CE with --num-negatives shared negatives, or full CE",
    )
    p.add_argument(
        "--replay-bucket-size",
        type=int,
        default=32,
        help="rows per LengthBucketedQueryEncoder bucket for replay_opt",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--fused-adam", action="store_true", help="fused AdamW (one CUDA kernel per step, same math)")
    p.add_argument(
        "--target-ndcg",
        type=float,
        default=0.0,
        help="absolute val NDCG@10 target for time to target (0 = --target-frac x RePlay's best)",
    )
    p.add_argument(
        "--target-frac",
        type=float,
        default=0.95,
        help="time to target = training time until val NDCG@10 reaches this fraction of RePlay's best",
    )
    p.add_argument("--profile-steps", type=int, default=0, help="profile N training steps per variant (0 = off)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=0, help="0 = always run all epochs (fair compute comparison)")
    p.add_argument("--ks", default="1,5,10,20,50")
    p.add_argument("--exclude-history", action="store_true")
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--infer-repeats", type=int, default=3)
    p.add_argument(
        "--no-sync-steps",
        dest="sync_steps",
        action="store_false",
        help="skip per-step CUDA sync (no step latency percentiles, slightly higher throughput)",
    )
    p.add_argument("--sweep", action="store_true", help="also run the sequence-length scaling sweep")
    p.add_argument("--sweep-lens", default="50,100,200,400,800")
    p.add_argument("--sweep-batch", type=int, default=128)
    p.add_argument("--sweep-iters", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="results")
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    args.ks = [int(k) for k in args.ks.split(",")]
    args.variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    args.sweep_lens = [int(x) for x in args.sweep_lens.split(",")]
    for v in args.variants:
        if v not in VARIANTS and _replay_variant(v) is None:
            raise SystemExit(f"unknown variant {v!r}; choose from {VARIANTS}")
    device = torch.device(args.device)
    amp_dtype = pick_amp_dtype(args.amp, device)
    REPLAY_ARGS.update(loss=args.replay_loss, num_negatives=args.num_negatives, bucket_size=args.replay_bucket_size)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = environment(device, amp_dtype)
    if device.type == "cuda":
        # verify the fused attention kernels (incl. dropout forward/backward) on this GPU before training;
        # any backend that fails is dropped from "auto"
        env["attention_self_check"] = self_check(device, amp_dtype or torch.float32, args.dropout)
    print(json.dumps(env, indent=2))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    seqs, num_items = load_sequences(args)
    train_ds = SequenceDataset(seqs, "train", args.max_seq_len, args.holdout)
    valid_ds = SequenceDataset(seqs, "valid", args.max_seq_len, args.holdout)
    test_ds = SequenceDataset(seqs, "test", args.max_seq_len, args.holdout)
    if args.eval_users and len(test_ds) > args.eval_users:
        keep = set(random.Random(args.seed).sample([u for u, _, _ in test_ds.items], args.eval_users))
        for ds in (valid_ds, test_ds):
            ds.items = [x for x in ds.items if x[0] in keep]
    lens = train_ds.lengths()
    data_info = {
        "dataset": args.dataset,
        "users": len(seqs),
        "items": num_items,
        "interactions": sum(map(len, seqs)),
        "train_seqs": len(train_ds),
        "test_users": len(test_ds),
        "train_len_mean": statistics.fmean(lens),
        "train_len_median": statistics.median(lens),
        "train_len_max": max(lens),
    }
    print(json.dumps(data_info, indent=2))

    similarity = args.similarity or ("cosine" if args.loss == "sampled_softmax" else "dot")
    temperature = args.temperature if args.temperature is not None else (0.05 if similarity == "cosine" else 1.0)
    cfg = SasRecConfig(
        num_items=num_items,
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        ffn_mult=args.ffn_mult,
        ffn_activation=args.activation,
        similarity=similarity,
        position_mode=args.position_mode,
    )
    # every variant starts from exactly the same weights (all variants share parameter names)
    torch.manual_seed(args.seed)
    init_state = SasRec(cfg).state_dict()

    results: dict[str, dict] = {}
    failed: dict[str, str] = {}
    for name in args.variants:
        torch.manual_seed(args.seed)
        model = build_variant(name, cfg, device)
        if model is not None and not getattr(model, "is_replay", False):
            model.load_state_dict(init_state)
        if model is None:
            print(
                f"\n=== {name}: skipped (not supported on {device}{'' if HAS_FLASH_ATTN else ', flash-attn not installed'})"
            )
            continue
        collate = collate_jagged
        if getattr(model, "is_replay", False):  # RePlay gets its own padded batches, built on the CPU
            from replay_sasrec import ReplayCollate

            collate = ReplayCollate(num_items, args.max_seq_len)
        kw = {"collate_fn": collate, "num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
        g = torch.Generator().manual_seed(args.seed)
        if args.max_tokens > 0:
            train_dl = DataLoader(
                train_ds, batch_sampler=TokenBudgetBatchSampler(lens, args.max_tokens, seed=args.seed), **kw
            )
        else:
            train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, **kw)
        loaders = (
            train_dl,
            DataLoader(valid_ds, batch_size=args.eval_batch_size, **kw),
            DataLoader(test_ds, batch_size=args.eval_batch_size, **kw),
        )
        print(f"\n=== {name}: {describe_backend(name, model, device)}")
        try:
            res = run_variant(name, model, loaders, args, device, amp_dtype, temperature)
        except torch.cuda.OutOfMemoryError:  # record it and keep going with the other variants
            failed[name] = f"out of GPU memory (max_seq_len={args.max_seq_len}, batch={args.batch_size})"
            print(f"  [{name}] {failed[name]}")
            del model
            torch.cuda.empty_cache()
            reset_peak(device)
            continue
        res["efficiency"]["attention"] = describe_backend(name, model, device)
        results[name] = res
        del model
        reset_peak(device)

    # non-personalised reference point: how much do the models learn beyond popularity?
    test_kw = {"collate_fn": collate_jagged, "num_workers": args.num_workers}
    baselines = {
        "mostpop": evaluate(
            MostPop(train_ds, num_items).to(device),
            DataLoader(test_ds, batch_size=args.eval_batch_size, **test_kw),
            ks=args.ks,
            device=device,
            exclude_history=args.exclude_history,
        )
    }
    print(f"\n=== mostpop: test ndcg@10 {baselines['mostpop']['ndcg@10']:.4f}")

    sweep = run_sweep(args, num_items, device, amp_dtype) if args.sweep else []

    # time to target quality: training time (evaluation excluded) until validation NDCG@10 first reaches
    # target_frac x the reference variant's best (RePlay if present)
    ref_name = "replay" if "replay" in results else (next(iter(results)) if results else None)
    target = None
    if ref_name is not None:
        target = args.target_ndcg or args.target_frac * results[ref_name]["best_val_ndcg@10"]
        for r in results.values():
            hit = next((h for h in r["history"] if h.get("val_ndcg@10", -1) >= target), None)
            r["efficiency"]["time_to_target_s"] = hit["train_time_s"] if hit else None
            r["efficiency"]["epoch_to_target"] = hit["epoch"] if hit else None
        print(
            f"\n=== time to val NDCG@10 >= {target:.4f} "
            f"({'given target' if args.target_ndcg else f'{args.target_frac:.0%} of {ref_name} best'}): "
            + ", ".join(f"{n} {r['efficiency']['time_to_target_s'] or float('nan'):.1f}s" for n, r in results.items())
        )

    # ---------------- report
    eff_rows = [r["efficiency"] for r in results.values()]
    base = results.get("replay") or (next(iter(results.values())) if results else None)
    if base:
        for r in eff_rows:
            r["speedup_vs_" + base["efficiency"]["variant"]] = (
                r["train_tokens_per_s"] / base["efficiency"]["train_tokens_per_s"]
            )
    qual_rows = [{"variant": n, **r["quality"]} for n, r in results.items()]
    qual_rows += [{"variant": f"{n} (baseline)", **q} for n, q in baselines.items()]
    hist_rows = [h for r in results.values() for h in r["history"]]

    write_csv(out / "efficiency.csv", eff_rows)
    write_csv(out / "quality.csv", qual_rows)
    write_csv(out / "history.csv", hist_rows)
    write_csv(out / "sweep.csv", sweep)
    (out / "results.json").write_text(
        json.dumps(
            {
                "environment": env,
                "data": data_info,
                "args": vars(args),
                "results": results,
                "failed": failed,
                "baselines": baselines,
                "sweep": sweep,
                "target_val_ndcg@10": target,
            },
            indent=2,
            default=str,
        )
    )

    speed_key = next((k for k in (eff_rows[0] if eff_rows else {}) if k.startswith("speedup_vs_")), None)
    eff_cols = [("variant", "variant", 0), ("attention", "attention", 0), ("train_tokens_per_s", "train tok/s", 0)]
    if speed_key:
        eff_cols.append((speed_key, "speed-up", 2))
    eff_cols += [
        ("epoch_time_median_s", "epoch s", 2),
        ("step_ms_p50", "step ms p50", 2),
        ("step_ms_p95", "step ms p95", 2),
        ("padding_overhead_x", "computed / real tokens", 2),
        ("train_peak_alloc_mib", "peak train MiB", 0),
        ("train_step_peak_alloc_mib", "of it: steps MiB", 0),
        ("val_eval_peak_alloc_mib", "of it: validation MiB", 0),
        ("gpu_util_mean_pct", "GPU util %", 1),
        ("power_mean_w", "power W", 1),
        ("energy_kj", "energy kJ", 1),
        ("infer_batch_ms_p50", "infer ms p50", 2),
        ("infer_users_per_s", "infer users/s", 0),
        ("infer_peak_alloc_mib", "peak infer MiB", 0),
        ("time_to_best_s", "time to best s", 1),
        ("time_to_target_s", "time to target s", 1),
        ("tokens_per_step", "tokens/step", 0),
        ("prof_gpu_busy_pct", "profiled GPU busy %", 0),
        ("prof_kernels_per_step", "kernels/step", 0),
    ]
    ks = args.ks
    qual_cols = [("variant", "variant", 0)]
    for k in [k for k in ks if k in (10, 20)] or ks[:2]:
        qual_cols += [
            (f"{m}@{k}", f"{m.upper() if m in ('hr', 'map') else m.capitalize()}@{k}", 4) for m in QUALITY_KEYS
        ]
    qual_cols += [("mrr", "MRR", 4), ("auc", "AUC", 4), (f"coverage@{max(ks)}", f"Coverage@{max(ks)}", 4)]

    md = [
        "# SASRec benchmark: jagged vs RePlay\n",
        f"**GPU:** {env['gpu'] or 'CPU'} (sm {env['compute_capability']}), torch {env['torch']}, AMP {env['amp_dtype']}, "
        f"flash-attn usable: {env['flash_attn_usable']}\n",
        *(
            [f"**Attention self-check:** {', '.join(f'{k}: {v}' for k, v in env['attention_self_check'].items())}\n"]
            if env.get("attention_self_check")
            else []
        ),
        f"**Data:** {data_info['dataset']}: {data_info['users']:,} users, {data_info['items']:,} items, "
        f"{data_info['interactions']:,} interactions; train length mean {data_info['train_len_mean']:.1f}, "
        f"median {data_info['train_len_median']}, max {data_info['train_len_max']}\n",
        f"**Setup:** {args.epochs} epochs, d={args.d_model}, layers={args.num_layers}, heads={args.num_heads}, "
        f"max_len={args.max_seq_len}, loss={args.loss}, holdout={args.holdout}, batch={args.batch_size}"
        f"{f', max_tokens={args.max_tokens}' if args.max_tokens else ''}\n",
        *[f"**{n}:** {msg}\n" for n, msg in failed.items()],
        "\n## Compute efficiency\n",
        md_table(eff_rows, eff_cols),
        "\n## Recommendation quality (test, full-catalog ranking, best-validation checkpoint)\n",
        md_table(qual_rows, qual_cols),
    ]
    if args.holdout == 1:
        md.append(
            "\nWith leave-one-out (holdout=1) every user has exactly one relevant item, so Recall@K = HR@K and "
            "Precision@K = HR@K / K. Use `--holdout 3` (or more) for recall/precision over several items.\n"
        )
    if sweep:
        md += [
            "\n## Scaling sweep (fwd+bwd, Zipf-like lengths)\n",
            md_table(
                sweep,
                [
                    ("variant", "variant", 0),
                    ("max_len", "max len", 0),
                    ("fill", "fill", 2),
                    ("step_ms", "step ms", 2),
                    ("peak_alloc_mib", "peak MiB", 0),
                    ("status", "status", 0),
                ],
            ),
        ]
    (out / "summary.md").write_text("".join(md))
    print("\n" + "".join(md))
    try:
        make_plots(out, results, sweep)
    except Exception as e:  # noqa: BLE001 - plots are a convenience, never lose the results
        print(f"plotting failed: {e}")
    print(f"results written to {out.resolve()}")
    return {"environment": env, "results": results, "sweep": sweep}


if __name__ == "__main__":
    main()
