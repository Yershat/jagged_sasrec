"""Pick ``max_seq_len`` from the hardware instead of hard-coding it.

A padded SASRec pays ``O(B * L^2)`` attention memory for every batch, so ``L``
is usually fixed at a safe 50 or 200 and long histories are cut. The jagged
model only pays for real tokens (and FlashAttention-style kernels never build
the ``L x L`` matrix), so on a given GPU it can often afford the users' *whole*
history. :func:`auto_max_seq_len` measures that instead of guessing:

for growing candidate lengths it runs one training step (forward, loss,
backward) on the *worst-case* batch, i.e. the ``batch_size`` longest
histories truncated to the candidate length, and records peak GPU memory and
step time. It returns the longest candidate that stays inside the memory
budget (a fraction of the GPU's memory) and, optionally, a step-time budget.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict

import torch

from .jagged import lengths_to_offsets
from .losses import next_item_loss
from .model import SasRec, SasRecConfig

DEFAULT_CANDIDATES = (50, 100, 200, 300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800, 6400)


def _candidates(max_history: int, candidates: Sequence[int] | None) -> list[int]:
    cands = sorted({c for c in (candidates or DEFAULT_CANDIDATES) if c < max_history})
    return [*cands, max_history]  # the full history is always the last option


def _probe(cfg, lengths, device, amp_dtype, loss, num_negatives, repeats) -> dict:
    model = SasRec(cfg).to(device).train()
    offsets = lengths_to_offsets(torch.tensor(lengths)).to(device)
    values = torch.randint(1, cfg.num_items + 1, (sum(lengths),), device=device)
    max_seqlen = max(lengths)

    def step():
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            h = model(values, offsets, max_seqlen)
        out = next_item_loss(
            model.score_space(h.float()),
            values,
            offsets,
            model.score_space(model.item_embeddings.float()),
            loss=loss,
            num_negatives=num_negatives,
        )
        out.backward()
        model.zero_grad(set_to_none=True)

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    step()  # warm-up (kernel compilation, allocator)
    times = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        step()
        if cuda:
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000)
    row = {"tokens": sum(lengths), "step_ms": statistics.median(times)}
    if cuda:
        row["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    return row


def auto_max_seq_len(
    cfg: SasRecConfig,
    history_lengths: Sequence[int],
    batch_size: int,
    device: torch.device | str,
    *,
    amp_dtype: torch.dtype | None = None,
    memory_fraction: float = 0.8,
    step_ms_budget: float | None = None,
    candidates: Sequence[int] | None = None,
    loss: str = "sampled_softmax",
    num_negatives: int = 128,
    repeats: int = 3,
    verbose: bool = True,
) -> tuple[int, list[dict]]:
    """Longest ``max_seq_len`` whose worst-case training step fits the budgets.

    Args:
        cfg: model config; ``max_seq_len`` is overridden per candidate.
        history_lengths: training input length of every user, *untruncated*.
        batch_size: sequences per training batch (the worst case uses the longest ones).
        memory_fraction: share of the GPU's total memory a step may use (CUDA only).
        step_ms_budget: optional cap on the worst-case step time in milliseconds.
        candidates: lengths to try (default: 50 ... 6400); the longest history is always tried last.

    Returns:
        ``(max_seq_len, report)`` where ``report`` has one row per probed length. On CPU
        without ``step_ms_budget`` there is nothing to measure against, so the full
        history length is returned without probing.
    """
    device = torch.device(device)
    longest = sorted(history_lengths, reverse=True)[:batch_size]
    max_history = longest[0]
    cuda = device.type == "cuda"
    if not cuda and step_ms_budget is None:
        return max_history, []
    limit_mib = torch.cuda.get_device_properties(device).total_memory / 2**20 * memory_fraction if cuda else None

    chosen, report = None, []
    for length in _candidates(max_history, candidates):
        lengths = [min(n, length) for n in longest]
        c = SasRecConfig(**{**asdict(cfg), "max_seq_len": length})
        try:
            row = {"max_seq_len": length, **_probe(c, lengths, device, amp_dtype, loss, num_negatives, repeats)}
        except torch.cuda.OutOfMemoryError:
            row = {"max_seq_len": length, "status": "OOM"}
            report.append(row)
            if cuda:
                torch.cuda.empty_cache()
            break
        too_big = limit_mib is not None and row["peak_mib"] > limit_mib
        too_slow = step_ms_budget is not None and row["step_ms"] > step_ms_budget
        row["status"] = "over memory budget" if too_big else "over time budget" if too_slow else "ok"
        report.append(row)
        if verbose:
            mem = f", peak {row['peak_mib']:.0f}/{limit_mib:.0f} MiB" if "peak_mib" in row else ""
            print(
                f"  max_seq_len {length:5d}: {row['tokens']:,} tokens, step {row['step_ms']:.1f} ms{mem} -> {row['status']}"
            )
        if row["status"] != "ok":
            break
        chosen = length
    if chosen is None:
        chosen = min(_candidates(max_history, candidates))
        if verbose:
            print(f"  nothing fits the budget; falling back to max_seq_len={chosen}")
    return chosen, report
