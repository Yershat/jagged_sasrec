"""Jagged tensor utilities.

A batch of variable-length sequences is stored the way HSTU / FBGEMM / TorchRec
store it: one flat ``values`` tensor holding every token of every sequence
back-to-back, plus an ``offsets`` tensor of shape ``[B + 1]`` such that
sequence ``b`` lives in ``values[offsets[b]:offsets[b + 1]]``.

``offsets`` is exactly the ``cu_seqlens`` argument expected by Flash
Attention's varlen kernels, which is what lets the model run without padding.

All helpers here are pure PyTorch, work on CPU and CUDA, and avoid host/device
syncs where possible (callers pass ``total`` / ``max_seqlen`` when known).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def lengths_to_offsets(lengths: torch.Tensor) -> torch.Tensor:
    """``[B]`` lengths -> ``[B + 1]`` offsets (exclusive cumulative sum)."""
    return torch.cat([lengths.new_zeros(1), torch.cumsum(lengths, dim=0)])


def offsets_to_lengths(offsets: torch.Tensor) -> torch.Tensor:
    """``[B + 1]`` offsets -> ``[B]`` lengths."""
    return offsets[1:] - offsets[:-1]


def segment_ids(offsets: torch.Tensor, total: int | None = None) -> torch.Tensor:
    """For each token, the index of the sequence it belongs to. Shape ``[T]``."""
    lengths = offsets_to_lengths(offsets)
    batch = torch.arange(lengths.numel(), device=offsets.device)
    return torch.repeat_interleave(batch, lengths, output_size=total)


def position_ids(offsets: torch.Tensor, total: int | None = None) -> torch.Tensor:
    """For each token, its position inside its own sequence (0-based). Shape ``[T]``."""
    seg = segment_ids(offsets, total)
    t = seg.numel()
    return torch.arange(t, device=offsets.device) - offsets[:-1][seg]


def last_indices(offsets: torch.Tensor) -> torch.Tensor:
    """Flat index of the last token of every (non-empty) sequence. Shape ``[B]``."""
    return offsets[1:] - 1


def jagged_to_padded(
    values: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
    padding_value: float = 0.0,
) -> torch.Tensor:
    """``[T, *]`` jagged values -> ``[B, max_len, *]`` right-padded dense tensor.

    Sequences longer than ``max_len`` are truncated (their tail is dropped).
    """
    batch = offsets.numel() - 1
    out = values.new_full((batch, max_len, *values.shape[1:]), padding_value)
    seg = segment_ids(offsets, values.shape[0])
    pos = torch.arange(values.shape[0], device=values.device) - offsets[:-1][seg]
    keep = pos < max_len
    out[seg[keep], pos[keep]] = values[keep]
    return out


def padded_to_jagged(padded: torch.Tensor, offsets: torch.Tensor, total: int | None = None) -> torch.Tensor:
    """``[B, L, *]`` right-padded dense tensor -> ``[T, *]`` jagged values."""
    seg = segment_ids(offsets, total)
    pos = torch.arange(seg.numel(), device=padded.device) - offsets[:-1][seg]
    return padded[seg, pos]


def next_token_targets(values: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-item targets inside each sequence.

    Returns ``(targets, valid)`` where ``targets[i] = values[i + 1]`` when token
    ``i + 1`` belongs to the same sequence, and ``valid[i]`` is False for the
    last token of every sequence (it has nothing to predict).
    """
    targets = torch.roll(values, shifts=-1, dims=0)
    valid = torch.ones_like(values, dtype=torch.bool)
    if values.numel() > 0:
        valid[last_indices(offsets).clamp_min(0)] = False
    targets = torch.where(valid, targets, torch.zeros_like(targets))
    return targets, valid


def split_next_token(
    values: torch.Tensor, offsets: torch.Tensor, max_seqlen: int
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Split training sequences into model inputs and next-item targets.

    Every sequence ``s`` becomes input ``s[:-1]`` and targets ``s[1:]`` (as RePlay's
    ``NextTokenTransform`` does). Dropping the last token matters with right-aligned
    positions: the last *supervised* token then sits at position ``max_seq_len - 1``,
    which is exactly where the last token sits at inference. Feeding the whole sequence
    instead would leave that position embedding untrained (its token has no target).

    Returns ``(inputs, input_offsets, input_max_seqlen, targets)``; ``targets`` is
    aligned with ``inputs``.
    """
    targets, valid = next_token_targets(values, offsets)
    input_lengths = (offsets_to_lengths(offsets) - 1).clamp_min(0)
    return values[valid], lengths_to_offsets(input_lengths), max(max_seqlen - 1, 0), targets[valid]


@dataclass
class JaggedBatch:
    """A mini-batch of item-id sequences in jagged layout.

    Attributes:
        values: ``[T]`` int64 item ids (all sequences concatenated).
        offsets: ``[B + 1]`` int64 sequence boundaries.
        max_seqlen: longest sequence in the batch (host int, avoids a GPU sync).
        targets: optional ``[B]`` int64 held-out item per sequence (evaluation).
        user_ids: optional ``[B]`` int64 user ids.
    """

    values: torch.Tensor
    offsets: torch.Tensor
    max_seqlen: int
    targets: torch.Tensor | None = None
    user_ids: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return self.offsets.numel() - 1

    @property
    def num_tokens(self) -> int:
        return self.values.numel()

    def to(self, device: torch.device | str, non_blocking: bool = False) -> JaggedBatch:
        def mv(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device, non_blocking=non_blocking)

        return JaggedBatch(
            values=mv(self.values),
            offsets=mv(self.offsets),
            max_seqlen=self.max_seqlen,
            targets=mv(self.targets),
            user_ids=mv(self.user_ids),
        )

    def pin_memory(self) -> JaggedBatch:
        def pin(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.pin_memory()

        return JaggedBatch(pin(self.values), pin(self.offsets), self.max_seqlen, pin(self.targets), pin(self.user_ids))
