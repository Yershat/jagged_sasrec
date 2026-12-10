"""Next-item training objectives on jagged outputs.

All losses take the per-token user states ``h`` (``[T, d]``), the jagged item
ids and offsets, and supervise every position with the next item of the same
sequence (the last position of each sequence is skipped).

* ``bce``             – original SASRec: one random negative per position,
                        binary cross-entropy on (positive, negative) logits.
* ``sampled_softmax`` – HSTU-style: softmax over the positive and ``K`` shared
                        uniformly-sampled negatives, accidental hits masked.
* ``full_softmax``    – cross-entropy over the whole catalog (best quality,
                        ``O(T * num_items)`` memory; fine for ML-1M-sized data).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .jagged import next_token_targets

LOSSES = ("bce", "sampled_softmax", "full_softmax")


def next_item_loss(
    h: torch.Tensor,
    values: torch.Tensor,
    offsets: torch.Tensor,
    item_emb: torch.Tensor,
    loss: str = "sampled_softmax",
    num_negatives: int = 256,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean next-item loss over all supervised positions in the batch.

    ``h`` and ``item_emb`` should already be in scoring space (see
    :meth:`SasRec.score_space`), e.g. L2-normalised for cosine similarity.
    ``temperature`` divides the logits of the two softmax losses.
    """
    targets, valid = next_token_targets(values, offsets)
    h, targets = h[valid], targets[valid]
    num_items = item_emb.shape[0] - 1
    if targets.numel() == 0:
        return h.sum() * 0.0

    if loss == "full_softmax":
        logits = h @ item_emb[1:].T  # [N, num_items]; column j is item j + 1
        return F.cross_entropy(logits.float() / temperature, targets - 1)

    if loss == "bce":
        neg = torch.randint(1, num_items + 1, targets.shape, device=h.device, generator=generator)
        # one gather for positives and negatives: one gradient buffer for the item table, not two
        pos_emb, neg_emb = item_emb[torch.cat([targets, neg])].split(targets.numel())
        pos_logit = (h * pos_emb).sum(-1)
        neg_logit = (h * neg_emb).sum(-1)
        ones, zeros = torch.ones_like(pos_logit), torch.zeros_like(neg_logit)
        return F.binary_cross_entropy_with_logits(pos_logit.float(), ones.float()) + F.binary_cross_entropy_with_logits(
            neg_logit.float(), zeros.float()
        )

    if loss == "sampled_softmax":
        neg = torch.randint(1, num_items + 1, (num_negatives,), device=h.device, generator=generator)
        # one gather for positives and negatives: its backward writes a single [num_items + 1, d]
        # gradient buffer instead of one per gather (matters for large catalogs)
        pos_emb, neg_emb = item_emb[torch.cat([targets, neg])].split([targets.numel(), num_negatives])
        pos_logit = (h * pos_emb).sum(-1, keepdim=True)  # [N, 1]
        neg_logit = h @ neg_emb.T  # [N, K]
        neg_logit = neg_logit.masked_fill(neg[None, :] == targets[:, None], -torch.inf)
        logits = torch.cat([pos_logit, neg_logit], dim=-1).float() / temperature
        return F.cross_entropy(logits, torch.zeros_like(targets))

    raise ValueError(f"unknown loss {loss!r}, expected one of {LOSSES}")
