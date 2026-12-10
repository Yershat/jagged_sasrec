"""Next-item training objectives on jagged outputs.

:func:`item_loss` takes user states ``h`` (``[N, d]``) and their target item ids
(``[N]``); use :func:`jagged_sasrec.jagged.split_next_token` to build both from
training sequences. :func:`next_item_loss` is the older interface that runs on the
states of whole sequences and skips the last position of each.

* ``bce``             – original SASRec: one random negative per position,
                        binary cross-entropy on (positive, negative) logits.
* ``sampled_softmax`` – HSTU / RePlay ``CESampled``: softmax over the positive and ``K``
                        distinct uniformly-sampled negatives shared by the batch, accidental hits masked.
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
    return item_loss(
        h[valid],
        targets[valid],
        item_emb,
        loss=loss,
        num_negatives=num_negatives,
        temperature=temperature,
        generator=generator,
    )


def item_loss(
    h: torch.Tensor,
    targets: torch.Tensor,
    item_emb: torch.Tensor,
    loss: str = "sampled_softmax",
    num_negatives: int = 256,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean loss of user states ``h`` ``[N, d]`` against target item ids ``targets`` ``[N]``.

    ``h`` and ``item_emb`` should already be in scoring space (see
    :meth:`SasRec.score_space`). ``temperature`` divides the logits of the two softmax losses.
    """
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
        # K distinct uniform negatives shared by the batch (sampled without replacement, like RePlay's
        # UniformNegativeSamplingTransform); accidental hits of the positive are masked below, as in RePlay's CESampled
        k = min(num_negatives, num_items - 1)
        neg = torch.multinomial(torch.ones(num_items, device=h.device), k, generator=generator) + 1
        # one gather for positives and negatives: its backward writes a single [num_items + 1, d]
        # gradient buffer instead of one per gather (matters for large catalogs)
        pos_emb, neg_emb = item_emb[torch.cat([targets, neg])].split([targets.numel(), k])
        pos_logit = (h * pos_emb).sum(-1, keepdim=True)  # [N, 1]
        neg_logit = h @ neg_emb.T  # [N, K]
        neg_logit = neg_logit.masked_fill(neg[None, :] == targets[:, None], -torch.inf)
        logits = torch.cat([pos_logit, neg_logit], dim=-1).float() / temperature
        return F.cross_entropy(logits, torch.zeros_like(targets))

    raise ValueError(f"unknown loss {loss!r}, expected one of {LOSSES}")
