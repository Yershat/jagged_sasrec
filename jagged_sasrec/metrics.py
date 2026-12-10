"""Full-catalog ranking evaluation (no sampled negatives).

Every user is scored against **every** item. With ``n`` held-out items per
user (``targets`` is ``[B, n]``) and a top-K list:

* ``hr@K``         HitRate: 1 if at least one held-out item is in the top K.
* ``recall@K``     (# held-out items in top K) / n.
* ``precision@K``  (# held-out items in top K) / K.
* ``f1@K``         harmonic mean of the user's precision@K and recall@K.
* ``ndcg@K``       DCG of the hits / ideal DCG (``min(n, K)`` hits at the top).
* ``map@K``        average precision at the ranks of the hits, / ``min(n, K)``.
* ``mrr``          1 / (rank of the best-ranked held-out item), un-truncated.
* ``auc``          fraction of other items ranked below the target (mean over targets).
* ``coverage@K``   share of the catalog that appears in at least one top-K list.

With the standard leave-one-out protocol (``n = 1``), recall@K equals hr@K and
precision@K equals hr@K / K.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from .jagged import JaggedBatch, segment_ids


def ranks_of_targets(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """0-based position of each target in the full ranked list (ties count against it).

    ``scores``: ``[B, N]``; ``targets``: ``[B]`` or ``[B, n]``. Returns the same shape as ``targets``.
    """
    squeeze = targets.dim() == 1
    if squeeze:
        targets = targets[:, None]
    target_scores = scores.gather(1, targets)  # [B, n]
    ranks = torch.stack([(scores >= target_scores[:, j : j + 1]).sum(1) - 1 for j in range(targets.shape[1])], 1)
    return ranks[:, 0] if squeeze else ranks


def ranking_metrics(ranks: torch.Tensor, ks: Sequence[int], num_items: int) -> dict[str, torch.Tensor]:
    """Per-user metric values from ``[B, n]`` 0-based target ranks (sum them to aggregate)."""
    ranks = ranks.float()
    n = ranks.shape[1]
    out: dict[str, torch.Tensor] = {}
    sorted_ranks = ranks.sort(dim=1).values
    for k in ks:
        hit = (sorted_ranks < k).float()  # [B, n]
        num_hits = hit.sum(1)
        recall = num_hits / n
        precision = num_hits / k
        out[f"hr@{k}"] = (num_hits > 0).float()
        out[f"recall@{k}"] = recall
        out[f"precision@{k}"] = precision
        out[f"f1@{k}"] = torch.where(num_hits > 0, 2 * precision * recall / (precision + recall).clamp_min(1e-12), 0.0)
        dcg = (hit / torch.log2(sorted_ranks + 2)).sum(1)
        ideal = (1.0 / torch.log2(torch.arange(min(n, k), device=ranks.device) + 2.0)).sum()
        out[f"ndcg@{k}"] = dcg / ideal
        hit_index = torch.cumsum(hit, 1)  # the j-th hit (1-based) has hit_index j
        out[f"map@{k}"] = (hit * hit_index / (sorted_ranks + 1)).sum(1) / min(n, k)
    out["mrr"] = 1.0 / (sorted_ranks[:, 0] + 1)
    out["auc"] = (1.0 - ranks / max(num_items - 1, 1)).clamp(0, 1).mean(1)
    return out


@torch.no_grad()
def evaluate(
    model,
    batches: Iterable[JaggedBatch],
    ks: Sequence[int] = (1, 5, 10, 20),
    device: torch.device | str = "cpu",
    exclude_history: bool = False,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Average ranking metrics over all users (see module docstring)."""
    was_training = model.training
    model.eval()
    device = torch.device(device)
    sums: dict[str, float] = {}
    n_users = 0
    num_items = model.item_embeddings.shape[0] - 1
    top_items = {k: torch.zeros(num_items + 1, dtype=torch.bool, device=device) for k in ks}
    for batch in batches:
        batch = batch.to(device, non_blocking=True)
        id_offset = 0
        if hasattr(model, "scores_and_targets"):  # models with their own scoring path (e.g. RePlay's inference)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                scores, targets, id_offset = model.scores_and_targets(batch)
            scores = scores.float()
            rows, cols = model.history_ids(batch) if exclude_history else (None, None)
        else:
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                user = model.user_embeddings(batch)
            scores = model.score_all(user.float())
            targets = batch.targets
            if exclude_history:
                rows, cols = segment_ids(batch.offsets, batch.num_tokens), batch.values
        targets = targets if targets.dim() == 2 else targets[:, None]
        if exclude_history:
            target_scores = scores.gather(1, targets)
            scores[rows, cols] = -torch.inf
            scores.scatter_(1, targets, target_scores)  # never mask a held-out item
        ranks = ranks_of_targets(scores, targets)
        for name, val in ranking_metrics(ranks, ks, num_items).items():
            sums[name] = sums.get(name, 0.0) + val.sum().item()
        top = scores.topk(max(ks), dim=1).indices
        for k in ks:
            top_items[k][top[:, :k].reshape(-1) + id_offset] = True
        n_users += ranks.shape[0]
    model.train(was_training)
    result = {name: v / max(n_users, 1) for name, v in sums.items()}
    for k in ks:
        result[f"coverage@{k}"] = top_items[k][1:].float().mean().item()
    return result
