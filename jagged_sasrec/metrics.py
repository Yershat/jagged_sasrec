"""Full-catalog ranking evaluation (no sampled negatives)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from .jagged import JaggedBatch, segment_ids


def ranks_of_targets(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """0-based rank of each target among all items (ties count against the target)."""
    target_scores = scores.gather(1, targets[:, None])
    return (scores >= target_scores).sum(dim=1) - 1


@torch.no_grad()
def evaluate(
    model,
    batches: Iterable[JaggedBatch],
    ks: Sequence[int] = (1, 5, 10, 20),
    device: torch.device | str = "cpu",
    exclude_history: bool = False,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """HR@K, NDCG@K and MRR for leave-one-out targets, ranking against every item."""
    was_training = model.training
    model.eval()
    sums: dict[str, float] = {f"hr@{k}": 0.0 for k in ks} | {f"ndcg@{k}": 0.0 for k in ks} | {"mrr": 0.0}
    n = 0
    device = torch.device(device)
    for batch in batches:
        batch = batch.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            user = model.user_embeddings(batch)
        scores = model.score_all(user.float())
        if exclude_history:
            hist = scores.clone()
            hist[segment_ids(batch.offsets, batch.num_tokens), batch.values] = -torch.inf
            # never mask the target itself (it may also appear in the history)
            hist.scatter_(1, batch.targets[:, None], scores.gather(1, batch.targets[:, None]))
            scores = hist
        ranks = ranks_of_targets(scores, batch.targets).float()
        for k in ks:
            hit = ranks < k
            sums[f"hr@{k}"] += hit.sum().item()
            sums[f"ndcg@{k}"] += (hit / torch.log2(ranks + 2)).sum().item()
        sums["mrr"] += (1.0 / (ranks + 1)).sum().item()
        n += ranks.numel()
    model.train(was_training)
    return {k: v / max(n, 1) for k, v in sums.items()}
