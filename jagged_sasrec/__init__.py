"""SASRec on HSTU-style jagged tensors with varlen Flash Attention."""

from .attention import (
    HAS_FLASH_ATTN,
    AttentionBackend,
    check_backend,
    effective_backend,
    flash_attn_supported,
    jagged_causal_attention,
    resolve_backend,
    self_check,
)
from .data import (
    SequenceDataset,
    TokenBudgetBatchSampler,
    collate_jagged,
    load_csv,
    load_movielens_1m,
    load_movielens_20m,
    make_synthetic,
)
from .jagged import (
    JaggedBatch,
    jagged_to_padded,
    lengths_to_offsets,
    next_token_targets,
    offsets_to_lengths,
    padded_to_jagged,
    position_ids,
    segment_ids,
    split_next_token,
)
from .losses import item_loss, next_item_loss
from .metrics import evaluate, ranking_metrics, ranks_of_targets
from .model import SasRec, SasRecConfig

__version__ = "0.1.0"

__all__ = [
    "HAS_FLASH_ATTN",
    "AttentionBackend",
    "check_backend",
    "self_check",
    "JaggedBatch",
    "SasRec",
    "SasRecConfig",
    "SequenceDataset",
    "TokenBudgetBatchSampler",
    "collate_jagged",
    "effective_backend",
    "evaluate",
    "flash_attn_supported",
    "ranking_metrics",
    "ranks_of_targets",
    "jagged_causal_attention",
    "jagged_to_padded",
    "lengths_to_offsets",
    "load_csv",
    "load_movielens_1m",
    "load_movielens_20m",
    "make_synthetic",
    "item_loss",
    "next_item_loss",
    "next_token_targets",
    "offsets_to_lengths",
    "padded_to_jagged",
    "position_ids",
    "resolve_backend",
    "segment_ids",
    "split_next_token",
]
