"""RePlay's SasRec as a benchmark competitor.

Wraps the **unmodified** SasRec model and loss from RePlay
(https://github.com/sb-ai-lab/RePlay, ``pip install "replay-rec[torch]"``,
``replay.nn.sequential.SasRec``) so the Kaggle benchmark can train and
evaluate it with exactly the same data, splits, optimizer, epochs and
full-catalog metrics as our models.

What comes from RePlay (as shipped):
  * the model: ``SasRecBody`` = ``SequenceEmbedding`` + ``PositionAwareAggregator``
    + ``DefaultAttentionMask`` + ``SasRecTransformerLayer`` (``torch.nn.MultiheadAttention``,
    Conv1d point-wise FFN) + ``LayerNorm``, with a tied embedding head;
  * the loss: ``CESampled`` (sampled softmax, dot-product logits) with negatives from
    ``UniformNegativeSamplingTransform`` shared across the batch, or full ``CE``;
  * RePlay's batch layout: left-padded ``[B, max_len]`` sequences, padding id = cardinality,
    next-token labels, as produced by ``make_default_sasrec_transforms``.

What comes from our harness: batching from the same leave-one-out split, the
optimizer (Adam, lr 1e-3, betas 0.9/0.98, RePlay's own defaults), AMP, timing
and evaluation. We call the model directly instead of through Lightning so
that both sides are timed identically.
"""

from __future__ import annotations

import torch
from torch import nn

from jagged_sasrec.jagged import offsets_to_lengths, segment_ids

try:
    from replay.data import FeatureHint, FeatureSource, FeatureType
    from replay.data.nn import TensorFeatureInfo, TensorFeatureSource, TensorSchema
    from replay.nn.agg import SumAggregator
    from replay.nn.embedding import SequenceEmbedding
    from replay.nn.loss import CE, CESampled
    from replay.nn.mask import DefaultAttentionMask
    from replay.nn.sequential import PositionAwareAggregator, SasRec, SasRecBody, SasRecTransformerLayer
    from replay.nn.transform import UniformNegativeSamplingTransform

    HAS_REPLAY = True
except Exception:  # noqa: BLE001 - optional dependency
    HAS_REPLAY = False


class ReplaySasRec(nn.Module):
    """Adapter exposing RePlay's SasRec through the benchmark's model interface."""

    is_replay = True

    def __init__(
        self,
        num_items: int,
        max_seq_len: int = 200,
        d_model: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        ffn_hidden: int | None = None,
        dropout: float = 0.2,
        activation: str = "relu",
        loss: str = "ce_sampled",
        num_negatives: int = 128,
    ):
        if not HAS_REPLAY:
            raise ImportError('RePlay is not installed: pip install "replay-rec[torch]"')
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.pad = num_items  # RePlay: item ids 0..N-1, padding value = cardinality
        self.loss_kind = loss
        schema = TensorSchema(
            [
                TensorFeatureInfo(
                    "item_id",
                    is_seq=True,
                    feature_type=FeatureType.CATEGORICAL,
                    embedding_dim=d_model,
                    padding_value=num_items,
                    cardinality=num_items,
                    feature_hint=FeatureHint.ITEM_ID,
                    feature_sources=[TensorFeatureSource(FeatureSource.INTERACTIONS, "item_id")],
                )
            ]
        )
        body = SasRecBody(
            embedder=SequenceEmbedding(schema=schema),
            embedding_aggregator=PositionAwareAggregator(
                embedding_aggregator=SumAggregator(embedding_dim=d_model),
                max_sequence_length=max_seq_len,
                dropout=dropout,
            ),
            attn_mask_builder=DefaultAttentionMask(reference_feature_name="item_id", num_heads=num_heads),
            encoder=SasRecTransformerLayer(
                embedding_dim=d_model,
                num_heads=num_heads,
                num_blocks=num_layers,
                dropout=dropout,
                activation=activation,
                hidden_dim=ffn_hidden,
            ),
            output_normalization=nn.LayerNorm(d_model),
        )
        if loss == "ce_sampled":
            loss_module = CESampled(ignore_index=num_items)
            self.sampler = UniformNegativeSamplingTransform(cardinality=num_items, num_negative_samples=num_negatives)
        elif loss == "ce":
            loss_module = CE(ignore_index=num_items)
            self.sampler = None
        else:
            raise ValueError(loss)
        self.model = SasRec(body=body, loss=loss_module)

    # ------------------------------------------------------------------ layout
    def padded_length(self, max_seqlen: int) -> int:  # noqa: ARG002 - RePlay pads to max_len
        return self.max_seq_len

    def _left_pad(self, values: torch.Tensor, offsets: torch.Tensor):
        batch = offsets.numel() - 1
        length = self.max_seq_len
        lengths = offsets_to_lengths(offsets)
        seg = segment_ids(offsets, values.numel())
        pos = torch.arange(values.numel(), device=values.device) - offsets[:-1][seg]
        slot = length - lengths[seg] + pos
        ids = values.new_full((batch, length), self.pad)
        ids[seg, slot] = values - 1  # our ids 1..N -> RePlay ids 0..N-1
        padding_mask = ids != self.pad
        return ids, padding_mask

    # ------------------------------------------------------------------ training
    def training_loss(self, batch) -> torch.Tensor:
        ids, padding_mask = self._left_pad(batch.values, batch.offsets)
        positives = torch.full_like(ids, self.pad)
        positives[:, :-1] = ids[:, 1:]
        target_mask = torch.zeros_like(padding_mask)
        target_mask[:, :-1] = padding_mask[:, :-1] & padding_mask[:, 1:]
        positives = positives.masked_fill(~target_mask, self.pad)
        kwargs = {
            "feature_tensors": {"item_id": ids},
            "padding_mask": padding_mask,
            "positive_labels": positives.unsqueeze(-1),
            "target_padding_mask": target_mask.unsqueeze(-1),
        }
        if self.sampler is not None:
            kwargs["negative_labels"] = self.sampler({"item_id": ids})["negative_labels"].to(ids.device)
        else:
            kwargs["negative_labels"] = None
        return self.model(**kwargs)["loss"]

    # ------------------------------------------------------------------ evaluation interface
    @property
    def item_embeddings(self) -> torch.Tensor:
        """Only its shape is used by the evaluator: ``[num_items + 1, d]``."""
        w = self.model.body.embedder.get_item_weights(None)
        return torch.cat([w.new_zeros(1, w.shape[-1]), w[: self.num_items]], 0)

    def user_embeddings(self, batch) -> torch.Tensor:
        ids, padding_mask = self._left_pad(batch.values, batch.offsets)
        hidden = self.model.body({"item_id": ids}, padding_mask)
        return hidden[:, -1, :]

    def score_all(self, user: torch.Tensor) -> torch.Tensor:
        """``[B, num_items + 1]`` scores in our id space (column 0 = padding, -inf)."""
        logits = self.model.get_logits(user.to(self.model.body.embedder.get_item_weights(None).dtype))
        logits = logits[:, : self.num_items].float()
        return torch.cat([logits.new_full((logits.shape[0], 1), -torch.inf), logits], 1)
