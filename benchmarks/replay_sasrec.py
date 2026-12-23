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

from dataclasses import dataclass

import torch
from torch import nn

from jagged_sasrec.jagged import offsets_to_lengths, segment_ids


@dataclass
class ReplayBatch:
    """A batch in RePlay's own layout, built on the CPU by the DataLoader like RePlay's data modules do:
    left-padded ``item_id`` ``[B, L]`` (RePlay ids ``0..N-1``, padding = ``N``) and its ``item_id_mask``.
    ``targets`` (our ids ``1..N``) and ``user_ids`` are only used by the evaluator."""

    item_id: torch.Tensor
    item_id_mask: torch.Tensor
    targets: torch.Tensor
    user_ids: torch.Tensor
    num_tokens: int

    @property
    def batch_size(self) -> int:
        return self.item_id.shape[0]

    def to(self, device, non_blocking: bool = False) -> ReplayBatch:
        return ReplayBatch(
            self.item_id.to(device, non_blocking=non_blocking),
            self.item_id_mask.to(device, non_blocking=non_blocking),
            self.targets.to(device, non_blocking=non_blocking),
            self.user_ids,
            self.num_tokens,
        )

    def pin_memory(self) -> ReplayBatch:
        return ReplayBatch(
            self.item_id.pin_memory(), self.item_id_mask.pin_memory(), self.targets.pin_memory(),
            self.user_ids, self.num_tokens,
        )  # fmt: skip


class ReplayCollate:
    """``SequenceDataset`` items -> :class:`ReplayBatch` padded to ``max_len`` (RePlay pads to the fixed length)."""

    def __init__(self, num_items: int, max_len: int):
        self.pad, self.max_len = num_items, max_len

    def __call__(self, items) -> ReplayBatch:
        ids = torch.full((len(items), self.max_len), self.pad, dtype=torch.long)
        for row, (_, seq, _) in enumerate(items):
            seq = seq[-self.max_len :]
            ids[row, self.max_len - len(seq) :] = torch.tensor(seq) - 1  # our ids 1..N -> RePlay ids 0..N-1
        return ReplayBatch(
            item_id=ids,
            item_id_mask=ids != self.pad,
            targets=torch.tensor([t for _, _, t in items], dtype=torch.long),
            user_ids=torch.tensor([u for u, _, _ in items], dtype=torch.long),
            num_tokens=sum(len(seq[-self.max_len :]) for _, seq, _ in items),
        )


try:
    from replay.data import FeatureHint, FeatureSource, FeatureType
    from replay.data.nn import TensorFeatureInfo, TensorFeatureSource, TensorSchema
    from replay.nn.agg import SumAggregator
    from replay.nn.embedding import SequenceEmbedding
    from replay.nn.loss import CE, CESampled
    from replay.nn.mask import DefaultAttentionMask
    from replay.nn.sequential import (
        LengthBucketedQueryEncoder,
        PositionAwareAggregator,
        SasRec,
        SasRecBody,
        SasRecTransformerLayer,
    )
    from replay.nn.transform import (
        AdaptiveTrimTransform,
        RenameTransform,
        TargetAwareAdaptiveTrimTransform,
        UniformNegativeSamplingTransform,
    )
    from replay.nn.transform.template import make_default_sasrec_transforms

    HAS_REPLAY = True
except Exception:  # noqa: BLE001 - optional dependency
    HAS_REPLAY = False


if HAS_REPLAY:

    class _AmpSafeSasRecLayer(SasRecTransformerLayer):
        """RePlay's layer, output cast back to the input dtype.

        ``LengthBucketedQueryEncoder`` (replay-rec 0.23) allocates its output with the dtype of the input
        embeddings (float32) and writes each bucket's output into it; under autocast the layer returns
        bf16/fp16 and the index-put fails ("Index put requires the source and destination dtypes match").
        Same parameters and state_dict keys as ``SasRecTransformerLayer``.
        """

        def forward(self, feature_tensors, input_embeddings, padding_mask, attention_mask):
            out = super().forward(feature_tensors, input_embeddings, padding_mask, attention_mask)
            return out.to(input_embeddings.dtype)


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
        encoder: str = "default",
        bucket_size: int = 32,
        attention_backend: str = "auto",
    ):
        """``encoder`` picks the query encoder inside RePlay's ``SasRecBody``:

        * ``"default"``: RePlay's ``SasRecTransformerLayer`` on the full ``[B, max_len]`` batch.
        * ``"bucketed"``: RePlay's own padding optimisations: ``TargetAwareAdaptiveTrimTransform`` (train) /
          ``AdaptiveTrimTransform`` (eval) crop the common left padding, and ``LengthBucketedQueryEncoder``
          runs groups of ``bucket_size`` similarly long rows.
        * ``"jagged"``: :class:`jagged_sasrec.JaggedSasRecTransformerLayer`, the padding-free drop-in encoder,
          with :class:`jagged_sasrec.replay_layer.NoAttentionMask` (no dense mask is built).
        * ``"jagged_mask"``: the same encoder, but ``SasRecBody`` still builds RePlay's dense mask (unused).
        * ``"pr"``: the encoder as proposed in the RePlay PR, imported from RePlay itself
          (``replay.nn.sequential.JaggedSasRecTransformerLayer`` + ``replay.nn.mask.NoAttentionMask``):
          PyTorch's public varlen / nested-tensor attention, no Triton. Needs that RePlay branch on the path.
        """
        if not HAS_REPLAY:
            raise ImportError('RePlay is not installed: pip install "replay-rec[torch]"')
        super().__init__()
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.pad = num_items  # RePlay: item ids 0..N-1, padding value = cardinality
        self.loss_kind = loss
        self.encoder_kind = encoder
        self.attention_backend = attention_backend
        self.dropout = dropout
        self.bucket_size = bucket_size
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
            attn_mask_builder=self._make_mask_builder(encoder, num_heads),
            encoder=self._make_encoder(
                encoder,
                bucket_size,
                attention_backend,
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
        # RePlay's own batch pipeline (replay.nn.transform.template.make_default_sasrec_transforms), run on the GPU
        transforms = make_default_sasrec_transforms(schema)
        if encoder == "bucketed":  # trim right after the masks are named, before the target mask is unsqueezed
            i = next(i for i, t in enumerate(transforms["train"]) if isinstance(t, RenameTransform)) + 1
            transforms["train"].insert(i, TargetAwareAdaptiveTrimTransform(["item_id", "positive_labels"]))
            i = next(i for i, t in enumerate(transforms["validate"]) if isinstance(t, RenameTransform)) + 1
            transforms["validate"].insert(i, AdaptiveTrimTransform("item_id"))
        self.train_transforms = nn.ModuleList(
            ([self.sampler] if self.sampler is not None else []) + transforms["train"]
        )
        self.eval_transforms = nn.ModuleList(transforms["validate"])

    @staticmethod
    def _make_mask_builder(kind: str, num_heads: int) -> nn.Module:
        if kind == "pr":
            from replay.nn.mask import NoAttentionMask as ReplayNoAttentionMask

            return ReplayNoAttentionMask()
        if kind == "jagged":  # the jagged encoder never reads RePlay's dense [B*H, L, L] mask: don't build it
            from jagged_sasrec.replay_layer import NoAttentionMask

            return NoAttentionMask(num_heads)
        return DefaultAttentionMask(reference_feature_name="item_id", num_heads=num_heads)

    @staticmethod
    def _make_encoder(kind: str, bucket_size: int, attention_backend: str, **layer_args) -> nn.Module:
        if kind == "default":
            return SasRecTransformerLayer(**layer_args)
        if kind == "bucketed":
            return LengthBucketedQueryEncoder(_AmpSafeSasRecLayer(**layer_args), bucket_size, sequence_shift=1)
        if kind == "pr":
            from replay.nn.sequential import JaggedSasRecTransformerLayer as ReplayJaggedLayer

            return ReplayJaggedLayer(**layer_args)  # attention_backend="auto" as in the PR
        if kind in ("jagged", "jagged_mask"):
            from jagged_sasrec.replay_layer import JaggedSasRecTransformerLayer

            return JaggedSasRecTransformerLayer(**layer_args, attention_backend=attention_backend)
        raise ValueError(f"unknown encoder {kind!r}")

    def computed_tokens(self, batch: ReplayBatch) -> int:
        """Positions the encoder runs on for this RePlay batch (incl. padding)."""
        mask = batch.item_id_mask
        if self.encoder_kind == "default":
            return mask.numel()
        lengths = mask.sum(1)
        # positions needed: the items plus the shifted target position before the first one
        needed = torch.clamp(lengths + 1, max=mask.shape[1])
        if self.encoder_kind.startswith("jagged") or self.encoder_kind == "pr":
            return int(needed.sum())
        # bucketed: batch-wide trim, then each bucket of similarly long rows is cropped to its longest row
        needed = needed.sort(descending=True).values
        return int(
            sum(int(needed[i]) * len(needed[i : i + self.bucket_size]) for i in range(0, len(needed), self.bucket_size))
        )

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
    @staticmethod
    def _run(transforms, batch: ReplayBatch) -> dict:
        out = {"item_id": batch.item_id, "item_id_mask": batch.item_id_mask}
        for t in transforms:
            out = t(out)
        return out

    def training_loss(self, batch) -> torch.Tensor:
        if isinstance(batch, ReplayBatch):  # RePlay's own pipeline: transforms + SasRec.forward_train
            kwargs = self._run(self.train_transforms, batch)
            if self.sampler is None:
                kwargs["negative_labels"] = None
            return self.model(**kwargs)["loss"]
        # jagged batch (used by the length sweep): pad on the GPU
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

    def scores_and_targets(self, batch: ReplayBatch):
        """RePlay's own inference: eval transforms + ``SasRec.forward_inference`` logits ``[B, N]`` over its ids.

        Returns ``(scores, targets, id_offset)`` with targets in the same id space (ours - 1)."""
        logits = self.model(**self._run(self.eval_transforms, batch))["logits"]
        return logits, batch.targets - 1, 1

    def history_ids(self, batch: ReplayBatch):
        """(row, column) of every history item in the score matrix, for --exclude-history."""
        rows, cols = batch.item_id_mask.nonzero(as_tuple=True)
        return rows, batch.item_id[rows, cols]

    def score_all(self, user: torch.Tensor) -> torch.Tensor:
        """``[B, num_items + 1]`` scores in our id space (column 0 = padding, -inf)."""
        logits = self.model.get_logits(user.to(self.model.body.embedder.get_item_weights(None).dtype))
        logits = logits[:, : self.num_items].float()
        return torch.cat([logits.new_full((logits.shape[0], 1), -torch.inf), logits], 1)
