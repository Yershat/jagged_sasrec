"""Padding-free drop-in encoder for RePlay's SasRec.

:class:`JaggedSasRecTransformerLayer` has the same constructor, ``forward`` signature, submodules and
parameter names as ``replay.nn.sequential.SasRecTransformerLayer``. It plugs into RePlay's ``SasRecBody``
as ``encoder=...`` and works with RePlay's schema, embedder, aggregator, transforms, losses and trainer.
Inside, it packs the valid tokens of the left-padded ``[B, L, d]`` batch into a jagged ``[T, d]`` tensor
(``padding_mask`` gives the layout), runs the blocks with varlen causal attention on real tokens only,
and scatters the result back to ``[B, L, d]``.

The math is RePlay's: with the same weights, the hidden states on real tokens and the training loss
are identical (``tests/test_replay_layer.py``). Two details make the training loss match exactly:

* RePlay's ``NextTokenTransform`` also supervises the padding position right before the first item
  (its target is the first item). RePlay computes that position with an all-masked attention row,
  i.e. attention output 0, so here it is kept as a one-token segment whose attention output is zeroed
  (``sequence_shift=1``, like ``LengthBucketedQueryEncoder``).
* Other padding positions have no target; their output is 0 (RePlay leaves arbitrary values there).

Requires ``replay-rec`` (``pip install "replay-rec[torch]"``).
"""

from __future__ import annotations

import contextlib
from typing import Literal

import torch
import torch.nn.functional as F

from .attention import AttentionBackend, jagged_causal_attention


class NoAttentionMask(torch.nn.Module):
    """``attn_mask_builder`` for ``SasRecBody`` when the encoder is :class:`JaggedSasRecTransformerLayer`.

    RePlay's ``DefaultAttentionMask`` materialises a float ``[batch * heads, L, L]`` mask on every
    forward pass (5.2 GB at batch 128, L 3200). The jagged encoder takes causality from the sequence
    layout and padding from ``padding_mask``, so it never reads that mask; this builder returns ``None``.
    """

    def __init__(self, num_heads: int | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads

    def forward(self, feature_tensor, padding_mask):  # noqa: ARG002 - same signature as RePlay's builders
        return None


class JaggedSasRecTransformerLayer(torch.nn.Module):
    """RePlay's ``SasRecTransformerLayer`` on jagged tensors (same weights, no compute on padding).

    Usage, in place of RePlay's layer::

        body = SasRecBody(
            embedder=..., embedding_aggregator=..., attn_mask_builder=NoAttentionMask(),
            encoder=JaggedSasRecTransformerLayer(embedding_dim=64, num_heads=2, num_blocks=2, dropout=0.2),
            output_normalization=torch.nn.LayerNorm(64),
        )

    The ``attention_mask`` passed by ``SasRecBody`` is not used: attention is causal within each
    sequence, and padding is taken from ``padding_mask``, which is what RePlay's default
    ``DefaultAttentionMask`` encodes. Sequences must be contiguous in each row (RePlay left-pads).
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        num_blocks: int,
        dropout: float,
        activation: Literal["relu", "gelu"] = "gelu",
        hidden_dim: int | None = None,
        attention_backend: str = AttentionBackend.AUTO.value,
        sequence_shift: int = 1,
    ) -> None:
        """
        The first six arguments are RePlay's ``SasRecTransformerLayer`` arguments.

        :param attention_backend: jagged attention kernel (``auto`` picks the fastest one that passes the
            self-check on this GPU; see :func:`jagged_sasrec.attention.jagged_causal_attention`).
        :param sequence_shift: ``1`` (default) also computes the padding position right before each
            sequence, which RePlay's ``NextTokenTransform`` supervises with the first item; ``0`` skips it.
            Training only: inference scores the last position, so in ``eval()`` only real tokens are packed.
        """
        from replay.nn.ffn import PointWiseFeedForward

        super().__init__()
        if sequence_shift not in (0, 1):
            raise ValueError("sequence_shift must be 0 or 1")
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.attention_backend = attention_backend
        self.sequence_shift = sequence_shift
        # same submodules (and state_dict keys) as replay.nn.sequential.SasRecTransformerLayer
        self.attention_layers = torch.nn.ModuleList(
            [
                torch.nn.MultiheadAttention(
                    embed_dim=embedding_dim, num_heads=num_heads, dropout=dropout, batch_first=True
                )
                for _ in range(num_blocks)
            ]
        )
        self.attention_layernorms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(embedding_dim, eps=1e-8) for _ in range(num_blocks)]
        )
        self.forward_layers = torch.nn.ModuleList(
            [
                PointWiseFeedForward(
                    embedding_dim=embedding_dim, dropout=dropout, activation=activation, hidden_dim=hidden_dim
                )
                for _ in range(num_blocks)
            ]
        )
        self.forward_layernorms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(embedding_dim, eps=1e-8) for _ in range(num_blocks)]
        )

    @classmethod
    def from_replay(cls, layer: torch.nn.Module, **kwargs) -> JaggedSasRecTransformerLayer:
        """Build from a (trained) RePlay ``SasRecTransformerLayer``, copying its weights."""
        mha = layer.attention_layers[0]
        ffn = layer.forward_layers[0]
        act = "relu" if isinstance(ffn.activation, torch.nn.ReLU) else "gelu"
        new = cls(
            embedding_dim=mha.embed_dim,
            num_heads=mha.num_heads,
            num_blocks=layer.num_blocks,
            dropout=mha.dropout,
            activation=act,
            hidden_dim=ffn.conv1.out_channels,
            **kwargs,
        )
        new.load_state_dict(layer.state_dict())
        return new.to(next(layer.parameters()).device)

    def reset_parameters(self) -> None:  # same as RePlay
        for i in range(self.num_blocks):
            self.attention_layernorms[i].reset_parameters()
            self.forward_layernorms[i].reset_parameters()
            self.forward_layers[i].reset_parameters()
        for _, param in self.attention_layers.named_parameters():
            with contextlib.suppress(ValueError):
                torch.nn.init.xavier_normal_(param.data)

    # ------------------------------------------------------------------ packing

    def _pack(self, padding_mask: torch.Tensor):
        """Token positions to compute, jagged offsets and which tokens are the extra padding position."""
        b, length = padding_mask.shape
        lengths = padding_mask.sum(1)
        keep = padding_mask
        n_shift = torch.zeros_like(lengths)
        if self.sequence_shift and self.training:
            # left padding: the first real token (``length`` for an all-padding row, whose last position
            # still predicts the first item after NextTokenTransform)
            first = torch.where(lengths > 0, padding_mask.int().argmax(1), torch.full_like(lengths, length))
            has_shift = first > 0
            shift_pos = torch.zeros_like(padding_mask)
            shift_pos[torch.arange(b, device=padding_mask.device), (first - 1).clamp_min(0)] = has_shift
            keep = padding_mask | shift_pos
            n_shift = has_shift.long()
        flat = keep.flatten().nonzero().squeeze(1)  # [T'] positions in the flattened [B * L]
        is_extra = ~padding_mask.flatten()[flat]
        # each row = [extra padding token (0 or 1)] [its real tokens]: two segments, so real tokens
        # never attend to the padding token
        seg = torch.stack([n_shift, lengths.long()], 1).flatten()
        # drop empty segments (rows without a padding token, all-padding rows): some varlen kernels
        # mishandle zero-length entries in cu_seqlens, and they only cost empty program launches
        seg = seg[seg > 0]
        offsets = torch.cat([seg.new_zeros(1), seg.cumsum(0)])
        return flat, offsets, is_extra, length

    def forward(
        self,
        feature_tensors,  # noqa: ARG002 - RePlay's encoder interface
        input_embeddings: torch.Tensor,
        padding_mask: torch.BoolTensor,
        attention_mask: torch.Tensor | None = None,  # noqa: ARG002 - causal + padding_mask (see class doc)
    ) -> torch.Tensor:
        """
        :param input_embeddings: ``(batch_size, sequence_length, embedding_dim)``.
        :param padding_mask: ``(batch_size, sequence_length)``, ``True`` for real tokens.
        :returns: ``(batch_size, sequence_length, embedding_dim)``; 0 on padding positions that are not computed.
        """
        b, length, d = input_embeddings.shape
        flat, offsets, is_extra, max_seqlen = self._pack(padding_mask)
        x = input_embeddings.reshape(b * length, d)[flat]  # [T', d]
        zero_attn = is_extra[:, None, None]
        for i in range(self.num_blocks):
            mha = self.attention_layers[i]
            h, dh = mha.num_heads, d // mha.num_heads
            query = self.attention_layernorms[i](x)
            w, bias = mha.in_proj_weight, mha.in_proj_bias
            q = F.linear(query, w[:d], bias[:d]).view(-1, h, dh)
            k, v = F.linear(x, w[d:], bias[d:]).view(-1, 2, h, dh).unbind(1)
            p = mha.dropout if self.training else 0.0
            o = jagged_causal_attention(q, k, v, offsets, max_seqlen, p, self.attention_backend)
            o = o.masked_fill(zero_attn, 0.0)  # the extra padding token: all-masked row in RePlay -> 0
            x = query + mha.out_proj(o.reshape(-1, d))
            x = self.forward_layernorms[i](x)
            x = self.forward_layers[i](x.unsqueeze(0)).squeeze(0)  # RePlay's FFN adds the residual itself
        out = x.new_zeros(b * length, d)
        out[flat] = x
        return out.view(b, length, d)
