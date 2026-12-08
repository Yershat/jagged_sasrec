"""SASRec (Kang & McAuley, 2018) re-implemented on jagged tensors.

Every module consumes and produces flat ``[T, d_model]`` activations plus the
batch ``offsets``. No padding tokens are ever embedded, projected, attended to
or fed through the FFN, so compute scales with the real number of
interactions in the batch rather than ``batch_size * max_len``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttentionBackend, jagged_causal_attention
from .jagged import JaggedBatch, last_indices, offsets_to_lengths, position_ids, segment_ids


@dataclass
class SasRecConfig:
    num_items: int  # item ids are 1..num_items, 0 is reserved for padding / "no item"
    max_seq_len: int = 200
    d_model: int = 64
    num_heads: int = 2
    num_layers: int = 2
    ffn_mult: int = 4
    ffn_activation: str = "gelu"  # "gelu" or "relu" (original SASRec / HSTU baseline)
    dropout: float = 0.2
    attn_dropout: float = 0.0
    attention_backend: str = AttentionBackend.AUTO.value
    similarity: str = "dot"  # "dot" or "cosine" (L2-normalised user / item vectors)
    # "right_aligned": the most recent item always gets position max_seq_len - 1, exactly like the
    # original left-padded SASRec (so jagged and padded models compute the same function).
    # "left_aligned": positions count from the oldest kept item (0, 1, 2, ...).
    position_mode: str = "right_aligned"

    def to_dict(self) -> dict:
        return asdict(self)


class JaggedMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, attn_dropout: float, backend: str):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_dropout = attn_dropout
        self.backend = backend
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, offsets: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        t = x.shape[0]
        q, k, v = self.qkv(x).view(t, 3, self.num_heads, self.head_dim).unbind(dim=1)
        o = jagged_causal_attention(
            q,
            k,
            v,
            offsets,
            max_seqlen,
            dropout_p=self.attn_dropout if self.training else 0.0,
            backend=self.backend,
        )
        return self.out(o.reshape(t, -1))


class SasRecBlock(nn.Module):
    """Pre-LayerNorm transformer block: x + MHA(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, cfg: SasRecConfig):
        super().__init__()
        self.ln_attn = nn.LayerNorm(cfg.d_model)
        self.attn = JaggedMultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.attn_dropout, cfg.attention_backend)
        self.ln_ffn = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_mult * cfg.d_model),
            nn.ReLU() if cfg.ffn_activation == "relu" else nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_mult * cfg.d_model, cfg.d_model),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, offsets: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln_attn(x), offsets, max_seqlen))
        x = x + self.drop(self.ffn(self.ln_ffn(x)))
        return x


class SasRec(nn.Module):
    """Jagged SASRec.

    ``forward(values, offsets, max_seqlen)`` returns one ``[T, d_model]`` user
    state per token; the state at token ``i`` is a causal summary of the
    sequence up to and including ``i`` and is used to predict token ``i + 1``.
    Scores are dot products with the (shared) item embedding table.
    """

    def __init__(self, cfg: SasRecConfig):
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(cfg.num_items + 1, cfg.d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(SasRecBlock(cfg) for _ in range(cfg.num_layers))
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.item_emb.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @property
    def item_embeddings(self) -> torch.Tensor:
        """``[num_items + 1, d_model]``; row 0 is the padding item."""
        return self.item_emb.weight

    def score_space(self, x: torch.Tensor) -> torch.Tensor:
        """Map user states or item embeddings into the space used for scoring."""
        return F.normalize(x, dim=-1) if self.cfg.similarity == "cosine" else x

    def score_all(self, user: torch.Tensor) -> torch.Tensor:
        """``[B, d]`` user states -> ``[B, num_items + 1]`` scores (column 0 = padding, set to -inf)."""
        scores = self.score_space(user) @ self.score_space(self.item_embeddings).T
        scores[:, 0] = -torch.inf
        return scores

    def jagged_positions(self, offsets: torch.Tensor, total: int) -> torch.Tensor:
        """Position-embedding index of every jagged token (see ``SasRecConfig.position_mode``)."""
        pos = position_ids(offsets, total)
        if self.cfg.position_mode == "left_aligned":
            return pos
        if self.cfg.position_mode != "right_aligned":
            raise ValueError(f"unknown position_mode {self.cfg.position_mode!r}")
        lengths = offsets_to_lengths(offsets)
        return pos + (self.cfg.max_seq_len - lengths)[segment_ids(offsets, total)]

    def forward(self, values: torch.Tensor, offsets: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        if max_seqlen > self.cfg.max_seq_len:
            raise ValueError(f"max_seqlen={max_seqlen} exceeds cfg.max_seq_len={self.cfg.max_seq_len}")
        pos = self.jagged_positions(offsets, values.numel())
        x = self.item_emb(values) * math.sqrt(self.cfg.d_model) + self.pos_emb(pos)
        x = self.emb_drop(x)
        for block in self.blocks:
            x = block(x, offsets, max_seqlen)
        return self.final_ln(x)

    def encode(self, batch: JaggedBatch) -> torch.Tensor:
        """All per-token user states for a :class:`JaggedBatch`. ``[T, d_model]``."""
        return self(batch.values, batch.offsets, batch.max_seqlen)

    def user_embeddings(self, batch: JaggedBatch) -> torch.Tensor:
        """State at the last token of every sequence. ``[B, d_model]``."""
        return self.encode(batch)[last_indices(batch.offsets)]

    @torch.no_grad()
    def recommend(self, batch: JaggedBatch, k: int = 10, exclude_history: bool = True) -> torch.Tensor:
        """Top-``k`` next items for every sequence. ``[B, k]`` item ids."""
        scores = self.score_all(self.user_embeddings(batch))
        if exclude_history:
            scores[segment_ids(batch.offsets, batch.num_tokens), batch.values] = -torch.inf
        return scores.topk(k, dim=-1).indices
