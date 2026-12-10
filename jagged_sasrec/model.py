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


# Гиперпараметры модели SASRec.
@dataclass
class SasRecConfig:
    num_items: int  # item ids are 1..num_items, 0 is reserved for padding / "no item"
    max_seq_len: int = 200
    d_model: int = 64
    num_heads: int = 2
    num_layers: int = 2
    ffn_mult: int = 4
    ffn_activation: str = "gelu"  # "gelu" or "relu" (original SASRec / HSTU baseline)
    dropout: float = 0.2  # также dropout на вероятностях внимания, как в RePlay
    attention_backend: str = AttentionBackend.AUTO.value
    similarity: str = "dot"  # "dot" or "cosine" (L2-normalised user / item vectors)
    # right_aligned: последние элементы последовательности получают наибольшие индексы позиций
    position_mode: str = "right_aligned"

    def to_dict(self) -> dict:
        return asdict(self)


class OriginalSasRecBlock(nn.Module):
    """The original SASRec block (Kang & McAuley code, RePlay's ``SasRecTransformerLayer``).

    Shape-agnostic: ``attend(q, k, v, dropout_p)`` takes ``[..., H, Dh]`` projections and
    does the (jagged or padded) causal attention, so the same block serves both models.
    """

    def __init__(self, cfg: SasRecConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.ffn_mult * cfg.d_model
        if d % cfg.num_heads != 0:
            raise ValueError(f"d_model={d} must be divisible by num_heads={cfg.num_heads}")
        self.num_heads = cfg.num_heads
        self.head_dim = d // cfg.num_heads
        self.attn_dropout = cfg.dropout  
        self.ln_attn = nn.LayerNorm(d, eps=1e-8)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)  
        self.ln_ffn = nn.LayerNorm(d, eps=1e-8)
        self.ffn = nn.Sequential(
            nn.Linear(d, h),
            nn.ReLU() if cfg.ffn_activation == "relu" else nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, d),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor, attend) -> torch.Tensor:
        d = x.shape[-1]
        lead = x.shape[:-1]
        query = self.ln_attn(x)
        w, b = self.qkv.weight, self.qkv.bias
        q = F.linear(query, w[:d], b[:d]).view(*lead, self.num_heads, self.head_dim)
        k, v = F.linear(x, w[d:], b[d:]).view(*lead, 2, self.num_heads, self.head_dim).unbind(-3)
        o = attend(q, k, v, self.attn_dropout if self.training else 0.0)
        x = query + self.out(o.reshape(*lead, d))
        x = self.ln_ffn(x)
        return x + self.ffn(x)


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
        self.blocks = nn.ModuleList(OriginalSasRecBlock(cfg) for _ in range(cfg.num_layers))
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """RePlay / original SASRec initialisation."""
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
            elif ".qkv." in name or ".out." in name:
                nn.init.zeros_(p)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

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

        def attend(q, k, v, p):
            return jagged_causal_attention(q, k, v, offsets, max_seqlen, p, self.cfg.attention_backend)

        for block in self.blocks:
            x = block(x, attend)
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
