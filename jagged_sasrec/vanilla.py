"""Vanilla (padded) SASRec baseline.

Same architecture, parameters and outputs as :class:`~jagged_sasrec.model.SasRec`,
but executed the classic way: every batch is **left-padded** to a dense
``[B, L]`` tensor (``L = max_seq_len`` like the original SASRec code, or the
longest sequence in the batch with ``pad_to="batch"``), and attention uses a
dense causal + key-padding mask. Padding tokens are embedded, projected,
attended to and pushed through the FFN, then masked out.

The public interface is identical to the jagged model (it takes ``values,
offsets, max_seqlen`` and returns per-token states ``[T, d]``), so training,
losses and evaluation are shared and benchmarks compare like for like. The
only difference is how the transformer executes.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .jagged import offsets_to_lengths, segment_ids
from .model import OriginalSasRecBlock, SasRec, SasRecConfig


class PaddedMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, attn_dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_dropout = attn_dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, length, d = x.shape
        q, k, v = self.qkv(x).view(b, length, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.attn_dropout if self.training else 0.0
        )  # [B, H, L, Dh]
        return self.out(o.transpose(1, 2).reshape(b, length, d))


class PaddedSasRecBlock(nn.Module):
    def __init__(self, cfg: SasRecConfig):
        super().__init__()
        self.ln_attn = nn.LayerNorm(cfg.d_model)
        self.attn = PaddedMultiHeadAttention(cfg.d_model, cfg.num_heads, cfg.attn_dropout)
        self.ln_ffn = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_mult * cfg.d_model),
            nn.ReLU() if cfg.ffn_activation == "relu" else nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_mult * cfg.d_model, cfg.d_model),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln_attn(x), mask))
        x = x + self.drop(self.ffn(self.ln_ffn(x)))
        return x


class VanillaSasRec(SasRec):
    """Classic padded SASRec. ``pad_to`` is ``"max_len"`` (original) or ``"batch"``."""

    def __init__(self, cfg: SasRecConfig, pad_to: str = "max_len"):
        if pad_to not in ("max_len", "batch"):
            raise ValueError(pad_to)
        super().__init__(cfg)
        self.pad_to = pad_to
        block_cls = OriginalSasRecBlock if cfg.arch == "sasrec" else PaddedSasRecBlock
        self.blocks = nn.ModuleList(block_cls(cfg) for _ in range(cfg.num_layers))
        self.reset_parameters()

    def padded_length(self, max_seqlen: int) -> int:
        return self.cfg.max_seq_len if self.pad_to == "max_len" else max_seqlen

    def forward(self, values: torch.Tensor, offsets: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        if max_seqlen > self.cfg.max_seq_len:
            raise ValueError(f"max_seqlen={max_seqlen} exceeds cfg.max_seq_len={self.cfg.max_seq_len}")
        length = self.padded_length(max_seqlen)
        batch = offsets.numel() - 1
        total = values.numel()
        lengths = offsets_to_lengths(offsets)
        seg = segment_ids(offsets, total)
        pos_in_seq = torch.arange(total, device=values.device) - offsets[:-1][seg]
        slot = length - lengths[seg] + pos_in_seq  # left padding: last item always in slot L-1

        ids = values.new_zeros(batch, length)
        ids[seg, slot] = values
        idx = torch.arange(length, device=values.device)
        valid = idx[None, :] >= (length - lengths)[:, None]  # [B, L]

        if self.cfg.position_mode == "right_aligned":  # original SASRec: last item at max_seq_len - 1
            pos = (idx + (self.cfg.max_seq_len - length))[None].expand(batch, -1)
        else:
            pos = (idx[None, :] - (length - lengths)[:, None]).clamp_min(0)
        x = self.item_emb(ids) * math.sqrt(self.cfg.d_model) + self.pos_emb(pos)
        x = self.emb_drop(x) * valid[..., None]
        causal = idx[None, :] <= idx[:, None]
        eye = torch.eye(length, dtype=torch.bool, device=values.device)
        # padded query rows may attend to themselves so softmax never sees an all-masked row
        mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]  # [B, 1, L, L]
        if self.cfg.arch == "sasrec":

            def attend(q, k, v, p):  # [B, L, H, Dh] -> SDPA on [B, H, L, Dh]
                o = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, dropout_p=p
                )
                return o.transpose(1, 2)

            for block in self.blocks:
                x = block(x, attend) * valid[..., None]
        else:
            for block in self.blocks:
                x = block(x, mask) * valid[..., None]
        x = self.final_ln(x)
        return x[seg, slot]
