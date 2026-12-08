"""Load a trained RePlay SasRec into the jagged model.

RePlay (https://github.com/sb-ai-lab/RePlay) ``replay.nn.sequential.SasRec`` and
``SasRec(SasRecConfig(arch="sasrec", ...))`` are the same network, so a model
trained with RePlay can be served (or fine-tuned) on jagged tensors without any
padding. Only item ids shift: RePlay uses ``0..N-1`` with padding ``N``; we use
``1..N`` with padding ``0``.

    from jagged_sasrec.replay_compat import from_replay
    jagged_model = from_replay(replay_model)          # identical outputs, no padding
"""

from __future__ import annotations

import torch

from .model import SasRec, SasRecConfig


def config_from_replay(replay_model, **overrides) -> SasRecConfig:
    """Infer a :class:`SasRecConfig` (``arch="sasrec"``) from a RePlay ``SasRec`` instance."""
    body = replay_model.body
    emb = _item_embedding(body)
    enc = body.encoder
    attn0 = enc.attention_layers[0]
    ffn0 = enc.forward_layers[0]
    d = emb.weight.shape[1]
    hidden = ffn0.conv1.weight.shape[0]
    if hidden % d != 0:
        raise ValueError(f"FFN hidden size {hidden} must be a multiple of d_model {d}")
    act = type(ffn0.activation).__name__.lower()
    cfg = dict(
        num_items=emb.weight.shape[0] - 1,
        max_seq_len=body.embedding_aggregator.pe.num_embeddings,
        d_model=d,
        num_heads=attn0.num_heads,
        num_layers=enc.num_blocks,
        ffn_mult=hidden // d,
        ffn_activation="relu" if "relu" in act else "gelu",
        dropout=float(attn0.dropout),
        arch="sasrec",
        similarity="dot",
        position_mode="right_aligned",
    )
    cfg.update(overrides)
    return SasRecConfig(**cfg)


def _item_embedding(body):
    embedders = body.embedder.feature_embedders
    name = next(iter(embedders)) if len(embedders) == 1 else "item_id"
    return embedders[name].emb


def state_dict_from_replay(replay_model) -> dict[str, torch.Tensor]:
    """Map RePlay SasRec parameters to :class:`SasRec` (``arch="sasrec"``) parameter names."""
    body = replay_model.body
    enc = body.encoder
    w = _item_embedding(body).weight.detach()  # [N + 1, d], row N = padding
    n = w.shape[0] - 1
    sd = {
        "item_emb.weight": torch.cat([torch.zeros_like(w[:1]), w[:n]], 0),
        "pos_emb.weight": body.embedding_aggregator.pe.weight.detach().clone(),
        "final_ln.weight": body.output_normalization.weight.detach().clone(),
        "final_ln.bias": body.output_normalization.bias.detach().clone(),
    }
    for i in range(enc.num_blocks):
        a, f = enc.attention_layers[i], enc.forward_layers[i]
        p = f"blocks.{i}."
        sd |= {
            p + "ln_attn.weight": enc.attention_layernorms[i].weight,
            p + "ln_attn.bias": enc.attention_layernorms[i].bias,
            p + "qkv.weight": a.in_proj_weight,
            p + "qkv.bias": a.in_proj_bias,
            p + "out.weight": a.out_proj.weight,
            p + "out.bias": a.out_proj.bias,
            p + "ln_ffn.weight": enc.forward_layernorms[i].weight,
            p + "ln_ffn.bias": enc.forward_layernorms[i].bias,
            p + "ffn.0.weight": f.conv1.weight.squeeze(-1),
            p + "ffn.0.bias": f.conv1.bias,
            p + "ffn.3.weight": f.conv2.weight.squeeze(-1),
            p + "ffn.3.bias": f.conv2.bias,
        }
    return {k: v.detach().clone() for k, v in sd.items()}


def from_replay(replay_model, **config_overrides) -> SasRec:
    """Build a jagged :class:`SasRec` with the weights of a RePlay ``SasRec``."""
    model = SasRec(config_from_replay(replay_model, **config_overrides))
    model.load_state_dict(state_dict_from_replay(replay_model))
    return model
