"""Our arch="sasrec" model is the same network as RePlay's SasRec (needs replay-rec)."""

import pytest
import torch

replay = pytest.importorskip("replay.nn.sequential")

from jagged_sasrec import VanillaSasRec, collate_jagged  # noqa: E402
from jagged_sasrec.replay_compat import from_replay  # noqa: E402

SEQS = [[1, 2, 3, 4], [7], [5, 9, 9, 2, 1, 8, 3], [4, 4]]


def build_replay(num_items=12, max_len=16, d=32, heads=2, layers=2):
    from replay.data import FeatureHint, FeatureSource, FeatureType
    from replay.data.nn import TensorFeatureInfo, TensorFeatureSource, TensorSchema
    from replay.nn.agg import SumAggregator
    from replay.nn.embedding import SequenceEmbedding
    from replay.nn.loss import CE
    from replay.nn.mask import DefaultAttentionMask
    from replay.nn.sequential import PositionAwareAggregator, SasRec, SasRecBody, SasRecTransformerLayer

    schema = TensorSchema(
        [
            TensorFeatureInfo(
                "item_id",
                is_seq=True,
                feature_type=FeatureType.CATEGORICAL,
                embedding_dim=d,
                padding_value=num_items,
                cardinality=num_items,
                feature_hint=FeatureHint.ITEM_ID,
                feature_sources=[TensorFeatureSource(FeatureSource.INTERACTIONS, "item_id")],
            )
        ]
    )
    body = SasRecBody(
        embedder=SequenceEmbedding(schema=schema),
        embedding_aggregator=PositionAwareAggregator(SumAggregator(embedding_dim=d), max_len, 0.2),
        attn_mask_builder=DefaultAttentionMask(reference_feature_name="item_id", num_heads=heads),
        encoder=SasRecTransformerLayer(d, heads, layers, 0.2, activation="relu", hidden_dim=d),
        output_normalization=torch.nn.LayerNorm(d),
    )
    return SasRec(body=body, loss=CE(ignore_index=num_items)).eval()


def replay_last_hidden(model, seqs, num_items, max_len):
    ids = torch.full((len(seqs), max_len), num_items)
    for b, s in enumerate(seqs):
        ids[b, max_len - len(s) :] = torch.tensor(s) - 1
    hidden = model.body({"item_id": ids}, ids != num_items)
    return hidden, ids


def test_jagged_model_reproduces_replay_outputs():
    torch.manual_seed(0)
    rp = build_replay()
    ours = from_replay(rp).eval()
    batch = collate_jagged([(i, s, [0]) for i, s in enumerate(SEQS)])
    with torch.no_grad():
        hidden, _ = replay_last_hidden(rp, SEQS, 12, 16)
        h = ours.encode(batch)
        for b, s in enumerate(SEQS):
            o0, o1 = batch.offsets[b].item(), batch.offsets[b + 1].item()
            torch.testing.assert_close(h[o0:o1], hidden[b, 16 - len(s) :], atol=1e-5, rtol=1e-5)
        # identical full-catalog scores (ours has an extra padding column 0)
        theirs = rp.get_logits(hidden[:, -1])[:, :12]
        mine = ours.score_all(ours.user_embeddings(batch))[:, 1:]
        torch.testing.assert_close(mine, theirs, atol=1e-4, rtol=1e-4)


def test_vanilla_sasrec_arch_matches_jagged():
    torch.manual_seed(0)
    ours = from_replay(build_replay()).eval()
    van = VanillaSasRec(ours.cfg).eval()
    van.load_state_dict(ours.state_dict())
    batch = collate_jagged([(i, s, [0]) for i, s in enumerate(SEQS)])
    with torch.no_grad():
        torch.testing.assert_close(ours.encode(batch), van.encode(batch), atol=1e-5, rtol=1e-5)
