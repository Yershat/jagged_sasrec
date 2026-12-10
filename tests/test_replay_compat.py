"""Our arch="sasrec" model is the same network as RePlay's SasRec (needs replay-rec)."""

import pytest
import torch

replay = pytest.importorskip("replay.nn.sequential")

from jagged_sasrec import collate_jagged  # noqa: E402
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


def test_replay_native_pipeline_matches_adapter_evaluation():
    """RePlay's own batches + transforms + forward_inference rank exactly like the jagged-batch adapter path."""
    import sys
    from pathlib import Path

    pytest.importorskip("replay")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from replay_sasrec import ReplayCollate, ReplaySasRec
    from torch.utils.data import DataLoader

    from jagged_sasrec import SequenceDataset, collate_jagged, make_synthetic
    from jagged_sasrec.metrics import evaluate

    seqs, n = make_synthetic(num_users=200, num_items=150, seed=0)
    torch.manual_seed(0)
    m = ReplaySasRec(num_items=n, max_seq_len=40, d_model=16, num_heads=1, num_layers=1, num_negatives=16).eval()

    class Adapter(torch.nn.Module):  # the jagged-batch path: user_embeddings + score_all
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        item_embeddings = property(lambda self: self.inner.item_embeddings)

        def user_embeddings(self, b):
            return self.inner.user_embeddings(b)

        def score_all(self, u):
            return self.inner.score_all(u)

    ds = SequenceDataset(seqs, "test", 40)
    for excl in (False, True):
        a = evaluate(
            Adapter(m), DataLoader(ds, batch_size=64, collate_fn=collate_jagged), ks=(10,), exclude_history=excl
        )
        b = evaluate(m, DataLoader(ds, batch_size=64, collate_fn=ReplayCollate(n, 40)), ks=(10,), exclude_history=excl)
        assert a == pytest.approx(b)
