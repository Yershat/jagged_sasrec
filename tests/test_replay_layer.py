"""The padding-free encoder is a drop-in for RePlay's SasRecTransformerLayer (needs replay-rec)."""

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("replay.nn.sequential")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from jagged_sasrec.replay_layer import JaggedSasRecTransformerLayer  # noqa: E402

N, L = 30, 8
# short (left-padded), exactly full, and longer-than-window histories
SEQS = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11], [12], [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], [24, 25]]


def _replay_and_jagged(dropout=0.0, layers=2, heads=2):
    from replay_sasrec import ReplaySasRec

    torch.manual_seed(0)
    rp = ReplaySasRec(
        num_items=N, max_seq_len=L, d_model=16, num_heads=heads, num_layers=layers, dropout=dropout, loss="ce"
    )
    jg = ReplaySasRec(
        num_items=N, max_seq_len=L, d_model=16, num_heads=heads, num_layers=layers, dropout=dropout, loss="ce"
    )
    jg.load_state_dict(rp.state_dict())
    jg.model.body.encoder = JaggedSasRecTransformerLayer.from_replay(rp.model.body.encoder, attention_backend="padded")
    return rp, jg


def _batch():
    from replay_sasrec import ReplayCollate

    return ReplayCollate(N, L)([(u, s, [0]) for u, s in enumerate(SEQS)])


def test_same_parameters_as_replay_layer():
    rp, jg = _replay_and_jagged()
    a, b = rp.model.body.encoder.state_dict(), jg.model.body.encoder.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("train", [True, False])
def test_hidden_states_match_replay_on_real_tokens(train):
    rp, jg = _replay_and_jagged()
    batch = _batch()
    ids, mask = batch.item_id, batch.item_id_mask
    rp.train(train), jg.train(train)
    with torch.no_grad():
        theirs = rp.model.body({"item_id": ids}, mask)
        mine = jg.model.body({"item_id": ids}, mask)
    torch.testing.assert_close(mine[mask], theirs[mask], atol=1e-5, rtol=1e-5)


def test_training_loss_matches_replay_with_short_histories():
    """Includes RePlay's extra target (first item, predicted from the padding position before it)."""
    rp, jg = _replay_and_jagged()
    rp.train(), jg.train()
    batch = _batch()
    with torch.no_grad():
        torch.testing.assert_close(jg.training_loss(batch), rp.training_loss(batch), atol=1e-5, rtol=1e-5)


def test_gradients_match_replay():
    rp, jg = _replay_and_jagged()
    rp.train(), jg.train()
    batch = _batch()
    rp.training_loss(batch).backward()
    jg.training_loss(batch).backward()
    gr = dict(rp.named_parameters())
    for name, p in jg.named_parameters():
        torch.testing.assert_close(p.grad, gr[name].grad, atol=1e-5, rtol=1e-4, msg=name)


def test_inference_scores_match_replay():
    from replay_sasrec import ReplayCollate
    from torch.utils.data import DataLoader

    from jagged_sasrec import SequenceDataset, make_synthetic

    rp, jg = _replay_and_jagged()
    rp.eval(), jg.eval()
    seqs, n = make_synthetic(num_users=50, num_items=N - 1, seed=0)
    dl = DataLoader(SequenceDataset(seqs, "test", L), batch_size=16, collate_fn=ReplayCollate(N, L))
    with torch.no_grad():
        for b in dl:
            torch.testing.assert_close(jg.scores_and_targets(b)[0], rp.scores_and_targets(b)[0], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("encoder", ["bucketed", "jagged", "jagged_mask"])
def test_encoder_options_give_replay_loss_and_scores(encoder):
    """ReplaySasRec(encoder=...) for the benchmark: RePlay's own trim + bucketing, and the jagged encoder."""
    from replay_sasrec import ReplaySasRec

    kw = {"num_items": N, "max_seq_len": L, "d_model": 16, "num_heads": 2, "num_layers": 2, "dropout": 0.0}
    torch.manual_seed(0)
    rp = ReplaySasRec(**kw, loss="ce")
    other = ReplaySasRec(**kw, loss="ce", encoder=encoder, bucket_size=2, attention_backend="padded")
    prefix = "model.body.encoder.encoder." if encoder == "bucketed" else "model.body.encoder."
    other.load_state_dict({k.replace("model.body.encoder.", prefix): v for k, v in rp.state_dict().items()})
    batch = _batch()
    rp.train(), other.train()
    with torch.no_grad():
        torch.testing.assert_close(other.training_loss(batch), rp.training_loss(batch), atol=1e-5, rtol=1e-5)
    rp.eval(), other.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            other.scores_and_targets(batch)[0], rp.scores_and_targets(batch)[0], atol=1e-5, rtol=1e-5
        )
    assert other.computed_tokens(batch) < rp.computed_tokens(batch)


def test_jagged_option_builds_no_dense_mask():
    from replay_sasrec import ReplaySasRec

    from jagged_sasrec.replay_layer import NoAttentionMask

    m = ReplaySasRec(num_items=N, max_seq_len=L, d_model=16, num_heads=2, num_layers=1, encoder="jagged", loss="ce")
    assert isinstance(m.model.body.attn_mask_builder, NoAttentionMask)
    assert m.model.body.attn_mask_builder({}, torch.ones(2, L, dtype=torch.bool)) is None


def test_bucket_size_variant_names():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from kaggle_benchmark import _replay_variant

    assert _replay_variant("replay_opt_b128") == ("bucketed", 128)
    assert _replay_variant("replay_jagged") == ("jagged", None)
    assert _replay_variant("jagged") is None


def test_pack_has_no_empty_segments():
    layer = JaggedSasRecTransformerLayer(embedding_dim=8, num_heads=1, num_blocks=1, dropout=0.0).train()
    # full row (no padding token), short row, all-padding row
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
    flat, offsets, is_extra, _ = layer._pack(mask)
    lengths = offsets.diff()
    assert (lengths > 0).all()
    assert offsets[-1].item() == flat.numel()
    assert lengths.tolist() == [4, 1, 2, 1]
    assert is_extra.sum().item() == 2


def test_eval_packs_only_real_tokens():
    layer = JaggedSasRecTransformerLayer(embedding_dim=8, num_heads=1, num_blocks=1, dropout=0.0).eval()
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.bool)
    flat, offsets, is_extra, _ = layer._pack(mask)
    assert offsets.diff().tolist() == [4, 2] and not is_extra.any() and flat.numel() == 6
