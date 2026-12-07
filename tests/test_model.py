import pytest
import torch

from jagged_sasrec import SasRec, SasRecConfig, VanillaSasRec, collate_jagged, next_item_loss
from jagged_sasrec.jagged import jagged_to_padded


def make_batch(seqs):
    return collate_jagged([(i, s, 0) for i, s in enumerate(seqs)])


SEQS = [[1, 2, 3, 4], [7], [5, 9, 9, 2, 1, 8, 3], [4, 4]]


@pytest.fixture
def model():
    return SasRec(SasRecConfig(num_items=10, max_seq_len=16, d_model=32, num_heads=2, num_layers=2)).eval()


def test_shapes(model):
    batch = make_batch(SEQS)
    h = model.encode(batch)
    assert h.shape == (sum(map(len, SEQS)), 32)
    assert model.user_embeddings(batch).shape == (4, 32)
    assert model.recommend(batch, k=3).shape == (4, 3)


def test_batch_composition_does_not_change_outputs(model):
    """A sequence's states are identical whether it is alone or packed with others."""
    batch = make_batch(SEQS)
    h = model.encode(batch)
    for b, seq in enumerate(SEQS):
        alone = model.encode(make_batch([seq]))
        s, e = batch.offsets[b].item(), batch.offsets[b + 1].item()
        torch.testing.assert_close(h[s:e], alone, atol=1e-5, rtol=1e-5)


def test_causality(model):
    """Changing a future item never changes earlier states."""
    a = model.encode(make_batch([[5, 9, 9, 2, 1, 8, 3]]))
    b = model.encode(make_batch([[5, 9, 9, 2, 7, 7, 7]]))
    torch.testing.assert_close(a[:4], b[:4])
    assert not torch.allclose(a[4:], b[4:])


def test_matches_left_aligned_padded_sasrec(model):
    """Jagged output equals a classic padded run where every sequence is padded to max_len."""
    batch = make_batch(SEQS)
    h = model.encode(batch)
    padded = jagged_to_padded(h, batch.offsets, batch.max_seqlen)
    for b, seq in enumerate(SEQS):
        torch.testing.assert_close(padded[b, : len(seq)], model.encode(make_batch([seq])), atol=1e-5, rtol=1e-5)


def test_recommend_excludes_history(model):
    batch = make_batch([[1, 2, 3]])
    top = model.recommend(batch, k=7, exclude_history=True)
    assert not set(top[0].tolist()) & {0, 1, 2, 3}


def test_too_long_sequence_raises(model):
    with pytest.raises(ValueError):
        model.encode(make_batch([list(range(1, 11)) * 2]))


@pytest.mark.parametrize("loss", ["bce", "sampled_softmax", "full_softmax"])
@pytest.mark.parametrize("similarity", ["dot", "cosine"])
def test_losses_backprop(loss, similarity):
    model = SasRec(
        SasRecConfig(num_items=10, max_seq_len=16, d_model=16, num_heads=2, num_layers=1, similarity=similarity)
    )
    batch = make_batch(SEQS)
    h = model.encode(batch)
    out = next_item_loss(
        model.score_space(h),
        batch.values,
        batch.offsets,
        model.score_space(model.item_embeddings),
        loss=loss,
        num_negatives=8,
    )
    assert out.ndim == 0 and torch.isfinite(out)
    out.backward()
    assert model.item_emb.weight.grad is not None
    assert model.blocks[0].attn.qkv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("pad_to", ["max_len", "batch"])
def test_vanilla_matches_single_sequence_runs_and_is_causal(pad_to):
    cfg = SasRecConfig(num_items=10, max_seq_len=16, d_model=32, num_heads=2, num_layers=2)
    model = VanillaSasRec(cfg, pad_to=pad_to).eval()
    batch = make_batch(SEQS)
    h = model.encode(batch)
    assert h.shape == (sum(map(len, SEQS)), 32) and torch.isfinite(h).all()
    if pad_to == "max_len":  # positions depend only on the sequence itself
        for b, seq in enumerate(SEQS):
            s, e = batch.offsets[b].item(), batch.offsets[b + 1].item()
            torch.testing.assert_close(h[s:e], model.encode(make_batch([seq])), atol=1e-5, rtol=1e-5)
    a = model.encode(make_batch([[5, 9, 9, 2, 1, 8, 3]]))
    c = model.encode(make_batch([[5, 9, 9, 2, 7, 7, 7]]))
    torch.testing.assert_close(a[:4], c[:4], atol=1e-5, rtol=1e-5)


def test_vanilla_has_same_parameter_count():
    cfg = SasRecConfig(num_items=10, max_seq_len=16, d_model=32, num_heads=2, num_layers=2)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(VanillaSasRec(cfg)) == n(SasRec(cfg))


@pytest.mark.parametrize("position_mode", ["right_aligned", "left_aligned"])
@pytest.mark.parametrize("pad_to", ["max_len", "batch"])
def test_jagged_equals_vanilla_padded(position_mode, pad_to):
    """Same weights -> jagged and classic padded SASRec produce the same outputs."""
    cfg = SasRecConfig(num_items=10, max_seq_len=16, d_model=32, num_heads=2, num_layers=2, position_mode=position_mode)
    jagged = SasRec(cfg).eval()
    vanilla = VanillaSasRec(cfg, pad_to=pad_to).eval()
    vanilla.load_state_dict(jagged.state_dict())
    batch = make_batch(SEQS)
    torch.testing.assert_close(jagged.encode(batch), vanilla.encode(batch), atol=1e-5, rtol=1e-5)
