import pytest
import torch

from jagged_sasrec import SasRec, SasRecConfig, collate_jagged, next_item_loss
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
    assert model.blocks[0].qkv.weight.grad.abs().sum() > 0


def test_training_trains_the_inference_position():
    """With right-aligned positions the last input token sits at max_seq_len - 1 at inference;
    training on s[:-1] -> s[1:] must put a supervised token there too (it used to get no gradient)."""
    from jagged_sasrec import item_loss, split_next_token

    torch.manual_seed(0)
    model = SasRec(SasRecConfig(num_items=10, max_seq_len=8, d_model=16, num_heads=2, num_layers=1))
    batch = make_batch(SEQS)
    inputs, offsets, max_len, targets = split_next_token(batch.values, batch.offsets, batch.max_seqlen)
    h = model(inputs, offsets, max_len)
    item_loss(h, targets, model.item_embeddings, loss="full_softmax").backward()
    assert model.pos_emb.weight.grad[-1].abs().sum() > 0
