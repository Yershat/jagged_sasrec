import torch

from jagged_sasrec.jagged import (
    jagged_to_padded,
    last_indices,
    lengths_to_offsets,
    next_token_targets,
    offsets_to_lengths,
    padded_to_jagged,
    position_ids,
    segment_ids,
    split_next_token,
)


def test_offsets_roundtrip():
    lengths = torch.tensor([3, 1, 4, 2])
    offsets = lengths_to_offsets(lengths)
    assert offsets.tolist() == [0, 3, 4, 8, 10]
    assert offsets_to_lengths(offsets).tolist() == lengths.tolist()


def test_segment_and_position_ids():
    offsets = torch.tensor([0, 3, 4, 6])
    assert segment_ids(offsets).tolist() == [0, 0, 0, 1, 2, 2]
    assert position_ids(offsets).tolist() == [0, 1, 2, 0, 0, 1]
    assert last_indices(offsets).tolist() == [2, 3, 5]


def test_padded_roundtrip_with_feature_dims():
    offsets = torch.tensor([0, 2, 7, 8])
    values = torch.randn(8, 3, 4)
    padded = jagged_to_padded(values, offsets, max_len=5)
    assert padded.shape == (3, 5, 3, 4)
    assert torch.equal(padded[0, :2], values[:2])
    assert torch.all(padded[0, 2:] == 0)
    assert torch.equal(padded[1], values[2:7])
    assert torch.equal(padded_to_jagged(padded, offsets), values)


def test_jagged_to_padded_truncates():
    offsets = torch.tensor([0, 4])
    values = torch.arange(1, 5)
    assert jagged_to_padded(values, offsets, 2).tolist() == [[1, 2]]


def test_next_token_targets_do_not_cross_sequences():
    values = torch.tensor([10, 11, 12, 20, 30, 31])
    offsets = torch.tensor([0, 3, 4, 6])
    targets, valid = next_token_targets(values, offsets)
    assert valid.tolist() == [True, True, False, False, True, False]
    assert targets[valid].tolist() == [11, 12, 31]


def test_split_next_token_drops_last_token_of_each_sequence():
    values = torch.tensor([10, 11, 12, 20, 30, 31])
    offsets = torch.tensor([0, 3, 4, 6])
    inputs, input_offsets, input_max, targets = split_next_token(values, offsets, 3)
    assert inputs.tolist() == [10, 11, 30]
    assert input_offsets.tolist() == [0, 2, 2, 3]
    assert input_max == 2
    assert targets.tolist() == [11, 12, 31]
