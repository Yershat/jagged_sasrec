import pytest
import torch


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def random_offsets(lengths):
    lengths = torch.tensor(lengths)
    return torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)])
