import torch

from jagged_sasrec.data import SequenceDataset, TokenBudgetBatchSampler, collate_jagged, load_csv, make_synthetic
from jagged_sasrec.metrics import ranks_of_targets


def test_leave_one_out_split():
    seqs = [[1, 2, 3, 4, 5], [6, 7, 8]]
    tr = SequenceDataset(seqs, "train", 10)
    va = SequenceDataset(seqs, "valid", 10)
    te = SequenceDataset(seqs, "test", 10)
    assert [x[1] for x in tr.items] == [[1, 2, 3]]  # [6] alone has nothing to supervise
    assert va.items == [(0, [1, 2, 3], 4), (1, [6], 7)]
    assert te.items == [(0, [1, 2, 3, 4], 5), (1, [6, 7], 8)]


def test_truncation_keeps_most_recent():
    te = SequenceDataset([list(range(1, 11))], "test", 3)
    assert te.items[0][1] == [7, 8, 9]


def test_collate_is_jagged():
    b = collate_jagged([(0, [1, 2, 3], 4), (1, [5], 6)])
    assert b.values.tolist() == [1, 2, 3, 5]
    assert b.offsets.tolist() == [0, 3, 4]
    assert b.max_seqlen == 3 and b.targets.tolist() == [4, 6]


def test_token_budget_sampler():
    lengths = [5, 3, 8, 1, 7, 2]
    s = TokenBudgetBatchSampler(lengths, max_tokens=10, seed=1)
    batches = list(s)
    assert sorted(i for b in batches for i in b) == list(range(6))
    assert all(sum(lengths[i] for i in b) <= 10 for b in batches)


def test_load_csv(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("user_id,item_id,timestamp\nu1,a,3\nu1,b,1\nu1,c,2\nu2,a,1\n")
    seqs, n = load_csv(p, min_seq_len=2)
    assert n == 3 and seqs == [[1, 2, 3]]  # sorted by time: b, c, a


def test_synthetic_is_ragged():
    seqs, n = make_synthetic(num_users=50, num_items=20, min_len=5, max_len=30)
    assert len({len(s) for s in seqs}) > 5 and all(1 <= i <= n for s in seqs for i in s)


def test_ranks():
    scores = torch.tensor([[-torch.inf, 0.9, 0.1, 0.5], [-torch.inf, 0.1, 0.2, 0.3]])
    assert ranks_of_targets(scores, torch.tensor([3, 3])).tolist() == [1, 0]
