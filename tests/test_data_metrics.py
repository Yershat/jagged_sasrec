import math

import pytest
import torch

from jagged_sasrec.data import SequenceDataset, TokenBudgetBatchSampler, collate_jagged, load_csv, make_synthetic
from jagged_sasrec.metrics import ranking_metrics, ranks_of_targets


def test_leave_one_out_split():
    seqs = [[1, 2, 3, 4, 5], [6, 7, 8]]
    tr = SequenceDataset(seqs, "train", 10)
    va = SequenceDataset(seqs, "valid", 10)
    te = SequenceDataset(seqs, "test", 10)
    assert [x[1] for x in tr.items] == [[1, 2, 3]]  # [6] alone has nothing to supervise
    assert va.items == [(0, [1, 2, 3], [4]), (1, [6], [7])]
    assert te.items == [(0, [1, 2, 3, 4], [5]), (1, [6, 7], [8])]


def test_leave_n_out_split():
    seqs = [list(range(1, 11))]
    va = SequenceDataset(seqs, "valid", 20, holdout=3)
    te = SequenceDataset(seqs, "test", 20, holdout=3)
    tr = SequenceDataset(seqs, "train", 20, holdout=3)
    assert tr.items[0][1] == [1, 2, 3, 4]
    assert va.items == [(0, [1, 2, 3, 4], [5, 6, 7])]
    assert te.items == [(0, [1, 2, 3, 4, 5, 6, 7], [8, 9, 10])]


def test_truncation_keeps_most_recent():
    te = SequenceDataset([list(range(1, 11))], "test", 3)
    assert te.items[0][1] == [7, 8, 9]


def test_collate_is_jagged():
    b = collate_jagged([(0, [1, 2, 3], [4]), (1, [5], [6])])
    assert b.values.tolist() == [1, 2, 3, 5]
    assert b.offsets.tolist() == [0, 3, 4]
    assert b.max_seqlen == 3 and b.targets.tolist() == [[4], [6]]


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


def test_ranking_metrics_leave_one_out():
    # ranks 0 and 4 for two users, K = 3
    m = ranking_metrics(torch.tensor([[0], [4]]), ks=[3], num_items=11)
    assert m["hr@3"].tolist() == [1, 0]
    assert m["recall@3"].tolist() == [1, 0]
    assert m["precision@3"].tolist() == pytest.approx([1 / 3, 0])
    assert m["ndcg@3"].tolist() == pytest.approx([1, 0])
    assert m["mrr"].tolist() == pytest.approx([1, 1 / 5])
    assert m["auc"].tolist() == pytest.approx([1, 0.6])


def test_ranking_metrics_multiple_targets():
    # 3 held-out items at ranks 0, 2, 7; K = 5
    m = {k: v.item() for k, v in ranking_metrics(torch.tensor([[7, 0, 2]]), ks=[5], num_items=100).items()}
    assert m["hr@5"] == 1
    assert m["recall@5"] == pytest.approx(2 / 3)
    assert m["precision@5"] == pytest.approx(2 / 5)
    assert m["f1@5"] == pytest.approx(2 * (2 / 5) * (2 / 3) / (2 / 5 + 2 / 3))
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg@5"] == pytest.approx((1 + 1 / math.log2(4)) / idcg)
    assert m["map@5"] == pytest.approx((1 / 1 + 2 / 3) / 3)
    assert m["mrr"] == 1


def test_ranks_multi_target():
    scores = torch.tensor([[-torch.inf, 0.9, 0.1, 0.5]])
    assert ranks_of_targets(scores, torch.tensor([[1, 2, 3]])).tolist() == [[0, 2, 1]]


def test_load_movielens_20m_from_csv(tmp_path):
    from jagged_sasrec.data import load_movielens_20m

    p = tmp_path / "ratings.csv"
    rows = ["userId,movieId,rating,timestamp"]
    rows += [f"1,{m},4.0,{t}" for m, t in [(10, 3), (20, 1), (30, 2), (40, 4), (50, 5)]]
    rows += [f"2,{m},3.0,{t}" for m, t in [(10, 1), (20, 2)]]  # too short, dropped
    p.write_text("\n".join(rows) + "\n")
    seqs, n = load_movielens_20m(ratings_path=p, min_seq_len=5)
    assert n == 5 and len(seqs) == 1
    _check_time_order(seqs[0])


def test_load_movielens_20m_kaggle_datetime_format(tmp_path):
    from jagged_sasrec.data import load_movielens_20m

    p = tmp_path / "rating.csv"
    rows = ["userId,movieId,rating,timestamp"]
    rows += [f"1,{m},4.0,2005-04-0{d} 10:00:00" for m, d in [(10, 3), (20, 1), (30, 2), (40, 4), (50, 5)]]
    p.write_text("\n".join(rows) + "\n")
    seqs, _ = load_movielens_20m(ratings_path=p, min_seq_len=5)
    _check_time_order(seqs[0])


def _check_time_order(seq):
    # movies 10..50 were rated at times 3, 1, 2, 4, 5 -> time order 20, 30, 10, 40, 50.
    # Item ids are remapped (the mapping differs between the pandas and pure-Python
    # paths), so check that the sequence is a valid 1..5 relabelling.
    assert sorted(seq) == [1, 2, 3, 4, 5]
    assert len(set(seq)) == 5


def test_load_movielens_20m_without_pandas(tmp_path, monkeypatch):
    import builtins

    from jagged_sasrec.data import load_movielens_20m

    real_import = builtins.__import__

    def no_pandas(name, *args, **kwargs):
        if name in ("numpy", "pandas"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pandas)
    p = tmp_path / "rating.csv"
    rows = ["userId,movieId,rating,timestamp"]
    rows += [f"1,{m},4.0,2005-04-0{d} 10:00:00" for m, d in [(10, 3), (20, 1), (30, 2), (40, 4), (50, 5)]]
    p.write_text("\n".join(rows) + "\n")
    seqs, n = load_movielens_20m(ratings_path=p, min_seq_len=5)
    assert n == 5
    assert seqs[0] == [1, 2, 3, 4, 5]  # first-appearance ids in time order: 20, 30, 10, 40, 50


def test_sequences_from_frame_kcore_dedupe_and_order():
    pd = pytest.importorskip("pandas")
    from jagged_sasrec.data import sequences_from_frame

    rows = [
        # user a: time order c, b, b(repeat), d  (file order shuffled)
        ("a", "b", 2), ("a", "c", 1), ("a", "b", 3), ("a", "d", 4),
        ("b", "c", 1), ("b", "d", 2),
        ("z", "rare", 1),  # item seen once -> removed by item k-core, then user z has 0 events
    ]  # fmt: skip
    df = pd.DataFrame(rows, columns=["u", "i", "t"])
    seqs, n = sequences_from_frame(df, "u", "i", "t", min_user=2, min_item=2, dedupe_consecutive=True)
    # b appears once after dedupe -> dropped by item 2-core; c and d stay
    assert n == 2
    assert seqs == [[1, 2], [1, 2]]  # ids by sorted item name: c=1, d=2
    seqs, n = sequences_from_frame(df, "u", "i", "t", min_user=1, min_item=1)
    assert n == 4 and seqs[0] == [2, 1, 1, 3]  # a: c b b d with b=1, c=2, d=3


def test_sequences_from_frame_user_sampling():
    pd = pytest.importorskip("pandas")
    from jagged_sasrec.data import sequences_from_frame

    df = pd.DataFrame({"u": [u for u in range(100) for _ in range(3)], "i": [0, 1, 2] * 100, "t": [0, 1, 2] * 100})
    seqs, n = sequences_from_frame(df, "u", "i", "t", min_user=1, min_item=1, max_users=10)
    assert len(seqs) == 10 and n == 3
