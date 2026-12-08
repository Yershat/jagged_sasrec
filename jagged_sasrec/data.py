"""Datasets, leave-one-out splits and jagged collation."""

from __future__ import annotations

import csv
import io
import random
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

from .jagged import JaggedBatch

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML_20M_URL = "https://files.grouplens.org/datasets/movielens/ml-20m.zip"


# --------------------------------------------------------------------------- loading


def _remap(user_events: dict[object, list[tuple[float, object]]], min_seq_len: int) -> tuple[list[list[int]], int]:
    """Sort each user's events by time, drop short users, map item ids to 1..N."""
    item_map: dict[object, int] = {}
    seqs: list[list[int]] = []
    for user in sorted(user_events, key=str):
        events = sorted(user_events[user], key=lambda e: e[0])  # stable: ties keep file order
        if len(events) < min_seq_len:
            continue
        seq = []
        for _, item in events:
            if item not in item_map:
                item_map[item] = len(item_map) + 1
            seq.append(item_map[item])
        seqs.append(seq)
    return seqs, len(item_map)


def load_movielens_1m(
    root: str | Path = "data", min_seq_len: int = 5, ratings_path: str | Path | None = None
) -> tuple[list[list[int]], int]:
    """Parse MovieLens-1M, downloading it once if needed. Returns ``(sequences, num_items)``.

    Pass ``ratings_path`` to use an existing ``ratings.dat`` (e.g. a Kaggle
    dataset under ``/kaggle/input``) instead of downloading.
    """
    root = Path(root)
    path = Path(ratings_path) if ratings_path else root / "ml-1m" / "ratings.dat"
    if not path.exists() and ratings_path:
        raise FileNotFoundError(path)
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ML_1M_URL) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extractall(root)
    events: dict[object, list[tuple[float, object]]] = defaultdict(list)
    with open(path, encoding="latin-1") as f:
        for line in f:
            user, item, _rating, ts = line.strip().split("::")
            events[int(user)].append((float(ts), int(item)))
    return _remap(events, min_seq_len)


def load_movielens_20m(
    root: str | Path = "data", min_seq_len: int = 5, ratings_path: str | Path | None = None
) -> tuple[list[list[int]], int]:
    """Parse MovieLens-20M (138k users, 27k items, 20M ratings), downloading it once if needed.

    Pass ``ratings_path`` to an existing ``ratings.csv`` (e.g. under ``/kaggle/input``)
    to skip the ~190 MB download. Uses pandas/numpy for speed when available.
    """
    root = Path(root)
    path = Path(ratings_path) if ratings_path else root / "ml-20m" / "ratings.csv"
    if not path.exists() and ratings_path:
        raise FileNotFoundError(path)
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        zip_path = root / "ml-20m.zip"
        if not zip_path.exists():
            urllib.request.urlretrieve(ML_20M_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("ml-20m/ratings.csv", root)
    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        return load_csv(path, user_col="userId", item_col="movieId", time_col="timestamp", min_seq_len=min_seq_len)

    df = pd.read_csv(path, usecols=["userId", "movieId", "timestamp"])
    if df["timestamp"].dtype == object:  # Kaggle's copy stores "2005-04-02 23:53:47" strings
        df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("int64") // 10**9
    df = df.sort_values(["userId", "timestamp"], kind="stable")
    users = df["userId"].to_numpy()
    items = df["movieId"].to_numpy()
    bounds = np.flatnonzero(np.diff(users)) + 1
    per_user = [seq for seq in np.split(items, bounds) if len(seq) >= min_seq_len]
    # contiguous ids 1..N for the items that remain
    uniq, inverse = np.unique(np.concatenate(per_user), return_inverse=True)
    inverse = inverse + 1
    seqs, start = [], 0
    for seq in per_user:
        seqs.append(inverse[start : start + len(seq)].tolist())
        start += len(seq)
    return seqs, len(uniq)


def _parse_time(value: str) -> float:
    """Unix seconds, or an ISO date-time string such as ``2005-04-02 23:53:47``."""
    try:
        return float(value)
    except ValueError:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()


def load_csv(
    path: str | Path,
    user_col: str = "user_id",
    item_col: str = "item_id",
    time_col: str = "timestamp",
    min_seq_len: int = 5,
) -> tuple[list[list[int]], int]:
    """Load any interaction log with user / item / timestamp columns."""
    events: dict[object, list[tuple[float, object]]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            events[row[user_col]].append((_parse_time(row[time_col]), row[item_col]))
    return _remap(events, min_seq_len)


def make_synthetic(
    num_users: int = 2000,
    num_items: int = 500,
    min_len: int = 5,
    max_len: int = 100,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[list[list[int]], int]:
    """Learnable toy data: each user walks ``item -> item + step`` with a per-user step
    in {1, 2, 3} and occasional random jumps. Lengths are uniform in [min_len, max_len]
    so batches are genuinely ragged."""
    rng = random.Random(seed)
    seqs = []
    for _ in range(num_users):
        length = rng.randint(min_len, max_len)
        step = rng.choice((1, 2, 3))
        item = rng.randint(1, num_items)
        seq = []
        for _ in range(length):
            seq.append(item)
            item = rng.randint(1, num_items) if rng.random() < noise else (item - 1 + step) % num_items + 1
        seqs.append(seq)
    return seqs, num_items


# --------------------------------------------------------------------------- splits


class SequenceDataset(Dataset):
    """Hold-out split of user sequences (leave-``n``-out, ``n = holdout``).

    * ``train``: ``seq[:-2n]`` — every position is supervised with its next item.
    * ``valid``: input ``seq[:-2n]``, targets ``seq[-2n:-n]``.
    * ``test`` : input ``seq[:-n]``,  targets ``seq[-n:]``.

    ``holdout=1`` is the standard SASRec leave-one-out protocol. With
    ``holdout > 1`` every user has ``n`` relevant items, which makes Recall@K
    and Precision@K differ from HitRate@K. Users with fewer than ``2n + 2``
    interactions are skipped (they need at least 2 training items).
    Inputs keep only their most recent ``max_seq_len`` items.
    """

    def __init__(self, sequences: Sequence[Sequence[int]], split: str, max_seq_len: int, holdout: int = 1):
        if split not in ("train", "valid", "test"):
            raise ValueError(split)
        if holdout < 1:
            raise ValueError("holdout must be >= 1")
        self.split = split
        self.holdout = n = holdout
        self.items: list[tuple[int, list[int], list[int]]] = []
        for uid, seq in enumerate(sequences):
            seq = list(seq)
            if split == "train":
                inp, tgt = seq[: -2 * n], [0] * n
                if len(inp) < 2:
                    continue
            elif len(seq) < 2 * n + 1:
                continue
            elif split == "valid":
                inp, tgt = seq[: -2 * n], seq[-2 * n : -n]
            else:
                inp, tgt = seq[:-n], seq[-n:]
            if not inp:
                continue
            self.items.append((uid, inp[-max_seq_len:], tgt))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[int, list[int], list[int]]:
        return self.items[idx]

    def lengths(self) -> list[int]:
        return [len(x[1]) for x in self.items]


def collate_jagged(batch: list[tuple[int, list[int], list[int] | int]]) -> JaggedBatch:
    """Concatenate sequences into a :class:`JaggedBatch` (no padding).

    ``targets`` becomes a ``[B, n]`` tensor (``n`` held-out items per user).
    """
    lengths = [len(seq) for _, seq, _ in batch]
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    targets = [t if isinstance(t, (list, tuple)) else [t] for _, _, t in batch]
    return JaggedBatch(
        values=torch.tensor([i for _, seq, _ in batch for i in seq], dtype=torch.long),
        offsets=torch.tensor(offsets, dtype=torch.long),
        max_seqlen=max(lengths) if lengths else 0,
        targets=torch.tensor(targets, dtype=torch.long),
        user_ids=torch.tensor([u for u, _, _ in batch], dtype=torch.long),
    )


class TokenBudgetBatchSampler(Sampler[list[int]]):
    """Batches by total number of tokens instead of number of sequences.

    With jagged tensors the cost of a step is proportional to the token count,
    so packing to a fixed budget keeps GPU utilisation flat no matter how skewed
    the length distribution is. Sequences are shuffled, then greedily packed.
    """

    def __init__(self, lengths: Sequence[int], max_tokens: int, shuffle: bool = True, seed: int = 0):
        if max(lengths, default=0) > max_tokens:
            raise ValueError("max_tokens is smaller than the longest sequence")
        self.lengths = list(lengths)
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        order = list(range(len(self.lengths)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        batches, cur, tokens = [], [], 0
        for i in order:
            n = self.lengths[i]
            if cur and tokens + n > self.max_tokens:
                batches.append(cur)
                cur, tokens = [], 0
            cur.append(i)
            tokens += n
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())
