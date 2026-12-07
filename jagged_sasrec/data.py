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


def load_movielens_1m(root: str | Path = "data", min_seq_len: int = 5) -> tuple[list[list[int]], int]:
    """Download (once) and parse MovieLens-1M. Returns ``(sequences, num_items)``."""
    root = Path(root)
    path = root / "ml-1m" / "ratings.dat"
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
            events[row[user_col]].append((float(row[time_col]), row[item_col]))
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
    """Leave-one-out split of user sequences.

    * ``train``: ``seq[:-2]`` — every position is supervised with its next item.
    * ``valid``: input ``seq[:-2]``, target ``seq[-2]``.
    * ``test`` : input ``seq[:-1]``, target ``seq[-1]``.

    Inputs keep only their most recent ``max_seq_len`` items.
    """

    def __init__(self, sequences: Sequence[Sequence[int]], split: str, max_seq_len: int):
        if split not in ("train", "valid", "test"):
            raise ValueError(split)
        self.split = split
        self.items: list[tuple[int, list[int], int]] = []
        for uid, seq in enumerate(sequences):
            if len(seq) < 3:
                continue
            if split == "train":
                inp, tgt = list(seq[:-2]), 0
                if len(inp) < 2:
                    continue
            elif split == "valid":
                inp, tgt = list(seq[:-2]), seq[-2]
            else:
                inp, tgt = list(seq[:-1]), seq[-1]
            self.items.append((uid, inp[-max_seq_len:], tgt))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[int, list[int], int]:
        return self.items[idx]

    def lengths(self) -> list[int]:
        return [len(x[1]) for x in self.items]


def collate_jagged(batch: list[tuple[int, list[int], int]]) -> JaggedBatch:
    """Concatenate sequences into a :class:`JaggedBatch` (no padding)."""
    lengths = [len(seq) for _, seq, _ in batch]
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    return JaggedBatch(
        values=torch.tensor([i for _, seq, _ in batch for i in seq], dtype=torch.long),
        offsets=torch.tensor(offsets, dtype=torch.long),
        max_seqlen=max(lengths) if lengths else 0,
        targets=torch.tensor([t for _, _, t in batch], dtype=torch.long),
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
