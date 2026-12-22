"""Time-ordered data, graph edges, and minibatches."""

from collections import defaultdict
from pathlib import Path
import csv

import numpy as np
import torch


def load_interactions(path: Path, item_count: int):
    events = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"userID", "itemID", "timestamp"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain userID, itemID, and timestamp")
        for ordinal, row in enumerate(reader):
            item = int(row["itemID"])
            if not 0 <= item < item_count:
                raise ValueError(f"Item ID {item} does not match the title feature matrix")
            events[int(row["userID"])].append((int(row["timestamp"]), ordinal, item))
    if not events:
        raise ValueError(f"No interactions in {path}")
    train, validation, test, transitions, weights = [], [], [], [], []
    for user, original_id in enumerate(sorted(events)):
        seq = np.asarray([item for _, _, item in sorted(events[original_id])], dtype=np.int64)
        if len(seq) < 4:
            raise ValueError(f"User {original_id} has fewer than four interactions")
        prefix = seq[:-2]
        train.append(prefix)
        validation.append((user, seq[:-2], int(seq[-2])))
        test.append((user, seq[:-1], int(seq[-1])))
        seen = {int(prefix[0])}
        for index in range(1, len(prefix)):
            target = int(prefix[index])
            if target not in seen:
                transitions.append((user, prefix[:index], target))
                weights.append(1.0 / (len(prefix) - 1))
            seen.add(target)
    positives = [set(map(int, prefix)) for prefix in train]
    edges = torch.tensor(
        [(u, i) for u, items in enumerate(positives) for i in sorted(items)], dtype=torch.long
    ).T.contiguous()
    return edges, positives, transitions, np.asarray(weights, dtype=np.float32), validation, test


def make_batch(records, device):
    histories = np.zeros((len(records), max(len(history) for _, history, _ in records)), dtype=np.int64)
    lengths = np.array([len(history) for _, history, _ in records], dtype=np.int64)
    for row, (_, history, _) in enumerate(records):
        histories[row, : lengths[row]] = history
    users = torch.tensor([user for user, _, _ in records], device=device)
    targets = torch.tensor([target for _, _, target in records], device=device)
    return users, torch.from_numpy(histories).to(device), torch.from_numpy(lengths).to(device), targets


def sample_negatives(users, positive_items, item_count, pool_size, rng):
    negatives = rng.integers(0, item_count, size=(len(users), pool_size))
    for row, user in enumerate(users):
        for column in range(pool_size):
            while int(negatives[row, column]) in positive_items[user]:
                negatives[row, column] = rng.integers(0, item_count)
    return negatives
