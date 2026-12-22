"""Fixed-checkpoint analyses for Tables 5 and 6."""

import numpy as np
import torch

from .data import make_batch
from .model import mask_history, recommendation_scores, standardize, user_side_scores
from .train import evaluate


def pair_credit(target, alternatives):
    return (target > alternatives).float() + 0.5 * (target == alternatives).float()


@torch.inference_mode()
def score_gaps(initial, direct, fused, records, config):
    """Select the 20 alternatives once, before either type of ranking supervision."""
    gaps = []
    credits = {(training, rule): [] for training in ("matching", "fused") for rule in ("s_M", "s_C+s_M")}
    for start in range(0, len(records), 256):
        ids, histories, lengths, targets = make_batch(records[start : start + 256], initial[1].device)
        target = targets[:, None]
        initial_c = user_side_scores(*initial, ids, histories, lengths)
        initial_c = standardize(mask_history(initial_c, histories, lengths))
        observed = initial_c.gather(1, target)
        initial_c.scatter_(1, target, -torch.inf)
        scores, alternatives = initial_c.topk(20, dim=1)
        gaps.append((observed - scores).abs().cpu().numpy())
        for training, (users, items) in [("matching", direct), ("fused", fused)]:
            combined, _, matching = recommendation_scores(
                users, items, items, ids, histories, lengths, config
            )
            for rule, values in [("s_M", matching), ("s_C+s_M", combined)]:
                correct = pair_credit(values.gather(1, target), values.gather(1, alternatives))
                credits[training, rule].append(correct.cpu().numpy())

    gaps = np.concatenate(gaps)
    valid = np.isfinite(gaps).all(axis=1)
    if not valid.any():
        raise ValueError("Table 5 needs a held-out item and 20 unseen alternatives per user")
    gaps = gaps[valid]
    boundaries = np.quantile(gaps, [1 / 3, 2 / 3])
    groups = np.searchsorted(boundaries, gaps)
    rows = []
    for rule in ("s_M", "s_C+s_M"):
        direct_acc = np.concatenate(credits["matching", rule])[valid].astype(float)
        fused_acc = np.concatenate(credits["fused", rule])[valid].astype(float)
        for index, label in enumerate(("Small", "Medium", "Large")):
            mask = groups == index
            if not mask.any():
                continue
            a, b = direct_acc[mask].mean(), fused_acc[mask].mean()
            rows.append(
                dict(
                    inference=rule,
                    gap=label,
                    pairs=int(mask.sum()),
                    train_fused=float(b),
                    train_matching=float(a),
                    gain_pp=float(100 * (a - b)),
                )
            )
    return dict(excluded_users=int((~valid).sum()), boundaries=boundaries.tolist(), rows=rows)


@torch.inference_mode()
def history_groups(users, items, records, config):
    """Use the entire pre-test history for grouping, not the matching window."""
    rows = []
    for label, low, high in [("1-4", 1, 4), ("5-8", 5, 8), (">=9", 9, float("inf"))]:
        subset = [r for r in records if low <= len(r[1]) <= high]
        if not subset:
            continue
        metrics = evaluate(users, items, items, subset, config)
        c = metrics["s_C"]["ndcg@10"]
        fused = metrics["fused"]["ndcg@10"]
        rows.append(dict(history_length=label, users=len(subset), s_C=c, fused=fused, delta=fused - c))
    return rows
