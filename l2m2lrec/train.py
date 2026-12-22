"""Train and evaluate L2M2LRec and the paper's ablations."""

import argparse
import copy
import json
import math
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_interactions, make_batch, sample_negatives
from .model import (
    ItemGraph,
    mask_history,
    matching_scores,
    prepare_features,
    recommendation_scores,
    standardize,
    user_side_scores,
)
from .prepare_data import DATASETS


VARIANTS = ("full", "fuse-sup", "without-cf", "without-ranking", "separate")
CUTOFFS = (10, 20, 50)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def selection_score(metrics):
    return metrics["ndcg@10"] + metrics["ndcg@50"]


@torch.inference_mode()
def evaluate(users, items, matching_items, records, config, warmup=False, validation=False):
    scores_by_mode = ("collaborative",) if warmup else ("fused", "s_C", "s_M")
    sums = {mode: np.zeros((len(CUTOFFS), 2), dtype=np.float64) for mode in scores_by_mode}
    batch_size = config["batch_size"]
    for start in range(0, len(records), batch_size):
        user_ids, histories, lengths, targets = make_batch(records[start : start + batch_size], items.device)
        row_ids = torch.arange(len(user_ids), device=items.device)
        if warmup:
            collaborative = mask_history(users[user_ids] @ items.T, histories, lengths)
            modes = (("collaborative", collaborative),)
        else:
            fused, s_c, s_m = recommendation_scores(
                users, items, matching_items, user_ids, histories, lengths, config
            )
            modes = (("fused", fused), ("s_C", s_c), ("s_M", s_m))
        for mode, scores in modes:
            target_scores = scores[row_ids, targets]
            if validation or warmup:
                ranked = scores.topk(min(CUTOFFS[-1], len(items)), dim=1).indices
                matches = ranked == targets[:, None]
                ranks = (
                    torch.where(matches.any(dim=1), matches.long().argmax(dim=1) + 1, CUTOFFS[-1] + 1)
                    .cpu()
                    .numpy()
                )
            else:
                ranks = (scores > target_scores[:, None]).sum(dim=1).cpu().numpy() + 1
            eligible = torch.isfinite(target_scores).cpu().numpy()
            discounts = 1.0 / np.log2(ranks + 1)
            for index, k in enumerate(CUTOFFS):
                hits = (ranks <= k) & eligible
                sums[mode][index] += [hits.sum(), discounts[hits].sum()]
    return {
        mode: {
            f"{name}@{k}": float(array[index, metric] / len(records))
            for index, k in enumerate(CUTOFFS)
            for metric, name in enumerate(("recall", "ndcg"))
        }
        for mode, array in sums.items()
    }


def collaborative_loss(users, items, batch_users, targets, positive_items, pool_size, temperature, rng):
    if pool_size:
        negatives = sample_negatives(batch_users.cpu().numpy(), positive_items, len(items), pool_size, rng)
        negatives = torch.as_tensor(negatives, device=items.device)
        user_vectors = users[batch_users]
        positive = (user_vectors * items[targets]).sum(dim=1, keepdim=True)
        negative = torch.einsum("bd,bkd->bk", user_vectors, items[negatives])
        logits = torch.cat((positive, negative), dim=1) / temperature
        return F.cross_entropy(logits, torch.zeros_like(targets))
    logits = users[batch_users] @ items.T / temperature
    blocked = [
        (row, item)
        for row, (user, target) in enumerate(zip(batch_users.tolist(), targets.tolist()))
        for item in positive_items[user]
        if item != target
    ]
    if blocked:
        rows, items_to_mask = zip(*blocked)
        logits[rows, items_to_mask] = -torch.inf
    return F.cross_entropy(logits, targets)


def train_epoch(
    graph,
    match_graph,
    features,
    edges,
    positive_items,
    transitions,
    weights,
    optimizer,
    config,
    seed,
    variant,
    warmup=False,
):
    rng = np.random.default_rng(seed)
    optimizer.zero_grad(set_to_none=True)
    users, items = graph.embeddings(features)
    matching_items = items if match_graph is graph else match_graph.embeddings(features)[1]
    cf_weight = (
        1.0
        if warmup or variant == "without-ranking"
        else 0.0 if variant == "without-cf" else config.get("cf_weight", 0.5)
    )
    use_match = cf_weight < 1.0
    batch_size = config["batch_size"]
    n_edges = edges.shape[1]
    cf_batches = math.ceil(n_edges / batch_size)
    cf_sum, match_sum = 0.0, 0.0
    if cf_weight:
        order = rng.permutation(n_edges)
        for start in range(0, len(order), batch_size):
            batch = torch.as_tensor(order[start : start + batch_size], device=features.device)
            batch_users, targets = edges[:, batch]
            loss = collaborative_loss(
                users,
                items,
                batch_users,
                targets,
                positive_items,
                0 if warmup else config["negative_pool"],
                config["contrastive_temperature"],
                rng,
            )
            retain = (use_match and graph is match_graph) or start + batch_size < len(order)
            (cf_weight * loss / cf_batches).backward(retain_graph=retain)
            cf_sum += loss.item() / cf_batches
    if use_match:
        order = rng.permutation(len(transitions))
        total_weight = float(weights.sum())
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            records = [transitions[index] for index in indices]
            batch_users, histories, lengths, targets = make_batch(records, features.device)
            matching = matching_scores(
                matching_items,
                histories,
                lengths,
                config["history_length"],
                config["aggregation_temperature"],
            )
            if variant == "fuse-sup":
                user_side = user_side_scores(users, items, batch_users, histories, lengths)
                user_side = standardize(mask_history(user_side, histories, lengths))
                matching = standardize(mask_history(matching, histories, lengths))
                ranking_scores = 0.5 * user_side + 0.5 * matching
            else:
                ranking_scores = mask_history(matching, histories, lengths)
            logits = ranking_scores / config["ranking_temperature"]
            losses = F.cross_entropy(logits, targets, reduction="none")
            scale = torch.as_tensor(weights[indices], device=features.device) / total_weight
            loss = (scale * losses).sum()
            ((1.0 - cf_weight) * loss).backward(retain_graph=start + batch_size < len(order))
            match_sum += loss.item()
    torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
    optimizer.step()
    return cf_sum, match_sum


def run(args):
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for name in (
        "batch_size",
        "warmup_epochs",
        "max_epochs",
        "history_length",
        "aggregation_temperature",
        "cf_weight",
    ):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    if not 0.0 <= config.get("cf_weight", 0.5) <= 1.0:
        raise ValueError("--cf-weight must be between 0 and 1")
    directory = args.data_root / args.dataset
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    run_name = args.variant
    if config.get("cf_weight", 0.5) != 0.5:
        run_name += f"-lambda-{config['cf_weight']:g}"
    output = args.output or Path("runs") / args.dataset / str(args.seed) / run_name
    output.mkdir(parents=True, exist_ok=True)
    values = np.load(directory / "title_features.npy", allow_pickle=False)
    edges, positives, transitions, weights, validation, test = load_interactions(
        directory / f"{args.dataset}.inter", len(values)
    )
    features = prepare_features(
        torch.as_tensor(values, dtype=torch.float32, device=device), config["removed_components"]
    )
    del values
    edges = edges.to(device)
    if any(len(items) >= len(features) for items in positives):
        raise ValueError("Sampled collaborative training requires an unseen item for each user")
    if not transitions:
        raise ValueError("No eligible training transitions")
    torch.manual_seed(args.seed)
    graph = ItemGraph(
        edges,
        len(positives),
        len(features),
        features.shape[1],
        config["hidden_dim"],
        config["embedding_dim"],
        config["graph_layers"],
    ).to(device)
    initialization = output / "warmup.pt"
    if args.initial_checkpoint is None:
        optimizer = torch.optim.AdamW(
            graph.parameters(), lr=config["warmup_learning_rate"], weight_decay=config["weight_decay"]
        )
        best_key, best = (-1.0, -1.0), None
        for epoch in range(config["warmup_epochs"] + 1):
            if epoch:
                train_epoch(
                    graph,
                    graph,
                    features,
                    edges,
                    positives,
                    transitions,
                    weights,
                    optimizer,
                    config,
                    args.seed + 20000 + epoch,
                    args.variant,
                    warmup=True,
                )
            with torch.inference_mode():
                users, items = graph.embeddings(features)
                metrics = evaluate(users, items, items, validation, config, warmup=True)["collaborative"]
            key = (metrics["ndcg@10"], metrics["recall@10"])
            if key > best_key:
                best_key, best = key, copy.deepcopy(graph.state_dict())
            print(json.dumps({"stage": "warmup", "epoch": epoch, "validation": metrics}), flush=True)
        graph.load_state_dict(best)
        torch.save(best, initialization)
    else:
        graph.load_state_dict(torch.load(args.initial_checkpoint, map_location=device, weights_only=True))
        if args.variant == "full" and args.initial_checkpoint.resolve() != initialization.resolve():
            torch.save(graph.state_dict(), initialization)
    match_graph = copy.deepcopy(graph) if args.variant == "separate" else graph
    parameters = list(graph.parameters())
    if match_graph is not graph:
        parameters.extend(match_graph.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=config["joint_learning_rate"], weight_decay=config["weight_decay"]
    )
    seed = args.seed + 300000
    torch.manual_seed(seed)
    best_key, best_epoch, best_state = -1.0, 0, None
    epoch_seconds = []
    for epoch in range(config["max_epochs"] + 1):
        started = perf_counter()
        train_metrics = {}
        if epoch:
            cf, match = train_epoch(
                graph,
                match_graph,
                features,
                edges,
                positives,
                transitions,
                weights,
                optimizer,
                config,
                seed + epoch,
                args.variant,
            )
            train_metrics = {"collaborative_loss": cf, "candidate_ranking_loss": match}
        with torch.inference_mode():
            users, items = graph.embeddings(features)
            matching_items = items if match_graph is graph else match_graph.embeddings(features)[1]
            metrics = evaluate(users, items, matching_items, validation, config, validation=True)["fused"]
        key = selection_score(metrics)
        if key > best_key:
            best_key, best_epoch = key, epoch
            best_validation = metrics
            best_state = {"collaborative": copy.deepcopy(graph.state_dict())}
            if match_graph is not graph:
                best_state["matching"] = copy.deepcopy(match_graph.state_dict())
        if epoch:
            # Validation transfers ranks to the CPU before returning.
            epoch_seconds.append(perf_counter() - started)
        print(
            json.dumps({"stage": "joint", "epoch": epoch, "validation": metrics, **train_metrics}), flush=True
        )
        if epoch >= config["min_epochs"] and epoch - best_epoch >= config["patience"]:
            break
    graph.load_state_dict(best_state["collaborative"])
    if match_graph is not graph:
        match_graph.load_state_dict(best_state["matching"])
    torch.save(best_state, output / "checkpoint.pt")
    with torch.inference_mode():
        users, items = graph.embeddings(features)
        matching_items = items if match_graph is graph else match_graph.embeddings(features)[1]
        test_results = evaluate(users, items, matching_items, test, config)
    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "variant": args.variant,
        "best_epoch": best_epoch,
        "epochs_completed": epoch,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "configuration": config,
        "validation": best_validation,
        "test": test_results,
        "joint_seconds_per_epoch": sum(epoch_seconds) / len(epoch_seconds) if epoch_seconds else None,
    }
    write_json(output / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--history-length", type=int)
    parser.add_argument("--aggregation-temperature", type=float)
    parser.add_argument(
        "--cf-weight", type=float, help="Weight of the collaborative filtering loss; defaults to 0.5"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
