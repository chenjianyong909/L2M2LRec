"""Run the paper's diagnostics and figure analyses on saved checkpoints."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_interactions, make_batch
from .diagnostics import history_groups, score_gaps
from .model import ItemGraph, prepare_features, recommendation_scores
from .prepare_data import DATASETS
from .train import evaluate, write_json


@torch.inference_mode()
def load_run(args):
    run = args.run
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if result["dataset"] != args.dataset:
        raise ValueError("Run and dataset must match")
    if result["variant"] != "full":
        raise ValueError("--run must point to a full model")
    config = result["configuration"]
    device = torch.device(args.device)
    directory = args.data_root / args.dataset
    matrix = np.load(directory / "title_features.npy", allow_pickle=False)
    edges, positives, _, _, validation, test = load_interactions(
        directory / f"{args.dataset}.inter", len(matrix)
    )
    values = torch.as_tensor(matrix, dtype=torch.float32, device=device)
    features = prepare_features(values, config["removed_components"])
    graph = ItemGraph(
        edges.to(device),
        len(positives),
        len(values),
        values.shape[1],
        config["hidden_dim"],
        config["embedding_dim"],
        config["graph_layers"],
    ).to(device)

    def embeddings(path, warmup=False):
        state = torch.load(path, map_location=device, weights_only=True)
        graph.load_state_dict(state if warmup else state["collaborative"])
        return graph.embeddings(features)

    full = embeddings(run / "checkpoint.pt")
    extra = {}
    if args.analysis in ("gap", "tsne"):
        variant, other_run = (
            ("fuse-sup", args.fused_run)
            if args.analysis == "gap"
            else ("without-ranking", args.without_ranking_run)
        )
        other = json.loads((other_run / "result.json").read_text(encoding="utf-8"))
        if other["variant"] != variant or any(
            other[k] != result[k] for k in ("dataset", "seed", "configuration")
        ):
            raise ValueError(f"Expected {variant} with the same dataset, seed and configuration")
        extra[variant] = embeddings(other_run / "checkpoint.pt")
        if args.analysis == "gap":
            extra["initial"] = embeddings(run / "warmup.pt", warmup=True)
    return full, extra, values, validation, test, config


def sensitivity(users, items, validation, config):
    variations = {"history_length": (1, 2, 4, 8, 16), "aggregation_temperature": (0.05, 0.1, 0.2, 0.5)}
    return {
        name: [
            {
                "value": value,
                "ndcg@10": evaluate(
                    users,
                    items,
                    items,
                    validation,
                    {**config, name: value},
                    validation=True,
                )["fused"]["ndcg@10"],
            }
            for value in values
        ]
        for name, values in variations.items()
    }


def case_study(users, items, test, config):
    recent = [3356, 10276, 3055, 16133]
    candidate_ids = [7828, 2875]
    example = next(
        (
            record
            for record in test
            if record[2] == candidate_ids[0] and record[1][-len(recent) :].tolist() == recent
        ),
        None,
    )
    if example is None:
        raise ValueError("Figure 4 requires the paper's Sports interaction data")
    user_ids, histories, lengths, _ = make_batch([example], items.device)
    fused, s_c, s_m = recommendation_scores(users, items, items, user_ids, histories, lengths, config)
    cosine = F.normalize(items[recent], dim=1) @ F.normalize(items[candidate_ids], dim=1).T
    candidates = []
    for j, item in enumerate(candidate_ids):
        candidates.append(
            {
                "item_id": item,
                "cosine_similarities": cosine[:, j].tolist(),
                "s_C": s_c[0, item].item(),
                "s_M": s_m[0, item].item(),
                "fused": fused[0, item].item(),
                "rank": int((fused[0] > fused[0, item]).sum()) + 1,
            }
        )
    return {"recent_items": recent, "candidates": candidates}


def inference_cost(users, items, test, config):
    device = items.device
    if device.type != "cuda":
        raise ValueError("The inference-cost experiment uses CUDA")
    size = 256
    last = len(test) // size - 1
    if last < 0:
        raise ValueError("The inference-cost experiment requires 256 test users")
    batch_ids = np.linspace(0, last, 16, dtype=int)
    seconds, peaks = [], []
    for pos, batch in enumerate(batch_ids):
        ids, histories, lengths, _ = make_batch(test[batch * size : (batch + 1) * size], device)
        if pos == 0:
            for _ in range(5):
                recommendation_scores(users, items, items, ids, histories, lengths, config)[0].topk(20, dim=1)
        for _ in range(5):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            top = recommendation_scores(users, items, items, ids, histories, lengths, config)[0].topk(
                20, dim=1
            )
            torch.cuda.synchronize(device)
            seconds.append(perf_counter() - start)
            peaks.append(torch.cuda.max_memory_allocated(device))
            del top
    return {
        "gpu": torch.cuda.get_device_name(device),
        "mean_time_ms": mean(seconds) * 1000,
        "peak_allocated_mib": max(peaks) / 2**20,
        "measurements": len(seconds),
    }


def plot_tsne(raw, without_ranking, full, output):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    source = Path(__file__).resolve().parents[1] / "results" / "sports_tsne_sample.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = [int(row["item_id"]) for row in rows]
    labels = np.asarray([row["category"] for row in rows])
    categories = [
        "Hunting & Fishing",
        "Outdoor Gear",
        "Cycling",
        "Exercise & Fitness",
        "Accessories",
        "Paintball & Airsoft",
    ]
    colors = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    seed = 20260907
    for ax, vector, title in zip(
        axes,
        (F.normalize(raw, dim=1), without_ranking, full),
        ("Frozen Title Features", "w/o Ranking Loss", "L2M2LRec"),
    ):
        values = vector[index].cpu().numpy().astype(np.float64)
        pca = PCA(n_components=50, svd_solver="randomized", random_state=seed).fit_transform(values)
        xy = TSNE(
            perplexity=30, learning_rate=200, max_iter=1500, init="pca", random_state=seed
        ).fit_transform(pca)
        for category, color in zip(categories, colors):
            selected = labels == category
            ax.scatter(xy[selected, 0], xy[selected, 1], label=category, color=color, s=9, alpha=0.65)
        ax.set(title=title, xticks=[], yticks=[])
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=6)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("tsne", "case", "sensitivity", "inference", "gap", "history"))
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--without-ranking-run", type=Path)
    parser.add_argument("--fused-run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.analysis in ("case", "tsne") and args.dataset != "sports":
        parser.error("Use --dataset sports for the paper's case and t-SNE examples")
    if args.analysis == "tsne" and args.without_ranking_run is None:
        parser.error("t-SNE requires --without-ranking-run")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.analysis == "gap" and not args.fused_run:
        parser.error("gap requires --fused-run from the same warmup.pt")
    full, extra, raw, validation, test, config = load_run(args)
    users, items = full
    if args.analysis == "gap":
        write_json(args.output, score_gaps(extra["initial"], full, extra["fuse-sup"], test, config))
    elif args.analysis == "tsne":
        plot_tsne(raw, extra["without-ranking"][1], items, args.output)
    elif args.analysis == "history":
        write_json(args.output, history_groups(users, items, test, config))
    elif args.analysis == "case":
        write_json(args.output, case_study(users, items, test, config))
    elif args.analysis == "sensitivity":
        write_json(args.output, sensitivity(users, items, validation, config))
    else:
        del raw
        write_json(args.output, inference_cost(users, items, test, config))


if __name__ == "__main__":
    main()
