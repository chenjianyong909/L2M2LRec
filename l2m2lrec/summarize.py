"""Build Tables 2–4 from local runs or the archived paper measurements."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

METRICS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20")
DATASETS = ("baby", "sports", "clothing")
REFERENCE = Path(__file__).resolve().parents[1] / "results"


def read_csv(name):
    with (REFERENCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table2(measurements):
    baselines = read_csv("table2_baselines.csv")
    rows = []
    for dataset in DATASETS:
        runs = [x for x in measurements if x["dataset"] == dataset]
        if not runs:
            continue
        if len({x["seed"] for x in runs}) != len(runs):
            raise ValueError(f"Duplicate seed for {dataset}")
        refs = [x for x in baselines if x["dataset"] == dataset]
        rows.extend(refs)
        values = {m: [float(x[m]) for x in runs] for m in METRICS}
        averages = {m: mean(values[m]) for m in METRICS}
        std = {m + "_std": stdev(values[m]) if len(runs) > 1 else "" for m in METRICS}
        rows.append(dict(dataset=dataset, method="L2M2LRec", runs=len(runs), **averages, **std))
        gains = {m: 100 * (averages[m] / max(float(x[m]) for x in refs) - 1) for m in METRICS}
        rows.append(dict(dataset=dataset, method="Improv. (%)", **gains))
    return rows


def load_runs(root, seeds, table):
    runs = {}
    for path in sorted(root.rglob("result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        variant = result["variant"]
        if result["seed"] not in seeds or result["configuration"]["cf_weight"] != 0.5:
            continue
        if table == 2 and variant != "full":
            continue
        key = (result["dataset"], result["seed"], variant)
        if key in runs:
            raise ValueError(f"Duplicate result for {key}: {path}")
        runs[key] = result["test"]
    if not runs:
        raise ValueError(f"No matching results under {root}")
    return runs


def from_runs(root, table, seeds):
    runs = load_runs(root, seeds, table)
    datasets = [d for d in DATASETS if any(key[0] == d for key in runs)]

    def scores(dataset, seed, variant, rule):
        test = runs.get((dataset, seed, variant))
        if not test:
            raise ValueError(f"Missing {variant} for {dataset}, seed {seed}")
        return test[rule]

    if table == 2:
        return table2(
            [dict(dataset=d, seed=s, **scores(d, s, "full", "fused")) for d in datasets for s in seeds]
        )
    if len(seeds) != 1:
        raise ValueError("Tables 3 and 4 use one fixed seed")

    def ndcg(variant, rule):
        return {d: scores(d, seeds[0], variant, rule)["ndcg@10"] for d in datasets}

    if table == 3:
        variants = [
            ("L2M2LRec", "full", "fused"),
            ("w/o User-Item Affinity", "full", "s_M"),
            ("w/o History-Candidate Matching", "full", "s_C"),
            ("w/o Ranking Loss", "without-ranking", "fused"),
            ("w/o CF Loss", "without-cf", "fused"),
            ("w/o Parameter Sharing", "separate", "fused"),
        ]
        return [dict(variant=label, **ndcg(variant, rule)) for label, variant, rule in variants]
    return [
        dict(training=train, inference=infer, **ndcg(variant, rule))
        for infer, rule in [("s_M", "s_M"), ("s_C+s_M", "fused")]
        for train, variant in [("s_C+s_M", "fuse-sup"), ("s_M", "full")]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Root of local training outputs")
    source.add_argument(
        "--reference", action="store_true", help="Recompute Table 2 from archived metrics only"
    )
    parser.add_argument("--table", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="Default: 20260907–11 for Table 2; 20260907 otherwise"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference:
        if args.table != 2 or args.seeds:
            parser.error("--reference uses all five archived seeds for Table 2 only")
        rows = table2(read_csv("table2_per_seed.csv"))
    else:
        seeds = args.seeds or (list(range(20260907, 20260912)) if args.table == 2 else [20260907])
        rows = from_runs(args.runs, args.table, seeds)
    write_csv(args.output, rows)
    print(f"Saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
