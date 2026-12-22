"""Build a title catalog in the interaction file's item order."""

import argparse
import ast
import csv
import gzip
from pathlib import Path
import json


DATASETS = ("baby", "sports", "clothing")


def build_catalog(mapping, metadata, output):
    with mapping.open(encoding="utf-8", newline="") as stream:
        item_to_asin = {int(row["itemID"]): row["asin"] for row in csv.DictReader(stream, delimiter="\t")}
    if sorted(item_to_asin) != list(range(len(item_to_asin))):
        raise ValueError(f"Expected contiguous item IDs in {mapping}")
    asins = set(item_to_asin.values())
    titles = {}
    opener = gzip.open if metadata.suffix == ".gz" else open
    with opener(metadata, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = ast.literal_eval(line)
            asin = row.get("asin")
            if asin in asins and asin not in titles:
                titles[asin] = row.get("title") or ""
    if not titles:
        raise ValueError(f"No catalog ASINs were found in {metadata}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["itemID", "title"])
        writer.writerows((i, titles.get(item_to_asin[i], "")) for i in range(len(item_to_asin)))
    print(f"Saved {len(item_to_asin)} item titles to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    mapping = Path(__file__).resolve().parents[1] / "catalogs" / f"{args.dataset}.tsv"
    build_catalog(mapping, args.metadata, args.data_root / args.dataset / "catalog.csv")


if __name__ == "__main__":
    main()
