# L2M2LRec: Learning to Match and Matching to Learn for Recommendation

L2M2LRec learns which historical items matter for each candidate. A ranking loss supervises history–candidate matching **before** score fusion. The gradients through the matched pairs update the same item representations used for collaborative filtering.

This repository contains the L2M2LRec implementation, its ablations, diagnostic analyses and archived aggregate measurements. It does **not** include training implementations of the 15 baselines, raw interactions, pretrained model weights, or trained checkpoints.

## Quick start

Run commands from the repository root. The first command uses only the Python standard library (Python 3.10+) and recomputes the five-seed means, sample standard deviations and relative improvements for Table 2 from the archived measurements. It does not train a model.

```bash
python -m l2m2lrec.summarize --reference --output runs/reference/table2.csv
```

For training, install a CUDA-enabled build of PyTorch compatible with your system, then install the dependencies. The smoke tests run on synthetic CPU data without downloading an encoder or a dataset.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

| Path | Contents |
| --- | --- |
| `config.json` | Default model, optimization and checkpoint selection settings |
| `l2m2lrec/` | Catalog preparation, title encoding, training, scoring, analysis and reporting |
| `catalogs/` | Item ID to ASIN mappings for the three benchmarks |
| `results/` | Archived paper measurements and Sports sample IDs; see [data notes](results/README.md) |
| `runs/` | Local checkpoints and reports created by the commands below |

## 1. Prepare the data

Download `baby.inter`, `sports.inter` and `clothing.inter` from the [BM3 data archive](https://drive.google.com/drive/folders/13cBy1EA_saTUuXxVllKgtfci2A09jyaG?usp=sharing). Each tab-separated file must contain `userID`, `itemID` and `timestamp`. Keep the original item IDs and row order. Download the corresponding category metadata from the [Amazon product data page](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html#per-category) and put the compressed files in `metadata/`.

| Interaction file | Users | Items | Interactions |
| --- | ---: | ---: | ---: |
| `data/baby/baby.inter` | 19,445 | 7,050 | 160,792 |
| `data/sports/sports.inter` | 35,598 | 18,357 | 296,337 |
| `data/clothing/clothing.inter` | 39,387 | 23,033 | 278,677 |

```bash
python -m l2m2lrec.prepare_data --dataset baby --metadata metadata/meta_Baby.json.gz
python -m l2m2lrec.prepare_data --dataset sports --metadata metadata/meta_Sports_and_Outdoors.json.gz
python -m l2m2lrec.prepare_data --dataset clothing --metadata metadata/meta_Clothing_Shoes_and_Jewelry.json.gz
```

The commands construct `catalog.csv` in item ID order. Encode the titles once with the frozen [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) model. Use `--model PATH` for a local copy. If you already have the corresponding features, skip catalog construction and encoding and place `title_features.npy` in each dataset directory. Row `i` must be the 2,560-dimensional title vector for item `i`, before principal-component removal.

```bash
python -m l2m2lrec.encode_titles --dataset baby
python -m l2m2lrec.encode_titles --dataset sports
python -m l2m2lrec.encode_titles --dataset clothing
```

Interactions are sorted by timestamp, breaking ties by input order. The final interaction is held out for testing, the penultimate interaction for validation, and all earlier interactions form the training graph. Evaluation ranks the full catalog excluding the items seen before each prediction.

## 2. Train L2M2LRec and reproduce Table 2

Start with a single Sports run:

```bash
python -m l2m2lrec.train --dataset sports --seed 20260907
python -m l2m2lrec.summarize --runs runs --table 2 --seeds 20260907 --output runs/single.csv
```

The model saves `warmup.pt`, `checkpoint.pt` and `result.json` in `runs/<dataset>/<seed>/full/`. During pretraining we select by validation NDCG@10, breaking ties by Recall@10. During joint training we select by the sum of validation NDCG@10 and NDCG@50. We accumulate minibatch gradients before one optimizer step per epoch. Test results are computed at the selected checkpoint, not used for selection.

For the complete comparison, run the following **instead of** the single-run example. Loops in this README use Bash. The default Table 2 report expects all five seeds for each included dataset. It combines your local model results with the archived baseline scores; it does not substitute archived L2M2LRec scores for missing runs.

```bash
for d in baby sports clothing; do
  for seed in 20260907 20260908 20260909 20260910 20260911; do
    python -m l2m2lrec.train --dataset "$d" --seed "$seed"
  done
done
python -m l2m2lrec.summarize --runs runs --table 2 --output runs/table2.csv
```

## 3. Ablations and supervision strategies (Tables 3–4)

For each dataset, initialize every training variant from the **same** `warmup.pt` as the corresponding full run. Use seed `20260907` for these and the following diagnostics.

```bash
for d in baby sports clothing; do
  for variant in without-ranking without-cf separate fuse-sup; do
    python -m l2m2lrec.train --dataset "$d" --seed 20260907 --variant "$variant" \
      --initial-checkpoint "runs/$d/20260907/full/warmup.pt"
  done
done
python -m l2m2lrec.summarize --runs runs --table 3 --output runs/table3.csv
python -m l2m2lrec.summarize --runs runs --table 4 --output runs/table4.csv
```

| Table 3 variant | Training run | Test score |
| --- | --- | --- |
| L2M2LRec | `full` | `fused` |
| w/o User-Item Affinity | `full` | `s_M` |
| w/o History-Candidate Matching | `full` | `s_C` |
| w/o Ranking Loss | `without-ranking` | `fused` |
| w/o CF Loss | `without-cf` | `fused` |
| w/o Parameter Sharing | `separate` | `fused` |

`s_C` is the user-side score and `s_M` is the history–candidate matching score. `fused` (written `s_C+s_M` in the tables) averages the two scores after standardizing each over unseen candidates. The first two ablations change only the inference rule. Table 4 compares `full` and `fuse-sup` at both inference rules (`s_M` and `fused`). Both runs retain the CF loss; only the input to the ranking loss changes.

## 4. Diagnostics (Tables 5–6)

```bash
for d in baby sports clothing; do
  run="runs/$d/20260907"
  python -m l2m2lrec.analyze gap --dataset "$d" --run "$run/full" \
    --fused-run "$run/fuse-sup" --output "$run/table5.json"
  python -m l2m2lrec.analyze history --dataset "$d" --run "$run/full" --output "$run/table6.json"
done
```

- **Table 5:** Before joint training, pair the target with the 20 highest-scoring unseen alternatives under the standardized user-side score. Split the absolute gaps into dataset-wide tertiles. Both models and both inference rules use the same pairs and groups. Ties receive half credit. Gains are in percentage points.
- **Table 6:** Group users by the entire pre-test history (1–4, 5–8, or at least 9 interactions), keeping the matching window fixed. Compare `s_C` against the fused score on the same checkpoint.

## 5. Representation analysis, hyperparameters and efficiency

For the Sports examples, use the saved runs from Section 3:

```bash
run=runs/sports/20260907
python -m l2m2lrec.analyze tsne --dataset sports --run "$run/full" \
  --without-ranking-run "$run/without-ranking" --output "$run/figure3.pdf"
python -m l2m2lrec.analyze case --dataset sports --run "$run/full" --output "$run/figure4.json"
```

For Figure 5, vary the history window and aggregation temperature at validation time. Changing the CF loss weight requires separate joint training runs. The full run supplies the 0.5 point. Read `validation.ndcg@10` in each selected run's `result.json`; the other weights are stored in `full-lambda-<weight>/`.

```bash
for d in baby sports clothing; do
  run="runs/$d/20260907"
  python -m l2m2lrec.analyze sensitivity --dataset "$d" --run "$run/full" --output "$run/figure5.json"
  for weight in 0.1 0.3 0.7 0.9; do
    python -m l2m2lrec.train --dataset "$d" --seed 20260907 --cf-weight "$weight" \
      --initial-checkpoint "$run/full/warmup.pt"
  done
  python -m l2m2lrec.analyze inference --dataset "$d" --run "$run/full" --output "$run/figure6.json"
done
```

For Table 7, `joint_seconds_per_epoch` includes validation but excludes pretraining, epoch zero and final testing. For Figure 6, `inference` benchmarks cached embeddings on CUDA in FP32, using 256 users per batch. Obtain test NDCG@10 from `test.fused.ndcg@10` of that same run. Timings depend on hardware and software. The reported efficiency experiments used an NVIDIA A40.
