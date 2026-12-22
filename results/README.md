# Reference measurements

These CSV files contain archived measurements, not predictions produced when installing or testing the repository. Rates are fractions unless indicated otherwise. Results from new runs belong in `runs/`.

| File | Source and interpretation |
| --- | --- |
| `table2_baselines.csv` | 15 baseline methods × 3 datasets; single-run test metrics in paper order. |
| `table2_per_seed.csv` | Test metrics from each of the five L2M2LRec runs per dataset. Average each metric across runs, not prediction scores. Relative improvement is `100 * (mean / best_baseline - 1)` per dataset and metric. |
| `table2_paired_tests.csv` | Archived two-sided paired t-tests by user. First average each user's metric over five fixed L2M2LRec checkpoints, then subtract the corresponding baseline metric. `p` is the nominal value used for the manuscript markers; `p_holm` adjusts the 12 comparisons and `p_bonferroni_all_potential` uses 15 × 12 possible comparisons. These tests condition on the available checkpoints. Aggregate metrics alone cannot recreate the tests. |
| `table3_ablation.csv`, `table4_supervision.csv` | Test NDCG@10 for seed 20260907. Columns correspond to datasets. |
| `table5_pairwise.csv` | Accuracy by initial gap. `train_fused` and `train_matching` identify the training supervision. `gain_pp` is the difference in percentage points. |
| `table6_history.csv` | Test NDCG@10 and absolute change by pre-test history length. |
| `table7_seconds.csv` | Reported seconds per training epoch including validation; for L2M2LRec, joint training only. |
| `sports_tsne_sample.csv` | Sampled Sports item IDs and categories for Figure 3. |
| `figure5_cf_weight.csv` | Selected validation NDCG@10 for the CF weight sweep. The window and temperature sweeps use `analyze sensitivity`. |
| `figure6_efficiency.csv` | Test NDCG@10, mean milliseconds per batch and peak allocated GPU memory in MiB, from the same checkpoint per method and dataset. |

The archive contains no user-level rank panels, raw interaction logs or trained weights. The TSVs in `catalogs/` provide item ID mappings, not item titles or interactions.
