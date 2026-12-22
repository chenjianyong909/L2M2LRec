"""Small CPU checks. No downloads, model weights or GPU required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from l2m2lrec import analyze, train
from l2m2lrec.diagnostics import pair_credit
from l2m2lrec.model import mask_history, standardize
from l2m2lrec.summarize import from_runs, read_csv, table2


class ReproductionTests(unittest.TestCase):
    def test_metrics(self):
        scores = torch.tensor([[1.0, 20.0, 3.0, 5.0]])
        masked = mask_history(scores, torch.tensor([[1, 0]]), torch.tensor([1]))
        scaled = standardize(masked)
        self.assertTrue(torch.isneginf(scaled[0, 1]))
        self.assertAlmostEqual(scaled[0, 2].item(), 0.0)
        credit = pair_credit(torch.tensor([[2.0]]), torch.tensor([[1.0, 2.0, 3.0]]))
        self.assertEqual(credit.tolist(), [[1.0, 0.5, 0.0]])

    def test_reference(self):
        rows = table2(read_csv("table2_per_seed.csv"))
        self.assertEqual(len(rows), 3 * (15 + 2))
        self.assertEqual(rows[-2]["runs"], 5)
        self.assertAlmostEqual(rows[-1]["ndcg@10"], 29.82, places=2)

    def test_small_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data" / "baby"
            data.mkdir(parents=True)
            rng = np.random.default_rng(7)
            np.save(data / "title_features.npy", rng.normal(size=(64, 16)).astype("float32"))
            with (data / "baby.inter").open("w") as f:
                f.write("userID\titemID\ttimestamp\n")
                for uid, n in enumerate((5, 7, 11) * 3):
                    for t, item in enumerate(rng.choice(64, size=n, replace=False)):
                        f.write(f"{uid}\t{item}\t{t}\n")
            config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
            config.update(
                hidden_dim=24,
                embedding_dim=8,
                removed_components=2,
                negative_pool=4,
                batch_size=5,
                warmup_epochs=1,
                max_epochs=1,
            )
            (root / "config.json").write_text(json.dumps(config))
            common = ["--device", "cpu", "--data-root", str(data.parent), "--dataset", "baby"]
            for variant in train.VARIANTS:
                args = [
                    "train",
                    *common,
                    "--config",
                    str(root / "config.json"),
                    "--variant",
                    variant,
                    "--output",
                    str(root / variant),
                ]
                if variant != "full":
                    args.extend(["--initial-checkpoint", str(root / "full/warmup.pt")])
                with patch("sys.argv", args), patch("builtins.print"):
                    train.main()
                run = json.loads((root / variant / "result.json").read_text())
                self.assertTrue(np.isfinite(run["validation"]["ndcg@10"]))
                state = torch.load(root / variant / "checkpoint.pt", weights_only=True)
                self.assertEqual("matching" in state, variant == "separate")
            tables = [from_runs(root, i, [20260907]) for i in (2, 3, 4)]
            self.assertEqual(list(map(len, tables)), [17, 6, 4])
            self.assertEqual(tables[1][1]["baby"], tables[2][1]["baby"])
            self.assertEqual(tables[1][0]["baby"], tables[2][-1]["baby"])
            for analysis in ("history", "gap", "sensitivity"):
                args = [
                    "analyze",
                    analysis,
                    *common,
                    "--run",
                    str(root / "full"),
                    "--output",
                    str(root / (analysis + ".json")),
                ]
                if analysis == "gap":
                    args.extend(["--fused-run", str(root / "fuse-sup")])
                with patch("sys.argv", args):
                    analyze.main()
            groups = json.loads((root / "history.json").read_text())
            self.assertEqual([r["users"] for r in groups], [3, 3, 3])
            gap = json.loads((root / "gap.json").read_text())
            self.assertEqual(len(gap["rows"]), 6)
            self.assertEqual(sum(r["pairs"] for r in gap["rows"]), 2 * 9 * 20)
            sweep = json.loads((root / "sensitivity.json").read_text())
            self.assertEqual(len(sweep["history_length"]), 5)


if __name__ == "__main__":
    unittest.main()
