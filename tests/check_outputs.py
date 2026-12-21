"""Verify the README figures and reported results after running the default demo."""

import csv
from pathlib import Path
import sys
import unittest
from PIL import Image

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "outputs"


def read(filename):
    with (OUT / filename).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    def test_images(self):
        for name in ("ambiguity", "geometry", "noise", "training"):
            with Image.open(OUT / (name + ".png")) as img:
                self.assertGreater(img.width, 1000)
                img.verify()
        with Image.open(OUT / "demo.gif") as anim:
            self.assertGreaterEqual(anim.n_frames, 20)
            anim.seek(anim.n_frames - 1)
            anim.load()

    def test_fusion(self):
        rows = {r["model"]: r for r in read("table1_fusion.csv")}
        self.assertEqual(len(rows), 7)
        self.assertEqual(int(rows["A"]["correct_pairs"]), 0)
        self.assertEqual(int(rows["E"]["correct_pairs"]), 467)
        self.assertAlmostEqual(float(rows["E"]["tail_rmse"]), 0.03861, delta=1e-5)
        self.assertEqual(float(rows["D"]["high_conf_wrong_per_1000"]), 11)

    def test_extensions(self):
        rows = {r["model"]: r for r in read("table2_position.csv")}
        self.assertAlmostEqual(float(rows["Pair"]["ood_dx_mae"]), 0.06272, delta=1e-5)
        self.assertAlmostEqual(float(rows["Joint"]["jitter45_acc_pct"]), 75.3, delta=0.04)
        self.assertEqual(len(read("noise.csv")), 26)

    def test_geometry_and_training(self):
        rows = {r["model"]: r for r in read("table3_geometry.csv")}
        self.assertAlmostEqual(float(rows["MSE"]["gap"]), 0.001869, delta=1e-6)
        self.assertAlmostEqual(float(rows["GEO"]["gap"]), 0.000903, delta=1e-6)
        changes = read("table4_strategy.csv")
        self.assertAlmostEqual(float(changes[1]["delta_pp"]), 3.67, delta=0.01)
        self.assertAlmostEqual(float(changes[2]["delta_pp"]), 8.20, delta=0.01)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
