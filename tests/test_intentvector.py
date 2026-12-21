"""Fast offline checks for the core assumptions and the shipped checkpoints."""

import unittest
import numpy as np
import torch

from intentvector.audit import audit
from intentvector.checkpoints import load
from intentvector.data import subset
from intentvector.evaluate import group_rows, predict
from intentvector.geometry import geometric_loss
from intentvector.paired import counterfactual, blend
from intentvector.synthetic import make_dataset, resample


class IntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.models, cls.history = load()
        cls.data = make_dataset(groups=100)
        cls.test = subset(cls.data, "test")

    def test_grouped_split(self):
        self.assertEqual(audit(self.data)["counts"], {"train": 320, "val": 40, "test": 40})
        for split in ["train", "val"]:
            other = subset(self.data, split)
            self.assertTrue(set(self.test["group_id"]).isdisjoint(other["group_id"]))

    def test_ambiguous_inputs(self):
        d = self.test
        pairs = group_rows(d).reshape(-1, 2)
        a, b = pairs.T
        np.testing.assert_array_equal(d["pen"][a], d["pen"][b])
        pen, _ = predict(self.models["A", 2026], d)
        torch.testing.assert_close(pen[a], pen[b])
        all_outliers = resample(d, 2026, 0.1, 1.0)
        np.testing.assert_array_equal(all_outliers[a], all_outliers[b])
        z, l = predict(self.models["E", 2026], dict(d, gaze=all_outliers))
        torch.testing.assert_close(z[a], z[b])
        torch.testing.assert_close(l[a], l[b])

    def test_no_future_observations(self):
        d = self.test
        # Only inputs are supplied; future pen and gaze are deliberately changed.
        pen = d["pen"].copy()
        gaze = d["gaze"].copy()
        pen[:, 1] = 0
        gaze[:, 10:] = 1
        for name in ["E", "Joint"]:
            model = self.models[name, 2026]
            z, l = predict(model, d, 10)
            z2, l2 = predict(model, dict(pen=pen, gaze=gaze), 10)
            self.assertEqual(tuple(z.shape), (len(pen), 4, 4, 2))
            self.assertEqual(tuple(l.shape), (len(pen), 4))
            torch.testing.assert_close(z, z2)
            torch.testing.assert_close(l, l2)
            predict(model, d, 1)

    def test_constraints_and_gradients(self):
        target = torch.from_numpy(self.test["target"])
        gap, ang = geometric_loss(target)
        self.assertEqual(float(gap), 0.0)
        self.assertLess(float(ang), 1e-6)
        broken = target.clone()
        broken[:, -1, -1, 0] += 0.04
        broken.requires_grad_()
        gap, ang = geometric_loss(broken)
        self.assertGreater(float(gap.detach()), 0.0)
        (gap + ang).backward()
        self.assertTrue(torch.isfinite(broken.grad).all())
        self.assertGreater(float(broken.grad.norm()), 0.0)

    def test_paired_targets(self):
        d = subset(self.data, "train")
        target, dx, y = [torch.from_numpy(d[k]) for k in ("target", "dx", "label")]
        alt, offset = counterfactual(target, dx, y)
        torch.testing.assert_close(target[:, :2], alt[:, :2])
        torch.testing.assert_close(alt[:, 2, 3], alt[:, 3, 0])
        self.assertTrue((dx[y >= 2] * offset[y >= 2] > 0).all())

    def test_joint_checkpoint(self):
        self.assertEqual(len(self.history), 7 * 30)
        self.assertEqual(len(self.models), 43)
        for seed in (2026, 2027, 2028):
            joint = blend(self.models["Pair", seed], self.models["NoPair", seed])
            for key, value in self.models["Joint", seed].state_dict().items():
                torch.testing.assert_close(value, joint.state_dict()[key], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
