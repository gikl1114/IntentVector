"""数据完整性与配对泄漏检查。"""

import numpy as np
from .synthetic import PAIRS


def audit(data, extreme=False):
    group, labels, split = [data[k] for k in ("group_id", "label", "split")]
    rows = np.lexsort((labels, group)).reshape(-1, 4)
    np.testing.assert_array_equal(labels[rows], np.tile(np.arange(4), (len(rows), 1)))
    assert len(np.unique(group)) == len(rows)
    assert np.all(group[rows] == group[rows[:, :1]])
    assert np.all(split[rows] == split[rows[:, :1]])
    for field in ("target", "pen", "gaze"):
        x = data[field]
        assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    clean = data["target"]
    np.testing.assert_array_equal(clean[:, :, 3], np.roll(clean[:, :, 0], -1, axis=1))
    widths = np.abs(data["dx"])
    bounds = [(0.14, 0.175), (0.205, 0.235)] if extreme else [(0, 0.12), (0.085, 0.185)]
    checks = {}
    for i, family in enumerate(PAIRS):
        a, b = rows[:, 2 * i], rows[:, 2 * i + 1]
        for field in ("pen", "outlier", "schedule", "noise_factor"):
            np.testing.assert_array_equal(data[field][a], data[field][b])
        np.testing.assert_array_equal(clean[a, :2], clean[b, :2])
        assert (np.abs(clean[a, 2:] - clean[b, 2:]).max(axis=(1, 2, 3)) > 0).all()
        mask = data["outlier"][a]
        np.testing.assert_array_equal(data["gaze"][a][mask], data["gaze"][b][mask])
        val = widths[labels // 2 == i]
        assert val.min() >= bounds[i][0] - 1e-6 and val.max() <= bounds[i][1] + 1e-6
        checks[family] = {
            "pairs": len(a),
            "max_abs_pen_diff": float(abs(data["pen"][a] - data["pen"][b]).max()),
            "abs_dx_min": float(val.min()),
            "abs_dx_max": float(val.max()),
        }
    return {
        "counts": {str(s): int((split == s).sum()) for s in np.unique(split)},
        "paired": checks,
        "outlier_fraction": float(data["outlier"].mean()),
        "unique_targets": int(np.unique(clean.reshape(len(group), -1), axis=0).shape[0]),
        "corner_count": int((~data["smooth"]).sum()),
        "unique_schedules": int(len(np.unique(data["schedule"], axis=0))),
    }
