"""复用同一随机种子和按组划分，训练只在训练组上改变噪声。"""

import numpy as np
from .synthetic import simulate, make_dataset
from .audit import audit

NOISE = [
    (0.1, 0.2),
    (0.1, 0.0),
    (0.1, 0.4),
    (0.1, 0.6),
    (0.1, 0.8),
    (0.1, 1.0),
    (0.05, 0.2),
    (0.2, 0.2),
]
PROB = [0.50, 0.06, 0.08, 0.08, 0.06, 0.10, 0.06, 0.06]


def subset(d, split):
    return {k: v[d["split"] == split] for k, v in d.items()}


def training_data(data):
    train = subset(data, "train")
    rows = np.lexsort((train["label"], train["group_id"])).reshape(-1, 4)
    # 固定每个组的条件，所有模型用同一版训练数据，不做测试集选参。
    levels = np.repeat(np.arange(len(PROB)), np.rint(np.array(PROB) * len(rows)).astype(int))
    np.random.default_rng(7704).shuffle(levels)
    for ix, code in zip(rows, levels):
        if code:
            vals, mask, _, _ = simulate(
                train["target"][ix], 2026, int(train["group_id"][ix[0]]), 20, *NOISE[code]
            )
            train["gaze"][ix] = vals
            train["outlier"][ix] = mask
    return train


def datasets():
    data = make_dataset()
    unseen = make_dataset(groups=250, seed=12027, extreme=True)
    counts = audit(data)["counts"]
    assert counts == {"train": 8000, "val": 1000, "test": 1000}
    audit(unseen, True)
    groups = [set(map(bytes, subset(data, k)["pen"])) for k in counts] + [
        set(map(bytes, unseen["pen"]))
    ]
    for i, group in enumerate(groups):
        for previous in groups[:i]:
            assert group.isdisjoint(previous)
    return data, unseen
