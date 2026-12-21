"""四类轮廓。所有随机几何参数在同一对样本生成前确定。"""

import numpy as np

LETTERS = "ABCD"
NAMES = ("深弧", "浅弧", "底点偏左", "底点偏右")
EN = ("Deep", "Shallow", "Left", "Right")
PAIRS = ("AB", "CD")


def bezier(points, t):
    t = np.asarray(t, dtype=float)
    u = 1 - t
    return np.stack([u**3, 3 * u * u * t, 3 * u * t * t, t**3], axis=-1) @ points


def quarter(a, corner, b, k):
    a, c, b = np.asarray([a, corner, b], dtype=float)
    return np.stack([a, a + k[0] * (c - a), b + k[1] * (c - b), b])


def shape(top, bottom, k):
    """每个接缝两侧各存一个端点，C0 不靠渲染器补线。"""
    left, right = (0.16, 0.48), (0.84, 0.48)
    path = np.stack(
        [
            quarter(left, (left[0], top[1]), top, k[0]),
            quarter(top, (right[0], top[1]), right, k[1]),
            quarter(right, (right[0], bottom[1]), bottom, k[2]),
            quarter(bottom, (left[0], bottom[1]), left, k[3]),
        ]
    )
    return path


def four_shapes(rng, extreme=False):
    scale = rng.uniform(0.92, 1.08, 2)
    shift = rng.uniform(-0.03, 0.03, 2)
    paths, offsets = [], []
    for family, (x, y) in enumerate(((0.50, 0.16), (0.31, 0.22))):
        top = (x + rng.uniform(-0.037, 0.037), y + rng.uniform(-0.035, 0.035))
        k = rng.uniform(0.47, 0.635, (4, 2))
        # 同一套随机数可构造常规区间和未见的偏移区间。
        z, z2 = rng.uniform(-1, 1, 2)
        if family == 0:
            u = z * 0.12 if not extreme else np.copysign(0.14 + 0.035 * abs(z), z)
            bottoms = [(u, rng.uniform(0.74, 0.865)), (u, rng.uniform(0.55, 0.68))]
        else:
            depth = rng.uniform(0.69, 0.86)
            a, b = (0.085, 0.185) if not extreme else (0.205, 0.235)
            bottoms = [(-a - (b - a) * abs(z), depth), (a + (b - a) * abs(z2), depth)]
        for dx, bottom_y in bottoms:
            path = shape(top, (0.5 + dx, bottom_y), k)
            paths.append((path - 0.5) * scale + 0.5 + shift)
            offsets.append(dx)
    return np.asarray(paths, dtype=np.float32), offsets


def pen_noise(rng, strength):
    err = np.zeros((2, 4, 2))

    def delta(lo, hi):
        angle = rng.uniform(0, 2 * np.pi)
        return strength * rng.uniform(lo, hi) * np.array([np.cos(angle), np.sin(angle)])

    err[rng.integers(2), rng.integers(1, 3)] = delta(0.045, 0.115)
    err[1, 0] = delta(0.025, 0.065)
    return err


def simulate(target, seed, gid, steps, sigma_gaze, p_outlier):
    """每组独立随机流。噪声扫描只需重建测试组，组内四条样本共享噪声。"""
    rng = np.random.default_rng([seed, int(gid), 5301])
    w = rng.dirichlet([6, 12, 6])
    if rng.random() < 0.20:  # 偶尔跳过一侧锚点
        w[rng.choice([0, 2])] = 0
        w /= w.sum()
    counts = rng.multinomial(steps - 1, w)
    counts[1] += 1
    order = np.repeat(np.arange(3), counts)
    if rng.random() < 0.25:  # 短暂回看已画弧线
        start = rng.integers(0, steps - 1)
        order[start : start + max(1, steps // 10)] = 3
    anchors = np.stack(
        [
            bezier(target[:, 2], 0.55),
            target[:, 2, 3],
            bezier(target[:, 3], 0.45),
            bezier(target[:, 0], 0.65),
        ],
        axis=1,
    )
    factor = rng.uniform(0.75, 1.25)
    noisy = anchors[:, order] + sigma_gaze * factor * rng.standard_normal((steps, 2))
    priority = rng.permutation(steps)
    if rng.random() < 0.55:  # 走神可连续出现；保持不同离群率下替换位置嵌套
        length = max(2, steps // 5)
        start = rng.integers(0, steps - length + 1)
        block = np.arange(start, start + length)
        priority = np.r_[block, priority[~np.isin(priority, block)]]
    mask = np.zeros(steps, dtype=bool)
    mask[priority[: round(steps * p_outlier)]] = True
    noisy[:, mask] = rng.random((steps, 2))[mask]
    return np.clip(noisy, 0, 1), mask, order, factor


def make_dataset(
    groups=2500, steps=20, seed=2026, sigma_gaze=0.10, p_outlier=0.20, pen_scale=1.0, extreme=False
):
    if groups < 10 or steps < 4 or seed < 0:
        raise ValueError("groups >= 10, steps >= 4 and seed >= 0 required")
    if (
        not np.isfinite([sigma_gaze, p_outlier, pen_scale]).all()
        or sigma_gaze < 0
        or pen_scale < 0
        or not 0 <= p_outlier <= 1
    ):
        raise ValueError("Invalid noise parameters")
    geom, hand, split_rng, row_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    n = groups * 4
    target = np.empty((n, 4, 4, 2), np.float32)
    pen = np.empty((n, 2, 4, 2), np.float32)
    gaze = np.empty((n, steps, 2), np.float32)
    outlier = np.empty((n, steps), bool)
    schedule = np.empty((n, steps), np.int8)
    offset, factor = np.empty((2, n), np.float32)
    label = np.tile(np.arange(4, dtype=np.int64), groups)
    smooth = np.ones((n, 4), dtype=bool)
    for gid in range(groups):
        s = slice(4 * gid, 4 * gid + 4)
        target[s], offset[s] = four_shapes(geom, extreme)
        pen[s] = np.clip(target[s, :2] + pen_noise(hand, pen_scale), 0, 1)
        gaze[s], outlier[s], schedule[s], factor[s] = simulate(
            target[s], seed, gid, steps, sigma_gaze, p_outlier
        )
    group_id = np.repeat(np.arange(groups, dtype=np.int64), 4)
    parts = np.full(groups, "train", dtype="<U5")
    perm = split_rng.permutation(groups)
    size = groups // 10
    parts[perm[:size]], parts[perm[size : 2 * size]] = "test", "val"
    if extreme:
        parts[:] = "ood"
    data = dict(
        pen=pen,
        gaze=gaze,
        target=target,
        label=label,
        group_id=group_id,
        split=parts[group_id],
        outlier=outlier,
        smooth=smooth,
        dx=offset,
        schedule=schedule,
        noise_factor=factor,
    )
    ix = row_rng.permutation(n)
    return {key: array[ix] for key, array in data.items()}


def resample(test, seed, sigma_gaze, p_outlier):
    result = np.empty_like(test["gaze"])
    rows = np.lexsort((test["label"], test["group_id"])).reshape(-1, 4)
    for rr in rows:
        result[rr] = simulate(
            test["target"][rr],
            seed,
            test["group_id"][rr[0]],
            result.shape[1],
            sigma_gaze,
            p_outlier,
        )[0]
    return result
