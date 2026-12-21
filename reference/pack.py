"""为独立的纯数值计算生成输入文件，无需 torch。"""

import numpy as np

FRONT = np.array(
    [-0.34, 0, -0.34, -0.17, -0.19, -0.32, 0, -0.32, 0, -0.32, 0.19, -0.32, 0.34, -0.17, 0.34, 0],
    "f",
).reshape(1, 2, 4, 2)
TAIL = np.array(
    [0.34, 0, 0.34, 0.13, 0.19, 0.25, 0, 0.25, 0, 0.25, -0.19, 0.25, -0.34, 0.13, -0.34, 0], "f"
).reshape(1, 2, 4, 2)


def features(pen, gaze):
    n, t = len(pen), gaze.shape[1]
    full = pen.shape[1] == 2
    origin = pen[:, 0, 0].copy()
    origin[:, 0] = (pen[:, 0, 0, 0] + pen[:, 1, 3, 0]) / 2 if full else 0.5
    if not full:
        right = pen[:, :, ::-1].copy()
        right[..., 0] = 1 - right[..., 0]
        pen = np.concatenate([pen, right], 1)
    rel = (pen - origin[:, None, None] - FRONT) * 6
    gap = (pen[:, 0, 3] - pen[:, 1, 0]) * 16
    median = np.partition(gaze, (t - 1) // 2, axis=1)[:, (t - 1) // 2]
    distance = np.sum((gaze - median[:, None]) ** 2, axis=2, keepdims=True)
    time = np.linspace(0, 1, t, dtype="f")[None, :, None]
    kernel = np.exp(-0.5 * ((time - np.array([0.2, 0.5, 0.8], "f")) / 0.19) ** 2) / (
        1 + distance / 0.17**2
    )
    kernel /= kernel.sum(axis=1, keepdims=True)
    xy = kernel.transpose(0, 2, 1) @ (gaze - origin[:, None])
    points = np.concatenate([xy, (median - origin)[:, None]], axis=1)
    eye = (points - np.array([[0.14, 0.19], [0, 0.24], [-0.14, 0.19], [0, 0.22]], "f")) * 6
    return np.column_stack(
        [
            rel.reshape(n, 16),
            np.full(n, int(full), "f"),
            gap,
            eye.reshape(n, 8),
            pen.reshape(n, 16),
            (TAIL + origin[:, None, None]).reshape(n, 16),
        ]
    )


def pack(d):
    p, g = d["pen"], d["gaze"]
    a = features(p, g)
    b = features(p[:, :1], g[:, :10])
    valid = ~d["outlier"]
    return np.column_stack(
        [
            a,
            b,
            d["target"].reshape(-1, 32),
            d["label"],
            g.reshape(-1, 40),
            valid.mean(1),
            valid[:, :10].mean(1),
        ]
    ).astype("<f4")
