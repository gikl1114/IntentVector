"""CPU training for the pen, fusion, geometry and input-strategy ablations."""

import math
import numpy as np
import torch
from torch.nn import functional as F

from .attention import infer
from .geometry import geometric_loss, point_rmse
from .optim import LocalAdamW
from .checkpoints import GEOMETRY, build

LAYERS = (
    "pen_encoder",
    "eye_encoder",
    "fuse",
    "repair",
    "outputs",
    "cross.q",
    "cross.point_q",
    "cross.key.0",
    "cross.value",
    "cross.relative",
    "condition",
    "reliability.quality.0",
    "reliability.quality.2",
    "cross.task",
)


def random_stream(seed):
    state = seed & 0xFFFFFFFF
    while True:
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        yield state / 4294967296.0


@torch.no_grad()
def initialize(net, seed):
    stream = random_stream(seed)
    modules = dict(net.named_modules())
    for key in LAYERS:
        if key not in modules:
            continue
        module = modules[key]
        n, m = module.in_features, module.out_features
        values = torch.tensor([(next(stream) * 2 - 1) / math.sqrt(n) for _ in range((n + 1) * m)])
        module.weight.copy_(values[: n * m].view(m, n))
        if module.bias is not None:
            module.bias.copy_(values[n * m :])
        if key == "cross.task":
            module.weight.zero_()


def batches(n, stream):
    order = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(next(stream) * (i + 1))
        order[i], order[j] = order[j], order[i]
    for lo in range(0, n, 128):
        yield order[lo : lo + 128], next(stream) < 0.20


def tensors(data):
    return tuple(
        torch.from_numpy(data[key]) for key in ("pen", "gaze", "target", "label", "smooth")
    )


def fit(name, seed, epochs, train, val):
    """Only the two regularizers vary in the four pure-regression experiments."""
    torch.manual_seed(seed)
    net = build(name)
    initialize(net, seed)
    opt = LocalAdamW(net)
    p, g, t, y, s = tensors(train)
    vp, vg, vt, vy, vs = tensors(val)
    valid = torch.from_numpy(~train["outlier"]).float()
    stream = random_stream(seed ^ 7461333)
    records = []
    for epoch in range(1, epochs + 1):
        net.train()
        lr = 0.00035 + 0.002325 * (1 + math.cos(math.pi * (epoch - 1) / epochs))
        ramp = min(1.0, epoch / (epochs * 0.25))
        total = 0.0
        for ix, short in batches(len(p), stream):
            # Still consume the same random draw in the no-truncation control.
            short = short and name != "Full"
            end = 10 if short else 20
            z, logits, aux = infer(net, p[ix, : 1 if short else 2], g[ix, :end])
            mse = F.mse_loss(z, t[ix])
            total += float(mse.detach()) * len(ix)
            loss = 1000 * mse
            if name not in GEOMETRY:
                loss = loss + 2 * F.cross_entropy(logits, y[ix])
            if name != "MSE":
                gap, ang = geometric_loss(z, s[ix])
                loss = loss + ramp * (
                    (600 * gap if name != "G1" else 0.0) + (1.5 * ang if name != "C0" else 0.0)
                )
            if name in ("D", "E", "Mixed", "Fixed", "Full", "Refit"):
                quality = valid[ix, :end].mean(-1, keepdim=True)
                loss = loss + F.binary_cross_entropy(aux["gate"], quality)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {name} at epoch {epoch}")
            net.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
            opt.step(lr)
        net.eval()
        with torch.no_grad():
            z, scores, _ = infer(net, vp, vg)
            gap, angle = geometric_loss(z, vs)
            records.append(
                dict(
                    model=name,
                    seed=seed,
                    epoch=epoch,
                    train_mse=total / len(p),
                    val_mse=float((z - vt).square().mean()),
                    val_accuracy=float((scores.argmax(1) == vy).double().mean()),
                    val_tail_rmse=point_rmse(z[:, 2:], vt[:, 2:]),
                    val_c0=float(gap),
                    val_g1=float(angle),
                )
            )
    return net, records
