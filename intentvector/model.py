"""全局眼动统计与底点回归。冻结逐点注意力网络，独立训练分类和位置分支。"""

import torch
from torch import nn
from .attention import create, infer as reference_infer


def frame(pen):
    """Only observed input is used. Partial strokes do not expose the right endpoint."""
    left = pen[:, 0, 0]
    if pen.shape[1] == 1:
        return torch.stack([torch.full_like(left[:, 0], 0.5), left[:, 1]], 1), torch.ones_like(
            left[:, :1]
        )
    right = pen[:, 1, 3]
    return (left + right) / 2, ((right[:, :1] - left[:, :1]) / 0.68).clamp(0.5, 1.5)


def bottom(curves):
    return (curves[:, 2, 3] + curves[:, 3, 0]) * 0.5


def gaze_stats(gaze, center, scale):
    """A global branch. Location, dispersion, clipping and coarse temporal distribution."""
    g = (gaze - center[:, None]) / torch.cat([scale, torch.ones_like(scale)], 1)[:, None]
    spread = g.std(1, unbiased=False)
    med = g.median(1).values
    mean = g.mean(1)
    centered = g - mean[:, None]
    cov = (centered[..., 0] * centered[..., 1]).mean(1, keepdim=True)
    t = torch.linspace(-1, 1, g.shape[1], device=g.device, dtype=g.dtype)[None, :, None]
    dt = (g * t).mean(1)
    # Broad pooling remains useful when local distance-based weights become unreliable.
    windows = -0.5 * ((t - g.new_tensor([-0.68, 0.0, 0.68])) / 0.38).square()
    dist = (g - med[:, None]).square().sum(-1, keepdim=True)
    soft = (windows - torch.log1p(dist / 0.18**2)).softmax(1)
    pool = (soft.transpose(1, 2) @ g).flatten(1)
    pooled = (windows.softmax(1).expand(len(g), -1, -1).transpose(1, 2) @ g).flatten(1)
    loc = torch.cat([mean, med, pool, pooled], 1)
    loc = (loc - g.new_tensor([0.0, 0.20]).repeat(8)) * 5.0
    clip = torch.cat(
        [(gaze <= 1e-6).to(g.dtype).mean(1), (gaze >= 1.0 - 1e-6).to(g.dtype).mean(1)], 1
    )
    return torch.cat([loc, (spread - 0.18) * 6.0, cov * 24.0, dt * 8.0, clip * 5.0], 1)


def mlp(n, out):
    return nn.Sequential(
        nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, out)
    )


class IntentVector(nn.Module):
    """仅接受已到达的画笔和眼动。返回的 dx 以笔迹宽度归一化。"""

    def __init__(self, use_stats=True, blend=False):
        super().__init__()
        self.base = create("E").requires_grad_(False)
        self.use_stats = use_stats
        self.intent = mlp(21 + 25, 4)
        self.position = mlp(21 + 25, 2)
        self.central = mlp(21 + 25, 2) if blend else None

    @torch.no_grad()
    def features(self, pen, gaze):
        pred, logits, aux = reference_infer(self.base, pen, gaze)
        center, scale = frame(pen)
        old = bottom(pred) - center
        old = torch.cat([old[:, :1] / scale, old[:, 1:]], 1)
        pos = gaze - center[:, None]
        # Averaging over eight pen queries, preserving two heads per task.
        contexts = []
        for key in ("intent", "geometry"):
            w = aux[key].mean(2)
            contexts.append(((w @ pos - pos.new_tensor([0.0, 0.2])) * 5.0).flatten(1))
        top = (pen[:, 0, 3] - center) * 5.0
        progress = center.new_full((len(pen), 1), float(pen.shape[1] == 2))
        local = torch.cat(
            [
                logits.clamp(-12.0, 12.0) / 4.0,
                aux["gate"],
                *contexts,
                top,
                (center - 0.5) * 24.0,
                (scale - 1.0) * 10.0,
                progress,
                (old - old.new_tensor([0.0, 0.24])) * 6.0,
            ],
            1,
        )
        global_info = gaze_stats(gaze, center, scale)
        if not self.use_stats:
            global_info = torch.zeros_like(global_info)
        return torch.cat([local, global_info], 1), pred, logits, aux, center, scale

    def heads(self, features):
        logits = self.intent(features)
        # Continuous regression. The last layer is linear, with no training-range clipping.
        shift = self.position(features) * 0.12 + features.new_tensor([0.0, 0.24])
        if self.central is not None:
            ordinary = self.central(features) * 0.12 + features.new_tensor([0.0, 0.24])
            # Upper bounds from the TRAINING generator, soft family assignment.
            limit = 0.12 + 0.065 * logits.softmax(1)[:, 2:].sum(1)
            # The last quarter of the training support transitions to the paired fit.
            w = ((shift[:, 0].abs() / limit - 0.75) / 0.25).clamp(0.0, 1.0)
            shift = torch.lerp(ordinary, shift, w[:, None])
        return logits, shift

    def forward(self, pen, gaze, *, use_position=True, use_intent=True):
        x, old, old_logits, aux, center, scale = self.features(pen, gaze)
        logits, xy = self.heads(x)
        if not use_intent:
            logits = old_logits
        pred = old.clone()
        if use_position:
            point = center + torch.cat([xy[:, :1] * scale, xy[:, 1:]], 1)
            # Move both copies of the bottom and propagate the change into the handles.
            # Vertical sides stay vertical. The two bottom handles stay horizontal.
            change = point - bottom(old)
            for seg, joint, near, far in ((2, 3, 2, 1), (3, 0, 1, 2)):
                pred[:, seg, joint] = point
                pred[:, seg, near, 0] = old[:, seg, near, 0] + 0.45 * change[:, 0]
                pred[:, seg, near, 1] = point[:, 1]
                pred[:, seg, far, 1] = old[:, seg, far, 1] + 0.55 * change[:, 1]
        aux["dx"] = (bottom(pred)[:, 0] - center[:, 0]) / scale[:, 0]
        return pred, logits, aux


def infer(net, pen, gaze, **options):
    if isinstance(net, IntentVector):
        return net(pen, gaze, **options)
    return reference_infer(net, pen, gaze)
