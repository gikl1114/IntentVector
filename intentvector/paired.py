"""Counterfactual training: shared noise and pen, different signed bottom positions."""

import math
import torch
import torch.nn.functional as F

from .model import IntentVector, frame, bottom
from .optim import LocalAdamW


def anchors(target, order):
    def at(curve, t):
        u = 1.0 - t
        coeff = curve.new_tensor([u**3, 3 * u * u * t, 3 * u * t * t, t**3])
        return (curve * coeff[None, :, None]).sum(1)

    points = torch.stack(
        [at(target[:, 2], 0.55), target[:, 2, 3], at(target[:, 3], 0.45), at(target[:, 0], 0.65)], 1
    )
    return torch.gather(points, 1, order[..., None].expand(-1, -1, 2))


def counterfactual(target, dx, labels):
    """Reflect within each training interval; same class, noise, pen and arrival schedule."""
    shifted = torch.where(labels < 2, -dx, dx.sign() * (0.270 - dx.abs()))
    new = target.clone()
    center = (target[:, 0, 0, 0] + target[:, 1, 3, 0]) * 0.5
    scale = (target[:, 1, 3, 0] - target[:, 0, 0, 0]) / 0.68
    xnew = center + shifted * scale
    # Keep the two handle ratios from the training shape.
    for seg, joint, near, side in ((2, 3, 2, 0), (3, 0, 1, 3)):
        end = target[:, seg, side, 0]
        frac = (target[:, seg, near, 0] - end) / (target[:, seg, joint, 0] - end)
        new[:, seg, joint, 0] = xnew
        new[:, seg, near, 0] = end + frac * (xnew - end)
    assert (shifted[labels < 2].abs() <= 0.120001).all()
    assert (
        (shifted[labels >= 2].abs() >= 0.084999) & (shifted[labels >= 2].abs() <= 0.185001)
    ).all()
    return new, shifted


def training_set(d):
    assert set(d["split"]) == {"train"}
    p, target, y, dx, order, mask, factor = [
        torch.from_numpy(d[k])
        for k in ("pen", "target", "label", "dx", "schedule", "outlier", "noise_factor")
    ]
    alt, dx2 = counterfactual(target, dx, y)
    a = anchors(target, order.long())
    b = anchors(alt, order.long())
    center, scale = frame(p)
    off = bottom(target) - center
    torch.testing.assert_close(off[:, 0] / scale[:, 0], dx, atol=1e-6, rtol=0)
    return p, a, b, mask, factor, y, dx, dx2, off[:, 1]


def sample_epoch(data, generator):
    p, a, b, mask, factor, *_ = data
    n = len(p)
    # Keep the base model's training schedules and outlier indices. On a subset, use stronger jitter.
    u = torch.rand(n, generator=generator)
    base = torch.full((n,), 0.10)
    base[u < 0.08] = 0.05
    noisy = u > 0.60
    base[noisy] = 0.15 + 0.35 * torch.rand(int(noisy.sum()), generator=generator)
    jitter = torch.randn(a.shape, generator=generator) * (base * factor)[:, None, None]
    stray = torch.rand(a.shape, generator=generator)

    def corrupt(x):
        return torch.where(mask[..., None], stray, (x + jitter).clamp(0.0, 1.0))

    return corrupt(a), corrupt(b), base


def fit_head(name, seed, epochs, base, mixed):
    """Use a fixed base network; all three variants see identical pairs in identical order."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng = torch.Generator().manual_seed(10000 + seed)
    net = IntentVector(use_stats=name != "Local")
    net.base.load_state_dict(base.state_dict())
    opt = LocalAdamW(torch.nn.ModuleList([net.intent, net.position]))
    dataset = training_set(mixed)
    p, _, _, mask, _, y, dx, dx2, dy = dataset
    n = len(p)
    for epoch in range(1, epochs + 1):
        eyes, other, sigma = sample_epoch(dataset, rng)
        lr = 0.00030 + 0.00235 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs))
        net.train()
        net.base.eval()
        for idx in torch.randperm(n, generator=rng).split(128):
            short = torch.rand((), generator=rng).item() < 0.20
            length = 10 if short else 20
            hand = p[idx, : 1 if short else 2]
            gb = torch.cat([eyes[idx, :length], other[idx, :length]], 0)
            x, *_ = net.features(hand.repeat(2, 1, 1, 1), gb)
            logits, xy = net.heads(x)
            refx = torch.cat([dx[idx], dx2[idx]])
            refy = dy[idx].repeat(2)
            ce = F.cross_entropy(logits, y[idx].repeat(2))
            # Regress the signed offset and depth, not the intent label or an offset bin.
            loc = ((xy[:, 0] - refx).square() + (xy[:, 1] - refy).square()).mean()
            diff = xy[: len(idx), 0] - xy[len(idx) :, 0]
            w = (1.0 - mask[idx, :length].float().mean(1)) ** 2 * (0.10 / sigma[idx]).clamp(
                max=1.0
            ) ** 2
            secant = (w * (diff - dx[idx] + dx2[idx]).square()).mean()
            loss = ce + 95 * loc + (0.0 if name == "NoPair" else 90.0) * secant
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            net.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
            opt.step(lr)

    return net.eval()


def blend(pair, ordinary):
    """The classifier and paired head come from Pair; use the ordinary head for small offsets."""
    joint = IntentVector(blend=True)
    for k, value in pair.base.state_dict().items():
        torch.testing.assert_close(value, ordinary.base.state_dict()[k], rtol=0, atol=0)
    joint.base.load_state_dict(pair.base.state_dict())
    joint.intent.load_state_dict(pair.intent.state_dict())
    joint.position.load_state_dict(pair.position.state_dict())
    joint.central.load_state_dict(ordinary.position.state_dict())
    return joint.eval()
