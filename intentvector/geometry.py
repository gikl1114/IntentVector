"""显式几何损失和评测。末段与首段也作为一对接缝计算。"""

import torch
import torch.nn.functional as F


def joins(curves):
    # [B,M,4,2] -> 三个 [B,M,2]，忽略切向量中公共因子 3。
    start, handle1, handle2, end = curves.unbind(dim=2)
    gap = end - start.roll(-1, dims=1)
    incoming = end - handle2
    outgoing = (handle1 - start).roll(-1, dims=1)
    return gap, incoming, outgoing


def geometric_loss(curves, smooth_mask=None):
    """smooth_mask[b,m] 指定第 m 段之后是否为平滑接缝。角点仍参与 C0。"""
    gap, incoming, outgoing = joins(curves)
    c0 = gap.square().sum(-1).mean()
    cos = F.cosine_similarity(incoming, outgoing, dim=-1, eps=1e-5)
    direction = 1 - cos.clamp(-1, 1)
    if smooth_mask is not None:
        direction = (direction * smooth_mask).sum() / smooth_mask.sum().clamp_min(1)
    else:
        direction = direction.mean()
    return c0, direction


def sampled_crossing(curves, intervals=12):
    """用折线近似检测严格相交。排除相邻边、共线和擦边，不能证明拓扑合法。"""
    t = torch.linspace(0, 1, intervals + 1, device=curves.device, dtype=curves.dtype)
    u = 1 - t
    weights = torch.stack([u**3, 3 * u * u * t, 3 * u * t * t, t**3], dim=1)
    points = weights @ curves
    start = points[:, :, :-1].flatten(1, 2)
    end = points[:, :, 1:].flatten(1, 2)
    count = start.shape[1]
    i, j = torch.triu_indices(count, count, offset=2, device=curves.device)
    keep = (i != 0) | (j != count - 1)
    i, j = i[keep], j[keep]

    def side(a, b, c):
        ab, ac = b - a, c - a
        return ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0]

    a, b, c, d = start[:, i], end[:, i], start[:, j], end[:, j]
    opposite1 = side(a, b, c) * side(a, b, d) < 0
    opposite2 = side(c, d, a) * side(c, d, b) < 0
    return (opposite1 & opposite2).any(dim=1)


def point_rmse(prediction, target):
    # 每个二维控制点先求平方欧氏距离，再跨样本和控制点取均值、开根号。
    return (prediction - target).square().sum(-1).mean().sqrt().item()


@torch.no_grad()
def metrics(prediction, logits, target, label, smooth):
    gap, u, v = joins(prediction)
    gap = gap.norm(dim=-1)
    valid = (u.norm(dim=-1) > 1e-5) & (v.norm(dim=-1) > 1e-5)
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    dot = (u * v).sum(-1)
    angle = torch.rad2deg(torch.atan2(cross.abs(), dot))
    # 平滑位置只评估同向程度。尖角单独比较与目标转角的差。
    _, tu, tv = joins(target)
    ref = torch.rad2deg(
        torch.atan2((tu[..., 0] * tv[..., 1] - tu[..., 1] * tv[..., 0]).abs(), (tu * tv).sum(-1))
    )
    corners = valid & ~smooth
    regular = valid & smooth
    return {
        "n": len(label),
        "accuracy": (logits.argmax(-1) == label).float().mean().item(),
        "prefix_rmse": point_rmse(prediction[:, :2], target[:, :2]),
        "tail_rmse": point_rmse(prediction[:, 2:], target[:, 2:]),
        "gap": gap.mean().item(),
        "internal_gap": gap[:, :-1].mean().item(),
        "closure": gap[:, -1].mean().item(),
        "angle_deg": angle[regular].mean().item() if regular.any() else float("nan"),
        "corner_mae_deg": (angle - ref).abs()[corners].mean().item() if corners.any() else None,
        "degenerate": (~valid).float().mean().item(),
        "crossing": sampled_crossing(prediction).float().mean().item(),
    }
