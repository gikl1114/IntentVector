"""笔迹与眼动融合。forward 只接收画笔与眼动，诊断信息可选返回。"""

import math
import torch
from torch import nn
from .baseline import IntentNet, FRONT, TAIL, prefix_base, assemble


class PenGazeAttention(nn.Module):
    """8 个控制点查询 T 个注视点。两头各 8 维键、4 维值。"""

    def __init__(self, separate=False):
        super().__init__()
        self.q = nn.Linear(16, 16, bias=False)
        self.point_q = nn.Linear(4, 16)
        self.key = nn.Sequential(nn.Linear(8, 16), nn.Tanh())
        self.value = nn.Linear(8, 8)
        # 在每个头里学习相对位移、位移平方和横纵交叉项的偏置。
        self.relative = nn.Linear(5, 2, bias=False)
        self.task = nn.Linear(16, 16, bias=False) if separate else None
        if separate:
            # 以同一套查询为起点，再学习两个任务分别需要的修正。
            nn.init.zeros_(self.task.weight)

    def forward(self, h, pen_xy, gaze_xy):
        b, t, _ = gaze_xy.shape
        med = gaze_xy.median(dim=1, keepdim=True).values
        center = gaze_xy - med
        dist2 = center.square().sum(-1, keepdim=True)
        time = torch.linspace(-1, 1, t, device=h.device, dtype=h.dtype)[None, :, None].expand(
            b, -1, 1
        )
        # 坐标、相对中位数、归一化时刻、二次时间项、距中位数的距离项和纵向位置平方。
        xy = (gaze_xy - h.new_tensor([0.0, 0.21])) * 4
        token = torch.cat(
            [
                xy,
                center * 4,
                time,
                time.square(),
                torch.log1p(dist2 / 0.17**2),
                xy[..., 1:2].square(),
            ],
            -1,
        )
        k = self.key(token).view(b, t, 2, 8).transpose(1, 2)  # B,H,T,D
        v = self.value(token).view(b, t, 2, 4).transpose(1, 2)
        pos = torch.linspace(-1, 1, 8, device=h.device, dtype=h.dtype)[None, :, None].expand(
            b, -1, 1
        )
        q = self.q(h)[:, None, :] + self.point_q(torch.cat([pen_xy * 3, pos, pos.square()], -1))
        delta = gaze_xy[:, None, :, :] - pen_xy[:, :, None, :]
        rel = torch.cat([delta, delta.square(), delta[..., 0:1] * delta[..., 1:2]], -1)
        bias = self.relative(rel).permute(0, 3, 1, 2)  # B,H,8,T
        # 稳健先验使用中位数降权。远离笔尖本身不构成走神。
        bias = bias - torch.log1p(dist2 / 0.17**2).transpose(1, 2)[:, None, :, :]

        def attend(query):
            query = query.view(b, 8, 2, 8).transpose(1, 2)
            weight = (query @ k.transpose(-1, -2) / math.sqrt(8.0) + bias).softmax(-1)
            context = (weight @ v).mean(dim=2).reshape(b, 8)
            return context, weight

        if self.task is None:
            token_out, w = attend(q)
            return token_out, token_out, w, w
        shift = self.task(h)[:, None, :]
        intent, wi = attend(q + shift)
        shape, ws = attend(q - shift)
        return intent, shape, wi, ws


class Reliability(nn.Module):
    """从画笔特征和眼动分布估计整体可靠度。真实离群标记不进 forward。"""

    def __init__(self):
        super().__init__()
        self.quality = nn.Sequential(nn.Linear(24, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, h, g):
        med = g.median(dim=1, keepdim=True).values
        radius = (g - med).norm(dim=-1)
        change = (g[:, 1:] - g[:, :-1]).norm(dim=-1)
        if g.size(1) == 1:
            change = torch.zeros_like(radius)
        stats = torch.cat(
            [
                g.std(dim=1, unbiased=False) * 4,
                med.squeeze(1) * 3,
                radius.mean(1, keepdim=True) * 3,
                radius.median(1, keepdim=True).values * 3,
                change.mean(1, keepdim=True) * 3,
                (g[..., 1] < 0).float().mean(1, keepdim=True),
            ],
            1,
        )
        return self.quality(torch.cat([h, stats], 1)).sigmoid()


class FusionNet(IntentNet):
    """保留笔迹基线的编码和纠偏路径，加入逐点注意力和可靠性残差门控。"""

    def __init__(self, variant):
        super().__init__(True)
        self.variant = variant
        self.cross = PenGazeAttention(variant == "task")
        # 除 X 外的注意力组共用同样的软意图条件，保证 D/E 只改变查询。
        self.condition = nn.Linear(4, 24, bias=False) if variant != "plain" else None
        self.reliability = Reliability() if variant in ("gate", "task") else None

    def forward(self, pen, gaze, details=False):
        if pen.ndim != 4 or pen.shape[1] not in (1, 2) or tuple(pen.shape[2:]) != (4, 2):
            raise ValueError("Expected pen [B,1 or 2,4,2]")
        if (
            gaze is None
            or gaze.ndim != 3
            or gaze.shape[0] != len(pen)
            or gaze.shape[1] < 1
            or gaze.shape[2] != 2
        ):
            raise ValueError("Expected gaze [B,T,2] with T >= 1")
        base = prefix_base(pen)
        full = pen.size(1) == 2
        origin = pen[:, 0, 0].clone()
        origin[:, 0] = (pen[:, 0, 0, 0] + pen[:, 1, 3, 0]) / 2 if full else 0.5
        pos = base.reshape(len(base), 8, 2) - origin[:, None, :]
        local = (pos.flatten(1) - pen.new_tensor(FRONT)) * 6
        flag = pen.new_full((len(pen), 1), float(full))
        gap = (base[:, 0, 3] - base[:, 1, 0]) * 16
        h = self.pen_encoder(torch.cat([local, flag, gap], 1)).tanh()
        g = gaze - origin[:, None, :]
        zi, zs, wi, ws = self.cross(h, pos, g)
        r = self.reliability(h, g) if self.reliability is not None else h.new_ones((len(h), 1))

        # [h, r*e] 经线性层与 Wp*h+b + r*We*e 完全等价。
        def merge(z):
            e = self.eye_encoder(z).tanh()
            return self.fuse(torch.cat([h, r * e], 1))

        intent = merge(zi)
        logits = self.outputs(intent.tanh())[:, :4]
        shared = intent if self.cross.task is None else merge(zs)
        geo = shared if self.condition is None else shared + self.condition(logits.softmax(1))
        geo = geo.tanh()
        residual = self.outputs(geo)[:, 4:]
        delta = 0.1 * self.repair(torch.cat([h, gap], 1)).reshape(-1, 2, 4, 2)
        tail = (
            0.16 * residual.reshape(-1, 2, 4, 2)
            + origin[:, None, None]
            + pen.new_tensor(TAIL).view(1, 2, 4, 2)
        )
        if details:
            return logits, delta, tail, dict(gate=r, intent=wi, geometry=ws)
        return logits, delta, tail


# 对应报告表 1 的逐步消融。D0 和 D 共享架构，仅训练监督不同。
FUSION = ("A", "B", "X", "C", "D0", "D", "E")


def create(name):
    if name in ("A", "B"):
        return IntentNet(name == "B")
    return FusionNet({"X": "plain", "C": "cross", "D0": "gate", "D": "gate", "E": "task"}[name])


def infer(net, pen, gaze):
    if isinstance(net, FusionNet):
        logits, delta, tail, aux = net(pen, gaze, details=True)
    else:
        logits, delta, tail = net(pen, gaze if net.use_gaze else None)
        aux = {}
    return assemble(pen, delta, tail), logits, aux
