"""四分类的紧凑双分支网络。所有坐标参考系都由已到达的输入确定。"""

import torch
from torch import nn

# 用同一条中性弧线做坐标中心化，四个类别共用。尾部预测会加回坐标原点。
FRONT = [
    -0.34,
    0,
    -0.34,
    -0.17,
    -0.19,
    -0.32,
    0,
    -0.32,
    0,
    -0.32,
    0.19,
    -0.32,
    0.34,
    -0.17,
    0.34,
    0,
]
TAIL = [0.34, 0, 0.34, 0.13, 0.19, 0.25, 0, 0.25, 0, 0.25, -0.19, 0.25, -0.34, 0.13, -0.34, 0]


def prefix_base(pen):
    if pen.shape[1] == 2:
        return pen
    # 第二段尚未收到时，仅用第一段镜像占位。标志位通知模型当前进度。
    right = pen.flip(2).clone()
    right[..., 0] = 1 - right[..., 0]
    return torch.cat([pen, right], 1)


def assemble(pen, offset, tail):
    return torch.cat([prefix_base(pen) + offset, tail], dim=1)


class IntentNet(nn.Module):
    def __init__(self, use_gaze=True):
        super().__init__()
        self.use_gaze = use_gaze
        self.pen_encoder = nn.Linear(19, 16)
        self.eye_encoder = nn.Linear(8, 10)
        self.fuse = nn.Linear(26, 24)
        self.repair = nn.Linear(18, 16)
        self.outputs = nn.Linear(24, 20)  # 前4个值是意图 logits，后16个是后缀坐标残差

    def pool_gaze(self, gaze, origin):
        """中位数距离抑制异常点，三个软时间窗保留位置随时间的变化。"""
        median = gaze.median(dim=1).values
        distance = (gaze - median[:, None]).square().sum(-1, keepdim=True)
        t = torch.linspace(0, 1, gaze.size(1), device=gaze.device, dtype=gaze.dtype)[None, :, None]
        window = -0.5 * ((t - gaze.new_tensor([0.2, 0.5, 0.8])) / 0.19) ** 2
        weights = (window - torch.log1p(distance / 0.17**2)).softmax(1)
        xy = weights.transpose(1, 2) @ (gaze - origin[:, None])
        location = torch.cat([xy, (median - origin)[:, None]], dim=1)
        reference = gaze.new_tensor([[0.14, 0.19], [0, 0.24], [-0.14, 0.19], [0, 0.22]])
        return ((location - reference) * 6).flatten(1)

    def forward(self, pen, gaze=None):
        if pen.ndim != 4 or pen.shape[1] not in (1, 2) or pen.shape[2:] != (4, 2):
            raise ValueError("pen must have shape [B,1 or 2,4,2]")
        full = pen.shape[1] == 2
        origin = pen[:, 0, 0].clone()
        origin[:, 0] = (pen[:, 0, 0, 0] + pen[:, 1, 3, 0]) / 2 if full else 0.5
        base = prefix_base(pen)
        local = base - origin[:, None, None] - pen.new_tensor(FRONT).view(1, 2, 4, 2)
        gap = (base[:, 0, 3] - base[:, 1, 0]) * 16
        flag = pen.new_full((len(pen), 1), float(full))
        h = self.pen_encoder(torch.cat([6 * local.flatten(1), flag, gap], 1)).tanh()
        if self.use_gaze:
            if (
                gaze is None
                or gaze.ndim != 3
                or len(gaze) != len(pen)
                or gaze.size(1) < 1
                or gaze.size(2) != 2
            ):
                raise ValueError("gaze must be [B,T,2], T>=1")
            eye = self.eye_encoder(self.pool_gaze(gaze, origin)).tanh()
        else:
            eye = h.new_zeros((len(pen), 10))
        fused = self.fuse(torch.cat([h, eye], dim=1)).tanh()
        scores = self.outputs(fused)
        delta = 0.10 * self.repair(torch.cat([h, gap], 1)).reshape(-1, 2, 4, 2)
        tail = (
            0.16 * scores[:, 4:].reshape(-1, 2, 4, 2)
            + origin[:, None, None]
            + pen.new_tensor(TAIL).view(1, 2, 4, 2)
        )
        return scores[:, :4], delta, tail
