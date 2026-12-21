"""小型 CPU AdamW 与 CSV 写入。"""

import torch, math, csv


class LocalAdamW:
    """固定 beta 的 AdamW，仅用 CPU 张量原地更新，无编译器或优化器插件。"""

    def __init__(self, model):
        self.state = [(p, torch.zeros_like(p), torch.zeros_like(p)) for p in model.parameters()]
        self.step_id = 0

    @torch.no_grad()
    def step(self, lr):
        self.step_id += 1
        b1, b2 = 0.9, 0.999
        step_size = lr / (1 - b1**self.step_id)
        correction = math.sqrt(1 - b2**self.step_id)
        for p, m, v in self.state:
            if p.grad is None:
                continue
            p.mul_(1 - lr * 1e-4)
            m.lerp_(p.grad, 1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            denom = v.sqrt().div_(correction).add_(1e-8)
            p.addcdiv_(m, denom, value=-step_size)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
