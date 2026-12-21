# 实验复现说明

[返回首页](../README.md) · [报告](report.pdf) · [分组结果](results/)

## 三种运行方式

命令从仓库根目录运行。脚本内部用文件位置解析自带权重和默认输出路径。自定义 `--out` 和 `--weights` 路径按调用时的工作目录解释。

| 目的 | 命令 | 结果 |
|---|---|---|
| 核对报告数字、重画所有图 | `python run_demo.py` | `outputs/`，含表 1–4 与逐种子数据 |
| 从零训练核心对照 | `python train.py` | `runs/core/`，种子 2026，A、E、MSE、GEO |
| 从零训练全部对照 | `python train.py --full` | `runs/full/`，含三个种子的扩展实验 |

```bash
python run_demo.py --weights runs/core --out outputs/core
python run_demo.py --weights runs/full --out outputs/full
```

只运行与已有权重对应的命令。核心模式沿用两项主要对比，输出表 1、表 3 对应行和 A、E 的噪声曲线。全量模式输出表 1–4 和 Refit、Joint 的噪声曲线。为快速检查训练流程，可用 `python train.py --epochs 1 --out runs/smoke`。单轮结果不用于论文指标。

### 权重来源与数值精度

[模型参数](../checkpoints/models.npz)保存了 43 组模型状态，按模型名、训练种子、参数名组织，均为 float32 数组，读取时关闭 pickle。[训练日志](../checkpoints/history.csv)记录表 1 七组模型各 30 轮的训练和验证指标。脚本只从日志绘制训练曲线，测试结果均由前向推理重新计算。

表 1 与表 4 的归档参数来自项目的[独立双精度数值实现](../reference/numeric_core.cjs)，转为 float32 后由 PyTorch 评测。表 2 使用 PyTorch 重新训练的 E 作为冻结网络，表 3 使用 PyTorch 做纯回归。默认复训全部使用 PyTorch。不同浮点精度、依赖版本与 CPU 指令可能使末位数值有差别。

如需沿用表 1 和表 4 的原始双精度计算流程，另装 Node.js 18 或更高版本并运行下方命令。不需要 npm 包。默认演示和默认训练均不调用 Node.js。

```bash
python train.py --full --reference --out runs/reference
python run_demo.py --weights runs/reference --out outputs/reference
```

## 数据、训练与指标

- **合成与隔离**　数据种子 2026。每组四个样本，深弧与浅弧、左偏与右偏分别共享前两段和扰动。2,500 组按组拆为 2,000 / 250 / 250 组。大偏移测试使用独立种子 12027 生成 250 组。脚本检查各集合间的笔迹重合情况。每条轨迹含四段三次贝塞尔曲线，坐标位于单位画布。
- **流式观测**　每条样本有 20 个注视点。每组使用相同的噪声流和离群替换位置，标准条件为 σ = 0.10、离群率 20%，各组抖动系数为 0.75 至 1.25。前 10 步只输入第一段笔迹，第 11 步起输入前两段。生成器提供的离群掩码仅用于训练监督、诊断和绘图。推理输入只有笔迹和眼动。
- **模型接口**　`infer(net, pen, gaze)` 接收形状为 `[B, 1或2, 4, 2]` 和 `[B, T, 2]` 的张量，返回 `[B, 4, 4, 2]` 的控制点、四类 logits 和辅助量。笔迹分支预测前缀偏移，眼动分支按控制点查询注视序列，门控估计可用信息量。输出在[此处](../intentvector/baseline.py)拼接。
- **主干训练**　批量 128，AdamW，余弦学习率调度，梯度范数上限 10。坐标 MSE 权重 1,000，分类交叉熵权重 2。前四分之一训练逐步加入几何项，C⁰ 与 G¹ 最终权重为 600 和 1.5。需要门值监督时，额外以已到达的有效点比例计算二元交叉熵。混合噪声和截断设置见[训练代码](../intentvector/training.py)。
- **几何连续性**　C⁰ 为相邻端点距离平方的均值，G¹ 为沿绘制方向的两个切向量的 1 − cos 均值。四处接缝均包含在内。G¹ 只约束方向，不约束速度大小。报告的平均间距是欧氏距离均值，夹角单位为度。采样折线相交检测只作辅助诊断。
- **指标**　后缀 RMSE 先对每个控制点的二维误差求平方和，再跨后两段的控制点和样本求均值并开平方。底点是第三段终点与第四段起点的均值，横向偏移按笔迹中心与宽度归一化。成对成功要求同前缀的两个目标均分类正确。高置信误判按每千条样本统计，阈值严格大于 90%。

## 报告与源码的对应关系

| 实验 | 控制变量与模型代号 | 存档 |
|---|---|---|
| 表 1，融合方式 | A 仅笔迹、B 拼接、X 逐点注意力、C 加入软意图、D0 加入门控、D 加入门值监督、E 分设查询。训练种子 2026 | [表 1](results/table1_fusion.csv) · [X − B 组重采样](results/paired_bootstrap.csv) |
| 表 2，底点定位 | Refit 为重训 E。Local 关闭全局统计，NoPair 关闭位移差损失，Pair 两者均开启，Joint 按预测幅度融合 NoPair 与 Pair 的位置输出 | [表 2](results/table2_position.csv) · [逐种子](results/extension_by_seed.csv) |
| 表 3，几何约束 | MSE、C0、G1、GEO 四组均使用 E 结构，关闭分类和门值监督。分别加入位置、方向或两项几何损失 | [表 3](results/table3_geometry.csv) · [逐种子](results/geometry_by_seed.csv) |
| 表 4，训练策略 | Mixed 使用混合噪声与 20% 批次随机截断，Fixed 仅改为标准噪声，Full 仅关闭截断 | [表 4](results/table4_strategy.csv) · [逐种子](results/strategy_by_seed.csv) |

表 2–4 分别使用 2026、2027、2028 三个训练种子，表 3 的标准差按样本标准差计算。表 1 的 95% 区间在 250 个测试组上成组重采样 3,000 次，仅反映测试样本变化。两个实验图例固定为测试集第 292 组的深浅弧、第 1349 组的浅弧。单例与总体统计分开报告。

[成对训练](../intentvector/paired.py)在同一类内改变底点，保持笔迹、注视时序及噪声一致。NoPair 也见到配对样本，只关闭位移差损失。模型分别预测底点横向偏移和纵向深度，用有效点比例与抖动强度给位移差损失加权。横向外推范围对深浅弧为 0.140–0.175，对左右偏为 0.205–0.235，均在对应训练区间之外。

## 自动检查

```bash
python -m unittest discover -s tests -v
python run_demo.py
python tests/check_outputs.py
```

第一条检查分组隔离、完全随机眼动、前缀截断、梯度、成对目标与权重组合。最后一条核对随附权重的图像和表格，不能用于断言新训练模型应得到完全相同的数值。[Linux 检查](../.github/workflows/linux.yml)在推送到 main 时运行，也可手动触发。

本地验证环境为 Python 3.13.2、PyTorch 2.12.0+cpu、NumPy 2.4.6、Matplotlib 3.11.1、Pillow 12.2.0。所有图示使用 Matplotlib 自带的 DejaVu Sans 字体，采用 Agg 后端。
