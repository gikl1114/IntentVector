# IntentVector · 眼动引导的矢量轨迹补全

[在线演示](https://gikl1114.github.io/IntentVector/) · [技术报告](docs/report.pdf) · [实验与复现](docs/reproduction.md)

**同样的起笔，接下来要画深弧还是浅弧？** IntentVector 结合笔迹和注视点判断绘制意图，补全可编辑的贝塞尔曲线。

![左图只看笔迹，中图和右图根据不同的注视点分别补全深弧和浅弧](assets/demo.gif)

左图只看笔迹，给出同一个结果。中图和右图加入不同的眼动轨迹，分别补出深弧和浅弧。

以下结果来自合成笔迹和模拟眼动的两组对照实验。

- **意图识别**　加入眼动后，标准测试集准确率从 **50.0%** 提升至 **96.7%**。
- **曲线接缝**　加入位置和切线方向约束后，平均接缝间距缩小 **51.7%**。

<details>
<summary>查看意图识别、接缝、眼动噪声和训练曲线对比图</summary>

![同一段笔迹在两组视线引导下的补全结果](assets/ambiguity.png)

![加入几何约束前后的接缝放大对比](assets/geometry.png)

![眼动抖动与离群点比例对意图识别准确率的影响](assets/noise.png)

![训练误差和验证误差随训练轮次的变化](assets/training.png)

[查看各组实验数据](docs/results/)

</details>

## 运行演示

使用 Python 3.11–3.13，在项目根目录运行以下命令。项目已附模型权重，使用 CPU 即可。

```bash
python -m pip install -r requirements.txt
python run_demo.py
```

运行后打开 `outputs/demo.gif` 查看预测结果。离线浏览交互演示可直接打开 `docs/index.html`。
