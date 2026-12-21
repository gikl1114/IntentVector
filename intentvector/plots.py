"""Headless comparison figures. All panels use the actual test-set inputs and predictions."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import PercentFormatter
from PIL import Image

from .evaluate import predict
from .synthetic import bezier, EN

INK = "#1e293b"
MUTED = "#64748b"
LINE = "#e2e8f0"
PREDICTION = "#2563eb"
VIOLET = "#764ba2"
DAMAGED = "#f5576c"
BLUE = "#0ea5e9"
RED = "#ef4444"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelcolor": MUTED,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.solid_capstyle": "round",
    "figure.facecolor": "white",
    "axes.edgecolor": LINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
}


def sample(data, group, *classes):
    rows = [
        int(np.flatnonzero((data["group_id"] == group) & (data["label"] == c))[0]) for c in classes
    ]
    return {k: v[rows] for k, v in data.items()}


def draw(ax, curves, color, lw=2.5, ls="-", stop=1.0, z=3):
    for points in curves:
        xy = bezier(points, np.linspace(0, stop, 220))
        ax.plot(*xy.T, color=color, lw=lw, ls=ls, zorder=z)


def canvas(ax):
    ax.set(xlim=(-0.025, 1.025), ylim=(1.025, -0.025), xticks=[], yticks=[], aspect="equal")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(LINE)


def legend(fig, items, y=0.05):
    handles = [Line2D([], [], color=color, label=name, **opts) for name, color, opts in items]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        ncol=len(items),
        columnspacing=1.35,
        handletextpad=0.45,
        fontsize=10.7,
    )


def save(fig, path):
    fig.savefig(path, dpi=145)
    plt.close(fig)


def input_example(models, test, out):
    data = sample(test, 292, 0, 1)
    pen = data["pen"][0]
    np.testing.assert_array_equal(pen, data["pen"][1])
    frames = []
    fig = plt.figure(figsize=(11.5, 5.15), dpi=96)
    legend(
        fig,
        [
            ("Damaged pen", DAMAGED, dict(lw=2.3)),
            ("Target", INK, dict(ls="--", lw=1.7)),
            ("Pen only", VIOLET, dict(lw=2.8)),
            ("Fusion", PREDICTION, dict(lw=2.8)),
            ("Gaze", BLUE, dict(marker="o", ls="")),
            ("Outlier", RED, dict(marker="x", ls="", mew=1.8)),
        ],
        0.062,
    )
    title = fig.text(0.036, 0.925, "", weight="bold", fontsize=16)
    counter = fig.text(0.967, 0.928, "", ha="right", fontsize=12, color=MUTED)
    axes = [fig.add_axes([0.027 + 0.322 * j, 0.202, 0.303, 0.646]) for j in range(3)]
    details = [
        fig.text(0.1785 + 0.322 * j, 0.142, "", ha="center", weight="bold", fontsize=12)
        for j in range(3)
    ]
    # Draw each new pen segment progressively. Only completed segments go to the model.
    timeline = [(0, k / 6) for k in range(1, 7)] + [(n, 0) for n in range(1, 11)]
    timeline += [(10, k / 6) for k in range(1, 7)] + [(n, 0) for n in range(11, 21)] + [(20, 1)]
    durations = []
    for steps, partial in timeline:
        show_truth = steps == 20 and partial > 0
        complete = 0 if steps == 0 else 1 if steps <= 10 else 2
        title.set_text(
            "Same pen, different gaze" if not show_truth else "One prefix, two different targets"
        )
        counter.set_text(f"{complete} / 2 pen segments     {steps:02d} / 20 gaze points")
        if complete:
            a, la = predict(models["A", 2026], data, steps)
            b, lb = predict(models["E", 2026], data, steps)
            np.testing.assert_allclose(a[0].numpy(), a[1].numpy(), atol=1e-6)
        for j, ax in enumerate(axes):
            ax.clear()
            canvas(ax)
            row = max(0, j - 1)
            color = VIOLET if j == 0 else PREDICTION
            if show_truth:
                targets = data["target"] if j == 0 else data["target"][row : row + 1]
                for target in targets:
                    draw(ax, target, INK, 1.8, "--", z=4)
            if steps:
                pred = (a if j == 0 else b)[row].numpy()
                prob = (la if j == 0 else lb)[row].softmax(0).numpy()
                draw(ax, pred, color, 2.9)
                name = "Pen only" if j == 0 else f"Gaze {j}"
                details[j].set_text(f"{name}   /   {EN[prob.argmax()]}   {prob.max():.1%}")
                details[j].set_color(color)
                if j:
                    gaze = data["gaze"][row, :steps]
                    mask = data["outlier"][row, :steps]
                    ax.scatter(*gaze[~mask].T, s=23, c=BLUE, edgecolors="white", lw=0.6, zorder=6)
                    ax.scatter(*gaze[mask].T, s=34, c=RED, marker="x", lw=1.45, zorder=6)
                    if not show_truth:
                        ax.scatter(
                            *gaze[-1], s=138, facecolors="none", edgecolors=INK, lw=1.2, zorder=7
                        )
            else:
                details[j].set_text(["Pen only", "Pen + gaze 1", "Pen + gaze 2"][j])
            draw(ax, pen[:complete], DAMAGED, 2.25, z=5)
            if partial and complete < 2:
                draw(ax, pen[complete : complete + 1], DAMAGED, 2.25, stop=partial, z=5)
                ax.scatter(*bezier(pen[complete], partial), s=44, c=DAMAGED, zorder=6)
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        frames.append(frame)
        durations.append(2900 if show_truth else 820 if steps == 20 else 90 if partial else 220)
    fig.savefig(out / "ambiguity.png", dpi=145)
    plt.close(fig)
    frames[0].save(
        out / "demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=True,
    )
    np.savez_compressed(
        out / "example.npz",
        pen=data["pen"],
        gaze=data["gaze"],
        target=data["target"],
        outlier=data["outlier"],
        pen_only=a.numpy(),
        fusion=b.numpy(),
        fusion_prob=lb.softmax(1).numpy(),
    )


def seam_example(models, test, out):
    d = sample(test, 1349, 1)
    fig = plt.figure(figsize=(11.5, 4.48))
    fig.text(0.035, 0.9, "Bottom join", weight="bold", fontsize=16)
    fig.text(
        0.966,
        0.905,
        "Squares: control points      Circles: endpoints at the same magnification",
        ha="right",
        color=MUTED,
        fontsize=10.8,
    )
    curves = [predict(models[name, 2026], d)[0][0].numpy() for name in ("MSE", "GEO")]
    width = max(0.0065, 1.4 * max(np.linalg.norm(c[2, 3] - c[3, 0]) for c in curves))
    for j, (curve, title, color) in enumerate(
        zip(curves, ["Coordinate MSE", "MSE + C⁰ + G¹"], [VIOLET, PREDICTION])
    ):
        ax = fig.add_axes([0.023 + 0.493 * j, 0.23, 0.214, 0.525])
        canvas(ax)
        ax.set_axis_off()
        for seg in curve:
            ax.plot(*seg.T, lw=1, ls="--", color="#94a3b8", marker="s", mfc=INK, mec="white", ms=6)
        draw(ax, curve, color, 2.4)
        a, b = curve[2, 3], curve[3, 0]
        center = (a + b) / 2
        ax.add_patch(Circle(center, 0.059, ec=DAMAGED, fc="none", lw=1.6, zorder=6))
        zoom = fig.add_axes([0.237 + 0.493 * j, 0.26, 0.228, 0.465])
        zoom.set(
            xlim=(-width, width),
            ylim=(width * 0.79, -width * 0.79),
            xticks=[],
            yticks=[],
            aspect="equal",
        )
        zoom.set_facecolor("#f8fafc")
        for edge in zoom.spines.values():
            edge.set_visible(True)
        draw(zoom, curve[2:] - center, color, 3.1)
        zoom.plot(
            *(np.array([a, b]) - center).T,
            lw=1.6,
            ls=":",
            color=DAMAGED,
            marker="o",
            ms=7,
            mfc="white",
            mec=color,
            mew=1.7,
            zorder=5,
        )
        x = 0.248 + 0.493 * j
        fig.text(x, 0.77, title, ha="center", weight="bold", fontsize=13, color=color)
        fig.text(
            x,
            0.124,
            f"Endpoint gap   {np.linalg.norm(a-b):.5f}",
            ha="center",
            weight="bold",
            fontsize=13,
            color=color,
        )
    save(fig, out / "geometry.png")


def charts(headings, items):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.35))
    fig.subplots_adjust(left=0.078, right=0.972, wspace=0.245, bottom=0.173, top=0.725)
    legend(fig, items, y=0.926)
    for ax, title in zip(axes, headings):
        ax.set_title(title, fontsize=12.7, loc="left", pad=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.85, c="#e2e8f0")
        ax.tick_params(length=0, pad=6)
    return fig, axes


def noise_plot(rows, out):
    comparison = [("Refit", "Base fusion"), ("Joint", "Global statistics + position heads")]
    if rows[0]["model"] == "A":
        comparison = [("A", "Pen only"), ("E", "Pen + gaze")]
    styles = [
        dict(lw=2.25, ls="--", marker="o", ms=6, mfc="white", mew=1.4),
        dict(lw=2.65, marker="s", ms=6),
    ]
    colors = [VIOLET, PREDICTION]
    fig, axes = charts(
        ["Gaze jitter   /   20% outliers", "Random replacements   /   σ = 0.10"],
        [(m[1], c, s) for m, c, s in zip(comparison, colors, styles)],
    )
    for j, (sweep, ax) in enumerate(zip(["jitter", "outliers"], axes)):
        for i, (key, _) in enumerate(comparison):
            selected = [r for r in rows if r["sweep"] == sweep and r["model"] == key]
            x = [r["sigma" if j == 0 else "outliers"] for r in selected]
            y = [r["acc_pct"] for r in selected]
            ax.plot(x, y, color=colors[i], zorder=3 - i, **styles[i])
            if not j:
                ax.text(
                    0.467,
                    y[-1],
                    f"{y[-1]:.1f}%",
                    va="center",
                    weight="bold",
                    color=colors[i],
                    fontsize=10,
                )
        ax.set_ylim(44, 103)
        ax.set_xlim((-0.03, 1.03) if j else (-0.012, 0.545))
        ax.set_xticks(x if j else [0, 0.1, 0.2, 0.3, 0.45])
        ax.set_yticks(range(50, 101, 10))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if j:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_ylabel("Intent accuracy")
        ax.set_xlabel("Fraction replaced" if j else "Base standard deviation σ", labelpad=7)
    save(fig, out / "noise.png")


def training_plot(history, out):
    items = [
        ("A", "Pen only", VIOLET),
        ("B", "Gaze pooling", DAMAGED),
        ("E", "Attention + gate", PREDICTION),
    ]
    items = [item for item in items if any(r["model"] == item[0] for r in history)]
    fig, axes = charts(
        ["Training   /   coordinate MSE", "Validation   /   suffix control-point RMSE"],
        [(label, c, dict(lw=2.7)) for _, label, c in items],
    )
    for ax, field in zip(axes, ("train_mse", "val_tail_rmse")):
        for code, _, color in items:
            rows = [r for r in history if r["model"] == code]
            epoch = [int(r["epoch"]) for r in rows]
            values = [float(r[field]) for r in rows]
            ax.plot(
                epoch, values, lw=2.6, color=color, marker="o", markevery=[len(epoch) - 1], ms=5
            )
        ax.set_xlabel("Epoch", labelpad=6)
        ax.locator_params(axis="x", integer=True)
    save(fig, out / "training.png")


def render(models, test, noise, history, out):
    with plt.rc_context(STYLE):
        input_example(models, test, out)
        seam_example(models, test, out)
        noise_plot(noise, out)
        training_plot(history, out)
