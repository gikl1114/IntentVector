"""Evaluate the four controlled comparisons on held-out groups."""

from collections import defaultdict
import numpy as np
import torch

from .attention import FUSION
from .checkpoints import EXTENSIONS, GEOMETRY, STRATEGIES
from .data import datasets, subset
from .geometry import metrics, point_rmse
from .model import bottom, infer
from .optim import write_csv
from .synthetic import resample

JITTER = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45)
OUTLIERS = (0.0, 0.20, 0.40, 0.60, 0.80, 1.0)


def group_rows(data):
    """Sort within group so each row contains deep, shallow, left, right."""
    order = np.lexsort((data["label"], data["group_id"])).reshape(-1, 4)
    assert (data["label"][order] == np.arange(4)).all()
    assert (data["group_id"][order] == data["group_id"][order[:, :1]]).all()
    return order


def inputs(data, steps=20):
    pen = torch.from_numpy(data["pen"][:, : 1 if steps <= 10 else 2])
    gaze = torch.from_numpy(data["gaze"][:, :steps])
    return pen, gaze


@torch.inference_mode()
def predict(net, data, steps=20):
    """The only network inputs are the available pen segments and gaze prefix."""
    z, logits, _ = infer(net, *inputs(data, steps))
    if not (torch.isfinite(z).all() and torch.isfinite(logits).all()):
        raise ValueError("Non-finite prediction")
    return z, logits


def accuracy(logits, y):
    return 100 * float((logits.argmax(1) == y).double().mean())


def fusion_table(models, test, random_gaze, out):
    y = torch.from_numpy(test["label"])
    target = torch.from_numpy(test["target"])
    groups = group_rows(test)
    records = []
    by_group = {}
    for name in FUSION:
        if (name, 2026) not in models:
            continue
        net = models[name, 2026]
        z, logits = predict(net, test)
        _, unrelated = predict(net, random_gaze)
        ok = logits.argmax(1).eq(y).numpy()
        by_group[name] = ok[groups].mean(1)
        prob, cls = unrelated.softmax(1).max(1)
        errors = int(((prob > 0.90) & (cls != y)).sum())
        records.append(
            dict(
                model=name,
                accuracy_pct=accuracy(logits, y),
                correct_pairs=int(ok[groups.reshape(-1, 2)].all(1).sum()),
                pairs=len(y) // 2,
                tail_rmse=point_rmse(z[:, 2:], target[:, 2:]),
                prefix_rmse=point_rmse(z[:, :2], target[:, :2]),
                high_conf_wrong_per_1000=errors * 1000 / len(y),
            )
        )
    write_csv(out / "table1_fusion.csv", records)
    if "X" in by_group and "B" in by_group:
        delta = 100 * (by_group["X"] - by_group["B"])
        index = np.random.default_rng(149).integers(len(delta), size=(3000, len(delta)))
        low, high = np.quantile(delta[index].mean(1), [0.025, 0.975])
        write_csv(
            out / "paired_bootstrap.csv",
            [
                dict(
                    comparison="X-B",
                    accuracy_pp=delta.mean(),
                    low95_pp=low,
                    high95_pp=high,
                    groups=len(delta),
                    resamples=len(index),
                )
            ],
        )
    return records


def geometry_table(models, test, out):
    t, y, s = [torch.from_numpy(test[k]) for k in ("target", "label", "smooth")]
    rows = []
    for name in GEOMETRY:
        for seed in (2026, 2027, 2028):
            if (name, seed) not in models:
                continue
            z, logits = predict(models[name, seed], test)
            stats = metrics(z, logits, t, y, s)
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    **{
                        k: stats[k]
                        for k in ("gap", "closure", "angle_deg", "tail_rmse", "crossing")
                    }
                )
            )
    write_csv(out / "geometry_by_seed.csv", rows)
    summary = aggregate(rows, ("model",), sd=True)
    write_csv(out / "table3_geometry.csv", summary)
    return summary


def aggregate(rows, keys, sd=False):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in keys)].append(r)
    summary = []
    for key, group in grouped.items():
        row = dict(zip(keys, key), seeds=len(group))
        for field in group[0]:
            if field in keys or field == "seed":
                continue
            x = [item[field] for item in group]
            row[field] = float(np.mean(x))
            if sd and len(x) > 1:
                row[field + "_sd"] = float(np.std(x, ddof=1))
        summary.append(row)
    return summary


def extension_table(models, test, unseen, jitter, out):
    rows = []
    t = torch.from_numpy(test["target"])
    y = torch.from_numpy(test["label"])
    large = torch.from_numpy(unseen["target"])
    dx = torch.from_numpy(unseen["dx"])
    # True canvas frame is used for scoring only.
    left, right = large[:, 0, 0, 0], large[:, 1, 3, 0]
    for name in ("Refit", *EXTENSIONS):
        for seed in (2026, 2027, 2028):
            net = models[name, seed]
            z, l = predict(net, test)
            _, noisy = predict(net, jitter)
            z2, l2 = predict(net, unseen)
            pred = (bottom(z2)[:, 0] - (left + right) * 0.5) / ((right - left) / 0.68)
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    standard_rmse=point_rmse(z[:, 2:], t[:, 2:]),
                    standard_acc_pct=accuracy(l, y),
                    jitter45_acc_pct=accuracy(noisy, y),
                    ood_dx_mae=float((pred - dx).abs().mean()),
                    ood_tail_rmse=point_rmse(z2[:, 2:], large[:, 2:]),
                    ood_acc_pct=accuracy(l2, torch.from_numpy(unseen["label"])),
                    ood_abs_dx_true=float(dx.abs().mean()),
                    ood_abs_dx_pred=float(pred.abs().mean()),
                )
            )
    write_csv(out / "extension_by_seed.csv", rows)
    write_csv(out / "table2_position.csv", aggregate(rows, ("model",)))


def strategy_table(models, test, noisy, out):
    y = torch.from_numpy(test["label"])
    rows = []
    for name in STRATEGIES:
        for seed in (2026, 2027, 2028):
            net = models[name, seed]
            row = dict(model=name, seed=seed)
            for key, d, n in [
                ("standard", test, 20),
                ("outliers80", noisy, 20),
                ("short", test, 10),
            ]:
                row[key] = accuracy(predict(net, d, n)[1], y)
            rows.append(row)
    write_csv(out / "strategy_by_seed.csv", rows)
    means = {r["model"]: r for r in aggregate(rows, ("model",))}
    table = []
    for switch, control, case in [
        ("mixed_noise", "Fixed", "standard"),
        ("mixed_noise", "Fixed", "outliers80"),
        ("truncation", "Full", "short"),
        ("truncation", "Full", "standard"),
    ]:
        on, off = means["Mixed"][case], means[control][case]
        table.append(
            dict(strategy=switch, condition=case, off_pct=off, on_pct=on, delta_pp=on - off)
        )
    write_csv(out / "table4_strategy.csv", table)


def evaluate(models, out):
    data, unseen = datasets()
    test = subset(data, "test")
    y = torch.from_numpy(test["label"])
    t = torch.from_numpy(test["target"])
    full = ("Joint", 2026) in models
    methods = ("Refit", "Joint") if full else ("A", "E")
    seeds = (2026, 2027, 2028) if full else (2026,)
    settings = [("jitter", s, 0.20) for s in JITTER] + [("outliers", 0.10, p) for p in OUTLIERS]
    rows = []
    selected = {}
    for sweep, sigma, rate in settings:
        case = dict(test, gaze=resample(test, 2026, sigma, rate))
        if (sigma, rate) == (0.10, 0.20):
            np.testing.assert_allclose(case["gaze"], test["gaze"], atol=1e-6)
        if rate == 1.0:
            pairs = group_rows(test).reshape(-1, 2)
            np.testing.assert_array_equal(case["gaze"][pairs[:, 0]], case["gaze"][pairs[:, 1]])
        selected[sigma, rate] = case
        for name in methods:
            for seed in seeds:
                z, logits = predict(models[name, seed], case)
                rows.append(
                    dict(
                        sweep=sweep,
                        sigma=sigma,
                        outliers=rate,
                        model=name,
                        seed=seed,
                        acc_pct=accuracy(logits, y),
                        tail_rmse=point_rmse(z[:, 2:], t[:, 2:]),
                    )
                )
    write_csv(out / "noise_by_seed.csv", rows)
    noise = aggregate(rows, ("sweep", "sigma", "outliers", "model"))
    write_csv(out / "noise.csv", noise)
    fusion = fusion_table(models, test, selected[0.10, 1.0], out)
    geometry = geometry_table(models, test, out)
    if full:
        extension_table(models, test, unseen, selected[0.45, 0.20], out)
        strategy_table(models, test, selected[0.10, 0.80], out)
    return test, fusion, geometry, noise
