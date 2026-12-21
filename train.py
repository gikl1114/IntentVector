"""Train from synthetic data only. This entry point never reads the packaged weights."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from intentvector.checkpoints import FUSION, GEOMETRY, STRATEGIES, ROOT, DEFAULT, save
from intentvector.data import subset, training_data
from intentvector.synthetic import make_dataset
from intentvector.training import fit
from intentvector.paired import fit_head, blend


def train(folder, full=False, epochs=30, reference=False):
    if folder.resolve() == DEFAULT.resolve():
        raise ValueError("Use a separate folder for training.")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = make_dataset()
    mixed = training_data(data)
    fixed = subset(data, "train")
    val = subset(data, "val")
    models = {}
    history = []
    start = perf_counter()

    def run(name, seed):
        trainer = fit
        if reference and name in FUSION + STRATEGIES:
            from reference.fit import fit as trainer
        net, records = trainer(name, seed, epochs, fixed if name == "Fixed" else mixed, val)
        models[name, seed] = net
        if name in FUSION:
            history.extend(records)
        print(
            f'{name:8} {seed}   validation tail RMSE {records[-1]["val_tail_rmse"]:.5f}', flush=True
        )
        return net

    for name in FUSION if full else ("A", "E"):
        run(name, 2026)
    for seed in (2026, 2027, 2028) if full else (2026,):
        for name in GEOMETRY if full else ("MSE", "GEO"):
            run(name, seed)
        if not full:
            continue
        # The mixed, truncated control is the same network as the final fusion row.
        if seed == 2026:
            models["Mixed", seed] = models["E", seed]
        else:
            run("Mixed", seed)
        run("Fixed", seed)
        run("Full", seed)
        # The position heads were trained on a PyTorch refit, including in reference mode.
        if reference:
            run("Refit", seed)
        else:
            models["Refit", seed] = models["Mixed", seed]
        for name in ("Local", "NoPair", "Pair"):
            models[name, seed] = fit_head(name, seed, epochs, models["Refit", seed], mixed)
            print(f"{name:8} {seed}   head trained", flush=True)
        models["Joint", seed] = blend(models["Pair", seed], models["NoPair", seed])
    save(folder, models, history)
    print(f"Training finished in {perf_counter()-start:.1f}s. Checkpoints: {folder}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full", action="store_true", help="all four tables; default: two main comparisons"
    )
    p.add_argument(
        "--reference",
        action="store_true",
        help="original float64 optimizer for tables 1 and 4 (Node.js)",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", type=Path, help="output folder, default: runs/core or runs/full")
    args = p.parse_args()
    folder = args.out or ROOT / "runs" / ("full" if args.full else "core")
    train(folder, args.full, args.epochs, args.reference)
