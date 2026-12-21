"""Rebuild the comparison figures, animated demo and result tables on CPU."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from intentvector.checkpoints import DEFAULT, ROOT, load
from intentvector.evaluate import evaluate
from intentvector.plots import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT,
        help="Directory containing models.npz and history.csv",
    )
    parser.add_argument(
        "--out", type=Path, help="New results directory (default: outputs or outputs/core)"
    )
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    models, history = load(args.weights)
    full = ("Joint", 2026) in models
    out = args.out or (ROOT / "outputs" if full else ROOT / "outputs" / "core")
    if out.resolve() in (DEFAULT.resolve(), args.weights.resolve()):
        parser.error("Select a results directory separate from the weights.")
    out.mkdir(parents=True, exist_ok=True)
    print("1/3  Generating synthetic data and checking held-out groups...", flush=True)
    test, fusion, geometry, noise = evaluate(models, out)
    print("2/3  Rendering the comparison plots and incremental predictions...", flush=True)
    render(models, test, noise, history, out)
    print(f"3/3  Results in {out}  ({perf_counter()-start:.1f}s on CPU)")
    for r in (fusion[0], fusion[-1]):
        print(
            f"{r['model']}: {r['correct_pairs']}/{r['pairs']} pairs, suffix RMSE {r['tail_rmse']:.5f}"
        )
    print(f"Mean join gap: {geometry[0]['gap']:.6f} -> {geometry[-1]['gap']:.6f}")
    print("Open demo.gif, ambiguity.png, geometry.png, noise.png and training.png.")


if __name__ == "__main__":
    main()
