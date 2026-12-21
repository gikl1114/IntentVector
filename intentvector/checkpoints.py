"""Named float32 tensors only. Loading an experiment never requires pickle."""

from pathlib import Path
import csv

import numpy as np
import torch

from .attention import FUSION, create
from .model import IntentVector
from .optim import write_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "checkpoints"
GEOMETRY = ("MSE", "C0", "G1", "GEO")
EXTENSIONS = ("Local", "NoPair", "Pair", "Joint")
STRATEGIES = ("Mixed", "Fixed", "Full")


def build(name):
    if name in FUSION:
        return create(name)
    if name in EXTENSIONS:
        return IntentVector(use_stats=name != "Local", blend=name == "Joint")
    if name in GEOMETRY + STRATEGIES + ("Refit",):
        return create("E")
    raise ValueError(f"Unknown model: {name}")


def save(folder, models, history):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    params = {
        f"{name}_{seed}/{key}": value.detach().cpu().numpy()
        for (name, seed), model in models.items()
        for key, value in model.state_dict().items()
    }
    np.savez_compressed(folder / "models.npz", **params)
    write_csv(folder / "history.csv", history)


def load(folder=DEFAULT):
    """Load only models in this run. Each model is reconstructed with strict shape checks."""
    models = {}
    with np.load(Path(folder) / "models.npz", allow_pickle=False) as arrays:
        states = {}
        for key in arrays.files:
            handle, parameter = key.split("/", 1)
            name, seed = handle.rsplit("_", 1)
            states.setdefault((name, int(seed)), {})[parameter] = torch.from_numpy(arrays[key])
        for pair, state in states.items():
            net = build(pair[0])
            net.load_state_dict(state, strict=True)
            models[pair] = net.eval()
    with (Path(folder) / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    return models, history
