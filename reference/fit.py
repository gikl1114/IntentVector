"""Optional rerun of the original float64 optimizer used for the fusion and strategy ablations."""

from pathlib import Path
import json
import subprocess
import tempfile

import torch

from .pack import pack
from intentvector.attention import create, infer


def from_snapshot(snapshot, variant):
    net = create(variant)
    state = {}
    for layer in snapshot["layers"]:
        key, m, n = layer["name"], layer["O"], layer["I"]
        weights = torch.tensor(layer["w"], dtype=torch.float32)
        state[key + ".weight"] = weights[: m * n].reshape(m, n)
        if key + ".bias" in net.state_dict():
            state[key + ".bias"] = weights[m * n :]
    net.load_state_dict(state)
    return net.eval()


def fit(name, seed, epochs, train, val):
    variant = "E" if name in ("Mixed", "Full", "Fixed") else name
    rate = 0.0 if name == "Full" else 0.2
    runner = Path(__file__).with_name("run.cjs").resolve()
    with tempfile.TemporaryDirectory() as folder:
        pack(train).tofile(Path(folder) / "train.bin")
        pack(val).tofile(Path(folder) / "val.bin")
        subprocess.run(
            ["node", str(runner), variant, str(seed), "train", str(rate), str(epochs)],
            cwd=folder,
            check=True,
        )
        result = json.loads((Path(folder) / "result.json").read_text(encoding="utf8"))
    net = from_snapshot(result, variant)
    with torch.no_grad():
        p, g, t = (torch.from_numpy(val[k]) for k in ("pen", "gaze", "target"))
        pred, _, _ = infer(net, p, g)
        if abs(float((pred - t).square().mean()) - result["history"][-1]["val_mse"]) > 1e-5:
            raise RuntimeError("Reference and PyTorch validation losses disagree")
    return net, [dict(model=name, **row) for row in result["history"]]
