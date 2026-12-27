"""Compare all legal candidates on Rust trajectories, including exact terminal scores."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from train import ATOL, EXE, RTOL, SCALE, network


@torch.no_grad()
def verify(root, gen):
    path = root / f"V{gen}.bin"
    assert path.read_bytes()[:8] == b"A0160v01", f"unsupported magic in {path}"
    probe = path.with_suffix(".candidates")
    raw = path.with_suffix(".features")
    try:
        subprocess.check_call([str(EXE), str(path), "candidates", str(probe)])
        data = np.fromfile(probe, dtype=[("i", "u1"), ("x", "u1", 160), ("z", "<i4")])
        x = data["x"].copy()
        x.tofile(raw)
        rust = np.fromstring(
            subprocess.check_output([str(EXE), str(path), "check", str(raw)]), sep=" "
        )
    finally:
        probe.unlink(missing_ok=True)
        raw.unlink(missing_ok=True)
    net = network()
    net.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True)["model"])
    py = net(torch.from_numpy(x).float() / SCALE).flatten().numpy() * 100.0
    z = data["z"]
    rust = np.where(z < 0, rust, z)
    py = np.where(z < 0, py, z)
    np.testing.assert_allclose(rust, py, atol=ATOL, rtol=RTOL)
    starts = np.flatnonzero(data["i"] == 0)
    gaps = []
    for i, j in zip(starts, [*starts[1:], len(data)]):
        a, b = rust[i:j].argmax(), py[i:j].argmax()
        if a != b:
            gaps.append(float(rust[i + a] - rust[i + b]))
    print(gen, len(starts), len(data), float(np.abs(rust - py).max()), len(gaps), max(gaps, default=0.0))
    assert max(gaps, default=0.0) < 0.001


if __name__ == "__main__":
    torch.set_num_threads(4)
    for generation in (list(map(int, sys.argv[2:])) or [1, 40, 68, 75]):
        verify(Path(sys.argv[1]), generation)
