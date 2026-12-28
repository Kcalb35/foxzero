"""Replay the final phase 5B update from its previous checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory

import train
import torch

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path, nargs="?", default=Path("runs/phase5b"))
root = parser.parse_args().run
before = torch.load(root/"V76.pt", weights_only=True)
after = torch.load(root/"V77.pt", weights_only=True)
cfg = before["config"]
assert cfg == after["config"]
train.BATCH = cfg["batch"]
torch.set_num_threads(cfg["train_threads"])
torch.use_deterministic_algorithms(True)
device = torch.device(cfg["device"])
net = train.network().to(device)
net.load_state_dict(before["model"])
stage = cfg["stages"][0]
opt = train.make_optimizer(net, stage["lr"])
opt.load_state_dict(before["optimizer"])
torch.set_rng_state(before["cpu_rng"])
if device.type == "cuda":
    torch.cuda.set_rng_state_all(before["cuda_rng"])
datasets = [train.dataset_to_device(root, i, device) for i in range(74, 77)]
scale = train.SCALE.to(device)
with TemporaryDirectory(dir=root) as tmp:
    train.align_b3_residual(net, datasets, scale)
    train.fit(net, opt, datasets, Path(tmp), 77, stage["epochs"], stage["lr"], scale, device)
torch.testing.assert_close(train.cpu_state_dict(net.state_dict()), after["model"], rtol=0, atol=0)
torch.testing.assert_close(train.cpu_state_dict(opt.state_dict()), after["optimizer"], rtol=0, atol=0)
assert torch.equal(torch.get_rng_state(), after["cpu_rng"])
if device.type == "cuda":
    torch.testing.assert_close(torch.cuda.get_rng_state_all(), after["cuda_rng"], rtol=0, atol=0)
print("V76 -> V77 replay matched weights, optimizer and RNG exactly")
