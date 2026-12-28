"""Self-play at chance boundaries. Run from the repository root."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXE = Path("engine/target/release/examples/reach" + (".exe" if os.name == "nt" else ""))
VERSION = "REACH001"
MARGINS = "REACH002"
ROW = np.dtype([("x", "u1", 256), ("score", "<u2"), ("seed", "<u8")])
BRANCH = np.dtype([("x", "u1", 256), ("score", "<f4"), ("p", "<f4")])
PAIR = np.dtype([("arms", BRANCH, 2), ("seed", "<u8")])
LEVELS = [170, 220, 260, 280, 290, 300, 310]


def model():
    return nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64),
                         nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8))


def export(net, file, version=VERSION):
    with file.open("xb") as f:
        f.write(version.encode())
        for param in net.parameters():
            f.write(param.detach().cpu().numpy().T.astype("<f4").tobytes())


def simulate(net, path, seed, n, cfg, premium, train=False, eps=0, deviation=0, extra=()):
    cmd = [cfg.get("exe", EXE), net, path, seed, n, cfg["threads"], premium,
           "train" if train else "eval", eps, deviation, *extra]
    result = subprocess.check_output(list(map(str, cmd)), text=True)
    return json.loads(result)


def data(path, split_seed):
    data = np.fromfile(path, ROW)
    j = int(np.searchsorted(data["seed"], split_seed))
    assert np.all(data["seed"][:j] < split_seed) and np.all(data["seed"][j:] >= split_seed)
    return data[:j], data[j:]


def tensors(rows, device):
    x = torch.from_numpy(rows["x"].copy()).to(device)
    score = torch.from_numpy(rows["score"].astype("f")).to(device)
    return x, score


def targets(score):
    return torch.cat((((score-250)/50)[:, None],
                      (score[:, None] > score.new_tensor(LEVELS)).float()), dim=1)


@torch.no_grad()
def test(net, rows, cfg, path):
    dev = cfg["device"]
    x, score = tensors(rows, dev)
    pred = torch.cat([net(b.float() / 16) for b in x.split(8192)])
    est, prob = pred[:, 0]*50+250, pred[:, 4].sigmoid()*(x[:, 191] > 0)
    labels = (score > 280).float()
    take = np.linspace(0, len(rows)-1, min(256, len(rows)), dtype=int)
    probe = path.with_suffix(".probe")
    rows["x"][take].tofile(probe)
    out = subprocess.check_output([cfg["exe"], str(path), "check", str(probe)], text=True)
    rust = np.fromstring(out, sep=" ").reshape(-1, 2)
    parity = np.abs(rust-torch.stack([est, prob], 1).cpu().numpy()[take]).max(axis=0)
    assert parity[0] < .002 and parity[1] < 2e-5, parity
    return dict(holdout=len(rows), mse=float((est-score).square().mean()),
                brier=float((prob-labels).square().mean()), parity=parity.tolist(),
                bias=float((est-score).mean()), calibration=float((prob-labels).mean()))


def recipe(gen, cfg):
    n = cfg["games"]
    # The mean teaches the first decisions before a positive event is seen.
    # Then increase the utility increment paid only on a strict win.
    # end, game count, epsilon %, single-deviation %, epochs, LR, premium
    phases = [
        (1, 2*n, 100, 0, 6, .002, 0),
        (4, n, 15, 0, 5, .0015, 0),
        (9, n, 8, 0, 4, .001, 0),
        (16, n, 4, 0, 4, .0008, 15),
        (24, n, 2, 0, 4, .0005, 40),
        (38, n, 0, 60, 4, .0003, 80),
        (56, n*2, 0, 55, 4, .0002, 160),
        (80, n*2, 0, 50, 3, .0001, 240),
        (1000, n*2, 0, 50, 3, .00004, 400),
    ]
    if cfg.get("archive"):
        phases = [
            (1, 60000, 0, 50, 6, .0015, 0),
            (3, 60000, 0, 50, 4, .0008, 15),
            (5, 60000, 0, 50, 4, .0004, 40),
            (10, n, 0, 70, 5, .00035, 50),
            (20, n, 0, 60, 5, .00025, 100),
            (36, n, 0, 55, 4, .0002, 180),
            (60, n*2, 0, 50, 4, .0001, 300),
            (1000, n*2, 0, 40, 3, .00005, 500),
        ]
    if cfg.get("start"):
        phases = [
            (10, n, 0, 55, 4, .00023, 180),
            (30, n, 0, 50, 4, .00018, 280),
            (55, n, 0, 45, 4, .00012, 450),
            (80, n, 0, 40, 3, .00008, 650),
            (1000, n, 0, 35, 3, .00004, 850),
        ]
    if cfg.get("fork"):
        phases = [
            (15, n, 0, 35, 4, .00014, 400),
            (35, n, 0, 30, 4, .0001, 700),
            (65, n, 0, 25, 4, .00007, 900),
            (1000, n, 0, 20, 3, .00004, 1400),
        ]
    _, games, eps, dev, epochs, lr, premium = next(p for p in phases if gen <= p[0])
    return dict(games=games, eps=eps, deviation=dev, epochs=epochs, lr=lr, premium=premium)


def replay_weights(gen, cfg):
    if cfg.get("archive") or cfg.get("start"):
        return (1.,) if gen == 1 else (.7, .3) if gen == 2 else (.6, .25, .15)
    if gen in (1, 2, 25):
        return (1.,)
    if gen in (3, 26):
        return (.75, .25)
    return (.6, .25, .15)


def first_seed(gen, cfg):
    if cfg.get("archive") and gen <= 5:
        return 1070000000 + gen*1000000
    return cfg["base"] + gen*1000000


def reencode(gen, cfg, root):
    path = Path(cfg["archive"]) / f"D{gen+69}"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["seed"] == first_seed(gen, cfg) and meta["games"] == 60000
    assert meta["rules"] == cfg["rules"] and meta["mode"] == "train-deviate"
    n = int(subprocess.check_output([cfg["exe"], "import", str(path.with_suffix(".rows")),
                                     str(root / f"D{gen}.rows")], text=True))
    scores = np.fromfile(path.with_suffix(".scores"), "<u2")
    assert len(scores) == meta["games"] and np.isclose(scores.mean(), meta["mean"])
    return dict(seed=meta["seed"], games=meta["games"], rows=n, version=MARGINS,
                archive=str(path), mean=meta["mean"], win=float((scores>280).mean()),
                seconds=meta["seconds"], steps=meta["decisions"])


@torch.no_grad()
def returns(net, x, score, seeds, lam):
    """One frozen network. Lambda returns stop at the actual end of each game.

    Data are ordered by roll and contain only complete on-policy suffixes.
    The final state is supervised by exact scoring. Earlier states mix the
    sampled next-roll estimate with the recursively backed return. No reward
    is discounted and no estimate crosses a game or a deviation.
    """
    truth = targets(score)
    if lam == 1:
        return truth
    y = torch.cat([net(b.float()/16) for b in x.split(16384)])
    y[:, 1:] = y[:, 1:].sigmoid()
    y[:, 4] *= (x[:, 191] > 0)
    ends = np.flatnonzero(np.r_[seeds[:-1] != seeds[1:], True])
    lens = np.diff(np.r_[-1, ends])
    assert lens.min() > 0 and lens.max() <= 31
    # Process groups backward in parallel. Sorting by length means only a
    # prefix of the groups is still active on each step.
    order = np.argsort(-lens)
    last = torch.as_tensor(ends[order], device=x.device)
    q = truth.index_select(0, last)
    backed = torch.empty_like(y)
    backed.index_copy_(0, last, q)
    for step in range(1, int(lens.max())):
        n = int((lens > step).sum())
        ix = last[:n] - step
        q = q[:n]*lam + y.index_select(0, ix+1)*(1-lam)
        backed.index_copy_(0, ix, q)
    return backed


def branch_data(pairs, device):
    arms = np.concatenate(pairs)["arms"]
    x = torch.from_numpy(arms["x"].copy()).to(device)
    y = torch.from_numpy(np.stack([(arms["score"]-250)/50, arms["p"]], -1)).to(device)
    return x, y


def comparison_loss(pred, y):
    # The same simulated dice at both alternatives remove common variation
    # from the difference. Keep absolute targets to prevent a moving offset.
    scores = pred[:, :, 0]
    logits = pred[:, :, 4]
    ds = scores - y[:, :, 0]
    dp = logits.sigmoid() - y[:, :, 1]
    abs_loss = ds.square().mean() + F.binary_cross_entropy_with_logits(logits, y[:, :, 1])
    relative = (ds[:, 0]-ds[:, 1]).square().mean() + 2*(dp[:, 0]-dp[:, 1]).square().mean()
    return .4*abs_loss + .6*relative


def fit(net, opt, sets, weights, plan, cfg, pairs=None):
    device = cfg["device"]
    batch = cfg["batch"]
    for group in opt.param_groups:
        group["lr"] = plan["lr"]
    counts = [len(a) for a in sets]
    rows = np.concatenate(sets)
    x, score = tensors(rows, device)
    y = returns(net, x, score, rows["seed"], cfg.get("lam", 1.))
    del rows
    del score
    steps = (counts[0] + batch - 1)//batch
    if pairs:
        px, py = branch_data(pairs, device)
        sizes = [len(p) for p in pairs]
        group = batch//4
    log = []
    for _ in range(plan["epochs"]):
        start, lo, offset = perf_counter(), 0, 0
        idx = []
        for n, w in zip(counts, weights, strict=True):
            hi = round((sum(weights[:len(idx)+1]))*steps*batch)
            idx.append(torch.randint(offset, offset+n, (hi-lo,), device=device))
            lo, offset = hi, offset+n
        ids = torch.cat(idx)[torch.randperm(steps*batch, device=device)]
        if pairs:
            # Use the same replay mix for the auxiliary comparisons.
            groups = torch.multinomial(torch.tensor(weights, device=device), steps*group,
                                       replacement=True)
            offsets = torch.tensor(np.cumsum([0]+sizes[:-1]), device=device)
            size = torch.tensor(sizes, device=device)
            paired = (offsets[groups]+(torch.rand(len(groups), device=device)*size[groups]).long()).view(steps, group)
        total = torch.zeros(3, device=device)
        for i, b in enumerate(ids.view(-1, batch)):
            features = x.index_select(0, b)
            if pairs:
                features = torch.cat((features, px.index_select(0, paired[i]).view(-1, 256)))
            prediction = net(features.float() / 16)
            out = prediction[:batch]
            truth = y.index_select(0, b)
            mse = F.mse_loss(out[:, 0], truth[:, 0])
            ce = F.binary_cross_entropy_with_logits(out[:, 1:], truth[:, 1:])
            loss = mse + .8*ce
            if cfg.get("risk", 0.):
                loss = loss + cfg["risk"] * F.binary_cross_entropy_with_logits(out[:, 4], truth[:, 4])
            fork_loss = loss.detach()*0
            if pairs:
                fork_loss = comparison_loss(prediction[batch:].view(-1, 2, 8), py.index_select(0, paired[i]))
                loss = loss + cfg["pair_weight"] * fork_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += torch.stack([mse.detach(), ce.detach(), fork_loss.detach()])
        mse, ce, pair = (total/steps).tolist()
        log.append(dict(mse=2500*mse, ce=ce, pair=pair, seconds=perf_counter()-start))
    return log, steps*plan["epochs"]


def run(root, cfg, until, resume):
    device = cfg["device"]
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    net = model().to(device)
    opt = torch.optim.AdamW(net.parameters(), fused=device.startswith("cuda"))
    prev = 0
    if not resume and cfg.get("start"):
        d = torch.load(cfg["start"], map_location=device, weights_only=False)
        assert d["cfg"]["features"] == cfg["features"] and d["cfg"]["rules"] == cfg["rules"]
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        export(net, root / "V0.bin", cfg["features"])
    if resume:
        prev = max(int(p.stem[1:]) for p in root.glob("V*.pt"))
        d = torch.load(root / f"V{prev}.pt", map_location=device, weights_only=False)
        assert d["cfg"] == cfg and prev == d["generation"]
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        torch.set_rng_state(d["rng"].cpu())
        np.random.set_state(d["numpy"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(d["cuda"].cpu())
        # A killed generator may have created a truncated batch. A complete
        # checkpoint is the commit point. Preserve partials outside replay
        # and regenerate the whole next generation with the original seeds.
        incomplete = [p for prefix in ("D", "V", "E")
                      for p in root.glob(f"{prefix}{prev+1}.*") if p.is_file()]
        if incomplete:
            backup = Path(tempfile.mkdtemp(prefix=f"interrupted-{prev+1}-", dir=root))
            for p in incomplete:
                p.rename(backup / p.name)
            print("Preserved interrupted files in", backup, flush=True)
    for gen in range(prev+1, until+1):
        start = perf_counter()
        plan = recipe(gen, cfg)
        seed = first_seed(gen, cfg)
        old = "-" if gen == 1 and not cfg.get("start") else root / f"V{gen-1}.bin"
        path = root / f"V{gen}.bin"
        if cfg.get("archive") and gen <= 5:
            sim = reencode(gen, cfg, root)
        else:
            extra = (["fork", cfg["fork"], cfg["search"]+gen*1000000]
                     if cfg.get("fork") else [])
            sim = simulate(old, root / f"D{gen}", seed, plan["games"], cfg, plan["premium"],
                           True, plan["eps"], plan["deviation"], extra=extra)
        assert sim["version"] == cfg["features"]
        t1 = perf_counter()
        replay = replay_weights(gen, cfg)
        samples = []
        pairs = []
        for j in range(gen, gen-len(replay), -1):
            split = first_seed(j, cfg) + recipe(j, cfg)["games"]*98//100
            train, val = data(root / f"D{j}.rows", split)
            samples.append(train)
            if cfg.get("fork"):
                aux = np.fromfile(root / f"D{j}.pairs", PAIR)
                assert np.all(aux["seed"][1:] >= aux["seed"][:-1])
                pairs.append(aux[:np.searchsorted(aux["seed"], split)])
                if j == gen:
                    sim["pair_train"] = len(pairs[-1])
            if j == gen:
                holdout = val
        log, steps = fit(net, opt, samples, replay, plan, cfg, pairs)
        t2 = perf_counter()
        export(net, path, cfg["features"])
        errors = test(net, holdout, cfg, path)
        val = simulate(path, root / f"E{gen}", cfg["val_seed"], cfg["val_games"],
                       cfg, plan["premium"])
        checkpoint = dict(net=net.state_dict(), opt=opt.state_dict(), generation=gen,
                          rng=torch.get_rng_state(), numpy=np.random.get_state(),
                          cuda=torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                          cfg=cfg, replay=replay, plan=plan, sim=sim, val=val, errors=errors)
        tmp = path.with_suffix(".tmp")
        torch.save(checkpoint, tmp)
        tmp.replace(path.with_suffix(".pt"))
        rec = dict(gen=gen, plan=plan, replay=replay, sim=sim, val=val, errors=errors,
                   epochs=log, steps=steps, generation_s=t1-start, train_s=t2-t1,
                   validation_s=perf_counter()-t2, elapsed=perf_counter()-start)
        with (root / "metrics.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)
        print(f"V{gen} train={sim['mean']:.2f} eval={val['mean']:.2f} "
              f"win={val['win']:.2%} mse={errors['mse']:.1f} brier={errors['brier']:.4f} "
              f"us={val['us']:.2f} gen={t1-start:.1f}s fit={t2-t1:.1f}s total={rec['elapsed']:.1f}s",
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--games", type=int, default=20000)
    parser.add_argument("--exe", default=EXE.as_posix())
    parser.add_argument("--archive", help="Directory containing the training-only D70-D74 records")
    parser.add_argument("--start", help="Fork an existing single-network checkpoint, with fresh RNG and replay")
    parser.add_argument("--lam", type=float, default=1.)
    parser.add_argument("--risk", type=float, default=0.)
    parser.add_argument("--fork", type=int, default=0, help="Percent of boundaries with paired counterfactuals")
    parser.add_argument("--search", type=int, default=99000000000)
    parser.add_argument("--pair-weight", type=float, default=.6)
    parser.add_argument("--seed", type=int, default=719)
    parser.add_argument("--base", type=int, default=12000000000)
    parser.add_argument("--val-seed", type=int, default=14000000000)
    parser.add_argument("--val-games", type=int, default=2500)
    args = parser.parse_args()
    root = args.root
    if args.resume:
        cfg = json.loads((root / "config.json").read_text())
    else:
        cfg = {k: v for k, v in vars(args).items() if k not in ("until", "resume", "root")}
        assert 0 < 2*cfg["games"] < 1000000
        assert 0 <= args.lam <= 1 and (args.lam == 1 or args.start)
        assert not (args.start and args.archive)
        assert 0 <= args.fork <= 100 and (not args.fork or args.start)
        version = MARGINS if args.archive else VERSION
        if args.start:
            version = torch.load(args.start, map_location="cpu", weights_only=False)["cfg"]["features"]
        cfg.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                   features=version, rules="solo/v1", data="boundary-u8-score16-seed64-v1",
                   levels=LEVELS, command=sys.argv)
        root.mkdir(parents=True, exist_ok=False)
        (root / "config.json").write_text(json.dumps(cfg, indent=2))
    run(root, cfg, args.until, args.resume)


if __name__ == "__main__":
    main()
