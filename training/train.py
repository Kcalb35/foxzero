"""FoxZero A0-160 solidified end-to-end training pipeline (75 generations, GPU/CPU).

Stages:
  V1:       random cold start (100k games, 5 epochs, lr=1e-3)
  V2..V4:   epsilon-greedy 15% (50k games, 3 epochs, lr=1e-3)
  V5..V11:  epsilon-greedy 10% (50k games, 3 epochs, lr=1e-3)
  V12..V40: epsilon-greedy 5%  (50k games, 3 epochs, lr=1e-3)
  V41..V50: single-step deviation 50% (max_choice=40, 60k games, 3 epochs, lr=3e-4,
            pick best of V36..V40, reset replay pool & AdamW)
  V51..V65: single-step deviation 50% (60k games, 3 epochs, lr=1e-4)
  V66..V75: single-step deviation 50% (60k games, 3 epochs, lr=3e-5)

Before every generation's fit, b3 (output bias) is shifted by the replay-weighted
mean residual on the 98% training splits, and all bias parameters use weight_decay=0.0.
Run from repository root.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

EXE = Path("engine/target/release/examples/learn" + (".exe" if os.name == "nt" else ""))
ROW = np.dtype([("x", "u1", 160), ("z", "<u2"), ("seed", "<u8")])
BATCH = 4096
ATOL, RTOL = 0.0002, 0.00001  # points
SCALE = torch.ones(160)
SCALE[11], SCALE[12], SCALE[112:136] = 3, 6, 6

VAL_SEED = 9000000
VAL_GAMES = 10000

STAGES = [
    dict(
        start=1, end=1, name="cold_start", mode="train", random_policy=True,
        eps=0, games=100000, epochs=5, lr=0.001, reset_replay=True, reset_optimizer=True,
    ),
    dict(
        start=2, end=4, name="eps15", mode="train", random_policy=False,
        eps=15, games=50000, epochs=3, lr=0.001, reset_replay=False, reset_optimizer=False,
    ),
    dict(
        start=5, end=11, name="eps10", mode="train", random_policy=False,
        eps=10, games=50000, epochs=3, lr=0.001, reset_replay=False, reset_optimizer=False,
    ),
    dict(
        start=12, end=40, name="eps5", mode="train", random_policy=False,
        eps=5, games=50000, epochs=3, lr=0.001, reset_replay=False, reset_optimizer=False,
    ),
    dict(
        start=41, end=50, name="sdev_3e4", mode="train-deviate", random_policy=False,
        eps=50, max_choice=40, games=60000, epochs=3, lr=0.0003,
        reset_replay=True, reset_optimizer=True, pick_best_window=5,
    ),
    dict(
        start=51, end=65, name="sdev_1e4", mode="train-deviate", random_policy=False,
        eps=50, max_choice=40, games=60000, epochs=3, lr=0.0001,
        reset_replay=False, reset_optimizer=False,
    ),
    dict(
        start=66, end=75, name="sdev_3e5", mode="train-deviate", random_policy=False,
        eps=50, max_choice=40, games=60000, epochs=3, lr=0.00003,
        reset_replay=False, reset_optimizer=False,
    ),
]


def interval(values):
    mean = values.mean()
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def network():
    return nn.Sequential(
        nn.Linear(160, 128), nn.ReLU(),
        nn.Linear(128, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )


def make_optimizer(net, lr):
    decay, no_decay = [], []
    for name, param in net.named_parameters():
        (no_decay if name.endswith(".bias") else decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def stage_for(stages, gen):
    for st in stages:
        if st["start"] <= gen <= st["end"]:
            return st
    raise ValueError(f"no stage configured for generation {gen}")


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def simulate(root, name, model, seed, games, eps, threads, mode, max_choice=None, *, zero_roll=False, one_roll=None, int16=False):
    prefix = root / name
    args = [str(EXE), str(model), str(prefix), str(seed), str(games), str(eps), str(threads), mode]
    if mode == "train-deviate":
        args.append(str(max_choice if max_choice is not None else 40))
    if one_roll:
        args.extend(["--one-roll", *map(str, one_roll)])
    elif zero_roll:
        args.append("--zero-roll")
    if int16:
        args.append("--int16")
    meta = json.loads(subprocess.check_output(args))
    assert meta.get("int16", False) == int16
    assert meta.get("zero_roll", False) == zero_roll
    if one_roll:
        assert meta["one_roll"] == list(one_roll)
    scores = np.fromfile(prefix.with_suffix(".scores"), "<u2").astype(float)
    assert len(scores) == games
    meta.update(mean=float(scores.mean()), command=args)
    if mode == "train-deviate":
        assert meta["greedy_games"] + meta["deviate_games"] == games
        assert meta["greedy_recorded"] + meta["deviate_recorded"] == meta["recorded"]
        greedy_mean = meta["greedy_score_sum"] / meta["greedy_games"] if meta["greedy_games"] else 0.0
        deviate_mean = meta["deviate_score_sum"] / meta["deviate_games"] if meta["deviate_games"] else 0.0
        deviated_pct = meta["deviated_games"] / meta["deviate_games"] * 100.0 if meta["deviate_games"] else 0.0
        meta.update(
            greedy_mean=float(greedy_mean),
            deviate_mean=float(deviate_mean),
            deviated_pct=float(deviated_pct),
        )
        print(
            f"{name} {games} games, mean {scores.mean():.4f} "
            f"(greedy {greedy_mean:.2f}, deviate {deviate_mean:.2f}, "
            f"deviated {deviated_pct:.1f}%, recorded {meta['recorded']})",
            flush=True,
        )
    else:
        print(f"{name} {games} games, {mode} mean {scores.mean():.4f} (recorded {meta.get('recorded', 0)})", flush=True)
    prefix.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return scores, meta


def dataset_to_device(root, index, device):
    path = root / f"D{index}"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    rows = np.memmap(path.with_suffix(".rows"), dtype=ROW, mode="r")
    ids = rows["seed"] - meta["seed"]
    scores = np.fromfile(path.with_suffix(".scores"), "<u2")
    assert len(rows) == meta["recorded"], (len(rows), meta["recorded"])
    assert len(scores) == meta["games"]
    assert np.all(ids[1:] >= ids[:-1]) and np.array_equal(scores[ids], rows["z"])
    cutoff = int(np.searchsorted(ids, meta["games"] * 98 // 100))
    x_cpu = torch.from_numpy(rows["x"].copy())
    y_cpu = torch.from_numpy(rows["z"].astype("f4") / 100.0)
    if device.type == "cuda":
        return x_cpu.to(device, non_blocking=False), y_cpu.to(device, non_blocking=False), cutoff
    return x_cpu, y_cpu, cutoff


@torch.no_grad()
def align_b3_residual(net, datasets, scale_dev):
    num_src = len(datasets)
    weights = [1.0] if num_src == 1 else ([0.25, 0.75] if num_src == 2 else [0.15, 0.25, 0.60])
    residual = 0.0
    for (xx, yy, limit), w in zip(datasets, weights, strict=True):
        step = max(1, limit // 65536)
        xs = xx[:limit:step]
        ys = yy[:limit:step]
        preds = torch.cat([net(b.float() / scale_dev).flatten() for b in xs.split(BATCH)])
        residual += w * float((ys - preds).mean().item())
    net[-1].bias.add_(residual)
    return float(residual)


def step_update(net, opt, x_u8, y, scale_dev):
    loss = (net(x_u8.float() / scale_dev).flatten() - y).square().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item()


def tiny_batch_check(x_dev, y_dev, scale_dev, device):
    probe = network().to(device)
    optimizer = make_optimizer(probe, lr=0.001)
    bx, by = x_dev[:128], y_dev[:128]
    with torch.no_grad():
        probe[-1].bias.fill_(float(by.mean().item()))
    losses = [step_update(probe, optimizer, bx, by, scale_dev) for _ in range(150)]
    assert losses[-1] < losses[0] * 0.1, (losses[0], losses[-1])
    print(f"tiny batch MSE: {losses[0]:.6f} -> {losses[-1]:.6f}", flush=True)


def fit(net, opt, datasets, root, gen, epochs, lr, scale_dev, device):
    for group in opt.param_groups:
        group["lr"] = lr
    x, y, n = datasets[-1]
    if gen == 1:
        tiny_batch_check(x, y, scale_dev, device)
    history = []
    num_src = len(datasets)
    for epoch in range(1, epochs + 1):
        sync_device(device)
        start = perf_counter()
        order = torch.randperm(n, device=device)
        total = 0.0
        for idx in order.split(BATCH):
            if num_src == 1:
                bx, by = x[idx], y[idx]
            else:
                size = len(idx)
                older = [size // 4] if num_src == 2 else [size * 15 // 100, size // 4]
                parts_x, parts_y = [], []
                for (xx, yy, limit), count in zip(datasets, [*older, size - sum(older)], strict=True):
                    picks = torch.randint(limit, (count,), device=device)
                    parts_x.append(xx[picks])
                    parts_y.append(yy[picks])
                bx = torch.cat(parts_x)
                by = torch.cat(parts_y)
            total += step_update(net, opt, bx, by, scale_dev) * len(idx)
        with torch.no_grad():
            pred = torch.cat([net(b.float() / scale_dev) for b in x[n:].split(BATCH)])
            mse = (pred.flatten() - y[n:]).square().mean().item()
        sync_device(device)
        row = dict(
            epoch=epoch,
            lr=lr,
            steps=(n + BATCH - 1) // BATCH,
            train_mse=total * 10000.0 / n,
            holdout_mse=mse * 10000.0,
            seconds=perf_counter() - start,
        )
        history.append(row)
        print(f"V{gen} {row}", flush=True)
        (root / f"V{gen}-epochs.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


@torch.no_grad()
def export_and_check(net, path, x_holdout_dev, scale_dev):
    with path.open("wb") as out:
        out.write(b"A0160v01")
        for layer in net:
            if isinstance(layer, nn.Linear):
                layer.weight.detach().T.contiguous().cpu().numpy().astype("<f4").tofile(out)
                layer.bias.detach().cpu().numpy().astype("<f4").tofile(out)
    probe = path.with_suffix(".probe")
    try:
        x_holdout_dev.cpu().numpy().tofile(probe)
        rust = np.fromstring(
            subprocess.check_output([str(EXE), str(path), "check", str(probe)]), sep=" "
        )
    finally:
        probe.unlink(missing_ok=True)
    py = (net(x_holdout_dev.float() / scale_dev).flatten() * 100.0).cpu().numpy()
    np.testing.assert_allclose(rust, py, atol=ATOL, rtol=RTOL)
    return float(np.abs(rust - py).max())


@torch.no_grad()
def activation_diagnostics(net, x_probe_dev, scale_dev):
    h1 = torch.relu(net[0](x_probe_dev.float() / scale_dev))
    h2 = torch.relu(net[2](h1))
    return dict(
        dead_l1=int((h1.max(dim=0).values == 0).sum().item()),
        dead_l2=int((h2.max(dim=0).values == 0).sum().item()),
        w1_norm=float(net[0].weight.norm().item()),
        w2_norm=float(net[2].weight.norm().item()),
        w3_norm=float(net[4].weight.norm().item()),
        b3=float(net[4].bias.item()),
    )


def distribution(scores):
    return dict(
        mean=float(scores.mean()),
        variance=float(scores.var(ddof=1)),
        std=float(scores.std(ddof=1)),
        min=int(scores.min()),
        max=int(scores.max()),
        p05=float(np.percentile(scores, 5)),
        p25=float(np.percentile(scores, 25)),
        p50=float(np.percentile(scores, 50)),
        p75=float(np.percentile(scores, 75)),
        p95=float(np.percentile(scores, 95)),
        above280_pct=float((scores > 280).mean() * 100.0),
    )


def build_config(args, device):
    return dict(
        features="A0160v01",
        rules="solo/v1",
        align_b3_each_gen=True,
        no_bias_decay=True,
        zero_roll=args.zero_roll,
        train_seed=args.train_seed,
        seed_base=args.seed_base,
        batch=BATCH,
        device=device.type,
        torch=str(torch.__version__),
        cuda_version=str(torch.version.cuda) if device.type == "cuda" else None,
        gpu_name=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        threads=args.threads,
        train_threads=args.train_threads,
        int16=args.int16,
        atol=ATOL,
        rtol=RTOL,
        val_seed=VAL_SEED,
        val_games=VAL_GAMES,
        replay_mix="60/25/15 with stage reset",
        stages=([dict(STAGES[-1], start=75, end=77, name="one_roll", games=4000,
                      reset_replay=True, nodes=args.one_roll_nodes, search_seed=args.search_seed_base)]
                if args.one_roll_from else STAGES),
    )


def cpu_state_dict(state):
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().clone()
    if isinstance(state, dict):
        return {k: cpu_state_dict(v) for k, v in state.items()}
    if isinstance(state, list):
        return [cpu_state_dict(v) for v in state]
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--until", type=int, default=75)
    parser.add_argument("--train-seed", type=int, default=101)
    parser.add_argument("--seed-base", type=int, default=1000000000)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--train-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--int16", action="store_true", help="Use AVX2 INT16 NNUE for self-play and validation")
    parser.add_argument("--zero-roll", action="store_true", help="Use 0-roll after D0 and validate both policies")
    parser.add_argument("--one-roll-from", type=Path, help="Branch from frozen zero-roll V74")
    parser.add_argument("--one-roll-nodes", type=int, default=6000,
                        help="Node threshold for V74 continuation self-play")
    parser.add_argument("--search-seed-base", type=int, default=3000000000)
    args = parser.parse_args()
    if not args.one_roll_from and (args.one_roll_nodes != 6000 or args.search_seed_base != 3000000000):
        parser.error("Search parameters require --one-roll-from")
    if args.one_roll_from and (args.one_roll_nodes <= 0 or args.search_seed_base < 0):
        parser.error("Expected positive node threshold and nonnegative search seed base")
    global BATCH
    if args.one_roll_from:
        args.zero_roll = True
        BATCH = 1024
        if not 75 <= args.until <= 77 or args.seed_base < 2000000000:
            parser.error("5B requires --until 75..77 and --seed-base >= 2000000000")
        if not args.resume:
            source = args.one_roll_from
            assert (source / "V74.bin").read_bytes() == Path("models/zero-roll-s101-V74.bin").read_bytes()
            args.run.mkdir(parents=True, exist_ok=False)
            for name in ("V74.bin", "V74.scores", "random.scores"):
                shutil.copyfile(source / name, args.run / name)
            ck = torch.load(source / "V74.pt", weights_only=True)
            assert ck["gen"] == 74 and ck["config"]["zero_roll"]
            assert args.train_seed == ck["config"]["train_seed"]
            ck.update(best=-1., best_gen=-1)
            torch.save(ck, args.run / "latest.pt")
            config = build_config(args, torch.device(args.device))
            (args.run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            args.resume = True

    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but not available"
    device = torch.device(args.device)
    torch.set_num_threads(args.train_threads)
    torch.manual_seed(args.train_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.train_seed)
    torch.use_deterministic_algorithms(True)

    root = args.run
    net = network().to(device)
    scale_dev = SCALE.to(device)

    if args.resume:
        saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
        config = build_config(args, device)
        assert saved.get("int16", False) == args.int16, "inference precision mismatch"
        assert saved["stages"] == config["stages"], "stage schedule mismatch"
        assert saved.get("zero_roll", False) == args.zero_roll, "self-play policy mismatch"
        assert saved["train_seed"] == config["train_seed"], "train_seed mismatch"
        assert saved["seed_base"] == config["seed_base"], "seed_base mismatch"
        opt = make_optimizer(net, config["stages"][0]["lr"])
        ck = torch.load(root / "latest.pt", weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start = int(ck["gen"]) + 1
        best = float(ck["best"])
        best_gen = int(ck["best_gen"])
        replay_start = int(ck["replay_start"])
        print(
            f"resumed from V{ck['gen']} (best V{best_gen}={best:.4f}, replay_start={replay_start}) -> V{args.until} on {device}",
            flush=True,
        )
    else:
        config = build_config(args, device)
        root.mkdir(parents=True, exist_ok=False)
        (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        simulate(root, "random", "-", VAL_SEED, VAL_GAMES, 0, args.threads, "eval")
        opt = make_optimizer(net, config["stages"][0]["lr"])
        start, best, best_gen, replay_start = 1, -1.0, -1, 0
        print(
            f"starting fresh run {root} V1..V{args.until} seed={args.train_seed} base={args.seed_base} device={device}",
            flush=True,
        )

    random_scores = np.fromfile(root / "random.scores", "<u2").astype(float)
    stages = config["stages"]
    cache = {}

    for gen in range(start, args.until + 1):
        started = perf_counter()
        st = stage_for(stages, gen)
        parent = gen - 1
        is_stage_start = gen == st["start"]
        source_gen = parent
        switch_source_gen = None
        if is_stage_start and st.get("pick_best_window") and gen > 1:
            win_start = max(1, parent - int(st["pick_best_window"]) + 1)
            candidates = []
            for g in range(win_start, parent + 1):
                rep_g = json.loads((root / f"V{g}-report.json").read_text(encoding="utf-8"))
                candidates.append((float(rep_g["distribution"]["mean"]), g))
            best_mean, source_gen = max(candidates, key=lambda item: item[0])
            switch_source_gen = source_gen
            if source_gen != parent:
                src_ck = torch.load(root / f"V{source_gen}.pt", weights_only=True)
                net.load_state_dict(src_ck["model"])
            print(
                f"V{gen}: switch guard picked V{source_gen} (mean={best_mean:.4f}) from V{win_start}..V{parent}",
                flush=True,
            )
        if is_stage_start and st.get("reset_replay"):
            replay_start = parent
            cache.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if is_stage_start and st.get("reset_optimizer") and gen > 1:
            opt = make_optimizer(net, st["lr"])
            print(f"V{gen}: stage '{st['name']}' reset replay (from D{replay_start}) & rebuilt AdamW (lr={st['lr']})", flush=True)

        previous = "-" if st.get("random_policy") else root / f"V{source_gen}.bin"
        base = config["seed_base"] + gen * 1_000_000
        simulate(
            root, f"D{parent}", previous, base, st["games"], st["eps"],
            config["threads"], st["mode"], st.get("max_choice"),
            zero_roll=args.zero_roll and previous != "-",
            int16=args.int16 and previous != "-",
            one_roll=(st["nodes"], st["search_seed"] + gen * 1_000_000) if args.one_roll_from else None,
        )

        needed = list(range(max(replay_start, gen - 3), gen))
        evicted = False
        for k in list(cache.keys()):
            if k not in needed:
                del cache[k]
                evicted = True
        if evicted and device.type == "cuda":
            torch.cuda.empty_cache()
        for idx in needed:
            if idx not in cache:
                cache[idx] = dataset_to_device(root, idx, device)
        datasets = [cache[idx] for idx in needed]

        b3_delta = align_b3_residual(net, datasets, scale_dev)
        print(
            f"V{gen}: aligned b3 by {b3_delta:+.6f} ({b3_delta * 100.0:+.2f} pts) -> b3={net[-1].bias.item():+.6f}",
            flush=True,
        )

        history = fit(net, opt, datasets, root, gen, st["epochs"], st["lr"], scale_dev, device)
        x_dev, _, n = datasets[-1]
        assert len(x_dev) - n >= BATCH, f"holdout too small: {len(x_dev) - n}"
        path = root / f"V{gen}.bin"
        error = export_and_check(net, path, x_dev[n : n + BATCH], scale_dev)
        diag = activation_diagnostics(net, x_dev[n : n + BATCH], scale_dev)
        scores, meta = simulate(root, f"V{gen}", path, VAL_SEED, VAL_GAMES, 0, config["threads"], "eval", int16=args.int16)

        rounds = (np.array(meta["round_sum"], dtype=float) / np.array(meta["round_n"], dtype=float)).tolist()
        opening = float(rounds[0])
        bias = opening - float(scores.mean())
        dist = distribution(scores)
        extra = {}
        if args.zero_roll:
            zero, zero_meta = simulate(root, f"Z{gen}", path, VAL_SEED, VAL_GAMES, 0,
                                       config["threads"], "eval", zero_roll=True, int16=args.int16)
            extra["zero_roll"] = dict(distribution=distribution(zero), evaluation=zero_meta,
                                      paired=interval(zero - scores))

        diff = {"random": [float(v) for v in interval(scores - random_scores)]}
        if gen > 1:
            prev_scores = np.fromfile(root / f"V{parent}.scores", "<u2").astype(float)
            diff["prev"] = [float(v) for v in interval(scores - prev_scores)]

        peak_mib = float(torch.cuda.max_memory_allocated(device) / 1024**2) if device.type == "cuda" else 0.0
        report = dict(
            gen=gen,
            stage=st["name"],
            mode=st["mode"],
            eps=100 if st.get("random_policy") else st["eps"],
            lr=st["lr"],
            replay_sources=[f"D{i}" for i in needed],
            validation=[float(v) for v in interval(scores)],
            distribution=dist,
            rounds=rounds,
            opening=opening,
            bias=bias,
            differences=diff,
            max_error=error,
            peak_vram_mib=peak_mib,
            elapsed=perf_counter() - started,
            train_rows=int(n),
            holdout_rows=int(len(x_dev) - n),
            b3_delta=b3_delta,
            diagnostics=diag,
            epochs=history,
            evaluation=meta,
            **extra,
        )
        if switch_source_gen is not None:
            report["switch_source_gen"] = switch_source_gen
        (root / f"V{gen}-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"V{gen} [{st['name']} lr={st['lr']}] mean={dist['mean']:.2f} var={dist['variance']:.2f} "
            f"std={dist['std']:.2f} min={dist['min']} max={dist['max']} >280={dist['above280_pct']:.2f}% "
            f"open={opening:.2f} bias={bias:+.2f} mse={history[-1]['holdout_mse']:.1f} "
            f"deadL1={diag['dead_l1']} deadL2={diag['dead_l2']} w2={diag['w2_norm']:.2f} "
            f"dt={report['elapsed']:.2f}s",
            flush=True,
        )
        improved = dist["mean"] > best
        if improved:
            best = dist["mean"]
            best_gen = gen
        ck = dict(
            model=cpu_state_dict(net.state_dict()),
            optimizer=cpu_state_dict(opt.state_dict()),
            gen=gen,
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            replay_start=replay_start,
            config=config,
            best=best,
            best_gen=best_gen,
        )
        torch.save(ck, root / f"V{gen}.pt")
        if improved:
            shutil.copyfile(path, root / "best.bin")
            shutil.copyfile(root / f"V{gen}.pt", root / "best.pt")
        torch.save(ck, root / "next.pt")
        (root / "next.pt").replace(root / "latest.pt")


if __name__ == "__main__":
    main()
