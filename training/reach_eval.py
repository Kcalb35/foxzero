"""Paired evaluation for the strict threshold and mean, with no exploration."""
import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

BASELINE = "models/zero-roll-s101-V74.bin"
EXAMPLES = Path("engine/target/release/examples")
SUFFIX = ".exe" if os.name == "nt" else ""


def wilson(wins, n, z=1.959963984540054):
    p = wins/n
    center = p + z*z/(2*n)
    radius = z*math.sqrt((p*(1-p) + z*z/(4*n))/n)
    return [(center-radius)/(1+z*z/n), (center+radius)/(1+z*z/n)]


def paired(values):
    mean = float(values.mean())
    half = float(1.959963984540054*values.std(ddof=1)/math.sqrt(len(values)))
    return [mean, mean-half, mean+half]


def summary(x, base=None):
    n = len(x)
    win = (x > 280).astype(float)
    k = int(win.sum())
    out = dict(n=n, mean=paired(x), rate=float(win.mean()), wins=k, exactly280=int((x==280).sum()),
               ci=wilson(k, n), lower95=wilson(k, n, 1.6448536269514722)[0],
               p01_05_10_50_95_99=np.percentile(x, [1, 5, 10, 50, 95, 99]).tolist(),
               worst=float(x.min()), below250=int((x<250).sum()), std=float(x.std(ddof=1)))
    if base is not None:
        out.update(delta=paired(x-base), delta_win=paired(win-(base>280)),
                   rescued=int(((x>280) & (base<=280)).sum()),
                   lost=int(((x<=280) & (base>280)).sum()))
    return out


def results(path, seed, n):
    with path.open() as f:
        data = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in data] == list(range(seed, seed+n))
    key = "score" if "score" in data[0] else "zero_roll"
    x = np.array([int(r[key]) for r in data])
    if key != "score":
        return x, {}
    assert all(sum(int(r[k]) for k in ["y","b","g","o","p","fox"]) == int(r[key]) for r in data)
    times = np.fromiter((int(t) for r in data for t in r["times"].split("|")), dtype=np.int64)
    assert times.sum() == sum(int(r["ns"]) for r in data)
    assert len(times) == sum(int(r["steps"]) for r in data)
    assert all(not int(r["dead"]) or int(r["score"]) <= 280 for r in data)
    dead = np.bincount([int(r["dead"]) for r in data if int(r["score"])<=280], minlength=7)
    return x, dict(steps=len(times), mean_ms=float(times.mean()/1e6),
                   p50_95_99_999_max_ms=(np.percentile(times,[50,95,99,99.9,100])/1e6).tolist(),
                   over100ms=int((times>100_000_000).sum()), dead=dead.tolist())


def evaluate(root, models, n, seed, search, threads, examples=EXAMPLES, reference=True, baseline_examples=EXAMPLES):
    root.mkdir(parents=True, exist_ok=False)
    def run(name, cmd, baseline):
        t = perf_counter()
        cmd = list(map(str, cmd))
        path = root / f"{name}.csv"
        if baseline:
            with path.open("xb") as out:
                meta = json.loads(subprocess.run(cmd, check=True, stdout=out, stderr=subprocess.PIPE).stderr)
        else:
            meta = json.loads(subprocess.check_output(cmd))
        seconds = perf_counter()-t
        scores, times = results(path, seed, n)
        meta.update(elapsed=seconds, cmd=cmd, sha256=sha256(Path(cmd[1]).read_bytes()).hexdigest(),
                    executable_sha256=sha256(Path(cmd[0]).read_bytes()).hexdigest())
        if baseline:
            times = dict(steps=meta["decisions"], mean_ms=meta["mean_ns"]/1e6,
                         p50_95_99_max_ms=[v/1e6 for v in meta["p50_95_99_max_ns"]])
        res = dict(**summary(scores, ref), timing=times, run=meta)
        (root/f"{name}.json").write_text(json.dumps(res, indent=2))
        print(f"{name}: {res['mean'][0]:.3f} {res['rate']:.3%} "
              f"{times['mean_ms']:.4f}ms {seconds:.1f}s", flush=True)
        all_scores[name] = scores
        return scores

    all_scores = {}
    ref = None
    if reference:
        ref = run("v74", [baseline_examples / ("paired"+SUFFIX), BASELINE, seed, n, threads, "--reuse"], True)
    for spec in models:
        name, path, premium, *budget = spec.split(",")
        assert name.isidentifier() and name not in all_scores and len(budget) in (0,5,6)
        scores = run(name, [examples/("reach"+SUFFIX), path, root/name, seed, n, threads, premium,
                            "eval", 0, 0, *budget[:5], *([search] if budget else []), *budget[5:]], False)
        if ref is None:
            ref = scores
    with (root/"paired.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", *all_scores])
        writer.writerows(zip(range(seed, seed+n), *all_scores.values(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("spec", nargs="+", help="id,model,premium[,width,samples,depth,nodes,prior[,endgame]]")
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    parser.add_argument("--baseline-examples", type=Path, default=EXAMPLES)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--search", type=int, default=97000000000)
    parser.add_argument("--skip-v74", action="store_true")
    a = parser.parse_args()
    assert a.games > 1
    evaluate(a.root, a.spec, a.games, a.seed, a.search, a.threads, a.examples, not a.skip_v74, a.baseline_examples)
