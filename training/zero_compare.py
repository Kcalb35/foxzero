"""Backfill phase 3 search scores and compare matched validation games."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def backfill(old, dst, cfg, threads):
    dst.mkdir(exist_ok=True)
    exe = Path("engine/target/release/examples/learn" + (".exe" if sys.platform == "win32" else ""))
    for g in range(1, 76):
        prefix = dst / f"Z{g}"
        meta_path = prefix.with_suffix(".json")
        if meta_path.exists():
            continue
        cmd = [str(exe), str(old / f"V{g}.bin"), str(prefix), str(cfg["val_seed"]),
               str(cfg["val_games"]), "0", str(threads), "eval", "--zero-roll"]
        meta = json.loads(subprocess.check_output(cmd))
        assert meta["zero_roll"] and meta["epsilon_pct"] == 0
        scores = np.fromfile(prefix.with_suffix(".scores"), "<u2")
        assert len(scores) == cfg["val_games"]
        meta.update(mean=float(scores.mean()), command=cmd)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(g, meta["mean"], flush=True)


def interval(diff):
    m = diff.mean()
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    return m, m - half, m + half


def compare(old, dst, run, cfg, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    series = {}
    for g in range(1, 76):
        row = {"gen": g}
        for name, root, policy in (("old", old, "V"), ("old_zero", dst, "Z"),
                                   ("new", run, "V"), ("new_zero", run, "Z")):
            stem = root / f"{policy}{g}"
            meta = read(stem.with_suffix(".json"))
            sc = np.fromfile(stem.with_suffix(".scores"), "<u2").astype(float)
            assert len(sc) == meta["games"] == cfg["val_games"]
            assert meta["seed"] == cfg["val_seed"] and meta["epsilon_pct"] == 0
            assert meta.get("zero_roll", False) == (policy == "Z")
            assert sc.mean() == meta["mean"]
            series.setdefault(name, []).append(sc)
            row[name] = sc.mean()
            row[name + "_gt280_pct"] = (sc > 280).mean() * 100
            row[name + "_s"] = meta["seconds"]
            row[name + "_wall_us_per_decision"] = 1e6 * meta["seconds"] / meta["decisions"]
        for name, x, y in (("greedy_gain", "new", "old"), ("zero_gain", "new_zero", "old_zero"),
                           ("search_gain", "new_zero", "new")):
            values = interval(series[x][-1] - series[y][-1])
            for suffix, value in zip(("", "_lo", "_hi"), values):
                row[name + suffix] = value
        data = read(run / f"D{g-1}.json")
        assert data["zero_roll"] == (g > 1)
        assert data["seed"] == cfg["seed_base"] + g * 1_000_000
        for tag, folder in (("old", old), ("new", run)):
            report = read(folder / f"V{g}-report.json")
            row[tag + "_mse"] = report["epochs"][-1]["holdout_mse"]
        rows.append(row)
    assert all(np.array_equal(series[k][0], series["new" + k[3:]][0]) for k in ("old", "old_zero"))
    with open(f"{output}-paired.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key, values in series.items():
        arr = np.stack(values)
        best = int(arr.mean(axis=1).argmax())
        print(key, "best", best + 1, arr[best].mean(), "last", arr[-1].mean())
        series[key] = arr
    best = int(series["new"].mean(axis=1).argmax())
    for tag in ("", "_zero"):
        a, b = series["new" + tag], series["old" + tag]
        for label, diff in (("best greedy", a[best] - b[67]), ("last", a[-1] - b[-1]),
                            ("V71-75", (a[-5:] - b[-5:]).mean(axis=0))):
            print("new" + tag, label, interval(diff))
        print("windows", [(i + 1, round(a[i:i+5].mean(), 3), round(b[i:i+5].mean(), 3))
                          for i in range(0, 75, 5)])
    print("best new greedy vs old zero", interval(series["new"][best] - series["old_zero"][67]))

    def col(key):
        return np.array([r[key] for r in rows])

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    fig.suptitle("FoxZero  ·  75 代同种子对照    /    每代 10,000 局验证", fontsize=16)
    teal, plum, gray = "#007767", "#994827", "#536889"
    x = col("gen")
    for ax, suffix, title in zip(axes[0], ("", "_zero"), ("无搜索验证均分", "0-Roll 验证均分")):
        ax.plot(x, col("old" + suffix), color=gray, label="阶段 3 训练")
        ax.plot(x, col("new" + suffix), color=teal, label="0-Roll 训练")
        ax.set_title(title)
    ax = axes[1, 0]
    for key, color, label in (("greedy_gain", plum, "无搜索"), ("zero_gain", teal, "0-Roll")):
        ax.plot(x, col(key), color=color, label=label)
        ax.fill_between(x, col(key + "_lo"), col(key + "_hi"), alpha=.14, color=color)
    ax.axhline(0, color=gray, lw=.8)
    ax.set_title("同代配对分差与 95% 区间（新训练 − 阶段 3）")
    ax = axes[1, 1]
    ax.plot(x, col("old_mse"), color=gray, label="阶段 3 训练")
    ax.plot(x, col("new_mse"), color=teal, label="0-Roll 训练")
    ax.set_title("各自自玩留出局面 MSE（分²）")
    for ax in axes.flat:
        ax.axvline(40.5, ls="--", lw=1, color="#a0aabb")
        ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 75])
        ax.set_xlim(1, 75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(f"{output}-paired.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--backfill", type=int, metavar="THREADS")
    parser.add_argument("--output", type=Path, default=Path("docs/phase5a3"))
    args = parser.parse_args()
    cfg = read(args.run / "config.json")
    old_cfg = read(args.old / "config.json")
    for key in ("rules", "features", "train_seed", "seed_base", "val_seed", "val_games", "batch", "stages"):
        assert old_cfg[key] == cfg[key], key
    dst = args.run / "phase3_zero"
    if args.backfill:
        backfill(args.old, dst, cfg, args.backfill)
    else:
        compare(args.old, dst, args.run, cfg, args.output)


if __name__ == "__main__":
    main()
