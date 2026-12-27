"""Self-contained reporting & visualization for FoxZero A0-160 training runs.

Usage:
  python training/report.py <run_dir> <out_prefix> [end_gen]
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_ci(diff):
    m = float(diff.mean())
    h = float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))
    return m, m - h, m + h


def fmt_ci(diff):
    m, lo, hi = paired_ci(diff)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def make_ticks(start, end):
    step = 5 if end >= 20 else 2
    ts = [start]
    for g in range(start + 1, end):
        if g % step == 0 and g - ts[-1] >= max(2, step // 2) and end - g >= max(2, step // 2 + 1):
            ts.append(g)
    if end != ts[-1]:
        ts.append(end)
    return ts


def main():
    run_dir = Path(sys.argv[1])
    out_prefix = Path(sys.argv[2])
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    cfg = read_json(run_dir / "config.json")
    stages = cfg["stages"]
    final_gen = int(stages[-1]["end"])
    end_gen = int(sys.argv[3]) if len(sys.argv) > 3 else final_gen
    sdev_stages = [st for st in stages if st["mode"] == "train-deviate"]
    sdev_start = int(sdev_stages[0]["start"])
    stage1_end = sdev_start - 1
    random_scores = np.fromfile(run_dir / "random.scores", "<u2").astype(float)

    rows = []
    epoch_rows = []
    scores_by_gen = {}
    for g in range(1, end_gen + 1):
        rep = read_json(run_dir / f"V{g}-report.json")
        d = read_json(run_dir / f"D{g - 1}.json")
        ev = rep["evaluation"]
        sc = np.fromfile(run_dir / f"V{g}.scores", "<u2").astype(float)
        scores_by_gen[g] = sc
        dist = rep["distribution"]
        epochs = rep["epochs"]
        rounds = rep["rounds"]
        parts = np.array(ev["area_sum"] + ev["resource_sum"], dtype=float) / len(sc)
        diffs = rep["differences"]
        d_prev = diffs["prev"][0] if "prev" in diffs else ""
        diag = rep.get("diagnostics", {})

        rows.append(
            dict(
                gen=g,
                stage=rep["stage"],
                mode=rep["mode"],
                eps=rep["eps"],
                lr=rep["lr"],
                mean=dist["mean"],
                variance=dist["variance"],
                std=dist["std"],
                min=dist["min"],
                max=dist["max"],
                p05=dist["p05"],
                p50=dist["p50"],
                p95=dist["p95"],
                above280_pct=dist["above280_pct"],
                opening=rep["opening"],
                bias=rep["bias"],
                **{f"round{i + 1}": float(v) for i, v in enumerate(rounds)},
                **dict(zip("yellow blue green orange purple fox_score foxes rerolls extras".split(), [float(v) for v in parts])),
                delta_prev=d_prev,
                selfplay_all=float(d["mean"]),
                selfplay_greedy=d.get("greedy_mean", ""),
                selfplay_deviate=d.get("deviate_mean", ""),
                deviated_pct=d.get("deviated_pct", ""),
                recorded_rows=int(d.get("recorded", rep["train_rows"] + rep["holdout_rows"])),
                train_rows=int(rep["train_rows"]),
                holdout_rows=int(rep["holdout_rows"]),
                steps=int(sum(e["steps"] for e in epochs)),
                train_mse=float(epochs[-1]["train_mse"]),
                holdout_mse=float(epochs[-1]["holdout_mse"]),
                generate_s=float(d["seconds"]),
                train_s=float(sum(e["seconds"] for e in epochs)),
                eval_s=float(ev["seconds"]),
                eval_per_s=float(ev["evaluations"] / ev["seconds"]),
                us_per_decision=float(1e6 * ev["seconds"] / ev["decisions"]),
                max_error=float(rep["max_error"]),
                peak_vram_mib=float(rep.get("peak_vram_mib", 0.0)),
                dead_l1=diag.get("dead_l1", ""),
                dead_l2=diag.get("dead_l2", ""),
                w1_norm=diag.get("w1_norm", ""),
                w2_norm=diag.get("w2_norm", ""),
                w3_norm=diag.get("w3_norm", ""),
                b3=diag.get("b3", ""),
                b3_delta=rep.get("b3_delta", ""),
                elapsed_s=float(rep["elapsed"]),
            )
        )
        for e in epochs:
            epoch_rows.append(dict(gen=g, **e))

    with Path(f"{out_prefix}-metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with Path(f"{out_prefix}-epochs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        w.writeheader()
        w.writerows(epoch_rows)

    def col(k):
        return np.array([float(r[k]) for r in rows])

    xs = np.arange(1, end_gen + 1)
    ticks = make_ticks(1, end_gen)
    stage_lines = [int(st["start"]) - 0.5 for st in sdev_stages if int(st["start"]) <= end_gen]
    best_g = max(range(1, end_gen + 1), key=lambda g: rows[g - 1]["mean"])
    best_sc = scores_by_gen[best_g]

    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "font.size": 10,
            "axes.titleweight": "bold",
            "text.color": "#18334b",
        }
    )
    teal, orange, blue, slate = "#007f75", "#d45727", "#3467ad", "#6c7888"

    # 3x2 progress dashboard
    fig, axes = plt.subplots(3, 2, figsize=(13.4, 10.6), layout="constrained")
    ((a1, a2), (a3, a4), (a5, a6)) = axes
    fig.suptitle(
        f"FoxZero A0-160（seed={cfg['train_seed']}, {cfg['device'].upper()}）V1–V{end_gen} 训练看板（10,000 局 · 无搜索）",
        fontsize=15,
    )

    a1.plot(xs, col("mean"), "o-", ms=3.0, lw=1.9, color=teal, label="实际验证均分")
    a1.plot(xs, col("opening"), "s-", ms=2.4, lw=1.5, color=orange, alpha=0.88, label="开局首步估值")
    a1.axhline(280.0, color=blue, ls="--", lw=1.1, label="官方最高评级 280")
    a1.set_title(f"平均得分与开局估值（最佳 V{best_g}={rows[best_g - 1]['mean']:.2f}）")
    a1.legend(frameon=False, fontsize=8.4, loc="lower right")

    a2.plot(xs, col("train_mse"), "o-", ms=2.8, lw=1.7, color=orange, label="混合训练 MSE")
    a2.plot(xs, col("holdout_mse"), "s-", ms=2.8, lw=1.7, color=teal, label="当代留出 MSE")
    a2.set_title(f"Loss（MSE，V{end_gen} 留出 {rows[-1]['holdout_mse']:.1f}）")
    a2.legend(frameon=False, fontsize=8.5, loc="upper right")

    a3.plot(xs, col("std"), "o-", ms=3.0, lw=1.8, color=blue, label="终分标准差 Std")
    ymin3, ymax3 = a3.get_ylim()
    a3.set_ylim(ymin3, ymax3 + (ymax3 - ymin3) * 0.14)
    a3.set_title(f"得分标准差（V{best_g}={rows[best_g - 1]['std']:.2f}）")
    a3.legend(frameon=False, fontsize=8.5, loc="lower right")

    a4.fill_between(xs, col("min"), col("max"), color="#d8e3ec", alpha=0.65, label="最低～最高")
    a4.fill_between(xs, col("p05"), col("p95"), color="#8bb5d9", alpha=0.45, label="P05～P95")
    a4.plot(xs, col("max"), lw=1.3, color=teal, label=f"最高 (峰值 {int(col('max').max())})")
    a4.plot(xs, col("p50"), lw=1.8, color=blue, label=f"中位数 (V{best_g}={int(rows[best_g - 1]['p50'])})")
    a4.plot(xs, col("min"), lw=1.3, color=orange, label=f"最低 (极小 {int(col('min').min())})")
    a4.set_ylim(min(25, col("min").min() - 48), col("max").max() + 18)
    a4.set_title(f"终分范围（V{best_g}: [{int(rows[best_g - 1]['min'])}, {int(rows[best_g - 1]['max'])}]）")
    a4.legend(frameon=False, fontsize=7.6, loc="lower center", ncol=3)

    a5.plot(xs, col("above280_pct"), "o-", ms=3.0, lw=1.9, color=teal, label=">280 分占比（%）")
    a5.set_title(f"超过 280 分概率（V{best_g}={rows[best_g - 1]['above280_pct']:.2f}%）")
    a5.legend(frameon=False, fontsize=8.5, loc="lower right")

    bar_colors = [slate if g <= stage1_end else orange for g in xs]
    a6.bar(xs, col("bias"), color=bar_colors, alpha=0.88)
    a6.axhline(0, color="#18334b", lw=1)
    a6.axhspan(-1.0, 1.0, color=teal, alpha=0.14, label="±1.0 参考带")
    a6.set_title(f"开局估值偏差（V{end_gen}={rows[-1]['bias']:+.2f}）")
    a6.legend(frameon=False, fontsize=8.5, loc="lower right")

    for ax in axes.ravel():
        for sw in stage_lines:
            ax.axvline(sw, color="#8a68a8", ls="--", lw=1.0, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", color="#dee6eb")
        ax.set_axisbelow(True)
        ax.set_xticks(ticks, [f"V{g}" for g in ticks])

    fig.savefig(f"{out_prefix}-progress.png", dpi=125)
    plt.close(fig)

    if end_gen >= final_gen:
        fig2, ((b1, b2), (b3, b4)) = plt.subplots(2, 2, figsize=(13.0, 8.2), layout="constrained")
        fig2.suptitle(f"FoxZero A0-160（V1–V{end_gen}）校准、得分构成、神经元活性与终分分布", fontsize=15)

        rs = np.arange(1, 7)
        cal_gens = list(dict.fromkeys([stage1_end, sdev_start + 9, sdev_start + 24, final_gen]))
        for g, color in zip(cal_gens, [slate, orange, blue, teal]):
            if 1 <= g <= end_gen:
                rr = rows[g - 1]
                b1.plot(rs, [rr[f"round{r}"] - rr["mean"] for r in rs], "o-", lw=1.8, color=color, label=f"V{g} ({rr['stage']})")
        b1.axhline(0, color="#18334b", lw=1)
        b1.set_xticks(rs, [f"第{r}轮" for r in rs])
        b1.set_title("各轮首次选骰估值 − 验证均分")
        b1.legend(frameon=False, fontsize=8.5, loc="lower right")

        fields = "yellow blue green orange purple fox_score".split()
        b2.stackplot(
            xs,
            *(col(k) for k in fields),
            labels=list("黄蓝绿橙紫") + ["狐狸"],
            colors=["#e8c459", "#528bca", "#4eae8e", "#ec8850", "#996bac", "#314c68"],
        )
        b2.set_title("每局平均得分构成")
        b2.set_ylim(0, col("mean").max() * 1.28)
        b2.legend(ncols=3, loc="upper left", fontsize=8.5, frameon=False)
        b2.set_xticks(ticks, [f"V{g}" for g in ticks])

        if all(r["dead_l2"] != "" for r in rows):
            b3.plot(xs, col("dead_l1"), "s-", ms=2.4, lw=1.7, color=orange, label="L1 死神经元 (/128)")
            b3.plot(xs, col("dead_l2"), "o-", ms=2.6, lw=1.9, color=teal, label="L2 死神经元 (/32)")
            b3.set_ylim(-0.5, max(12.0, max(col("dead_l1").max(), col("dead_l2").max()) + 3.0))
            b3.set_ylabel("死神经元数量")
            b3.set_title(f"死神经元演化（V{end_gen}: L1={int(rows[-1]['dead_l1'])}/128, L2={int(rows[-1]['dead_l2'])}/32）")
            b3.legend(frameon=False, fontsize=8.5, loc="upper right")
            for sw in stage_lines:
                b3.axvline(sw, color="#8a68a8", ls="--", lw=1.0, alpha=0.75)
            b3.set_xticks(ticks, [f"V{g}" for g in ticks])
        else:
            b3.plot(xs, col("mean"), "o-", ms=2.5, lw=1.8, color=teal)
            b3.set_title("验证均分轨迹")
            b3.set_xticks(ticks, [f"V{g}" for g in ticks])

        bins = np.arange(20, 340, 5)
        st1_sc = scores_by_gen[stage1_end]
        b4.hist(random_scores, bins=bins, alpha=0.32, color=slate, label=f"随机 (μ={random_scores.mean():.2f})")
        b4.hist(st1_sc, bins=bins, alpha=0.40, color=orange, label=f"V{stage1_end} 阶段一末 (μ={st1_sc.mean():.2f})")
        b4.hist(best_sc, bins=bins, alpha=0.52, color=teal, label=f"V{best_g} 最佳 (μ={best_sc.mean():.2f}, σ={best_sc.std(ddof=1):.2f})")
        b4.axvline(best_sc.mean(), color=teal, ls="--", lw=1.3)
        b4.set_title("终分分布演化（10,000 局验证集）")
        b4.set_xlabel("终分")
        b4.set_ylabel("对局数")
        b4.legend(frameon=False, fontsize=8.2, loc="upper left")

        for ax in (b1, b2, b3, b4):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", color="#dee6eb")
            ax.set_axisbelow(True)
        for ax in (b1, b2, b3):
            ax.spines["left"].set_visible(False)

        fig2.savefig(f"{out_prefix}-compare.png", dpi=125)
        plt.close(fig2)

    print(f"=== RUN SUMMARY: {run_dir} (V1..V{end_gen}) ===")
    print(
        f"random_mean={random_scores.mean():.4f} "
        f"total_elapsed_s={sum(r['elapsed_s'] for r in rows):.2f} "
        f"gen_s={sum(r['generate_s'] for r in rows):.2f} "
        f"train_s={sum(r['train_s'] for r in rows):.2f} "
        f"eval_s={sum(r['eval_s'] for r in rows):.2f} "
        f"recorded_rows={sum(r['recorded_rows'] for r in rows)} "
        f"steps={sum(r['steps'] for r in rows)} "
        f"max_err={max(r['max_error'] for r in rows):.6f} "
        f"peak_vram_mib={max(r['peak_vram_mib'] for r in rows):.1f}"
    )

    print("\n=== 5-GEN WINDOWS (paired by seed) ===")
    prev_win = None
    for s in range(1, end_gen + 1, 5):
        if s + 4 > end_gen:
            continue
        warr = np.stack([scores_by_gen[g] for g in range(s, s + 5)]).mean(axis=0)
        bavg = float(np.mean([rows[g - 1]["bias"] for g in range(s, s + 5)]))
        savg = float(np.mean([rows[g - 1]["std"] for g in range(s, s + 5)]))
        oavg = float(np.mean([rows[g - 1]["above280_pct"] for g in range(s, s + 5)]))
        dadj = fmt_ci(warr - prev_win) if prev_win is not None else "—"
        spg = f" sp_greedy={np.mean([rows[g - 1]['selfplay_greedy'] for g in range(s, s + 5)]):.2f}" if s >= sdev_start else ""
        print(
            f"V{s:2d}..V{s+4:2d}: mean={warr.mean():.2f} std_avg={savg:.2f} "
            f"bias={bavg:+.2f} >280={oavg:.2f}% vs_prev={dadj}{spg}"
        )
        prev_win = warr

    print("\n=== KEY MODELS ===")
    for g in dict.fromkeys([1, 15, 25, stage1_end, sdev_start + 9, sdev_start + 24, best_g, end_gen]):
        if g < 1 or g > end_gen:
            continue
        r = rows[g - 1]
        tag = " (BEST)" if g == best_g else (" (FINAL)" if g == end_gen else "")
        diag_str = f" deadL1={r['dead_l1']} deadL2={r['dead_l2']} w2={float(r['w2_norm']):.2f} b3={float(r['b3']):+.3f}" if r["dead_l2"] != "" else ""
        print(
            f"V{g:2d}{tag}: stage={r['stage']} lr={r['lr']} mean={r['mean']:.4f} var={r['variance']:.2f} "
            f"std={r['std']:.2f} min={int(r['min'])} max={int(r['max'])} "
            f"p05={r['p05']:.0f} p50={r['p50']:.0f} p95={r['p95']:.0f} >280={r['above280_pct']:.2f}% "
            f"open={r['opening']:.2f} bias={r['bias']:+.2f} mse={r['holdout_mse']:.2f}{diag_str} "
            f"us/dec={r['us_per_decision']:.2f}"
        )

    br = rows[best_g - 1]
    print(
        f"\nBEST V{best_g} AREAS: Y={br['yellow']:.2f} B={br['blue']:.2f} G={br['green']:.2f} "
        f"O={br['orange']:.2f} P={br['purple']:.2f} FoxScore={br['fox_score']:.2f} "
        f"foxes={br['foxes']:.3f} rerolls={br['rerolls']:.3f} extras={br['extras']:.3f}"
    )
    print(f"wrote {out_prefix}-metrics.csv, {out_prefix}-epochs.csv, {out_prefix}-progress.png" + (f", {out_prefix}-compare.png" if end_gen >= final_gen else ""))


if __name__ == "__main__":
    main()
