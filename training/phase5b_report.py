"""Rebuild phase 5B tables from scored games, training logs and checkpoints."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/phase5b")
SRC = Path("runs/v75_s101_zero_roll")
DOC = Path("docs/data/phase5b")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name, rows):
    with (DOC / f"phase5b-{name}.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def scores(path):
    return np.fromfile(path, "<u2").astype(float)


def games(label, n):
    with (DOC / f"phase5b-{label}.csv").open(encoding="ascii") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["seed"]))
    assert [int(r["seed"]) for r in rows] == list(range(9000000, 9000000+n))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "choices"}


def comparison(name, data, ref, ms):
    d = data - ref
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(name=name, n=len(d), mean=data.mean(), baseline=ref.mean(),
                delta=d.mean(), low=d.mean()-half, high=d.mean()+half,
                ms=ms, std=data.std(ddof=1), p10=np.percentile(data, 10),
                median=np.median(data), p90=np.percentile(data, 90),
                at_least_300=(data >= 300).mean(), wins=(d > 0).mean(),
                ties=(d == 0).mean(), losses=(d < 0).mean())


def main():
    zero = scores(SRC / "Z74.scores")
    assert np.array_equal(zero[:1200], games("zero", 1200)["score"])
    pairs, epochs, metrics = [], [], []
    fixed = games("V74", 1200)["score"]
    for label, n in [("greedy",1200), ("zero",1200), ("10ms",1200),
                     ("100ms",360), ("1000ms",120), ("V74",1200),
                     ("V75",1200), ("V76",1200), ("V77",1200), ("V74-100ms",360), ("V77-100ms",360)]:
        g = games(label, n)
        count = g["decisions"].sum()
        ms = g["ns"].sum()/count/1e6
        row = comparison(label, g["score"], zero[:n], ms)
        if label in ("V75","V76","V77"):
            row = comparison(label, g["score"], fixed, ms)
        if label == "V77-100ms":
            row = comparison(label, g["score"], games("V74-100ms",n)["score"], ms)
        row.update(over_ms=g["over_ns"].sum()/count/1e6, max_ms=g["max_ns"].max()/1e6,
                   game_ms_sd=(g["ns"]/g["decisions"]).std(ddof=1)/1e6)
        for k in ("throws","eval","nodes","changed","fallback","exact","interrupted"):
            row[k] = g[k].sum()/count
        pairs.append(row)
        print(label, *[round(row[k],3) for k in ("mean","delta","low","high","ms","over_ms","fallback")])
    save("paired", pairs)
    for gen in range(75,78):
        d = load(ROOT / f"D{gen-1}.json")
        v = load(ROOT / f"V{gen}-report.json")
        assert d["one_roll"] == [6000, 3000000000+gen*1000000]
        assert d["recorded"] == v["train_rows"] + v["holdout_rows"]
        for e in v["epochs"]:
            epochs.append(dict(gen=gen, **e))
        train = sum(e["seconds"] for e in v["epochs"])
        row = dict(gen=gen, seed=d["seed"], games=d["games"], rows=d["recorded"],
                   train_rows=v["train_rows"], held=v["holdout_rows"], selfplay=d["mean"],
                   greedy_selfplay=d["greedy_mean"], steps=sum(e["steps"] for e in v["epochs"]),
                   generation_s=d["seconds"], games_s=d["games"]/d["seconds"],
                   fit_s=train, rows_s=v["train_rows"]*len(v["epochs"])/train,
                   mse=v["epochs"][-1]["holdout_mse"], elapsed=v["elapsed"])
        for key, validation in [("V",v),("Z",v["zero_roll"])]:
            ev=validation["evaluation"]
            diff=comparison(key+str(gen),scores(ROOT/f"{key}{gen}.scores"),
                            scores(SRC/f"{key}74.scores"),1000*ev["seconds"]*ev["threads"]/ev["decisions"])
            for k in ("mean","delta","low","high","ms"):
                row[key+k]=diff[k]
            row[key+"seconds"]=ev["seconds"]
        row["one"]=next(r["mean"] for r in pairs if r["name"]==f"V{gen}")
        metrics.append(row)
        print(row)
    save("metrics",metrics)
    save("epochs",epochs)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    for key,start,label,color in [("Vmean",scores(SRC/"V74.scores").mean(),"Greedy · 10k","#9356a0"),
                                  ("Zmean",zero.mean(),"0-roll · 10k","#177a79"),
                                  ("one",fixed.mean(),"1-roll · 1.2k","#d57221")]:
        axes[0].plot(range(74,78),[start]+[r[key] for r in metrics],"o-",label=label,color=color)
    axes[0].set(xticks=range(74,78),title="Validation score",xlabel="Checkpoint")
    axes[0].legend(fontsize=8)
    axes[1].plot(range(1,10),[e["holdout_mse"] for e in epochs],"o-",color="#177a79")
    axes[1].set(title="Held-out MSE (points²)",xlabel="Epoch",xticks=range(1,10))
    axes[2].axhline(0,color="#555",lw=1)
    for i,r in enumerate(pairs[2:5]):
        axes[2].errorbar(i,r["delta"],yerr=r["high"]-r["delta"],fmt="o",capsize=6,color="#d57221")
    axes[2].set(title="V74 gain vs 0-roll · 95% CI",xticks=range(3),xticklabels=["10 ms","100 ms","1 s"])
    fig.savefig(DOC/"phase5b.png",dpi=160)


if __name__=="__main__":
    main()
