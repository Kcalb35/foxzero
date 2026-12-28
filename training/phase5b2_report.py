"""Tabulate the three V74 continuation checkpoints and draw validation curves."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from phase5b2 import DOC, RUN, interval, write


def read(label):
    with (DOC / f"phase5b2-{label}.csv").open() as f:
        return list(csv.DictReader(f))


def training_rows():
    config = json.loads((RUN / "config.json").read_text())
    stage = config["stages"][0]
    rows, epochs = [], []
    original = RUN.parent / "v75_s101_zero_roll"
    raw = {}
    for v in range(74,78):
        folder = original if v == 74 else RUN
        for key in ("V","Z"):
            tag = f"{key}{v}"
            raw[tag] = np.fromfile(folder / f"{tag}.scores", "<u2").astype(float)
            assert len(raw[tag]) == 10000
        if v == 74:
            continue
        d = json.loads((RUN / f"D{v-1}.json").read_text())
        rep = json.loads((RUN / f"V{v}-report.json").read_text())
        assert d["one_roll"] == [stage["nodes"], stage["search_seed"]+v*1000000]
        assert d["seed"] == config["seed_base"] + v*1000000
        assert rep["train_rows"]+rep["holdout_rows"] == d["recorded"]
        assert (RUN / f"D{v-1}.rows").stat().st_size == 170*d["recorded"]
        assert (RUN / f"V{v}.pt").exists()
        fit_s = sum(e["seconds"] for e in rep["epochs"])
        epochs.extend(dict(version=v, **e) for e in rep["epochs"])
        row = dict(version=v, seed=d["seed"], search_seed=d["one_roll"][1],
                   budget=stage["nodes"], games=d["games"], selfplay=d["mean"],
                   no_deviation=d["greedy_mean"], rows=d["recorded"], train=rep["train_rows"],
                   holdout=rep["holdout_rows"], steps=sum(e["steps"] for e in rep["epochs"]),
                   mse=rep["epochs"][-1]["holdout_mse"], export_error=rep["max_error"],
                   generation_s=d["seconds"], games_s=d["games"]/d["seconds"],
                   fit_s=fit_s, rows_s=rep["train_rows"]*len(rep["epochs"])/fit_s,
                   elapsed_s=rep["elapsed"])
        for key,meta in [("V",rep["evaluation"]), ("Z",rep["zero_roll"]["evaluation"])]:
            x = raw[f"{key}{v}"]
            assert meta["epsilon_pct"]==0 and meta["seed"]==9000000
            diff, low, high = interval(x-raw[f"{key}74"])
            fields=dict(mean=x.mean(), sd=x.std(ddof=1), minimum=x.min(), gt280=(x>280).mean(),
                        delta=diff, low=low, high=high, seconds=meta["seconds"],
                        ms_est=meta["seconds"]*1000*meta["threads"]/meta["decisions"])
            row.update({key+k:val for k,val in fields.items()})
        rows.append(row)
    write("train",rows)
    write("epochs",epochs)
    write("validation",[dict(seed=9000000+i, **{key:int(x[i]) for key,x in raw.items()})
                        for i in range(10000)])
    return rows, epochs, raw


def budget_plot():
    rows=read("budgets")[2:]
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    labels=[str(int(r["policy"])//1000)+"k" for r in rows]
    delta=np.array([float(r["delta"]) for r in rows])
    high=np.array([float(r["high"]) for r in rows])
    axes[0].axhline(0,color="#676767",lw=1)
    axes[0].errorbar(labels,delta,yerr=high-delta,fmt="o-",capsize=5,color="#16776e")
    axes[0].set(title="V74 gain vs 0-roll · 512 games · 95% CI",xlabel="Node threshold",ylabel="Points")
    bars=axes[1].bar(labels,[float(r["games_s"]) for r in rows],color="#5166ad")
    axes[1].bar_label(bars,fmt="%.2f",padding=3)
    axes[1].margins(y=.18)
    axes[1].set(title="Self-play · 10 threads · 64 games",xlabel="Node threshold",ylabel="Games / second")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.savefig(DOC/"phase5b2-budgets.png",dpi=150)
    plt.close(fig)


def training_plot():
    rows, epochs, raw=training_rows()
    fixed=[r for r in read("final") if r["reference"]=="zero" and r["policy"].startswith("V")]
    assert [r["policy"] for r in fixed] == ["V74","V75","V76","V77"]
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    versions=list(range(74,78))
    for key,label,color in [("V","Greedy · 10k","#68579a"),("Z","0-roll · 10k","#16776e")]:
        axes[0].plot(versions,[raw[f"{key}{v}"].mean() for v in versions],"o-",label=label,color=color)
    axes[0].plot(versions,[float(r["mean"]) for r in fixed],"o-",label="1-roll · 1,536",color="#ce6e21")
    axes[0].legend(fontsize=8)
    axes[0].set(title="Validation score",xticks=versions,xlabel="Checkpoint")
    for j in range(3):
        axes[1].plot(range(1+3*j,4+3*j),[e["holdout_mse"] for e in epochs[3*j:3*j+3]],
                     "o-",label=f"V{75+j}")
    axes[1].legend(fontsize=8)
    axes[1].set(title="Held-out MSE (points²)",xticks=range(1,10),xlabel="Epoch")
    diff=[r for r in read("final") if r["reference"]=="V74" and r["policy"]!="V74"]
    axes[2].axhline(0,color="#676767",lw=1)
    axes[2].errorbar(versions[1:],[float(r["delta"]) for r in diff],
                     yerr=[float(r["high"])-float(r["delta"]) for r in diff],
                     fmt="o",capsize=5,color="#ce6e21")
    axes[2].set(title="1-roll gain vs V74 · 95% CI",xticks=versions[1:],xlabel="Checkpoint")
    fig.savefig(DOC/"phase5b2-training.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    budget_plot()
    training_plot()
