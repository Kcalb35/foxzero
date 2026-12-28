"""Archive a training segment and recreate its learning curves and paired metrics."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reach_eval import summary


def read_scores(path, key="score"):
    with path.open() as f:
        data = list(csv.DictReader(f))
    return np.asarray([int(r["seed"]) for r in data]), np.asarray([int(r[key]) for r in data])


def report(folder, out, baseline, until=None):
    cfg = json.loads((folder / "config.json").read_text())
    hist = [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()][:until]
    out.mkdir(exist_ok=True, parents=True)
    gens = np.array([h["gen"] for h in hist])
    assert np.array_equal(gens, np.arange(1, len(gens)+1))
    seeds, base = read_scores(baseline, "zero_roll")
    assert len(base) == cfg["val_games"] and seeds[0] == cfg["val_seed"]
    scores = []
    records = []
    for h in hist:
        g, sim, val, err = h["gen"], h["sim"], h["val"], h["errors"]
        s, x = read_scores(folder/f"E{g}.csv")
        assert np.array_equal(s, seeds) and x.mean() == val["mean"]
        assert (x > 280).mean() == val["win"]
        scores.append(x)
        delta = summary(x, base)
        t = sum(e["seconds"] for e in h["epochs"])
        records.append(dict(gen=g, source="archive" if "archive" in sim else "self-play",
                            seed=sim["seed"], games=sim["games"], rows=sim["rows"], steps=h["steps"],
                            **{k:v for k,v in h["plan"].items() if k!="games"},
                            replay="/".join(str(round(100*w)) for w in h["replay"]),
                            self_mean=sim["mean"], self_rate=sim["win"], val_mean=val["mean"],
                            val_rate=val["win"], val_us=val["us"], **err,
                            generation_s=h["generation_s"], train_s=h["train_s"], eval_s=h["validation_s"],
                            games_s=sim["games"]/sim["seconds"], updates_s=h["steps"]/t,
                            examples_s=h["steps"]*cfg["batch"]/t, elapsed_s=h["elapsed"],
                            delta=delta["delta"][0], low=delta["delta"][1], high=delta["delta"][2],
                            delta_rate=delta["delta_win"][0], rate_low=delta["delta_win"][1],
                            rate_high=delta["delta_win"][2]))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "history.jsonl").write_text("".join(json.dumps(h)+"\n" for h in hist))
    with (out/"metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(records[0]))
        w.writeheader()
        w.writerows(records)
    with gzip.open(out/"paired.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "v74", *[f"V{i}" for i in gens]])
        w.writerows(zip(seeds, base, *scores, strict=True))
    best = max(records, key=lambda r:(r["val_rate"], r["val_mean"]))
    total = lambda field: sum(r[field] for r in records)
    totals = {k: total(k) for k in ("games","rows","steps","holdout","generation_s","train_s","eval_s","elapsed_s")}
    new = [r for r in records if r["source"]=="self-play"]
    sim_t = sum(r["generation_s"] for r in new)
    totals.update(new_games=sum(r["games"] for r in new),
                  selfplay_games_s=sum(r["games"] for r in new)/max(sim_t,1e-6),
                  train_samples_s=total("steps")*cfg["batch"]/total("train_s"),
                  max_abs=np.max([r["parity"] for r in records], axis=0).tolist(),
                  best=best, paired=summary(scores[best["gen"]-1],base), baseline=summary(base))
    (out/"summary.json").write_text(json.dumps(totals, indent=2))
    print(folder.name, totals["new_games"], totals["elapsed_s"], best["gen"], best["val_rate"])
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.spines.bottom":False,
                         "axes.titleweight":"bold", "axes.titlelocation":"left"})
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.6))
    fig.subplots_adjust(left=.075, right=.97, bottom=.1, top=.83, hspace=.55, wspace=.21)
    fig.text(.075,.93,"FoxZero  /  "+folder.name,fontsize=19,weight="bold",color="#19304a")
    fig.text(.075,.88,f"{len(gens)} checkpoints   ·   {len(base):,} paired validation games   ·   "
             f"best V{best['gen']}   /   {best['val_rate']:.2%} above 280   /   {best['val_mean']:.2f} mean",color="#495b70")
    def series(name):
        return np.asarray([r[name] for r in records])
    for ax in axs.flat:
        ax.grid(axis="y",alpha=.25)
        ax.set_xlabel("Generation")
        ax.margins(x=.02)
        ax.axvline(best["gen"],lw=.8,color="#485b79",alpha=.4)
    teal, navy, copper = "#087f78", "#263e61", "#c15729"
    for ax,name,title,ref,scale in [(axs[0,0],"rate","Strict win rate (%)",(base>280).mean(),100),
                                    (axs[0,1],"mean","Final score",base.mean(),1)]:
        ax.set_title(title)
        ax.plot(gens,series("val_"+name)*scale,lw=2.3,color=teal,label="Validation")
        ax.plot(gens,series("self_"+name)*scale,lw=1.45,color=navy,alpha=.8,label="Data source")
        ax.axhline(ref*scale,color=copper,ls="--",lw=1.2,label="V74")
        if name=="rate":
            ax.axhline(99,color="#5b6978",lw=.9,ls=":",label="99% target")
        ax.legend(frameon=False,ncol=2,fontsize=8)
    for ax,name,title,color in [(axs[1,0],"mse","Held-out final score MSE",navy),
                                (axs[1,1],"brier","Held-out Brier score for > 280",copper)]:
        ax.plot(gens,series(name),lw=2,color=color)
        ax.set_title(title)
    fig.savefig(out/"training.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("docs/data/reach"))
    p.add_argument("--until", type=int)
    args = p.parse_args()
    for folder in args.folders:
        report(folder, args.out/folder.name, args.baseline, args.until)
