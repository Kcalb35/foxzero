"""Archive completed REACH evaluation batches without running training or games."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import shutil
from statistics import mean

COLORS = ("y", "b", "g", "o", "p")
PARTS = ("score", *COLORS, "fox")


def failure_report(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not set(PARTS).issubset(rows[0]):
        return None
    rows = [{k: int(r[k]) for k in (*PARTS, "dead")} for r in rows]
    assert all(r["score"] == sum(r[k] for k in (*COLORS, "fox")) for r in rows)
    wins = [r for r in rows if r["score"] > 280]
    fails = [r for r in rows if r["score"] <= 280]
    assert all(r["dead"] == 0 for r in wins)
    averages = lambda data: {k: mean(r[k] for r in data) for k in PARTS} if data else {}
    minima = Counter("+".join(k for k in COLORS if r[k] == min(r[c] for c in COLORS)) for r in fails)
    return {"games": len(rows), "wins": len(wins), "failures": len(fails),
            "win_means": averages(wins), "failure_means": averages(fails),
            "failure_score_bands": {"below250": sum(r["score"] < 250 for r in fails),
                                    "250_to269": sum(250 <= r["score"] < 270 for r in fails),
                                    "270_to280": sum(270 <= r["score"] <= 280 for r in fails)},
            "failure_min_color_ties": dict(minima),
            "failure_first_dead_round": dict(Counter(r["dead"] for r in fails))}


def archive(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    reports = {}
    for path in sorted(source.glob("*.json")):
        shutil.copyfile(path, destination / path.name)
    for path in sorted(source.glob("*.csv")):
        assert path.stat().st_size > 0, f"Incomplete evaluation file: {path}"
        with path.open("rb") as src, (destination / (path.name + ".gz")).open("wb") as dst:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0) as compressed:
                shutil.copyfileobj(src, compressed)
        report = failure_report(path)
        if report is not None:
            reports[path.stem] = report
    (destination / "failure-summary.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"Archived {source} -> {destination}: {len(reports)} policy diagnostics")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("docs/data/reach"))
    args = p.parse_args()
    for folder in args.folders:
        archive(folder, args.out / folder.name)
