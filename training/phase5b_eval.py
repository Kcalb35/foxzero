"""Run aligned phase 5B validation from the repository root."""
import argparse
import csv
import subprocess
from pathlib import Path
from time import perf_counter

EXE = Path("engine/target/release/examples/expectimax")
ROOT = Path("runs/phase5b")
V74 = Path("models/zero-roll-s101-V74.bin")


def evaluate(label, model, mode, n, threads):
    output = Path(f"docs/data/phase5b/phase5b-{label}.csv")
    if output.exists():
        raise FileExistsError(f"Move previous results before rerunning: {output}")
    args = [str(EXE), str(model), "9000000", str(n), str(threads), mode, "81000000"]
    start = perf_counter()
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    assert sorted(int(r["seed"]) for r in rows) == list(range(9000000, 9000000+n))
    with output.open("x", encoding="ascii", newline="") as f:
        f.write(result.stdout)
    print(label, perf_counter()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "fixed", "post"])
    args = parser.parse_args()
    if args.stage == "baseline":
        evaluate("greedy", "desktop/src-tauri/b3align-s101-V68.bin", "greedy", 1200, 10)
        evaluate("zero", V74, "zero", 1200, 10)
        for mode, n in [("10ms", 1200), ("100ms", 360), ("1000ms", 120)]:
            evaluate(mode, V74, mode, n, 10)
    if args.stage == "fixed":
        for v in range(74, 78):
            evaluate(f"V{v}", ROOT/f"V{v}.bin", "6000nodes", 1200, 4)
    if args.stage == "post":
        for v in (74, 77):
            evaluate(f"V{v}-100ms", ROOT/f"V{v}.bin", "100ms", 360, 10)
