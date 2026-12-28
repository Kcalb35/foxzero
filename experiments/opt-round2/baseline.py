from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ENGINE,
    EXT,
    LAB,
    build_variant,
    format_bench_rows,
    run_bench,
    run_selfplay_bench,
    sha256_file,
)


def main() -> None:
    bin_dir = LAB / "bin"
    base_exe = bin_dir / f"base{EXT}"
    base_audit_exe = bin_dir / f"base_audit{EXT}"
    learn_base_exe = bin_dir / f"learn-base{EXT}"

    print("Building baseline binaries...", flush=True)
    build_variant(ENGINE, base_exe, example="expectimax", audit=False)
    build_variant(ENGINE, base_audit_exe, example="expectimax", audit=True)
    build_variant(ENGINE, learn_base_exe, example="learn", audit=False)
    print(f"base.exe sha256={sha256_file(base_exe)}", flush=True)
    print(f"base_audit.exe sha256={sha256_file(base_audit_exe)}", flush=True)
    print(f"learn-base.exe sha256={sha256_file(learn_base_exe)}", flush=True)

    configs = [
        ("int", "zero", 250, 6, 1),
        ("int", "10000nodes", 8, 4, 1),
        ("int", "50000nodes", 3, 4, 1),
        ("int", "50000nodes", 16, 4, 8),
        ("fp", "zero", 250, 6, 1),
        ("fp", "50000nodes", 3, 4, 1),
    ]
    all_rows: list[dict] = []
    for prec, mode, n, rounds, threads in configs:
        res = run_bench(
            [("base", base_exe)],
            mode=mode,
            n=n,
            rounds=rounds,
            threads=threads,
            precision=prec,
            audit=False,
            first=9002000,
        )
        all_rows.extend(res)
        print(format_bench_rows(res), flush=True)

    sp_res = run_selfplay_bench([("base", learn_base_exe)], batches=4, games_per_batch=32)
    print("Self-play baseline:", json.dumps(sp_res), flush=True)

    out_lines = [
        "# Phase 1 Fresh Baseline (pristine engine, V74, seeds 9002000.. / selfplay 2200000000..)",
        "",
        format_bench_rows(all_rows),
        "",
        "## Self-Play (learn, INT16, 50000 nodes, 8 threads, 4x32=128 games)",
        json.dumps(sp_res, indent=2),
        "",
        "## Raw JSON",
        json.dumps({"bench": all_rows, "selfplay": sp_res}, indent=2),
    ]
    (LAB / "baseline.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"Wrote {LAB / 'baseline.txt'}", flush=True)


if __name__ == "__main__":
    main()
