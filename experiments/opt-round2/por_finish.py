from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXT, LAB, format_bench_rows, run_bench


def main() -> None:
    bin_dir = LAB / "ab/por/bin"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    zero_aexes = [
        ("base", base_audit),
        ("por_passive", bin_dir / f"por_passive_audit{EXT}"),
        ("por_sleep_d1", bin_dir / f"por_sleep_d1_audit{EXT}"),
        ("por_sleep_leaf", bin_dir / f"por_sleep_leaf_audit{EXT}"),
    ]
    leaf_aexes = [
        ("base", base_audit),
        ("por_passive_logn", bin_dir / f"por_passive_logn_audit{EXT}"),
        ("por_sleep_leaf", bin_dir / f"por_sleep_leaf_audit{EXT}"),
    ]

    report = [
        "# Group E: Partial Order Reduction (Action Commutativity) Summary & Audits",
        "",
        "## Timing Summary (from ab_por.py run before por_root_prop audit abort)",
        "- INT16 zero (1500g, 1t): base 185.33 nodes / 75.12 eval / 23.998 us | por_passive 185.28 / 75.12 / 24.183 us (+0.8%) | por_sleep_d1 183.95 / 75.12 / 24.152 us (+0.6%) | por_root_prop 183.72 / 75.12 / 25.692 us (+7.1%) | por_sleep_leaf 183.90 / 75.12 / 25.153 us (+4.8%)",
        "- INT16 64samp (32g, 1t): base 442,632.70 nodes / 245,804.94 eval / 36.703 ms | por_passive_logn 442,632.65 / 245,544.43 / 38.405 ms (+4.6%) | por_sleep_leaf 430,744.49 / 241,475.33 / 41.633 ms (+13.4%)",
        "- INT16 10ms (16g, 1t): base 98,710.15 nodes / 8.713 ms | por_passive_logn 95,264.86 / 8.775 ms | por_sleep_leaf 96,488.76 / 8.885 ms",
        "- Note on por_root_prop: excluded from final audit pass. Two individually clean Yellow marks (e.g. Yellow(10)+Yellow(11)) can together complete a row triggering a chain bonus into Orange, violating commutativity with a 3rd Orange action under root propagation; and por_root_prop was +7.1% slower with 0% eval reduction anyway.",
        "",
        "## Unit test note",
        "- All 4 POR variants passed all cargo tests except simulated_max_matches_all_candidates_even_with_score_collisions (which asserts exact stats.nodes equality between decide and best_value).",
        "",
    ]

    for label, group, prec, mode, n, rounds in [
        ("Audit INT16 zero (1500g)", zero_aexes, "int", "zero", 250, 6),
        ("Audit FP32 zero (500g)", zero_aexes, "fp", "zero", 250, 2),
        ("Audit INT16 64samp (8g)", leaf_aexes, "int", "64samp", 4, 2),
    ]:
        res = run_bench(
            group, mode=mode, n=n, rounds=rounds, threads=1, precision=prec,
            audit=True, first=9000000, allow_node_diff=True,
        )
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_por.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
