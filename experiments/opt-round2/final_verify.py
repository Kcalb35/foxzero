from __future__ import annotations

import csv
import json
import shutil
import subprocess as sp
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ENGINE,
    EXT,
    LAB,
    MODEL,
    build_variant,
    format_bench_rows,
    run_bench,
    run_selfplay_bench,
    sha256_file,
)


def find_profdata() -> Path:
    sysroot = Path(sp.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    hits = list((sysroot / "lib/rustlib").rglob("llvm-profdata.exe"))
    assert hits, f"llvm-profdata.exe not found under {sysroot}"
    return hits[0]


def main() -> None:
    pristine = LAB / "pristine_engine"
    if not pristine.exists():
        import zipfile
        archive = Path(__file__).resolve().parent / "pristine-engine.zip"
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for member in z.namelist():
                assert (pristine / member).resolve().is_relative_to(pristine.resolve())
            z.extractall(pristine)
    assert pristine.exists(), f"Missing baseline snapshot: {pristine}"

    fin_dir = LAB / "final"
    bin_dir = fin_dir / "bin"
    stage = fin_dir / "build"
    pgo_dir = fin_dir / "pgo"
    log_dir = fin_dir / "logs"
    if pgo_dir.exists():
        shutil.rmtree(pgo_dir)
    pgo_dir.mkdir(parents=True, exist_ok=True)
    profdata = pgo_dir / "train.profdata"
    llvm_profdata = find_profdata()

    # 1. Collect PGO profile on integrated engine (disjoint seeds: 9006000.., 2200100000..).
    gen_ex = bin_dir / f"gen_expectimax{EXT}"
    gen_ln = bin_dir / f"gen_learn{EXT}"
    gen_env = {"RUSTFLAGS": f"-C profile-generate={pgo_dir.as_posix()}"}
    print("Building PGO instrumentation binaries...", flush=True)
    build_variant(ENGINE, gen_ex, example="expectimax", env_extra=gen_env, build_dir=stage, log_path=log_dir / "gen_ex.log")
    build_variant(ENGINE, gen_ln, example="learn", env_extra=gen_env, build_dir=stage, log_path=log_dir / "gen_ln.log")

    print("Collecting PGO profile (disjoint seeds)...", flush=True)
    for mode, n in (("zero", 500), ("50000nodes", 8)):
        sp.run(
            [str(gen_ex), str(MODEL), "9006000", str(n), "4", mode, "81006000", "--int16"],
            stdout=sp.DEVNULL,
            check=True,
        )
    tmp_sp = Path(tempfile.mkdtemp(dir=fin_dir, prefix="pgo-sp-"))
    try:
        sp.run(
            [
                str(gen_ln),
                str(MODEL),
                str(tmp_sp / "p"),
                "2200100000",
                "32",
                "50",
                "8",
                "train-deviate",
                "40",
                "--one-roll",
                "50000",
                "3200100000",
                "--int16",
            ],
            stdout=sp.DEVNULL,
            check=True,
        )
    finally:
        shutil.rmtree(tmp_sp, ignore_errors=True)

    raws = sorted(pgo_dir.glob("*.profraw"))
    assert raws, "No .profraw files generated!"
    sp.run([str(llvm_profdata), "merge", "-o", str(profdata), *[str(p) for p in raws]], check=True)
    assert profdata.exists() and profdata.stat().st_size > 0
    print(f"Merged {len(raws)} profraw files -> {profdata} ({profdata.stat().st_size} bytes)", flush=True)

    pgo_env = {
        "RUSTFLAGS": f"-C target-cpu=native -C profile-use={profdata.as_posix()}",
        "CARGO_PROFILE_RELEASE_LTO": "fat",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1",
    }

    # 2. Build before / after_rel / after_pgo (+ audit + learn variants).
    builds = [
        ("before", pristine, "expectimax", False, {}),
        ("after_rel", ENGINE, "expectimax", False, {}),
        ("after_pgo", ENGINE, "expectimax", False, pgo_env),
        ("before_audit", pristine, "expectimax", True, {}),
        ("after_rel_audit", ENGINE, "expectimax", True, {}),
        ("after_pgo_audit", ENGINE, "expectimax", True, pgo_env),
        ("learn-before", pristine, "learn", False, {}),
        ("learn-after_rel", ENGINE, "learn", False, {}),
        ("learn-after_pgo", ENGINE, "learn", False, pgo_env),
    ]
    shas: dict[str, str] = {}
    warnings: dict[str, list[str]] = {}
    for name, src, ex, aud, env_e in builds:
        out = bin_dir / f"{name}{EXT}"
        print(f"Building {name}...", flush=True)
        stderr = build_variant(src, out, example=ex, audit=aud, env_extra=env_e, build_dir=stage, log_path=log_dir / f"{name}.log")
        shas[name] = sha256_file(out)
        warns = [ln for ln in stderr.splitlines() if "profile" in ln.lower() or "warning:" in ln.lower()]
        if warns:
            warnings[name] = warns
        print(f"  {name}: sha256={shas[name][:16]} size={out.stat().st_size} warns={len(warns)}", flush=True)
    assert shas["before"] != shas["after_rel"] != shas["after_pgo"] != shas["before"]
    assert shas["learn-before"] != shas["learn-after_rel"] != shas["learn-after_pgo"] != shas["learn-before"]

    exes = [
        ("before", bin_dir / f"before{EXT}"),
        ("after_rel", bin_dir / f"after_rel{EXT}"),
        ("after_pgo", bin_dir / f"after_pgo{EXT}"),
    ]
    aexes = [
        ("before", bin_dir / f"before_audit{EXT}"),
        ("after_rel", bin_dir / f"after_rel_audit{EXT}"),
        ("after_pgo", bin_dir / f"after_pgo_audit{EXT}"),
    ]
    lexes = [
        ("before", bin_dir / f"learn-before{EXT}"),
        ("after_rel", bin_dir / f"learn-after_rel{EXT}"),
        ("after_pgo", bin_dir / f"learn-after_pgo{EXT}"),
    ]

    # 3. Interleaved final benchmarks (seeds 9002000.. matching docs/search-speed.md).
    configs = [
        ("int", "zero", 250, 6, 1),
        ("int", "10000nodes", 8, 4, 1),
        ("int", "50000nodes", 3, 4, 1),
        ("int", "50000nodes", 16, 4, 8),
        ("fp", "zero", 250, 6, 1),
        ("fp", "50000nodes", 3, 4, 1),
        ("int", "10ms", 4, 4, 1),
    ]
    report = ["# Final Integrated Verification (before vs after_rel vs after_pgo, V74)\n"]
    report.append(f"profdata: {profdata} ({profdata.stat().st_size} bytes)")
    report.append(f"warnings: {json.dumps(warnings, indent=2)}\n")
    csv_rows: list[dict] = []

    for prec, mode, n, rounds, thr in configs:
        res = run_bench(exes, mode=mode, n=n, rounds=rounds, threads=thr, precision=prec, first=9002000)
        label = f"Bench: {prec} {mode} ({n*rounds}g, {thr}t)"
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")
        for r in res:
            csv_rows.append({"phase": "bench", **r})

    # 4. Self-play learn 8t (128g = 4x32, exact SHA-256 verification).
    sp_res = run_selfplay_bench(lexes, batches=4, games_per_batch=32)
    print("\n=== Self-play learn (INT16, 50k, 8t, 128g) ===\n" + json.dumps(sp_res, indent=2), flush=True)
    report.append("## Self-play learn (INT16, 50k, 8t, 128g)\n" + json.dumps(sp_res, indent=2) + "\n")

    # 5. Full 940k+ candidate bit-exact audit (seeds 9000000..).
    audit_configs = [
        ("int", "zero", 250, 6, 1),
        ("int", "50000nodes", 8, 4, 8),
        ("fp", "zero", 250, 6, 1),
        ("fp", "50000nodes", 8, 4, 8),
    ]
    total_audited_per_variant = 0
    for prec, mode, n, rounds, thr in audit_configs:
        res = run_bench(aexes, mode=mode, n=n, rounds=rounds, threads=thr, precision=prec, audit=True, first=9000000)
        label = f"Audit: {prec} {mode} ({n*rounds}g, {thr}t)"
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")
        total_audited_per_variant += res[0]["audited_candidates"]
        for r in res:
            csv_rows.append({"phase": "audit", **r})

    report.append(f"Total audited candidates per variant: {total_audited_per_variant}")
    report.append(f"Total audited candidate checks (after_rel + after_pgo): {total_audited_per_variant * 2}")
    report.append("\n## SHAs\n" + json.dumps(shas, indent=2))

    txt_out = LAB / "final_verify.txt"
    txt_out.write_text("\n".join(report) + "\n", encoding="utf-8")

    csv_out = LAB / "final_results.csv"  # Preserve archived evidence; replay writes only to target.
    fieldnames = list(csv_rows[0].keys())
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in csv_rows:
            row = dict(r)
            row["diff_cols"] = ";".join(row["diff_cols"])
            w.writerow(row)
    print(f"\nWrote {txt_out} and {csv_out}", flush=True)


if __name__ == "__main__":
    main()
