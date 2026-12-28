from __future__ import annotations

import json
import subprocess as sp
import sys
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
    flags_dir = LAB / "flags"
    pgo_dir = flags_dir / "pgo"
    if pgo_dir.exists():
        import shutil
        shutil.rmtree(pgo_dir)
    pgo_dir.mkdir(parents=True, exist_ok=True)
    profdata = pgo_dir / "train.profdata"
    llvm_profdata = find_profdata()
    print(f"Using llvm-profdata: {llvm_profdata}", flush=True)

    stage = flags_dir / "build"
    bin_dir = flags_dir / "bin"
    log_dir = flags_dir / "logs"

    # Build PGO instrumentation binary first (disjoint training seeds 9006000..).
    gen_exe = bin_dir / f"gen{EXT}"
    print("Building PGO gen binary...", flush=True)
    build_variant(
        ENGINE,
        gen_exe,
        example="expectimax",
        env_extra={"RUSTFLAGS": f"-C profile-generate={pgo_dir.as_posix()}"},
        build_dir=stage,
        log_path=log_dir / "gen.log",
    )
    print("Collecting PGO profile on seeds 9006000.. (INT16 zero 500g, 50000nodes 8g)...", flush=True)
    for mode, n in (("zero", 500), ("50000nodes", 8)):
        sp.run(
            [
                str(gen_exe),
                str(MODEL),
                "9006000",
                str(n),
                "4",
                mode,
                "81006000",
                "--int16",
            ],
            stdout=sp.DEVNULL,
            check=True,
        )
    raws = sorted(pgo_dir.glob("*.profraw"))
    assert raws, "No .profraw files generated!"
    sp.run([str(llvm_profdata), "merge", "-o", str(profdata), *[str(p) for p in raws]], check=True)
    assert profdata.exists() and profdata.stat().st_size > 0, "Empty train.profdata!"
    print(f"Merged {len(raws)} profraw files -> {profdata} ({profdata.stat().st_size} bytes)", flush=True)

    configs: list[tuple[str, dict[str, str | None]]] = [
        ("orig", {}),
        ("native", {"RUSTFLAGS": "-C target-cpu=native"}),
        ("cgu1", {"CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1"}),
        ("thin", {"CARGO_PROFILE_RELEASE_LTO": "thin"}),
        ("fat_cgu1", {"CARGO_PROFILE_RELEASE_LTO": "fat", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1"}),
        ("native_fat_cgu1", {"RUSTFLAGS": "-C target-cpu=native", "CARGO_PROFILE_RELEASE_LTO": "fat", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1"}),
        ("pgo", {"RUSTFLAGS": f"-C profile-use={profdata.as_posix()}"}),
        ("pgo_native_thin", {"RUSTFLAGS": f"-C target-cpu=native -C profile-use={profdata.as_posix()}", "CARGO_PROFILE_RELEASE_LTO": "thin"}),
        ("pgo_native_fat_cgu1", {"RUSTFLAGS": f"-C target-cpu=native -C profile-use={profdata.as_posix()}", "CARGO_PROFILE_RELEASE_LTO": "fat", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1"}),
    ]

    exes: list[tuple[str, Path]] = []
    shas: dict[str, str] = {}
    pgo_warnings: dict[str, list[str]] = {}
    for name, env_extra in configs:
        exe = bin_dir / f"{name}{EXT}"
        print(f"Building {name}...", flush=True)
        stderr = build_variant(
            ENGINE,
            exe,
            example="expectimax",
            env_extra=env_extra,
            build_dir=stage,
            log_path=log_dir / f"{name}.log",
        )
        sha = sha256_file(exe)
        if name != "orig":
            assert sha != shas["orig"], f"Binary {name} identical to orig (stale reuse)!"
        shas[name] = sha
        warns = [ln for ln in stderr.splitlines() if "profile" in ln.lower() or "warning:" in ln.lower()]
        if warns:
            pgo_warnings[name] = warns
        exes.append((name, exe))
        print(f"  {name}: sha256={sha[:16]} size={exe.stat().st_size} warns={len(warns)}", flush=True)

    # Screening round (all 9 configs, interleaved)
    print("\n=== Screening: INT16 zero (250x4=1000g, 1t) ===", flush=True)
    scr_zero = run_bench(exes, mode="zero", n=250, rounds=4, threads=1, precision="int", first=9002000)
    print(format_bench_rows(scr_zero), flush=True)

    print("\n=== Screening: INT16 50000nodes (3x4=12g, 1t) ===", flush=True)
    scr_50k = run_bench(exes, mode="50000nodes", n=3, rounds=4, threads=1, precision="int", first=9002000)
    print(format_bench_rows(scr_50k), flush=True)

    # Pick top 3 non-orig by geometric mean speedup across zero and 50k.
    base_z = next(r["us_per_decision"] for r in scr_zero if r["name"] == "orig")
    base_50 = next(r["us_per_decision"] for r in scr_50k if r["name"] == "orig")
    scores = []
    for name, _ in configs[1:]:
        rz = next(r["us_per_decision"] for r in scr_zero if r["name"] == name)
        r5 = next(r["us_per_decision"] for r in scr_50k if r["name"] == name)
        geomean = ((base_z / rz) * (base_50 / r5)) ** 0.5
        scores.append((geomean, name))
    scores.sort(reverse=True)
    top3 = [name for _, name in scores[:3]]
    print(f"\nTop 3 winners by geomean speedup: {scores}", flush=True)
    confirm_exes = [("orig", bin_dir / f"orig{EXT}")] + [(n, bin_dir / f"{n}{EXT}") for n in top3]

    # Full confirmation
    print("\n=== Confirm: INT16 zero (250x6=1500g, 1t) ===", flush=True)
    cf_zero_int = run_bench(confirm_exes, mode="zero", n=250, rounds=6, threads=1, precision="int", first=9002000)
    print(format_bench_rows(cf_zero_int), flush=True)

    print("\n=== Confirm: INT16 50000nodes (16x4=64g, 8t) ===", flush=True)
    cf_50k_8t = run_bench(confirm_exes, mode="50000nodes", n=16, rounds=4, threads=8, precision="int", first=9002000)
    print(format_bench_rows(cf_50k_8t), flush=True)

    print("\n=== Confirm: FP32 zero (250x4=1000g, 1t) ===", flush=True)
    cf_zero_fp = run_bench(confirm_exes, mode="zero", n=250, rounds=4, threads=1, precision="fp", first=9002000)
    print(format_bench_rows(cf_zero_fp), flush=True)

    # Self-play learn comparison for orig vs top 1 compiler winner.
    best_name = top3[0]
    best_env = dict(configs)[best_name]
    learn_orig = bin_dir / f"learn-orig{EXT}"
    learn_best = bin_dir / f"learn-{best_name}{EXT}"
    print(f"\nBuilding learn binaries for orig vs {best_name}...", flush=True)
    build_variant(ENGINE, learn_orig, example="learn", env_extra={}, build_dir=stage, log_path=log_dir / "learn-orig.log")
    build_variant(ENGINE, learn_best, example="learn", env_extra=best_env, build_dir=stage, log_path=log_dir / f"learn-{best_name}.log")
    sp_res = run_selfplay_bench([("orig", learn_orig), (best_name, learn_best)], batches=4, games_per_batch=32)
    print("Self-play learn:", json.dumps(sp_res, indent=2), flush=True)

    # Bit-exact FOX_AUDIT=1 check on orig vs top winner + native + pgo_native_fat_cgu1
    audit_names = ["orig"]
    for cand in (best_name, "native", "pgo_native_fat_cgu1"):
        if cand not in audit_names:
            audit_names.append(cand)
    cfg_map = dict(configs)
    audit_exes = []
    for cand in audit_names:
        aexe = bin_dir / f"{cand}_audit{EXT}"
        print(f"Building audit binary {cand}_audit...", flush=True)
        build_variant(
            ENGINE,
            aexe,
            example="expectimax",
            audit=True,
            env_extra=cfg_map[cand],
            build_dir=stage,
            log_path=log_dir / f"{cand}_audit.log",
        )
        audit_exes.append((cand, aexe))

    audit_results = []
    for prec in ("int", "fp"):
        for mode, n, rounds, thr in (("zero", 250, 2, 1), ("50000nodes", 4, 2, 4)):
            print(f"\n=== Audit: {prec} {mode} ({n*rounds}g) ===", flush=True)
            ar = run_bench(audit_exes, mode=mode, n=n, rounds=rounds, threads=thr, precision=prec, audit=True, first=9000000)
            print(format_bench_rows(ar), flush=True)
            audit_results.extend(ar)

    report = [
        "# Phase 1 Compiler / LTO / PGO Matrix (pristine engine, V74)",
        "",
        f"profdata: {profdata} ({profdata.stat().st_size} bytes)",
        f"warnings: {json.dumps(pgo_warnings, indent=2)}",
        "",
        "## Screening: INT16 zero (1000g, 1t)",
        format_bench_rows(scr_zero),
        "",
        "## Screening: INT16 50000nodes (12g, 1t)",
        format_bench_rows(scr_50k),
        "",
        f"## Ranking (geomean speedup): {[(round(g, 4), n) for g, n in scores]}",
        "",
        "## Confirm: INT16 zero (1500g, 1t)",
        format_bench_rows(cf_zero_int),
        "",
        "## Confirm: INT16 50000nodes (64g, 8t)",
        format_bench_rows(cf_50k_8t),
        "",
        "## Confirm: FP32 zero (1000g, 1t)",
        format_bench_rows(cf_zero_fp),
        "",
        f"## Self-Play (learn, INT16, 50000 nodes, 8t, 128g): orig vs {best_name}",
        json.dumps(sp_res, indent=2),
        "",
        "## Bit-exact Audit (FOX_AUDIT=1, seeds 9000000..)",
        format_bench_rows(audit_results),
        "",
        "## SHAs",
        json.dumps(shas, indent=2),
    ]
    out_path = LAB / "flags_report.txt"
    out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
