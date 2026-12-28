from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import statistics as st
import subprocess as sp
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"
MODEL = ROOT / "models/zero-roll-s101-V74.bin"
LAB = ROOT / "engine/target/opt-round2"
EXT = ".exe" if os.name == "nt" else ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_engine(dst: Path, src: Path = ENGINE) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for d in ("src", "examples", "tests"):
        target = dst / d
        if target.exists():
            shutil.rmtree(target)
        if (src / d).exists():
            shutil.copytree(src / d, target, copy_function=shutil.copyfile)
    for f in ("Cargo.toml", "Cargo.lock", "game.json"):
        shutil.copyfile(src / f, dst / f)


def patch_expectimax_audit(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    repls = [
        (
            "let mut choices = String::new();",
            """let mut choices = String::new();
    let audit = std::env::var_os("FOX_AUDIT").is_some();
    let mut bits = String::new();""",
        ),
        (
            "write!(choices,",
            """if audit {
        for (a, v) in &d.candidates {
            write!(bits, "{a:?}={:08x};", v.to_bits()).unwrap();
        }
        bits.push('|');
    }
    write!(choices,""",
        ),
        (
            '    println!(\n        "{seed}',
            '    if audit { eprintln!("audit {seed} {bits}"); }\n    println!(\n        "{seed}',
        ),
    ]
    for old, new in repls:
        assert s.count(old) == 1, f"expected 1 match for {old!r}"
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")


def build_variant(
    src_dir: Path,
    out_bin: Path,
    example: str = "expectimax",
    audit: bool = False,
    env_extra: dict[str, str | None] | None = None,
    build_dir: Path | None = None,
    log_path: Path | None = None,
) -> str:
    stage = build_dir or (LAB / "build")
    copy_engine(stage, src_dir)
    if audit:
        assert example == "expectimax"
        patch_expectimax_audit(stage / "examples/expectimax.rs")
    env = os.environ.copy()
    # Clear potentially inherited compiler override vars unless explicitly set.
    for k in (
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_PROFILE_RELEASE_LTO",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS",
    ):
        env.pop(k, None)
    if env_extra:
        for k, v in env_extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    res = sp.run(
        ["cargo", "build", "--release", "--offline", "--example", example],
        cwd=stage,
        env=env,
        text=True,
        capture_output=True,
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(
            f"cargo build failed for {out_bin.name} (rc={res.returncode}):\n{res.stderr}"
        )
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    built = stage / "target/release/examples" / f"{example}{EXT}"
    shutil.copyfile(built, out_bin)
    return res.stderr


def run_cargo_test(
    src_dir: Path,
    build_dir: Path | None = None,
    env_extra: dict[str, str | None] | None = None,
) -> None:
    stage = build_dir or (LAB / "build")
    copy_engine(stage, src_dir)
    # Rewrite repo-relative include_bytes! paths so unit tests compile from nested staging dirs.
    v74_abs = (ROOT / "models/zero-roll-s101-V74.bin").as_posix()
    v68_abs = (ROOT / "desktop/src-tauri/b3align-s101-V68.bin").as_posix()
    for p in (stage / "src").glob("*.rs"):
        txt = p.read_text(encoding="utf-8")
        new_txt = txt.replace("../../models/zero-roll-s101-V74.bin", v74_abs).replace(
            "../../desktop/src-tauri/b3align-s101-V68.bin", v68_abs
        )
        if new_txt != txt:
            p.write_text(new_txt, encoding="utf-8")
    env = os.environ.copy()
    for k in (
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_PROFILE_RELEASE_LTO",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS",
    ):
        env.pop(k, None)
    if env_extra:
        for k, v in env_extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    res = sp.run(
        ["cargo", "test", "--release", "--offline"],
        cwd=stage,
        env=env,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"cargo test failed for {src_dir.name} (rc={res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )


def run_bench(
    bins: list[tuple[str, Path]],
    mode: str,
    n: int,
    rounds: int = 4,
    threads: int = 1,
    precision: str = "int",
    audit: bool = False,
    first: int = 9002000,
    save_csv: bool = False,
    allow_node_diff: bool = False,
) -> list[dict]:
    names = [name for name, _ in bins]
    rows: dict[str, list[dict[str, str]]] = {name: [] for name in names}
    wall: dict[str, list[float]] = {name: [] for name in names}
    traces: dict[str, list[str]] = {name: [] for name in names}
    for i in range(rounds):
        order = bins[i % len(bins) :] + bins[: i % len(bins)]
        start = first + i * n
        for name, path in order:
            env = os.environ.copy()
            if audit:
                env["FOX_AUDIT"] = "1"
            else:
                env.pop("FOX_AUDIT", None)
            cmd = [
                str(path),
                str(MODEL),
                str(start),
                str(n),
                str(threads),
                mode,
                str(start + 72000000),
            ]
            if precision == "int":
                cmd.append("--int16")
            r = sp.run(cmd, text=True, capture_output=True, env=env, check=True)
            data = sorted(csv.DictReader(r.stdout.splitlines()), key=lambda x: int(x["seed"]))
            assert [int(x["seed"]) for x in data] == list(range(start, start + n)), (
                name,
                start,
                len(data),
            )
            rows[name].extend(data)
            err_lines = r.stderr.splitlines()
            wall[name].append(float(err_lines[-1].split()[-1][:-1]))
            if audit:
                lines = sorted(x for x in err_lines if x.startswith("audit "))
                assert len(lines) == n, (name, len(lines), n)
                traces[name].extend(lines)

    ref_name = names[0]
    ref = rows[ref_name]
    summaries: list[dict] = []
    for name in names:
        z = rows[name]
        diff = [key for key in z[0] if any(x[key] != y[key] for x, y in zip(z, ref))]
        allowed = {"ns", "max_ns", "eval", "nodes"} if allow_node_diff else {"ns", "max_ns", "eval"}
        if not mode.endswith("ms"):
            assert set(diff) <= allowed, f"{name} diff={diff}"
            if audit:
                assert traces[name] == traces[ref_name], f"audit mismatch for {name}"

        def total(col: str) -> int:
            return sum(int(x[col]) for x in z)

        games = len(z)
        decisions = total("decisions")
        us_per_dec = total("ns") / decisions / 1000.0
        gps = games / sum(wall[name])
        mean_score = total("score") / games
        delta = [int(x["score"]) - int(y["score"]) for x, y in zip(z, ref)]
        d_mean = st.mean(delta)
        ci95 = 1.96 * st.stdev(delta) / (games ** 0.5) if games > 1 else 0.0
        rec = {
            "precision": precision,
            "mode": mode,
            "threads": threads,
            "name": name,
            "games": games,
            "decisions": decisions,
            "us_per_decision": round(us_per_dec, 3),
            "games_per_sec": round(gps, 3),
            "wall_s": round(sum(wall[name]), 4),
            "mean_score": round(mean_score, 3),
            "paired_delta": round(d_mean, 3),
            "ci95": round(ci95, 3),
            "avg_nodes": round(total("nodes") / decisions, 2),
            "avg_eval": round(total("eval") / decisions, 2),
            "audited_candidates": sum(x.count(";") for x in traces[name]) if audit else 0,
            "diff_cols": sorted(diff),
        }
        summaries.append(rec)
        if save_csv:
            csv_dir = LAB / "csv"
            csv_dir.mkdir(parents=True, exist_ok=True)
            out_csv = csv_dir / f"{precision}-{mode}-{threads}-{name}-{first}-{games}-{audit}.csv"
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(z[0].keys()))
                w.writeheader()
                w.writerows(z)
    return summaries


def format_bench_rows(rows: list[dict]) -> str:
    hdr = (
        f"{'prec':4} {'mode':11} {'thr':>3} {'name':20} {'games':>5} {'dec':>6} "
        f"{'us/dec':>9} {'g/s':>8} {'score':>7} {'delta':>7} {'ci95':>6} "
        f"{'nodes':>8} {'eval':>8} {'audit':>7}"
    )
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r['precision']:4} {r['mode']:11} {r['threads']:>3} {r['name']:20} "
            f"{r['games']:>5} {r['decisions']:>6} {r['us_per_decision']:>9.3f} "
            f"{r['games_per_sec']:>8.3f} {r['mean_score']:>7.3f} {r['paired_delta']:>7.3f} "
            f"{r['ci95']:>6.3f} {r['avg_nodes']:>8.2f} {r['avg_eval']:>8.2f} "
            f"{r['audited_candidates']:>7}"
        )
    return "\n".join(lines)


def run_selfplay_bench(
    bins: list[tuple[str, Path]],
    batches: int = 4,
    games_per_batch: int = 32,
) -> list[dict]:
    names = [name for name, _ in bins]
    seconds = {name: 0.0 for name in names}
    decisions = {name: 0 for name in names}
    recorded = {name: 0 for name in names}
    score_sum = {name: 0 for name in names}
    total_games = batches * games_per_batch
    hashes: dict[str, list[tuple[str, str]]] = {name: [] for name in names}
    out = Path(tempfile.mkdtemp(dir=LAB, prefix="samples-"))
    try:
        for i in range(batches):
            order = bins[i % len(bins) :] + bins[: i % len(bins)]
            batch_bytes: dict[str, dict[str, bytes]] = {}
            for name, path in order:
                prefix = out / f"{i}-{name}"
                raw = sp.check_output(
                    [
                        str(path),
                        str(MODEL),
                        str(prefix),
                        str(2200000000 + games_per_batch * i),
                        str(games_per_batch),
                        "50",
                        "8",
                        "train-deviate",
                        "40",
                        "--one-roll",
                        "50000",
                        str(3200000000 + games_per_batch * i),
                        "--int16",
                    ],
                    text=True,
                )
                meta = json.loads(raw)
                seconds[name] += float(meta["seconds"])
                decisions[name] += int(meta["decisions"])
                recorded[name] += int(meta["recorded"])
                score_sum[name] += int(meta["greedy_score_sum"]) + int(meta["deviate_score_sum"])
                batch_bytes[name] = {}
                hs = []
                for suffix in ("rows", "scores"):
                    b = Path(f"{prefix}.{suffix}").read_bytes()
                    assert b, f"empty {suffix} for {name} batch {i}"
                    batch_bytes[name][suffix] = b
                    hs.append(hashlib.sha256(b).hexdigest())
                hashes[name].append((hs[0], hs[1]))
            ref_name = names[0]
            for name in names[1:]:
                for suffix in ("rows", "scores"):
                    assert batch_bytes[name][suffix] == batch_bytes[ref_name][suffix], (
                        f"selfplay mismatch {name} vs {ref_name} batch {i} {suffix}"
                    )
    finally:
        shutil.rmtree(out, ignore_errors=True)

    results = []
    for name in names:
        t = seconds[name]
        results.append(
            {
                "name": name,
                "games": total_games,
                "decisions": decisions[name],
                "recorded": recorded[name],
                "mean_score": round(score_sum[name] / total_games, 3),
                "seconds": round(t, 4),
                "games_per_sec": round(total_games / t, 3),
                "rows_sha_batch0": hashes[name][0][0][:16],
                "scores_sha_batch0": hashes[name][0][1][:16],
            }
        )
    return results
