from pathlib import Path
import shutil, subprocess as sp, os, csv, statistics as st

here = Path(__file__).resolve().parent
root = here.parents[1]
lab = root / "engine/target/stage2"
ext = ".exe" if os.name == "nt" else ""


def build(src, name, example="expectimax"):
    for d in ("src", "examples"):
        shutil.copytree(
            src / d, lab / d, dirs_exist_ok=True, copy_function=shutil.copyfile
        )
    for f in ("Cargo.lock", "Cargo.toml", "game.json"):
        shutil.copy(src / f, lab / f)
    if name in ("before", "before_audit") and (here/"baseline.patch").exists():
        sp.run(
            [
                "git",
                "apply",
                "--ignore-space-change",
                "--directory=engine/target/stage2",
                here / "baseline.patch",
            ],
            cwd=root,
            check=True,
        )
    p = lab / "examples/expectimax.rs"
    s = (
        p.read_text()
        .replace(
            "let mut choices = String::new();",
            """let mut choices = String::new();
    let audit = std::env::var_os("FOX_AUDIT").is_some();
    let mut bits=String::new();""",
        )
        .replace(
            "write!(choices,",
            """if audit {
        for (a,v) in &d.candidates {write!(bits,"{a:?}={:08x};",v.to_bits()).unwrap();}
        bits.push('|');
    }
    write!(choices,""",
        )
        .replace(
            '    println!(\n        "{seed}',
            '    if audit {eprintln!("audit {seed} {bits}");}\n    println!(\n        "{seed}',
        )
    )
    assert "audit {seed}" in s
    if name.endswith("_audit"):
        p.write_text(s)
    sp.run(
        ["cargo", "build", "--release", "--offline", "--example", example],
        cwd=lab,
        check=True,
        stdout=sp.DEVNULL,
    )
    shutil.copy(
        lab / ("target/release/examples/" + example + ext),
        lab / (("" if example == "expectimax" else example + "-") + name + ext),
    )


def bench(
    names, mode, n, rounds=4, threads=1, precision="int", audit=False, first=9000000
):
    rows = {k: [] for k in names}
    wall = {k: [] for k in names}
    traces = {k: [] for k in names}
    for i in range(rounds):
        for k in names[i % len(names) :] + names[: i % len(names)]:
            env = os.environ.copy()
            if audit:
                env["FOX_AUDIT"] = "1"
            start = first + i * n
            r = sp.run(
                [
                    lab / (k + ext),
                    root / "models/zero-roll-s101-V74.bin",
                    str(start),
                    str(n),
                    str(threads),
                    mode,
                    str(start + 72000000),
                ]
                + (["--int16"] if precision == "int" else []),
                text=True,
                capture_output=True,
                env=env,
                check=True,
            )
            data = sorted(
                csv.DictReader(r.stdout.splitlines()), key=lambda x: int(x["seed"])
            )
            assert [int(x["seed"]) for x in data] == list(range(start, start + n))
            rows[k].extend(data)
            wall[k].append(float(r.stderr.splitlines()[-1].split()[-1][:-1]))
            if audit:
                lines = sorted(
                    x for x in r.stderr.splitlines() if x.startswith("audit ")
                )
                assert len(lines) == n
                traces[k].extend(lines)
    ref = rows[names[0]]
    for k, z in rows.items():
        diff = [key for key in z[0] if any(x[key] != y[key] for x, y in zip(z, ref))]
        if not mode.endswith("ms"):
            assert set(diff) <= set(["ns", "max_ns", "eval"]), diff
            assert traces[k] == traces[names[0]], k

        def total(a):
            return sum(int(x[a]) for x in z)

        ms = total("ns") / total("decisions") / 1e6
        delta = [int(x["score"]) - int(y["score"]) for x, y in zip(z, ref)]
        print(
            precision,
            mode,
            threads,
            k,
            len(z),
            total("decisions"),
            round(ms * 1000, 3),
            round(len(z) / sum(wall[k]), 3),
            round(total("score") / len(z), 3),
            round(st.mean(delta), 3),
            round(1.96 * st.stdev(delta) / len(z) ** 0.5, 3),
            round(total("nodes") / total("decisions"), 1),
            round(total("eval") / total("decisions"), 1),
            sum(x.count(";") for x in traces[k]),
            flush=True,
        )
        with (
            lab / f"{precision}-{mode}-{threads}-{k}-{first}-{len(z)}-{audit}.csv"
        ).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=z[0])
            w.writeheader()
            w.writerows(z)


if __name__ == "__main__":
    for audit in (False, True):
        names = [v + ("_audit" if audit else "") for v in ("before", "after")]
        for name in names:
            build(root / "engine", name)
        assert (lab / (names[0] + ext)).read_bytes() != (
            lab / (names[1] + ext)
        ).read_bytes()
        if not audit:
            for precision in ("int", "fp"):
                bench(names, "zero", 250, 6, 1, precision, first=9002000)
                bench(names, "50000nodes", 3, 4, 1, precision, first=9002000)
            bench(names, "50000nodes", 16, 4, 8, first=9002000)
            bench(names, "10000nodes", 8, 4, 1, first=9002000)
            bench(names, "10ms", 4, 4, 1, first=9002000)
        else:
            for precision in ("int", "fp"):
                bench(names, "zero", 250, 6, 1, precision, True)
                bench(names, "50000nodes", 8, 4, 8, precision, True)
