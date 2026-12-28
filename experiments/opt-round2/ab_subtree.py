from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_tt import add_key_helpers
from common import (
    ENGINE,
    EXT,
    LAB,
    build_variant,
    copy_engine,
    format_bench_rows,
    run_bench,
    run_cargo_test,
    sha256_file,
)


def replace_one(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"{path.name}: expected 1 match for:\n{old}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")


def apply_subtree(src: Path, ways: int, cap: int, le4_only: bool) -> None:
    add_key_helpers(src)
    search_p = src / "src/search.rs"
    one_p = src / "src/one_roll.rs"
    pool_cond = "s.pool.count_ones() <= 4" if le4_only else "true"

    if ways == 1:
        replace_one(
            search_p,
            "pub struct Search<'a> {",
            """#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SolvedSlot {
    key: [u64; 4],
    val: f32,
    nodes: u32,
    evals: u32,
    hits: u32,
    depth: u16,
    _pad: u16,
}

pub struct Search<'a> {""",
        )
        replace_one(
            search_p,
            "    estimates: Vec<Option<([u64; 4], f32)>>,",
            "    estimates: Vec<Option<([u64; 4], f32)>>,\n    solved: Vec<SolvedSlot>,",
        )
        replace_one(
            search_p,
            "            estimates: Vec::new(),",
            "            estimates: Vec::new(),\n            solved: Vec::new(),",
        )
        replace_one(
            search_p,
            "        if !enabled {\n            self.estimates = Vec::new();\n        }",
            "        if !enabled {\n            self.estimates = Vec::new();\n            self.solved = Vec::new();\n        }",
        )
        replace_one(
            one_p,
            "        leaf.estimates = std::mem::take(&mut self.estimates);",
            f"""        if self.reuse_estimates && self.solved.is_empty() {{
            self.solved.resize({cap}, SolvedSlot::default());
        }}
        leaf.estimates = std::mem::take(&mut self.estimates);
        leaf.solved = std::mem::take(&mut self.solved);""",
        )
        replace_one(
            one_p,
            "        self.estimates = std::mem::take(&mut b.leaf.estimates);",
            """        self.estimates = std::mem::take(&mut b.leaf.estimates);
        self.solved = std::mem::take(&mut b.leaf.solved);""",
        )
        replace_one(
            one_p,
            """                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;
                    self.stats.nodes += st.nodes;
                    self.stats.hits += st.hits;
                    self.stats.evaluations += st.evaluations;
                    self.stats.depth = self.stats.depth.max(depth + st.depth);
                    m.sum += result? as f64;""",
            f"""                    let skey = if !self.leaf.solved.is_empty() && {pool_cond} {{
                        child.interior_key32()
                    }} else {{
                        None
                    }};
                    let sidx = skey.map(|k| {{
                        use std::hash::{{Hash, Hasher}};
                        let mut h = rustc_hash::FxHasher::default();
                        k.hash(&mut h);
                        (h.finish() as usize) & (self.leaf.solved.len() - 1)
                    }});
                    if let (Some(k), Some(idx)) = (skey, sidx) {{
                        let slot = self.leaf.solved[idx];
                        if slot.key == k {{
                            self.throws += 1;
                            self.stats.nodes += slot.nodes as usize;
                            self.stats.hits += slot.hits as usize;
                            self.stats.evaluations += slot.evals as usize;
                            self.stats.depth = self.stats.depth.max(depth + slot.depth as usize);
                            m.sum += slot.val as f64;
                            m.count += 1;
                            continue;
                        }}
                    }}
                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;
                    self.stats.nodes += st.nodes;
                    self.stats.hits += st.hits;
                    self.stats.evaluations += st.evaluations;
                    self.stats.depth = self.stats.depth.max(depth + st.depth);
                    let v = result?;
                    if let (Some(k), Some(idx)) = (skey, sidx) {{
                        self.leaf.solved[idx] = SolvedSlot {{
                            key: k,
                            val: v,
                            nodes: st.nodes as u32,
                            evals: st.evaluations as u32,
                            hits: st.hits as u32,
                            depth: st.depth as u16,
                            _pad: 0,
                        }};
                    }}
                    m.sum += v as f64;""",
        )
    else:
        buckets = cap // 2
        replace_one(
            search_p,
            "pub struct Search<'a> {",
            """#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SolvedSlot {
    key: [u64; 4],
    val: f32,
    nodes: u32,
    evals: u32,
    hits: u32,
    depth: u16,
    _pad: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SolvedBucket2([SolvedSlot; 2]);

pub struct Search<'a> {""",
        )
        replace_one(
            search_p,
            "    estimates: Vec<Option<([u64; 4], f32)>>,",
            "    estimates: Vec<Option<([u64; 4], f32)>>,\n    solved: Vec<SolvedBucket2>,",
        )
        replace_one(
            search_p,
            "            estimates: Vec::new(),",
            "            estimates: Vec::new(),\n            solved: Vec::new(),",
        )
        replace_one(
            search_p,
            "        if !enabled {\n            self.estimates = Vec::new();\n        }",
            "        if !enabled {\n            self.estimates = Vec::new();\n            self.solved = Vec::new();\n        }",
        )
        replace_one(
            one_p,
            "        leaf.estimates = std::mem::take(&mut self.estimates);",
            f"""        if self.reuse_estimates && self.solved.is_empty() {{
            self.solved.resize({buckets}, SolvedBucket2::default());
        }}
        leaf.estimates = std::mem::take(&mut self.estimates);
        leaf.solved = std::mem::take(&mut self.solved);""",
        )
        replace_one(
            one_p,
            "        self.estimates = std::mem::take(&mut b.leaf.estimates);",
            """        self.estimates = std::mem::take(&mut b.leaf.estimates);
        self.solved = std::mem::take(&mut b.leaf.solved);""",
        )
        replace_one(
            one_p,
            """                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;
                    self.stats.nodes += st.nodes;
                    self.stats.hits += st.hits;
                    self.stats.evaluations += st.evaluations;
                    self.stats.depth = self.stats.depth.max(depth + st.depth);
                    m.sum += result? as f64;""",
            f"""                    let skey = if !self.leaf.solved.is_empty() && {pool_cond} {{
                        child.interior_key32()
                    }} else {{
                        None
                    }};
                    let sidx = skey.map(|k| {{
                        use std::hash::{{Hash, Hasher}};
                        let mut h = rustc_hash::FxHasher::default();
                        k.hash(&mut h);
                        (h.finish() as usize) & (self.leaf.solved.len() - 1)
                    }});
                    if let (Some(k), Some(idx)) = (skey, sidx) {{
                        let b = &mut self.leaf.solved[idx].0;
                        let hit = if b[0].key == k {{
                            Some(b[0])
                        }} else if b[1].key == k {{
                            let s = b[1];
                            b.swap(0, 1);
                            Some(s)
                        }} else {{
                            None
                        }};
                        if let Some(slot) = hit {{
                            self.throws += 1;
                            self.stats.nodes += slot.nodes as usize;
                            self.stats.hits += slot.hits as usize;
                            self.stats.evaluations += slot.evals as usize;
                            self.stats.depth = self.stats.depth.max(depth + slot.depth as usize);
                            m.sum += slot.val as f64;
                            m.count += 1;
                            continue;
                        }}
                    }}
                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;
                    self.stats.nodes += st.nodes;
                    self.stats.hits += st.hits;
                    self.stats.evaluations += st.evaluations;
                    self.stats.depth = self.stats.depth.max(depth + st.depth);
                    let v = result?;
                    if let (Some(k), Some(idx)) = (skey, sidx) {{
                        let b = &mut self.leaf.solved[idx].0;
                        b[1] = b[0];
                        b[0] = SolvedSlot {{
                            key: k,
                            val: v,
                            nodes: st.nodes as u32,
                            evals: st.evaluations as u32,
                            hits: st.hits as u32,
                            depth: st.depth as u16,
                            _pad: 0,
                        }};
                    }}
                    m.sum += v as f64;""",
        )


def main() -> None:
    ab_dir = LAB / "ab/subtree"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    base_sha = sha256_file(base_exe)

    specs = [
        ("sub_1w8k_all", 1, 8192, False),
        ("sub_1w16k_all", 1, 16384, False),
        ("sub_1w8k_le4", 1, 8192, True),
        ("sub_2w8k_le4", 2, 8192, True),
    ]
    exes = [("base", base_exe)]
    aexes = [("base", base_audit)]
    for name, ways, cap, le4 in specs:
        src = ab_dir / f"src_{name}"
        copy_engine(src, ENGINE)
        apply_subtree(src, ways, cap, le4)
        print(f"Testing {name}...", flush=True)
        run_cargo_test(src, build_dir=stage)
        exe = bin_dir / f"{name}{EXT}"
        aexe = bin_dir / f"{name}_audit{EXT}"
        build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
        build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
        assert sha256_file(exe) != base_sha
        exes.append((name, exe))
        aexes.append((name, aexe))

    report = ["# Group D: Full 0-Roll Subtree Cache A/B (INT16/FP32, V74)\n"]
    for label, mode, n, rounds, thr in [
        ("INT16 10000nodes (32g, 1t)", "10000nodes", 8, 4, 1),
        ("INT16 50000nodes (12g, 1t)", "50000nodes", 3, 4, 1),
        ("INT16 50000nodes (64g, 8t)", "50000nodes", 16, 4, 8),
        ("INT16 10ms (16g, 1t)", "10ms", 4, 4, 1),
    ]:
        res = run_bench(exes, mode=mode, n=n, rounds=rounds, threads=thr, precision="int", first=9002000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    for label, prec in [("Audit INT16 50000nodes (8g)", "int"), ("Audit FP32 50000nodes (8g)", "fp")]:
        res = run_bench(aexes, mode="50000nodes", n=4, rounds=2, threads=4, precision=prec, audit=True, first=9000000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_subtree.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
