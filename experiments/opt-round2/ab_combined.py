from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ab_nnue import FAST_ENCODE_FN, nnue_rs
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
    run_selfplay_bench,
    sha256_file,
)


def replace_one(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"{path.name}: expected 1 match for:\n{old}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")


def apply_fast_encode(src: Path) -> None:
    replace_one(
        src / "src/solo.rs",
        "    #[inline]\n    pub fn len(self) -> usize {\n        (self.0 >> 44) as usize\n    }",
        "    #[inline]\n    pub(crate) fn raw(self) -> u64 {\n        self.0\n    }\n\n    #[inline]\n    pub fn len(self) -> usize {\n        (self.0 >> 44) as usize\n    }",
    )
    a0_p = src / "src/a0.rs"
    s = a0_p.read_text(encoding="utf-8")
    start = s.index("pub fn encode(s: &State) -> Result<Features, &'static str> {")
    end = s.index('\n\n#[cfg(target_arch = "x86_64")]\n#[path = "nnue.rs"]')
    a0_p.write_text(s[:start] + FAST_ENCODE_FN + s[end:], encoding="utf-8")


def apply_c2(src: Path, nnz: bool, est_slots: int, bopen: bool, cadapt: bool, plus_sub: bool) -> None:
    copy_engine(src, ENGINE)
    (src / "src/nnue.rs").write_text(nnue_rs(nnz=nnz, d1=False), encoding="utf-8")
    apply_fast_encode(src)
    add_key_helpers(src)

    search_p = src / "src/search.rs"
    one_p = src / "src/one_roll.rs"
    buckets = est_slots // 2

    extra_structs = """#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EstSlot {
    key: [u64; 3],
    val: f32,
    _pad: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct EstBucket2([EstSlot; 2]);
"""
    if bopen:
        extra_structs += """
#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct BSlot {
    key: [u64; 3],
    val: f32,
    epoch: u32,
}
"""
    if cadapt:
        extra_structs += """
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ISlot {
    key: [u64; 4],
    val: f32,
    epoch: u32,
}
"""
    if plus_sub:
        extra_structs += """
#[repr(C)]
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
"""
    replace_one(search_p, "pub struct Search<'a> {", extra_structs + "\npub struct Search<'a> {")

    # Fields
    if cadapt:
        replace_one(
            search_p,
            "    cache: FxHashMap<State, f32>,",
            """    cache: FxHashMap<[u64; 4], f32>,
    overflow_cache: FxHashMap<State, f32>,
    cache_t1: Vec<ISlot>,
    cache_epoch: u32,
    cache_t1_len: usize,
    cache_large: bool,""",
        )
        replace_one(
            search_p,
            "            cache: FxHashMap::default(),",
            """            cache: FxHashMap::default(),
            overflow_cache: FxHashMap::default(),
            cache_t1: Vec::new(),
            cache_epoch: 1,
            cache_t1_len: 0,
            cache_large: false,""",
        )
    else:
        replace_one(
            search_p,
            "    cache: FxHashMap<State, f32>,",
            """    cache: FxHashMap<[u64; 4], f32>,
    overflow_cache: FxHashMap<State, f32>,""",
        )
        replace_one(
            search_p,
            "            cache: FxHashMap::default(),",
            """            cache: FxHashMap::default(),
            overflow_cache: FxHashMap::default(),""",
        )

    if bopen:
        replace_one(
            search_p,
            "    boundary_scores: FxHashMap<[u64; 4], f32>,",
            """    bscore_table: Vec<BSlot>,
    bscore_epoch: u32,
    bscore_len: usize,""",
        )
        replace_one(
            search_p,
            "            boundary_scores: Default::default(),",
            """            bscore_table: Vec::new(),
            bscore_epoch: 1,
            bscore_len: 0,""",
        )
    else:
        replace_one(
            search_p,
            "    boundary_scores: FxHashMap<[u64; 4], f32>,",
            "    boundary_scores: FxHashMap<[u64; 3], f32>,",
        )

    if plus_sub:
        replace_one(
            search_p,
            "    estimates: Vec<Option<([u64; 4], f32)>>,",
            "    estimates: Vec<EstBucket2>,\n    solved: Vec<SolvedSlot>,",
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
    else:
        replace_one(
            search_p,
            "    estimates: Vec<Option<([u64; 4], f32)>>,",
            "    estimates: Vec<EstBucket2>,",
        )

    # reset()
    reset_cache = (
        """        if self.cache_large {
            self.cache.clear();
            self.cache_large = false;
        }
        if !self.overflow_cache.is_empty() {
            self.overflow_cache.clear();
        }
        self.cache_t1_len = 0;
        if self.cache_epoch == u32::MAX {
            for slot in &mut self.cache_t1 {
                slot.epoch = 0;
            }
            self.cache_epoch = 1;
        } else {
            self.cache_epoch += 1;
        }"""
        if cadapt
        else """        self.cache.clear();
        self.overflow_cache.clear();"""
    )
    reset_bs = (
        """        self.bscore_len = 0;
        if self.bscore_epoch == u32::MAX {
            for slot in &mut self.bscore_table {
                slot.epoch = 0;
            }
            self.bscore_epoch = 1;
        } else {
            self.bscore_epoch += 1;
        }"""
        if bopen
        else "        self.boundary_scores.clear();"
    )
    helper_methods = ""
    if cadapt:
        helper_methods += """
    #[inline]
    fn interior_empty(&self) -> bool {
        self.cache_t1_len == 0 && !self.cache_large && self.overflow_cache.is_empty()
    }"""
    if bopen:
        helper_methods += """
    #[inline]
    fn boundary_empty(&self) -> bool {
        self.bscore_len == 0
    }"""
    replace_one(
        search_p,
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }""",
        f"""    pub fn reset(&mut self) {{
{reset_cache}
{reset_bs}
    }}
{helper_methods}""",
    )

    # estimate() using EstBucket2 + estimate_key24
    replace_one(
        search_p,
        """        let key = s.estimate_key();
        let mut h = rustc_hash::FxHasher::default();
        key.hash(&mut h);
        let index = (h.finish() as usize) & (self.estimates.len() - 1);
        if let Some((k, v)) = self.estimates[index]
            && k == key
        {
            self.estimate_hits += 1;
            return Ok(v);
        }
        let v = self
            .model
            .cached_score(&crate::a0::encode(s)?, &mut self.accumulator);
        self.estimates[index] = Some((key, v));
        Ok(v)""",
        """        let key = s.estimate_key24();
        let mut h = rustc_hash::FxHasher::default();
        key.hash(&mut h);
        let index = (h.finish() as usize) & (self.estimates.len() - 1);
        let b = &mut self.estimates[index].0;
        if b[0].key == key {
            self.estimate_hits += 1;
            return Ok(b[0].val);
        }
        if b[1].key == key {
            self.estimate_hits += 1;
            let v = b[1].val;
            b.swap(0, 1);
            return Ok(v);
        }
        let v = self
            .model
            .cached_score(&crate::a0::encode(s)?, &mut self.accumulator);
        self.estimates[index].0[1] = self.estimates[index].0[0];
        self.estimates[index].0[0] = EstSlot { key, val: v, _pad: 0 };
        Ok(v)""",
    )

    # boundary_scores lookup/insert
    if bopen:
        replace_one(
            search_p,
            """        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            return match self.boundary_scores.entry(s.estimate_key()) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    Ok(*e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    e.insert(v);
                    Ok(v)
                }
            };
        }""",
            """        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            use std::hash::{Hash, Hasher};
            let key = s.estimate_key24();
            if self.bscore_table.is_empty() {
                self.bscore_table.resize(512, BSlot::default());
            }
            let ep = self.bscore_epoch;
            if self.bscore_len * 2 >= self.bscore_table.len() {
                let new_cap = self.bscore_table.len() * 2;
                let mask = new_cap - 1;
                let mut grown = vec![BSlot::default(); new_cap];
                for slot in &self.bscore_table {
                    if slot.epoch == ep {
                        let mut h = rustc_hash::FxHasher::default();
                        slot.key.hash(&mut h);
                        let mut idx = (h.finish() as usize) & mask;
                        while grown[idx].epoch == ep {
                            idx = (idx + 1) & mask;
                        }
                        grown[idx] = *slot;
                    }
                }
                self.bscore_table = grown;
            }
            let mask = self.bscore_table.len() - 1;
            let mut h = rustc_hash::FxHasher::default();
            key.hash(&mut h);
            let mut idx = (h.finish() as usize) & mask;
            loop {
                let slot = self.bscore_table[idx];
                if slot.epoch == ep {
                    if slot.key == key {
                        self.stats.hits += 1;
                        return Ok(slot.val);
                    }
                    idx = (idx + 1) & mask;
                } else {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    self.bscore_table[idx] = BSlot { key, val: v, epoch: ep };
                    self.bscore_len += 1;
                    return Ok(v);
                }
            }
        }""",
        )
    else:
        replace_one(
            search_p,
            "return match self.boundary_scores.entry(s.estimate_key()) {",
            "return match self.boundary_scores.entry(s.estimate_key24()) {",
        )

    # Interior cache lookup/insert
    if cadapt:
        replace_one(
            search_p,
            """        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }""",
            """        let mut ikey = None;
        let mut t1_base = 0usize;
        let mut t1_hashed = false;
        if self.policy == Policy::ZeroRoll {
            ikey = s.interior_key32();
            if let Some(k) = &ikey {
                if self.cache_large {
                    if let Some(&v) = self.cache.get(k) {
                        self.stats.hits += 1;
                        return Ok(v);
                    }
                } else if self.cache_t1_len > 0 {
                    use std::hash::{Hash, Hasher};
                    let mut h = rustc_hash::FxHasher::default();
                    k.hash(&mut h);
                    t1_base = (h.finish() as usize) & 127;
                    t1_hashed = true;
                    let ep = self.cache_epoch;
                    for off in 0..4 {
                        let slot = self.cache_t1[(t1_base + off) & 127];
                        if slot.epoch == ep {
                            if slot.key == *k {
                                self.stats.hits += 1;
                                return Ok(slot.val);
                            }
                        } else {
                            break;
                        }
                    }
                }
            } else if !self.overflow_cache.is_empty()
                && let Some(&v) = self.overflow_cache.get(&s)
            {
                self.stats.hits += 1;
                return Ok(v);
            }
        }""",
        )
        replace_one(
            search_p,
            """        if self.policy == Policy::ZeroRoll {
            self.cache.insert(s, v);
        }""",
            """        if self.policy == Policy::ZeroRoll {
            if let Some(k) = ikey {
                if !self.cache_large {
                    if self.cache_t1.is_empty() {
                        self.cache_t1.resize(128, ISlot::default());
                    }
                    let ep = self.cache_epoch;
                    if !t1_hashed {
                        use std::hash::{Hash, Hasher};
                        let mut h = rustc_hash::FxHasher::default();
                        k.hash(&mut h);
                        t1_base = (h.finish() as usize) & 127;
                    }
                    if self.cache_t1_len < 64 {
                        let mut placed = false;
                        for off in 0..4 {
                            let idx = (t1_base + off) & 127;
                            if self.cache_t1[idx].epoch != ep {
                                self.cache_t1[idx] = ISlot { key: k, val: v, epoch: ep };
                                self.cache_t1_len += 1;
                                placed = true;
                                break;
                            }
                        }
                        if placed {
                            return Ok(v);
                        }
                    }
                    for slot in &self.cache_t1 {
                        if slot.epoch == ep {
                            self.cache.insert(slot.key, slot.val);
                        }
                    }
                    self.cache_large = true;
                }
                self.cache.insert(k, v);
            } else {
                self.overflow_cache.insert(s, v);
            }
        }""",
        )
    else:
        replace_one(
            search_p,
            """        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }""",
            """        let ikey = if self.policy == Policy::ZeroRoll {
            s.interior_key32()
        } else {
            None
        };
        if self.policy == Policy::ZeroRoll {
            let hit = if let Some(k) = &ikey {
                if !self.cache.is_empty() {
                    self.cache.get(k).copied()
                } else {
                    None
                }
            } else if !self.overflow_cache.is_empty() {
                self.overflow_cache.get(&s).copied()
            } else {
                None
            };
            if let Some(v) = hit {
                self.stats.hits += 1;
                return Ok(v);
            }
        }""",
        )
        replace_one(
            search_p,
            """        if self.policy == Policy::ZeroRoll {
            self.cache.insert(s, v);
        }""",
            """        if self.policy == Policy::ZeroRoll {
            if let Some(k) = ikey {
                self.cache.insert(k, v);
            } else {
                self.overflow_cache.insert(s, v);
            }
        }""",
        )

    # Unit tests in search.rs
    replace_one(
        search_p,
        "leaf.estimates.resize(1, None);",
        "leaf.estimates.resize(1, EstBucket2::default());",
    )
    empty_c = "search.interior_empty()" if cadapt else "search.cache.is_empty()"
    empty_b = "search.boundary_empty()" if bopen else "search.boundary_scores.is_empty()"
    replace_one(
        search_p,
        "assert!(search.cache.is_empty() && search.boundary_scores.is_empty());",
        f"assert!({empty_c} && {empty_b});",
    )
    replace_one(
        search_p,
        "let warm = !search.cache.is_empty() || !search.boundary_scores.is_empty();",
        f"let warm = !{empty_c} || !{empty_b};",
    )

    # one_roll.rs: means keyed by [u64; 3], estimates resized to buckets, optional subtree cache
    replace_one(
        one_p,
        "    means: FxHashMap<State, Mean>,",
        "    means: FxHashMap<[u64; 3], Mean>,",
    )
    replace_one(
        one_p,
        "            let m = self.means.entry(s).or_default();",
        "            let m = self.means.entry(s.estimate_key24()).or_default();",
    )
    replace_one(
        one_p,
        "self.estimates.resize(32768, None);",
        f"self.estimates.resize({buckets}, EstBucket2::default());",
    )
    if plus_sub:
        replace_one(
            one_p,
            "        leaf.estimates = std::mem::take(&mut self.estimates);",
            """        if self.reuse_estimates && self.solved.is_empty() {
            self.solved.resize(8192, SolvedSlot::default());
        }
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
            """                    let skey = if !self.leaf.solved.is_empty() && s.pool.count_ones() <= 4 {
                        child.interior_key32()
                    } else {
                        None
                    };
                    let sidx = skey.map(|k| {
                        use std::hash::{Hash, Hasher};
                        let mut h = rustc_hash::FxHasher::default();
                        k.hash(&mut h);
                        (h.finish() as usize) & (self.leaf.solved.len() - 1)
                    });
                    if let (Some(k), Some(idx)) = (skey, sidx) {
                        let slot = self.leaf.solved[idx];
                        if slot.key == k {
                            self.throws += 1;
                            self.stats.nodes += slot.nodes as usize;
                            self.stats.hits += slot.hits as usize;
                            self.stats.evaluations += slot.evals as usize;
                            self.stats.depth = self.stats.depth.max(depth + slot.depth as usize);
                            m.sum += slot.val as f64;
                            m.count += 1;
                            continue;
                        }
                    }
                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;
                    self.stats.nodes += st.nodes;
                    self.stats.hits += st.hits;
                    self.stats.evaluations += st.evaluations;
                    self.stats.depth = self.stats.depth.max(depth + st.depth);
                    let v = result?;
                    if let (Some(k), Some(idx)) = (skey, sidx) {
                        self.leaf.solved[idx] = SolvedSlot {
                            key: k,
                            val: v,
                            nodes: st.nodes as u32,
                            evals: st.evaluations as u32,
                            hits: st.hits as u32,
                            depth: st.depth as u16,
                            _pad: 0,
                        };
                    }
                    m.sum += v as f64;""",
        )


def build_and_test(src: Path, name: str, bin_dir: Path, stage: Path, base_sha: str) -> tuple[Path, Path]:
    print(f"Testing {name}...", flush=True)
    run_cargo_test(src, build_dir=stage)
    exe = bin_dir / f"{name}{EXT}"
    aexe = bin_dir / f"{name}_audit{EXT}"
    build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
    build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
    assert sha256_file(exe) != base_sha
    return exe, aexe


def main() -> None:
    ab_dir = LAB / "ab/combined"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    learn_base = LAB / "bin" / f"learn-base{EXT}"
    base_sha = sha256_file(base_exe)

    report = ["# Phase 3 Combined Ablation (INT16/FP32, V74)\n"]

    # Round 1: Settle NNUE (regblock vs nnz) + fast_encode
    r1_exes = [("base", base_exe)]
    for name, nnz in (("c1_reg", False), ("c1_nnz", True)):
        src = ab_dir / f"src_{name}"
        copy_engine(src, ENGINE)
        (src / "src/nnue.rs").write_text(nnue_rs(nnz=nnz, d1=False), encoding="utf-8")
        apply_fast_encode(src)
        exe, _ = build_and_test(src, name, bin_dir, stage, base_sha)
        r1_exes.append((name, exe))

    r1_zero = run_bench(r1_exes, mode="zero", n=250, rounds=6, threads=1, precision="int", first=9002000)
    r1_50k = run_bench(r1_exes, mode="50000nodes", n=3, rounds=4, threads=1, precision="int", first=9002000)
    r1_8t = run_bench(r1_exes, mode="50000nodes", n=16, rounds=4, threads=8, precision="int", first=9002000)
    for label, res in [
        ("Round 1 INT16 zero (1500g, 1t)", r1_zero),
        ("Round 1 INT16 50000nodes (12g, 1t)", r1_50k),
        ("Round 1 INT16 50000nodes (64g, 8t)", r1_8t),
    ]:
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    def geomean_lat(name: str) -> float:
        tz = next(r["us_per_decision"] for r in r1_zero if r["name"] == name)
        t1 = next(r["us_per_decision"] for r in r1_50k if r["name"] == name)
        t8 = next(r["us_per_decision"] for r in r1_8t if r["name"] == name)
        return (tz * t1 * t8) ** (1.0 / 3.0)

    best_nnz = geomean_lat("c1_nnz") < geomean_lat("c1_reg")
    best_nnue_name = "nnz" if best_nnz else "regblock"
    print(f"\nRound 1 winner: {best_nnue_name} (c1_reg={geomean_lat('c1_reg'):.3f}, c1_nnz={geomean_lat('c1_nnz'):.3f})", flush=True)
    report.append(f"Round 1 winner: `{best_nnue_name}`\n")

    # Round 2: Compact TT keys, estimates 2-way (16k vs 32k), open-addr boundary_scores, cache_adaptive
    c2_specs = [
        ("c2_2w16k", 16384, False, False),
        ("c2_2w32k", 32768, False, False),
        ("c2_bopen", 16384, True, False),
        ("c2_2w16k_cadapt", 16384, False, True),
    ]
    r2_exes = [("base", base_exe)]
    r2_map: dict[str, tuple[int, bool, bool]] = {}
    for name, est_slots, bopen, cadapt in c2_specs:
        src = ab_dir / f"src_{name}"
        apply_c2(src, nnz=best_nnz, est_slots=est_slots, bopen=bopen, cadapt=cadapt, plus_sub=False)
        exe, _ = build_and_test(src, name, bin_dir, stage, base_sha)
        r2_exes.append((name, exe))
        r2_map[name] = (est_slots, bopen, cadapt)

    r2_zero = run_bench(r2_exes, mode="zero", n=250, rounds=6, threads=1, precision="int", first=9002000)
    r2_10k = run_bench(r2_exes, mode="10000nodes", n=8, rounds=4, threads=1, precision="int", first=9002000)
    r2_50k = run_bench(r2_exes, mode="50000nodes", n=3, rounds=4, threads=1, precision="int", first=9002000)
    r2_8t = run_bench(r2_exes, mode="50000nodes", n=16, rounds=4, threads=8, precision="int", first=9002000)
    for label, res in [
        ("Round 2 INT16 zero (1500g, 1t)", r2_zero),
        ("Round 2 INT16 10000nodes (32g, 1t)", r2_10k),
        ("Round 2 INT16 50000nodes (12g, 1t)", r2_50k),
        ("Round 2 INT16 50000nodes (64g, 8t)", r2_8t),
    ]:
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    def geomean_r2(name: str) -> float:
        tz = next(r["us_per_decision"] for r in r2_zero if r["name"] == name)
        t10 = next(r["us_per_decision"] for r in r2_10k if r["name"] == name)
        t50 = next(r["us_per_decision"] for r in r2_50k if r["name"] == name)
        t8 = next(r["us_per_decision"] for r in r2_8t if r["name"] == name)
        return (tz * t10 * t50 * t8) ** 0.25

    best_c2 = min((name for name, *_ in c2_specs), key=geomean_r2)
    est_slots, bopen, cadapt = r2_map[best_c2]
    print(f"\nRound 2 winner: {best_c2} ({[(n, round(geomean_r2(n), 3)) for n, *_ in c2_specs]})", flush=True)
    report.append(f"Round 2 winner: `{best_c2}`\n")

    # Round 3: Optional add-on (sub_1w8k_le4) on top of best_c2 + learn selfplay comparison
    src_sub = ab_dir / "src_c3_plus_sub"
    apply_c2(src_sub, nnz=best_nnz, est_slots=est_slots, bopen=bopen, cadapt=cadapt, plus_sub=True)
    sub_exe, sub_aexe = build_and_test(src_sub, "c3_plus_sub", bin_dir, stage, base_sha)

    r3_exes = [("base", base_exe), (best_c2, bin_dir / f"{best_c2}{EXT}"), ("c3_plus_sub", sub_exe)]
    r3_zero = run_bench(r3_exes, mode="zero", n=250, rounds=6, threads=1, precision="int", first=9002000)
    r3_10k = run_bench(r3_exes, mode="10000nodes", n=8, rounds=4, threads=1, precision="int", first=9002000)
    r3_50k = run_bench(r3_exes, mode="50000nodes", n=3, rounds=4, threads=1, precision="int", first=9002000)
    r3_8t = run_bench(r3_exes, mode="50000nodes", n=16, rounds=4, threads=8, precision="int", first=9002000)
    for label, res in [
        ("Round 3 INT16 zero (1500g, 1t)", r3_zero),
        ("Round 3 INT16 10000nodes (32g, 1t)", r3_10k),
        ("Round 3 INT16 50000nodes (12g, 1t)", r3_50k),
        ("Round 3 INT16 50000nodes (64g, 8t)", r3_8t),
    ]:
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    # Learn 8-thread self-play comparison
    learn_c2 = bin_dir / f"learn-{best_c2}{EXT}"
    learn_sub = bin_dir / f"learn-c3_plus_sub{EXT}"
    build_variant(ab_dir / f"src_{best_c2}", learn_c2, example="learn", audit=False, build_dir=stage)
    build_variant(src_sub, learn_sub, example="learn", audit=False, build_dir=stage)
    sp_res = run_selfplay_bench(
        [("base", learn_base), (best_c2, learn_c2), ("c3_plus_sub", learn_sub)],
        batches=4, games_per_batch=32,
    )
    print("\n=== Round 3 Self-play (learn, INT16, 50k, 8t, 128g) ===\n" + json.dumps(sp_res, indent=2), flush=True)
    report.append("## Round 3 Self-play (learn, INT16, 50k, 8t, 128g)\n" + json.dumps(sp_res, indent=2) + "\n")

    # Pick final winner for Round 4 bit-exact audit (compare best_c2 vs c3_plus_sub)
    aexes = [
        ("base", base_audit),
        (best_c2, bin_dir / f"{best_c2}_audit{EXT}"),
        ("c3_plus_sub", sub_aexe),
    ]
    for label, prec, mode, n, rounds, thr in [
        ("Audit INT16 zero (500g)", "int", "zero", 250, 2, 1),
        ("Audit INT16 50000nodes (8g)", "int", "50000nodes", 4, 2, 4),
        ("Audit FP32 zero (500g)", "fp", "zero", 250, 2, 1),
        ("Audit FP32 50000nodes (8g)", "fp", "50000nodes", 4, 2, 4),
    ]:
        res = run_bench(aexes, mode=mode, n=n, rounds=rounds, threads=thr, precision=prec, audit=True, first=9000000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_combined.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
