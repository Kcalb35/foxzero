from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


KEY_HELPERS = r'''
    #[inline]
    pub(crate) fn estimate_key24(&self) -> [u64; 3] {
        debug_assert!(
            self.pending.is_empty()
                && self.phase == Phase::Roll
                && self.pool < 64
                && self.tray < 64
                && self.used < 64
                && self.round < 8
                && self.attempts < 4
                && self.blue < 2048
                && self.green < 16
                && self.rerolls < 32
                && self.extras < 32
        );
        const NIBBLE_MASKS: [u64; 64] = {
            let mut table = [0u64; 64];
            let mut i = 0;
            while i < 64 {
                let mut j = 0;
                while j < 6 {
                    if i & (1 << j) == 0 {
                        table[i] |= 0xfu64 << (4 * j);
                    }
                    j += 1;
                }
                i += 1;
            }
            table
        };
        let d = self.dice;
        let packed_dice = (d[0] as u64)
            | ((d[1] as u64) << 4)
            | ((d[2] as u64) << 8)
            | ((d[3] as u64) << 12)
            | ((d[4] as u64) << 16)
            | ((d[5] as u64) << 20);
        let w0 = self.orange.0 | ((self.yellow as u64) << 48);
        let w1 = self.purple.0
            | ((self.blue as u64) << 48)
            | ((self.green as u64) << 59)
            | ((self.passive as u64) << 63);
        let w2 = (packed_dice & NIBBLE_MASKS[self.pool as usize])
            | ((self.pool as u64) << 24)
            | ((self.tray as u64) << 30)
            | ((self.used as u64) << 36)
            | ((self.round as u64) << 42)
            | ((self.attempts as u64) << 45)
            | ((self.rerolls as u64) << 47)
            | ((self.extras as u64) << 52)
            | (1u64 << 63);
        [w0, w1, w2]
    }

    #[inline]
    pub(crate) fn interior_key32(&self) -> Option<[u64; 4]> {
        let plen = self.pending.len as usize;
        if plen > 6 || self.rerolls >= 32 || self.extras >= 32 {
            return None;
        }
        debug_assert!(
            self.pool < 64
                && self.tray < 64
                && self.used < 64
                && self.round < 8
                && self.attempts < 4
                && self.blue < 2048
                && self.green < 16
        );
        let [a, b, c, d, e, f] = self.dice;
        let w0 = self.orange.0 | ((self.yellow as u64) << 48);
        let w1 = self.purple.0
            | ((self.blue as u64) << 48)
            | ((self.green as u64) << 59)
            | ((self.passive as u64) << 63);
        let w2 = u64::from_le_bytes([a, b, c, d, e, f, self.pool, self.tray]);
        let mut w3 = (self.round as u64)
            | ((self.phase as u64) << 3)
            | ((self.attempts as u64) << 5)
            | ((plen as u64) << 7)
            | ((self.used as u64) << 10)
            | ((self.rerolls as u64) << 16)
            | ((self.extras as u64) << 21)
            | (1u64 << 63);
        for i in 0..plen {
            w3 |= (self.pending.items[i] as u64) << (26 + 6 * i);
        }
        Some([w0, w1, w2, w3])
    }
'''

KEY_TEST = r'''
    #[test]
    fn compact_keys_match_state_and_encode() {
        let mut s = Solo.initial();
        s.phase = Phase::Roll;
        s.pending = Default::default();
        s.dice = [1, 2, 3, 4, 5, 6];
        for pool in 0..64 {
            s.pool = pool;
            for d in 0..6 {
                let mut other = s;
                other.dice[d] = other.dice[d] % 6 + 1;
                assert_eq!(
                    s.estimate_key24() == other.estimate_key24(),
                    crate::a0::encode(&s).unwrap() == crate::a0::encode(&other).unwrap()
                );
            }
        }
        assert_ne!(s.estimate_key24()[2], 0);
        for seed in 0..24 {
            for step in random_game(seed).steps {
                let st = step.after;
                let k = st.interior_key32().unwrap();
                assert_ne!(k[3], 0);
                if st.pending.is_empty() && st.phase == Phase::Roll {
                    assert_ne!(st.estimate_key24()[2], 0);
                }
            }
        }
    }
'''


def add_key_helpers(src: Path) -> None:
    solo_p = src / "src/solo.rs"
    replace_one(
        solo_p,
        "    #[inline]\n    pub(crate) fn estimate_key(&self) -> [u64; 4] {",
        KEY_HELPERS + "\n    #[inline]\n    pub(crate) fn estimate_key(&self) -> [u64; 4] {",
    )
    replace_one(
        src / "src/search.rs",
        "    #[test]\n    fn boundary_key_tracks_visible_dice_and_full_board()",
        KEY_TEST + "\n    #[test]\n    fn boundary_key_tracks_visible_dice_and_full_board()",
    )


def apply_est_variant(src: Path, mode: str) -> None:
    add_key_helpers(src)
    search_p = src / "src/search.rs"
    one_p = src / "src/one_roll.rs"
    if mode == "est_24_1w32k":
        replace_one(
            search_p,
            "pub struct Search<'a> {",
            """#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct EstSlot {
    key: [u64; 3],
    val: f32,
    _pad: u32,
}

impl Default for EstSlot {
    fn default() -> Self {
        Self { key: [0; 3], val: 0.0, _pad: 0 }
    }
}

pub struct Search<'a> {""",
        )
        replace_one(
            search_p,
            "    boundary_scores: FxHashMap<[u64; 4], f32>,",
            "    boundary_scores: FxHashMap<[u64; 3], f32>,",
        )
        replace_one(
            search_p,
            "    estimates: Vec<Option<([u64; 4], f32)>>,",
            "    estimates: Vec<EstSlot>,",
        )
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
        let slot = self.estimates[index];
        if slot.key == key {
            self.estimate_hits += 1;
            return Ok(slot.val);
        }
        let v = self
            .model
            .cached_score(&crate::a0::encode(s)?, &mut self.accumulator);
        self.estimates[index] = EstSlot { key, val: v, _pad: 0 };
        Ok(v)""",
        )
        replace_one(
            search_p,
            "return match self.boundary_scores.entry(s.estimate_key()) {",
            "return match self.boundary_scores.entry(s.estimate_key24()) {",
        )
        replace_one(
            search_p,
            "leaf.estimates.resize(1, None);",
            "leaf.estimates.resize(1, EstSlot::default());",
        )
        replace_one(
            one_p,
            "self.estimates.resize(32768, None);",
            "self.estimates.resize(32768, EstSlot::default());",
        )
    else:
        buckets = 8192 if mode == "est_24_2w16k" else 16384
        replace_one(
            search_p,
            "pub struct Search<'a> {",
            """#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EstSlot {
    key: [u64; 3],
    val: f32,
    _pad: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct EstBucket2([EstSlot; 2]);

pub struct Search<'a> {""",
        )
        replace_one(
            search_p,
            "    boundary_scores: FxHashMap<[u64; 4], f32>,",
            "    boundary_scores: FxHashMap<[u64; 3], f32>,",
        )
        replace_one(
            search_p,
            "    estimates: Vec<Option<([u64; 4], f32)>>,",
            "    estimates: Vec<EstBucket2>,",
        )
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
        replace_one(
            search_p,
            "return match self.boundary_scores.entry(s.estimate_key()) {",
            "return match self.boundary_scores.entry(s.estimate_key24()) {",
        )
        replace_one(
            search_p,
            "leaf.estimates.resize(1, None);",
            "leaf.estimates.resize(1, EstBucket2::default());",
        )
        replace_one(
            one_p,
            "self.estimates.resize(32768, None);",
            f"self.estimates.resize({buckets}, EstBucket2::default());",
        )


def apply_bscore_adaptive(src: Path) -> None:
    add_key_helpers(src)
    search_p = src / "src/search.rs"
    replace_one(
        search_p,
        "pub struct Search<'a> {",
        """#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
struct BSlot {
    key: [u64; 3],
    val: f32,
    epoch: u32,
}

pub struct Search<'a> {""",
    )
    replace_one(
        search_p,
        "    boundary_scores: FxHashMap<[u64; 4], f32>,",
        """    boundary_scores: FxHashMap<[u64; 3], f32>,
    bscore_t1: Vec<BSlot>,
    bscore_epoch: u32,
    bscore_t1_len: usize,
    bscore_large: bool,""",
    )
    replace_one(
        search_p,
        "            boundary_scores: Default::default(),",
        """            boundary_scores: Default::default(),
            bscore_t1: Vec::new(),
            bscore_epoch: 1,
            bscore_t1_len: 0,
            bscore_large: false,""",
    )
    replace_one(
        search_p,
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }""",
        """    pub fn reset(&mut self) {
        self.cache.clear();
        if self.bscore_large {
            self.boundary_scores.clear();
            self.bscore_large = false;
        }
        self.bscore_t1_len = 0;
        if self.bscore_epoch == u32::MAX {
            for slot in &mut self.bscore_t1 {
                slot.epoch = 0;
            }
            self.bscore_epoch = 1;
        } else {
            self.bscore_epoch += 1;
        }
    }

    #[inline]
    fn boundary_empty(&self) -> bool {
        self.bscore_t1_len == 0 && !self.bscore_large
    }""",
    )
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
            let key = s.estimate_key24();
            if !self.bscore_large {
                if self.bscore_t1.is_empty() {
                    self.bscore_t1.resize(512, BSlot::default());
                }
                use std::hash::{Hash, Hasher};
                let mut h = rustc_hash::FxHasher::default();
                key.hash(&mut h);
                let base = (h.finish() as usize) & 511;
                let ep = self.bscore_epoch;
                let mut empty = None;
                for off in 0..4 {
                    let idx = (base + off) & 511;
                    let slot = self.bscore_t1[idx];
                    if slot.epoch == ep {
                        if slot.key == key {
                            self.stats.hits += 1;
                            return Ok(slot.val);
                        }
                    } else {
                        empty = Some(idx);
                        break;
                    }
                }
                if let Some(idx) = empty
                    && self.bscore_t1_len < 256
                {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    self.bscore_t1[idx] = BSlot { key, val: v, epoch: ep };
                    self.bscore_t1_len += 1;
                    return Ok(v);
                }
                if self.boundary_scores.capacity() == 0 {
                    self.boundary_scores.reserve(512);
                }
                for slot in &self.bscore_t1 {
                    if slot.epoch == ep {
                        self.boundary_scores.insert(slot.key, slot.val);
                    }
                }
                self.bscore_large = true;
            }
            return match self.boundary_scores.entry(key) {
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
    )
    replace_one(
        search_p,
        "assert!(search.cache.is_empty() && search.boundary_scores.is_empty());",
        "assert!(search.cache.is_empty() && search.boundary_empty());",
    )
    replace_one(
        search_p,
        "let warm = !search.cache.is_empty() || !search.boundary_scores.is_empty();",
        "let warm = !search.cache.is_empty() || !search.boundary_empty();",
    )


def apply_cache_key32_fx(src: Path) -> None:
    add_key_helpers(src)
    search_p = src / "src/search.rs"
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
    replace_one(
        search_p,
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }""",
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.overflow_cache.clear();
        self.boundary_scores.clear();
    }""",
    )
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


def apply_cache_adaptive(src: Path) -> None:
    add_key_helpers(src)
    search_p = src / "src/search.rs"
    replace_one(
        search_p,
        "pub struct Search<'a> {",
        """#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ISlot {
    key: [u64; 4],
    val: f32,
    epoch: u32,
}

pub struct Search<'a> {""",
    )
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
    replace_one(
        search_p,
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }""",
        """    pub fn reset(&mut self) {
        if self.cache_large {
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
        }
        self.boundary_scores.clear();
    }

    #[inline]
    fn interior_empty(&self) -> bool {
        self.cache_t1_len == 0 && !self.cache_large && self.overflow_cache.is_empty()
    }""",
    )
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
    replace_one(
        search_p,
        "assert!(search.cache.is_empty() && search.boundary_scores.is_empty());",
        "assert!(search.interior_empty() && search.boundary_scores.is_empty());",
    )
    replace_one(
        search_p,
        "let warm = !search.cache.is_empty() || !search.boundary_scores.is_empty();",
        "let warm = !search.interior_empty() || !search.boundary_scores.is_empty();",
    )


def main() -> None:
    ab_dir = LAB / "ab/tt"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    base_sha = sha256_file(base_exe)

    builders = [
        ("est_24_1w32k", lambda s: apply_est_variant(s, "est_24_1w32k")),
        ("est_24_2w16k", lambda s: apply_est_variant(s, "est_24_2w16k")),
        ("est_24_2w32k", lambda s: apply_est_variant(s, "est_24_2w32k")),
        ("bscore_adaptive", apply_bscore_adaptive),
        ("cache_key32_fx", apply_cache_key32_fx),
        ("cache_adaptive", apply_cache_adaptive),
    ]
    exes = [("base", base_exe)]
    aexes = [("base", base_audit)]
    for name, fn in builders:
        src = ab_dir / f"src_{name}"
        copy_engine(src, ENGINE)
        fn(src)
        print(f"Testing {name}...", flush=True)
        run_cargo_test(src, build_dir=stage)
        exe = bin_dir / f"{name}{EXT}"
        aexe = bin_dir / f"{name}_audit{EXT}"
        build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
        build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
        assert sha256_file(exe) != base_sha
        exes.append((name, exe))
        aexes.append((name, aexe))

    report = ["# Group B: TT & Compact Keys A/B (INT16, V74)\n"]
    r_zero = run_bench(exes, mode="zero", n=250, rounds=4, threads=1, precision="int", first=9002000)
    r_10k = run_bench(exes, mode="10000nodes", n=8, rounds=4, threads=1, precision="int", first=9002000)
    r_50k = run_bench(exes, mode="50000nodes", n=3, rounds=4, threads=1, precision="int", first=9002000)
    for label, res in [
        ("INT16 zero (1000g, 1t)", r_zero),
        ("INT16 10000nodes (32g, 1t)", r_10k),
        ("INT16 50000nodes (12g, 1t)", r_50k),
    ]:
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    # Top 2 1-Roll winners on 8t 50000nodes (64g)
    ranked = sorted(
        [(r["us_per_decision"], r["name"]) for r in r_50k if r["name"] != "base"]
    )
    top2 = [name for _, name in ranked[:2]]
    top_exes = [("base", base_exe)] + [(n, bin_dir / f"{n}{EXT}") for n in top2]
    r_8t = run_bench(top_exes, mode="50000nodes", n=16, rounds=4, threads=8, precision="int", first=9002000)
    print(f"\n=== INT16 50000nodes top2 (64g, 8t) ===\n" + format_bench_rows(r_8t), flush=True)
    report.append("## INT16 50000nodes top2 (64g, 8t)\n" + format_bench_rows(r_8t) + "\n")

    for label, mode, n, rounds, thr in [
        ("Audit INT16 zero (500g)", "zero", 250, 2, 1),
        ("Audit INT16 50000nodes (8g)", "50000nodes", 4, 2, 4),
    ]:
        res = run_bench(aexes, mode=mode, n=n, rounds=rounds, threads=thr, precision="int", audit=True, first=9000000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_tt.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
