from __future__ import annotations

import csv
import shutil
import subprocess as sp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENGINE, EXT, LAB, MODEL, build_variant, copy_engine

HERE = Path(__file__).resolve().parent


def replace_one(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"{path.name}: expected 1 match for:\n{old}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")


DIAG_RS = r'''
use rustc_hash::FxHashMap;
use std::hash::{Hash, Hasher};

#[derive(Default)]
pub struct SimCache {
    pub cap: usize,
    ways: usize,
    slots: Vec<(u64, crate::solo::State, u64)>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub saved_nodes: u64,
    pub saved_evals: u64,
}

impl SimCache {
    pub fn new(cap: usize, ways: usize) -> Self {
        assert!(cap.is_power_of_two() && ways.is_power_of_two() && cap >= ways);
        Self {
            cap,
            ways,
            slots: vec![(0, crate::solo::Solo::initial_const(), 0); cap],
            clock: 0,
            hits: 0,
            misses: 0,
            saved_nodes: 0,
            saved_evals: 0,
        }
    }
    pub fn clear(&mut self) {
        for x in &mut self.slots {
            x.0 = 0;
        }
        self.clock = 0;
    }
    #[inline]
    pub fn probe_and_insert(&mut self, s: &crate::solo::State, nodes: usize, evals: usize) -> bool {
        let mut h = rustc_hash::FxHasher::default();
        s.hash(&mut h);
        let sets = self.cap / self.ways;
        let base = ((h.finish() as usize) & (sets - 1)) * self.ways;
        self.clock += 1;
        for i in 0..self.ways {
            let slot = &mut self.slots[base + i];
            if slot.0 != 0 && slot.1 == *s {
                slot.0 = self.clock;
                self.hits += 1;
                self.saved_nodes += nodes as u64;
                self.saved_evals += evals as u64;
                return true;
            }
        }
        self.misses += 1;
        let mut victim = 0;
        let mut min_t = u64::MAX;
        for i in 0..self.ways {
            if self.slots[base + i].0 < min_t {
                min_t = self.slots[base + i].0;
                victim = i;
            }
        }
        self.slots[base + victim] = (self.clock, *s, 0);
        false
    }
}

#[derive(Default)]
pub struct EstSimCache {
    pub cap: usize,
    ways: usize,
    slots: Vec<(u64, [u64; 4])>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl EstSimCache {
    pub fn new(cap: usize, ways: usize) -> Self {
        assert!(cap.is_power_of_two() && ways.is_power_of_two() && cap >= ways);
        Self {
            cap,
            ways,
            slots: vec![(0, [0; 4]); cap],
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }
    #[inline]
    pub fn access(&mut self, key: &[u64; 4]) {
        let mut h = rustc_hash::FxHasher::default();
        key.hash(&mut h);
        let sets = self.cap / self.ways;
        let base = ((h.finish() as usize) & (sets - 1)) * self.ways;
        self.clock += 1;
        for i in 0..self.ways {
            let slot = &mut self.slots[base + i];
            if slot.0 != 0 && slot.1 == *key {
                slot.0 = self.clock;
                self.hits += 1;
                return;
            }
        }
        self.misses += 1;
        let mut victim = 0;
        let mut min_t = u64::MAX;
        for i in 0..self.ways {
            if self.slots[base + i].0 < min_t {
                min_t = self.slots[base + i].0;
                victim = i;
            }
        }
        self.slots[base + victim] = (self.clock, *key);
    }
}

pub const TREE_BUCKETS: usize = 10; // 1-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129-256, 257-512, 513-2048, >2048
pub const MAP_BUCKETS: usize = 6; // 0, 1-8, 9-32, 33-128, 129-512, >512
pub const CAT_COUNT: usize = 12;
// 0: Pending(1), 1: Pending(2), 2: Pending(>=3),
// 3: ActivePick(0), 4: ActivePick(1), 5: ActivePick(2),
// 6: PassivePick,
// 7: Extras(1), 8: Extras(2), 9: Extras(3), 10: Extras(>=4), 11: Other

pub const CAT_NAMES: [&str; CAT_COUNT] = [
    "Pending(len=1)",
    "Pending(len=2)",
    "Pending(len>=3)",
    "ActivePick(att=0)",
    "ActivePick(att=1)",
    "ActivePick(att=2)",
    "PassivePick",
    "Extras(extras=1)",
    "Extras(extras=2)",
    "Extras(extras=3)",
    "Extras(extras>=4)",
    "Other",
];

pub fn tree_bucket(n: usize) -> usize {
    match n {
        0..=4 => 0,
        5..=8 => 1,
        9..=16 => 2,
        17..=32 => 3,
        33..=64 => 4,
        65..=128 => 5,
        129..=256 => 6,
        257..=512 => 7,
        513..=2048 => 8,
        _ => 9,
    }
}

pub fn map_bucket(n: usize) -> usize {
    match n {
        0 => 0,
        1..=8 => 1,
        9..=32 => 2,
        33..=128 => 3,
        129..=512 => 4,
        _ => 5,
    }
}

pub fn state_cat(s: &crate::solo::State) -> usize {
    let plen = s.pending.len();
    if plen == 1 {
        0
    } else if plen == 2 {
        1
    } else if plen >= 3 {
        2
    } else {
        match s.phase {
            crate::solo::Phase::Pick if !s.passive => match s.attempts {
                0 => 3,
                1 => 4,
                _ => 5,
            },
            crate::solo::Phase::Pick => 6,
            crate::solo::Phase::Extras => match s.extras {
                1 => 7,
                2 => 8,
                3 => 9,
                _ => 10,
            },
            _ => 11,
        }
    }
}

pub struct Diag {
    // 1. Subtree repeat stats (1-Roll)
    pub throws_total: u64,
    pub throws_end: u64,
    pub throws_boundary: u64,
    pub throws_search: u64,
    pub total_1roll_nodes: u64,
    pub total_1roll_evals: u64,
    pub total_leaf_nodes: u64,
    pub total_leaf_evals: u64,
    pub same_sampling_hits: u64,
    pub same_sampling_saved_nodes: u64,
    pub same_sampling_saved_evals: u64,
    pub same_enum_after_sample_hits: u64,
    pub same_enum_after_sample_saved_nodes: u64,
    pub same_enum_after_sample_saved_evals: u64,
    pub same_enum_other_hits: u64,
    pub same_enum_other_saved_nodes: u64,
    pub same_enum_other_saved_evals: u64,
    pub cross_game_hits: u64,
    pub cross_game_saved_nodes: u64,
    pub cross_game_saved_evals: u64,
    pub call_unique_counts: Vec<usize>,
    pub cur_call_solved: FxHashMap<crate::solo::State, (usize, usize, bool)>,
    pub game_solved: FxHashMap<crate::solo::State, (usize, usize)>,
    pub sim_call_1w: Vec<SimCache>,
    pub sim_call_2w: Vec<SimCache>,
    pub sim_game_1w: Vec<SimCache>,
    pub sim_game_2w: Vec<SimCache>,

    // 2. Search tree size & TT stats
    pub call_count: u64,
    pub tree_calls: [u64; TREE_BUCKETS],
    pub tree_nodes: [u64; TREE_BUCKETS],
    pub cache_sizes: Vec<usize>,
    pub bscore_sizes: Vec<usize>,
    pub cache_hist: [u64; MAP_BUCKETS],
    pub bscore_hist: [u64; MAP_BUCKETS],
    pub val_boundary_hit: u64,
    pub val_boundary_miss: u64,
    pub val_terminal: u64,
    pub val_interior_hit: u64,
    pub val_interior_miss: u64,
    pub est_sim_1w: Vec<EstSimCache>,
    pub est_sim_2w: Vec<EstSimCache>,

    // 3. Commutativity & duplicate stats
    pub cat_visits: [u64; CAT_COUNT],
    pub cat_hits: [u64; CAT_COUNT],
    pub cat_boundary_hits: [u64; CAT_COUNT],
    pub cat_interior_hits: [u64; CAT_COUNT],
    pub passive_pick_states: u64,
    pub passive_pick_white_dup_states: u64,
    pub extras2_sub_nodes: u64,
    pub extras2_sub_hits: u64,
    pub extras2_sub_misses: u64,
    pub extras2_sub_d1_nodes: u64,
    pub extras2_sub_d2p_nodes: u64,
    pub extras2_expanded: u64,
    pub extras2_take_pairs: u64,
    pub extras2_commuting_pairs: u64,
    pub extras2_2step_total: u64,
    pub extras2_2step_dup: u64,

    // 4. Compact state & BonusStack
    pub pending_hist: [u64; 5], // 0, 1, 2, 3, 4+
    pub max_pending_len: usize,
    pub max_rerolls: u8,
    pub max_extras: u8,

    // 5. Deterministic endgame (Round 6 Passive)
    pub decisions_total: u64,
    pub decisions_r6p: u64,
    pub nodes_r6p: u64,
    pub r6p_throws_search: u64,
    pub r6p_leaf_nodes: u64,
    pub r6p_extras_nodes: [u64; 4], // 0, 1, 2, 3+
    pub r6p_size_calls: [u64; 3],   // <=16, 17..=128, >128
    pub r6p_size_nodes: [u64; 3],

    // 6. NNUE L1 sparsity & delta
    pub nnue_calls: u64,
    pub nnue_changed_sum: u64,
    pub nnue_changed_hist: [u64; 6], // 0, 1-4, 5-8, 9-16, 17-32, >32
    pub nnue_abs_d1: u64,
    pub nnue_abs_dgt1: u64,
    pub nnue_active_total: u64,
    pub nnue_active_zero: u64,
    pub nnue_pair_total: u64,
    pub nnue_pair_zero: u64,

    // Flags
    pub in_leaf: bool,
    pub track_0roll: bool,
}

impl Diag {
    pub fn new(track_0roll: bool) -> Self {
        let sc_caps = [2048, 4096, 8192, 16384, 32768];
        let est_caps = [8192, 16384, 32768, 65536];
        Self {
            throws_total: 0,
            throws_end: 0,
            throws_boundary: 0,
            throws_search: 0,
            total_1roll_nodes: 0,
            total_1roll_evals: 0,
            total_leaf_nodes: 0,
            total_leaf_evals: 0,
            same_sampling_hits: 0,
            same_sampling_saved_nodes: 0,
            same_sampling_saved_evals: 0,
            same_enum_after_sample_hits: 0,
            same_enum_after_sample_saved_nodes: 0,
            same_enum_after_sample_saved_evals: 0,
            same_enum_other_hits: 0,
            same_enum_other_saved_nodes: 0,
            same_enum_other_saved_evals: 0,
            cross_game_hits: 0,
            cross_game_saved_nodes: 0,
            cross_game_saved_evals: 0,
            call_unique_counts: Vec::new(),
            cur_call_solved: FxHashMap::default(),
            game_solved: FxHashMap::default(),
            sim_call_1w: sc_caps.iter().map(|&c| SimCache::new(c, 1)).collect(),
            sim_call_2w: sc_caps.iter().map(|&c| SimCache::new(c, 2)).collect(),
            sim_game_1w: sc_caps.iter().map(|&c| SimCache::new(c, 1)).collect(),
            sim_game_2w: sc_caps.iter().map(|&c| SimCache::new(c, 2)).collect(),
            call_count: 0,
            tree_calls: [0; TREE_BUCKETS],
            tree_nodes: [0; TREE_BUCKETS],
            cache_sizes: Vec::new(),
            bscore_sizes: Vec::new(),
            cache_hist: [0; MAP_BUCKETS],
            bscore_hist: [0; MAP_BUCKETS],
            val_boundary_hit: 0,
            val_boundary_miss: 0,
            val_terminal: 0,
            val_interior_hit: 0,
            val_interior_miss: 0,
            est_sim_1w: est_caps.iter().map(|&c| EstSimCache::new(c, 1)).collect(),
            est_sim_2w: est_caps.iter().map(|&c| EstSimCache::new(c, 2)).collect(),
            cat_visits: [0; CAT_COUNT],
            cat_hits: [0; CAT_COUNT],
            cat_boundary_hits: [0; CAT_COUNT],
            cat_interior_hits: [0; CAT_COUNT],
            passive_pick_states: 0,
            passive_pick_white_dup_states: 0,
            extras2_sub_nodes: 0,
            extras2_sub_hits: 0,
            extras2_sub_misses: 0,
            extras2_sub_d1_nodes: 0,
            extras2_sub_d2p_nodes: 0,
            extras2_expanded: 0,
            extras2_take_pairs: 0,
            extras2_commuting_pairs: 0,
            extras2_2step_total: 0,
            extras2_2step_dup: 0,
            pending_hist: [0; 5],
            max_pending_len: 0,
            max_rerolls: 0,
            max_extras: 0,
            decisions_total: 0,
            decisions_r6p: 0,
            nodes_r6p: 0,
            r6p_throws_search: 0,
            r6p_leaf_nodes: 0,
            r6p_extras_nodes: [0; 4],
            r6p_size_calls: [0; 3],
            r6p_size_nodes: [0; 3],
            nnue_calls: 0,
            nnue_changed_sum: 0,
            nnue_changed_hist: [0; 6],
            nnue_abs_d1: 0,
            nnue_abs_dgt1: 0,
            nnue_active_total: 0,
            nnue_active_zero: 0,
            nnue_pair_total: 0,
            nnue_pair_zero: 0,
            in_leaf: false,
            track_0roll,
        }
    }

    pub fn new_game(&mut self) {
        self.game_solved.clear();
        for c in &mut self.sim_game_1w {
            c.clear();
        }
        for c in &mut self.sim_game_2w {
            c.clear();
        }
    }

    pub fn begin_one_roll(&mut self) {
        self.cur_call_solved.clear();
        for c in &mut self.sim_call_1w {
            c.clear();
        }
        for c in &mut self.sim_call_2w {
            c.clear();
        }
    }

    pub fn end_one_roll(&mut self, total_nodes: usize, total_evals: usize) {
        self.total_1roll_nodes += total_nodes as u64;
        self.total_1roll_evals += total_evals as u64;
        self.call_unique_counts.push(self.cur_call_solved.len());
    }

    pub fn record_throw_search(
        &mut self,
        child: &crate::solo::State,
        nodes: usize,
        evals: usize,
        enumerate: bool,
    ) {
        self.throws_total += 1;
        self.throws_search += 1;
        self.total_leaf_nodes += nodes as u64;
        self.total_leaf_evals += evals as u64;
        if child.round == 6 && child.passive {
            self.r6p_throws_search += 1;
            self.r6p_leaf_nodes += nodes as u64;
        }
        if let Some(&(_, _, first_enum)) = self.cur_call_solved.get(child) {
            if !enumerate {
                self.same_sampling_hits += 1;
                self.same_sampling_saved_nodes += nodes as u64;
                self.same_sampling_saved_evals += evals as u64;
            } else if !first_enum {
                self.same_enum_after_sample_hits += 1;
                self.same_enum_after_sample_saved_nodes += nodes as u64;
                self.same_enum_after_sample_saved_evals += evals as u64;
            } else {
                self.same_enum_other_hits += 1;
                self.same_enum_other_saved_nodes += nodes as u64;
                self.same_enum_other_saved_evals += evals as u64;
            }
        } else {
            self.cur_call_solved.insert(*child, (nodes, evals, enumerate));
            if self.game_solved.contains_key(child) {
                self.cross_game_hits += 1;
                self.cross_game_saved_nodes += nodes as u64;
                self.cross_game_saved_evals += evals as u64;
            } else {
                self.game_solved.insert(*child, (nodes, evals));
            }
        }
        for c in &mut self.sim_call_1w {
            c.probe_and_insert(child, nodes, evals);
        }
        for c in &mut self.sim_call_2w {
            c.probe_and_insert(child, nodes, evals);
        }
        for c in &mut self.sim_game_1w {
            c.probe_and_insert(child, nodes, evals);
        }
        for c in &mut self.sim_game_2w {
            c.probe_and_insert(child, nodes, evals);
        }
    }

    pub fn record_tree(&mut self, nodes: usize) {
        self.call_count += 1;
        let b = tree_bucket(nodes);
        self.tree_calls[b] += 1;
        self.tree_nodes[b] += nodes as u64;
    }

    pub fn record_map_sizes(&mut self, cache_len: usize, bscore_len: usize) {
        self.cache_sizes.push(cache_len);
        self.bscore_sizes.push(bscore_len);
        self.cache_hist[map_bucket(cache_len)] += 1;
        self.bscore_hist[map_bucket(bscore_len)] += 1;
    }

    pub fn record_state_bounds(&mut self, s: &crate::solo::State) {
        let pl = s.pending.len();
        self.pending_hist[pl.min(4)] += 1;
        self.max_pending_len = self.max_pending_len.max(pl);
        self.max_rerolls = self.max_rerolls.max(s.rerolls);
        self.max_extras = self.max_extras.max(s.extras);
    }

    pub fn record_est_access(&mut self, key: &[u64; 4]) {
        for c in &mut self.est_sim_1w {
            c.access(key);
        }
        for c in &mut self.est_sim_2w {
            c.access(key);
        }
    }

    pub fn inspect_passive_pick(&mut self, s: &crate::solo::State) {
        if s.pending.is_empty() && s.phase == crate::solo::Phase::Pick && s.passive {
            self.passive_pick_states += 1;
            let list = s.action_list();
            let slice = list.as_slice();
            let mut has_dup = false;
            for i in 0..slice.len() {
                if let crate::solo::Action::Take(d1, m1) = slice[i] {
                    for j in (i + 1)..slice.len() {
                        if let crate::solo::Action::Take(d2, m2) = slice[j] {
                            if d1 != d2 && m1 == m2 {
                                has_dup = true;
                                break;
                            }
                        }
                    }
                    if has_dup {
                        break;
                    }
                }
            }
            if has_dup {
                self.passive_pick_white_dup_states += 1;
            }
        }
    }

    pub fn inspect_extras2_expansion(&mut self, s: &crate::solo::State, list: &[crate::solo::Action]) {
        self.extras2_expanded += 1;
        let takes: Vec<crate::solo::Action> = list
            .iter()
            .copied()
            .filter(|a| matches!(a, crate::solo::Action::Take(..)))
            .collect();
        let mut seen_s2 = std::collections::HashSet::new();
        for i in 0..takes.len() {
            let a1 = takes[i];
            let mut s1 = *s;
            s1.apply_legal_action_fast(a1);
            if s1.phase == crate::solo::Phase::Extras && s1.pending.is_empty() {
                for &a2 in s1.action_list().as_slice() {
                    if matches!(a2, crate::solo::Action::Take(..)) {
                        let mut s12 = s1;
                        s12.apply_legal_action_fast(a2);
                        self.extras2_2step_total += 1;
                        let key = (
                            s12.yellow, s12.blue, s12.green, s12.used, s12.extras,
                            s12.rerolls, s12.phase as u8, s12.orange, s12.purple, s12.pending,
                        );
                        if !seen_s2.insert(key) {
                            self.extras2_2step_dup += 1;
                        }
                    }
                }
            }
            for j in (i + 1)..takes.len() {
                let a2 = takes[j];
                self.extras2_take_pairs += 1;
                if s1.is_legal(a2) {
                    let mut s2 = *s;
                    s2.apply_legal_action_fast(a2);
                    if s2.is_legal(a1) {
                        let mut s12 = s1;
                        s12.apply_legal_action_fast(a2);
                        let mut s21 = s2;
                        s21.apply_legal_action_fast(a1);
                        if s12 == s21 {
                            self.extras2_commuting_pairs += 1;
                        }
                    }
                }
            }
        }
    }

    pub fn record_nnue(&mut self, changed: usize, abs_d1: u64, abs_dgt1: u64, zero_n: u64, zero_p: u64) {
        self.nnue_calls += 1;
        self.nnue_changed_sum += changed as u64;
        let b = match changed {
            0 => 0,
            1..=4 => 1,
            5..=8 => 2,
            9..=16 => 3,
            17..=32 => 4,
            _ => 5,
        };
        self.nnue_changed_hist[b] += 1;
        self.nnue_abs_d1 += abs_d1;
        self.nnue_abs_dgt1 += abs_dgt1;
        self.nnue_active_total += 128;
        self.nnue_active_zero += zero_n;
        self.nnue_pair_total += 64;
        self.nnue_pair_zero += zero_p;
    }
}

thread_local! {
    pub static DIAG: std::cell::RefCell<Diag> = std::cell::RefCell::new(Diag::new(true));
}

pub fn with_diag<R>(f: impl FnOnce(&mut Diag) -> R) -> R {
    DIAG.with(|d| f(&mut d.borrow_mut()))
}
'''

DIAG_EXAMPLE_RS = r'''
mod common;
use foxzero::{
    Engine,
    a0::Model,
    rng::{FastRng, GameStreams},
    search::{Budget, Policy, Search, diag::{CAT_COUNT, CAT_NAMES, MAP_BUCKETS, TREE_BUCKETS, with_diag}},
    solo::{Phase, Solo},
};

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 }
}

fn percentile(v: &mut [usize], num: usize, den: usize) -> usize {
    if v.is_empty() { return 0; }
    v.sort_unstable();
    let idx = ((v.len() - 1) * num) / den;
    v[idx]
}

fn run_mode(model: &Model, mode: &str, first: usize, n: usize, budget: Option<Budget>, search_base: usize) {
    let track_0roll = budget.is_none();
    with_diag(|d| *d = foxzero::search::diag::Diag::new(track_0roll));
    let mut score_sum = 0i64;
    let mut total_decisions = 0u64;
    let mut total_nodes = 0u64;
    for j in 0..n {
        with_diag(|d| d.new_game());
        let seed = (first + j) as u64;
        let mut rng = FastRng::seed_from_u64((search_base + j) as u64);
        let env = GameStreams::new(seed).env.next_u64();
        let mut counts = [[0; 2]; 7];
        let mut s = Solo.initial();
        let mut tree = Search::new(model, Policy::ZeroRoll);
        let mut max_cache_in_throw = 0usize;
        let mut max_bscore_in_throw = 0usize;
        let mut has_throw = false;
        for _ in 0..foxzero::sim::MAX_STEPS {
            if s.phase == Phase::End { break; }
            if s.phase == Phase::Roll && s.pending.is_empty() {
                if track_0roll && has_throw {
                    with_diag(|d| d.record_map_sizes(max_cache_in_throw, max_bscore_in_throw));
                }
                let i = &mut counts[s.round as usize][s.passive as usize];
                let t = common::roll(&s, env, *i);
                *i += 1;
                s.apply_valid_roll_fast(&t);
                tree.reset();
                max_cache_in_throw = 0;
                max_bscore_in_throw = 0;
                has_throw = true;
                continue;
            }
            total_decisions += 1;
            let is_r6p = s.round == 6 && s.passive;
            let extras_idx = (s.extras as usize).min(3);
            let d = if let Some(b) = budget.filter(|_| s.action_list().len() > 1) {
                let a = tree.one_roll(&s, b, rng.next_u64()).unwrap();
                a.decision
            } else {
                let d = tree.decide(&s).unwrap();
                if track_0roll {
                    let (cl, bl) = tree.map_lens();
                    max_cache_in_throw = max_cache_in_throw.max(cl);
                    max_bscore_in_throw = max_bscore_in_throw.max(bl);
                    with_diag(|dd| dd.record_tree(d.stats.nodes));
                }
                d
            };
            total_nodes += d.stats.nodes as u64;
            with_diag(|dd| {
                dd.decisions_total += 1;
                if is_r6p {
                    dd.decisions_r6p += 1;
                    dd.nodes_r6p += d.stats.nodes as u64;
                    dd.r6p_extras_nodes[extras_idx] += d.stats.nodes as u64;
                    let sb = if d.stats.nodes <= 16 { 0 } else if d.stats.nodes <= 128 { 1 } else { 2 };
                    dd.r6p_size_calls[sb] += 1;
                    dd.r6p_size_nodes[sb] += d.stats.nodes as u64;
                }
            });
            s.apply_legal_action_fast(d.candidates[d.best].0);
        }
        if track_0roll && has_throw {
            with_diag(|d| d.record_map_sizes(max_cache_in_throw, max_bscore_in_throw));
        }
        score_sum += Solo.final_score(&s).unwrap() as i64;
    }

    println!("==================================================================");
    println!("MODE={mode} games={n} first={first} mean_score={:.4} decisions={total_decisions} nodes={total_nodes} avg_nodes={:.2}",
        score_sum as f64 / n as f64, total_nodes as f64 / total_decisions as f64);
    println!("==================================================================");

    with_diag(|d| {
        if !track_0roll {
            println!("\n[1] 1-Roll Full 0-Roll Subtree Repeat Rate (Item VII)");
            let same_hits = d.same_sampling_hits + d.same_enum_after_sample_hits + d.same_enum_other_hits;
            let same_nodes = d.same_sampling_saved_nodes + d.same_enum_after_sample_saved_nodes + d.same_enum_other_saved_nodes;
            let same_evals = d.same_sampling_saved_evals + d.same_enum_after_sample_saved_evals + d.same_enum_other_saved_evals;
            let all_hits = same_hits + d.cross_game_hits;
            let all_nodes = same_nodes + d.cross_game_saved_nodes;
            let all_evals = same_evals + d.cross_game_saved_evals;
            println!("  throws_total={} end={} boundary={} search={}",
                d.throws_total, d.throws_end, d.throws_boundary, d.throws_search);
            println!("  total_1roll_nodes={} total_leaf_nodes={} total_1roll_evals={} total_leaf_evals={}",
                d.total_1roll_nodes, d.total_leaf_nodes, d.total_1roll_evals, d.total_leaf_evals);
            println!("  SAME one_roll(): hits={} ({:.2}% of search throws) saved_nodes={} ({:.2}% of 1roll, {:.2}% of leaf) saved_evals={} ({:.2}% of 1roll, {:.2}% of leaf)",
                same_hits, pct(same_hits, d.throws_search),
                same_nodes, pct(same_nodes, d.total_1roll_nodes), pct(same_nodes, d.total_leaf_nodes),
                same_evals, pct(same_evals, d.total_1roll_evals), pct(same_evals, d.total_leaf_evals));
            println!("    - sampling_repeat:   hits={} ({:.2}%) saved_nodes={} ({:.2}% of 1roll) saved_evals={}",
                d.same_sampling_hits, pct(d.same_sampling_hits, d.throws_search),
                d.same_sampling_saved_nodes, pct(d.same_sampling_saved_nodes, d.total_1roll_nodes), d.same_sampling_saved_evals);
            println!("    - enum_after_sample: hits={} ({:.2}%) saved_nodes={} ({:.2}% of 1roll) saved_evals={}",
                d.same_enum_after_sample_hits, pct(d.same_enum_after_sample_hits, d.throws_search),
                d.same_enum_after_sample_saved_nodes, pct(d.same_enum_after_sample_saved_nodes, d.total_1roll_nodes), d.same_enum_after_sample_saved_evals);
            println!("    - enum_other:        hits={} ({:.2}%) saved_nodes={} ({:.2}% of 1roll) saved_evals={}",
                d.same_enum_other_hits, pct(d.same_enum_other_hits, d.throws_search),
                d.same_enum_other_saved_nodes, pct(d.same_enum_other_saved_nodes, d.total_1roll_nodes), d.same_enum_other_saved_evals);
            println!("  CROSS-CALL (same game, additional): hits={} ({:.2}% of search throws) saved_nodes={} ({:.2}% of 1roll) saved_evals={} ({:.2}% of 1roll)",
                d.cross_game_hits, pct(d.cross_game_hits, d.throws_search),
                d.cross_game_saved_nodes, pct(d.cross_game_saved_nodes, d.total_1roll_nodes),
                d.cross_game_saved_evals, pct(d.cross_game_saved_evals, d.total_1roll_evals));
            println!("  TOTAL (same+cross): hits={} ({:.2}% of search throws) saved_nodes={} ({:.2}% of 1roll, {:.2}% of leaf) saved_evals={} ({:.2}% of 1roll)",
                all_hits, pct(all_hits, d.throws_search),
                all_nodes, pct(all_nodes, d.total_1roll_nodes), pct(all_nodes, d.total_leaf_nodes),
                all_evals, pct(all_evals, d.total_1roll_evals));
            let mut u = d.call_unique_counts.clone();
            let avg_u = u.iter().sum::<usize>() as f64 / u.len().max(1) as f64;
            println!("  unique children per one_roll(): calls={} avg={:.1} P50={} P95={} P99={} max={}",
                u.len(), avg_u,
                percentile(&mut u, 50, 100), percentile(&mut u, 95, 100),
                percentile(&mut u, 99, 100), u.last().copied().unwrap_or(0));
            println!("  Simulated fixed-size subtree caches (throw_hit%, node_saved% of 1roll, eval_saved% of 1roll):");
            for (label, list) in [
                ("per-call 1-way", &d.sim_call_1w),
                ("per-call 2-way", &d.sim_call_2w),
                ("per-game 1-way", &d.sim_game_1w),
                ("per-game 2-way", &d.sim_game_2w),
            ] {
                for c in list {
                    println!("    {label} cap={:5}: throw={:5.2}% node={:5.2}% eval={:5.2}%",
                        c.cap, pct(c.hits, c.hits + c.misses),
                        pct(c.saved_nodes, d.total_1roll_nodes),
                        pct(c.saved_evals, d.total_1roll_evals));
                }
            }
        }

        println!("\n[2] Search Tree Size & TT Statistics (Item II)");
        let tlabels = ["1..=4", "5..=8", "9..=16", "17..=32", "33..=64", "65..=128", "129..=256", "257..=512", "513..=2048", ">2048"];
        let t_nodes_sum: u64 = d.tree_nodes.iter().sum();
        println!("  Tree node histogram (calls={}, nodes={}):", d.call_count, t_nodes_sum);
        for i in 0..TREE_BUCKETS {
            println!("    {:>10}: calls={:8} ({:5.2}%)  nodes={:10} ({:5.2}%)",
                tlabels[i], d.tree_calls[i], pct(d.tree_calls[i], d.call_count),
                d.tree_nodes[i], pct(d.tree_nodes[i], t_nodes_sum));
        }
        let mlabels = ["0", "1..=8", "9..=32", "33..=128", "129..=512", ">512"];
        let mut cs = d.cache_sizes.clone();
        let mut bs = d.bscore_sizes.clone();
        let map_unit = if track_0roll { "per throw" } else { "per best_value" };
        println!("  Interior cache max size ({map_unit}, n={}): P99={} max={}",
            cs.len(), percentile(&mut cs, 99, 100), cs.last().copied().unwrap_or(0));
        for i in 0..MAP_BUCKETS {
            println!("    {:>10}: {:8} ({:5.2}%)", mlabels[i], d.cache_hist[i], pct(d.cache_hist[i], cs.len() as u64));
        }
        println!("  Boundary scores max size ({map_unit}, n={}): P99={} max={}",
            bs.len(), percentile(&mut bs, 99, 100), bs.last().copied().unwrap_or(0));
        for i in 0..MAP_BUCKETS {
            println!("    {:>10}: {:8} ({:5.2}%)", mlabels[i], d.bscore_hist[i], pct(d.bscore_hist[i], bs.len() as u64));
        }
        let vt = d.val_boundary_hit + d.val_boundary_miss + d.val_terminal + d.val_interior_hit + d.val_interior_miss;
        println!("  value() visit breakdown (total={vt}):");
        println!("    boundary_hit={:10} ({:5.2}%)  boundary_miss={:10} ({:5.2}%)",
            d.val_boundary_hit, pct(d.val_boundary_hit, vt), d.val_boundary_miss, pct(d.val_boundary_miss, vt));
        println!("    terminal    ={:10} ({:5.2}%)", d.val_terminal, pct(d.val_terminal, vt));
        println!("    interior_hit={:10} ({:5.2}%)  interior_miss={:10} ({:5.2}%)",
            d.val_interior_hit, pct(d.val_interior_hit, vt), d.val_interior_miss, pct(d.val_interior_miss, vt));
        if !track_0roll {
            println!("  Simulated estimates cross-roll cache hit rates:");
            for (label, list) in [("1-way", &d.est_sim_1w), ("2-way", &d.est_sim_2w)] {
                for c in list {
                    println!("    {label} cap={:5}: hit={:5.2}% ({}/{})",
                        c.cap, pct(c.hits, c.hits + c.misses), c.hits, c.hits + c.misses);
                }
            }
        }

        println!("\n[3] Action Commutativity & Duplicate State Breakdown (Item I)");
        let cv_sum: u64 = d.cat_visits.iter().sum();
        let ch_sum: u64 = d.cat_hits.iter().sum();
        println!("  By parent state category (visits={cv_sum}, hits={ch_sum}):");
        for i in 0..CAT_COUNT {
            if d.cat_visits[i] == 0 { continue; }
            println!("    {:18}: visits={:10} ({:5.2}%)  hits={:9} ({:5.2}% hit rate, {:5.2}% of all hits)  b_hit={} i_hit={}",
                CAT_NAMES[i], d.cat_visits[i], pct(d.cat_visits[i], cv_sum),
                d.cat_hits[i], pct(d.cat_hits[i], d.cat_visits[i]), pct(d.cat_hits[i], ch_sum),
                d.cat_boundary_hits[i], d.cat_interior_hits[i]);
        }
        println!("  PassivePick states visited={} with duplicate Take(c,m)+Take(5,m)={} ({:.2}%)",
            d.passive_pick_states, d.passive_pick_white_dup_states,
            pct(d.passive_pick_white_dup_states, d.passive_pick_states));
        println!("  Extras(>=2) subtrees: nodes={} ({:.2}% of value() visits)  hits={} misses={}  depth==1: {}  depth>=2: {}",
            d.extras2_sub_nodes, pct(d.extras2_sub_nodes, cv_sum),
            d.extras2_sub_hits, d.extras2_sub_misses,
            d.extras2_sub_d1_nodes, d.extras2_sub_d2p_nodes);
        println!("  Extras(>=2) expansion commutation: expanded={} take_pairs={} commuting_pairs={} ({:.2}%)  2step_total={} 2step_dup={} ({:.2}%)",
            d.extras2_expanded, d.extras2_take_pairs, d.extras2_commuting_pairs,
            pct(d.extras2_commuting_pairs, d.extras2_take_pairs),
            d.extras2_2step_total, d.extras2_2step_dup,
            pct(d.extras2_2step_dup, d.extras2_2step_total));

        println!("\n[4] Compact State & BonusStack Stats (Item III)");
        let ps: u64 = d.pending_hist.iter().sum();
        for (i, label) in ["0", "1", "2", "3", "4+"].iter().enumerate() {
            println!("  pending.len={label}: {:10} ({:5.2}%)", d.pending_hist[i], pct(d.pending_hist[i], ps));
        }
        println!("  max_pending_len={} max_rerolls={} max_extras={}",
            d.max_pending_len, d.max_rerolls, d.max_extras);

        println!("\n[5] Deterministic Endgame Share: Round 6 Passive (Item IV)");
        println!("  root R6P decisions={} ({:.2}%)  nodes={} ({:.2}%)",
            d.decisions_r6p, pct(d.decisions_r6p, d.decisions_total),
            d.nodes_r6p, pct(d.nodes_r6p, total_nodes));
        if !track_0roll {
            println!("  throws landing in R6P: {} ({:.2}% of search throws)  leaf_nodes={} ({:.2}% of leaf)",
                d.r6p_throws_search, pct(d.r6p_throws_search, d.throws_search),
                d.r6p_leaf_nodes, pct(d.r6p_leaf_nodes, d.total_leaf_nodes));
        }
        for (i, lbl) in ["extras=0", "extras=1", "extras=2", "extras>=3"].iter().enumerate() {
            println!("    root R6P {lbl}: nodes={} ({:.2}% of R6P)",
                d.r6p_extras_nodes[i], pct(d.r6p_extras_nodes[i], d.nodes_r6p));
        }
        for (i, lbl) in ["<=16", "17..=128", ">128"].iter().enumerate() {
            println!("    root R6P tree {lbl}: calls={} ({:.2}%) nodes={} ({:.2}%)",
                d.r6p_size_calls[i], pct(d.r6p_size_calls[i], d.decisions_r6p),
                d.r6p_size_nodes[i], pct(d.r6p_size_nodes[i], d.nodes_r6p));
        }

        println!("\n[6] NNUE L1 Sparsity & Delta Stats (Item V)");
        println!("  nnue_calls={} avg_changed={:.2}",
            d.nnue_calls, d.nnue_changed_sum as f64 / d.nnue_calls.max(1) as f64);
        let clabels = ["0", "1..=4", "5..=8", "9..=16", "17..=32", ">32"];
        for i in 0..6 {
            println!("    changed {:>7}: {:10} ({:5.2}%)",
                clabels[i], d.nnue_changed_hist[i], pct(d.nnue_changed_hist[i], d.nnue_calls));
        }
        let dt = d.nnue_abs_d1 + d.nnue_abs_dgt1;
        println!("    |d|==1: {} ({:.2}%)  |d|>1: {} ({:.2}%)",
            d.nnue_abs_d1, pct(d.nnue_abs_d1, dt), d.nnue_abs_dgt1, pct(d.nnue_abs_dgt1, dt));
        println!("    active==0: {}/{} ({:.2}%)  pair==(0,0): {}/{} ({:.2}%)",
            d.nnue_active_zero, d.nnue_active_total, pct(d.nnue_active_zero, d.nnue_active_total),
            d.nnue_pair_zero, d.nnue_pair_total, pct(d.nnue_pair_zero, d.nnue_pair_total));
    });
    println!();
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    {
        println!("CPU features: avx2={} fma={} bmi2={} popcnt={} avx512f={} avx512vnni={}",
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("fma"),
            std::is_x86_feature_detected!("bmi2"),
            std::is_x86_feature_detected!("popcnt"),
            std::is_x86_feature_detected!("avx512f"),
            std::is_x86_feature_detected!("avx512vnni"));
        // Also check avxvnni if supported by std in this rustc
        println!("CPU extra: sse4.2={} avx={} f16c={} bmi1={} lzcnt={}",
            std::is_x86_feature_detected!("sse4.2"),
            std::is_x86_feature_detected!("avx"),
            std::is_x86_feature_detected!("f16c"),
            std::is_x86_feature_detected!("bmi1"),
            std::is_x86_feature_detected!("lzcnt"));
    }
    let args: Vec<_> = std::env::args().collect();
    let model = Model::load(&args[1]).into_int16().expect("INT16 unavailable");
    run_mode(&model, "zero", 9006000, 1500, None, 81006000);
    run_mode(&model, "10000nodes", 9006000, 32, Some(Budget::Nodes(10000)), 81006000);
    run_mode(&model, "50000nodes", 9006000, 16, Some(Budget::Nodes(50000)), 81006000);
}
'''


def prepare_diag_src(dst: Path) -> None:
    copy_engine(dst, ENGINE)
    (dst / "src/diag.rs").write_text(DIAG_RS, encoding="utf-8")
    (dst / "examples/diag.rs").write_text(DIAG_EXAMPLE_RS, encoding="utf-8")

    # Add Solo::initial_const() helper in isolated solo.rs
    solo_p = dst / "src/solo.rs"
    replace_one(
        solo_p,
        "impl Solo {\n",
        """impl Solo {
    pub const fn initial_const() -> State {
        State {
            round: 1,
            passive: false,
            phase: Roll,
            attempts: 0,
            dice: [0; 6],
            pool: ALL,
            tray: 0,
            used: 0,
            rerolls: 1,
            extras: 0,
            pending: BonusStack::EMPTY,
            yellow: 0x1248,
            blue: 0,
            green: 0,
            orange: Track::EMPTY,
            purple: Track::EMPTY,
        }
    }
""",
    )

    # Instrument nnue.rs
    nnue_p = dst / "src/nnue.rs"
    replace_one(
        nnue_p,
        """        unsafe {
            for base in (0..160).step_by(32) {
                let u = _mm256_loadu_si256(x.as_ptr().add(base).cast());
                let v = _mm256_loadu_si256(c.x.as_ptr().add(base).cast());
                let mut mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(u, v)) as u32);
                while mask != 0 {
                    let i = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = x[i] as i16 - c.x[i] as i16;
                    let row = &self.w[i];
                    for j in 0..128 {
                        c.a[j] = c.a[j].wrapping_add(row[j].wrapping_mul(d));
                    }
                }
            }""",
        """        unsafe {
            let mut _ch = 0usize;
            let mut _d1 = 0u64;
            let mut _dgt = 0u64;
            for base in (0..160).step_by(32) {
                let u = _mm256_loadu_si256(x.as_ptr().add(base).cast());
                let v = _mm256_loadu_si256(c.x.as_ptr().add(base).cast());
                let mut mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(u, v)) as u32);
                while mask != 0 {
                    let i = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = x[i] as i16 - c.x[i] as i16;
                    _ch += 1;
                    if d.abs() == 1 { _d1 += 1; } else { _dgt += 1; }
                    let row = &self.w[i];
                    for j in 0..128 {
                        c.a[j] = c.a[j].wrapping_add(row[j].wrapping_mul(d));
                    }
                }
            }""",
    )
    replace_one(
        nnue_p,
        """            let mut active = [0i16; 128];
            for j in 0..128 {
                active[j] = c.a[j].wrapping_add(self.bias[j]).max(0);
            }""",
        """            let mut active = [0i16; 128];
            let mut _zn = 0u64;
            let mut _zp = 0u64;
            for j in 0..128 {
                active[j] = c.a[j].wrapping_add(self.bias[j]).max(0);
                if active[j] == 0 { _zn += 1; }
            }
            for j in (0..128).step_by(2) {
                if active[j] == 0 && active[j + 1] == 0 { _zp += 1; }
            }
            crate::search::diag::with_diag(|dd| dd.record_nnue(_ch, _d1, _dgt, _zn, _zp));""",
    )

    # Instrument search.rs
    search_p = dst / "src/search.rs"
    s = search_p.read_text(encoding="utf-8")
    s = '#[path = "diag.rs"]\npub mod diag;\n' + s
    search_p.write_text(s, encoding="utf-8")

    replace_one(
        search_p,
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }""",
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }

    pub fn map_lens(&self) -> (usize, usize) {
        (self.cache.len(), self.boundary_scores.len())
    }""",
    )
    replace_one(
        search_p,
        """        let key = s.estimate_key();
        let mut h = rustc_hash::FxHasher::default();""",
        """        let key = s.estimate_key();
        diag::with_diag(|dd| dd.record_est_access(&key));
        let mut h = rustc_hash::FxHasher::default();""",
    )
    replace_one(
        search_p,
        "fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {",
        "fn value(&mut self, mut s: State, a: Action, depth: usize, parent_cat: usize, in_extras2: bool) -> Result<f32, &'static str> {",
    )
    replace_one(
        search_p,
        """        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;""",
        """        s.apply_legal_action_fast(a);
        diag::with_diag(|dd| {
            dd.record_state_bounds(&s);
            dd.cat_visits[parent_cat] += 1;
            if in_extras2 {
                dd.extras2_sub_nodes += 1;
                if depth == 1 { dd.extras2_sub_d1_nodes += 1; } else { dd.extras2_sub_d2p_nodes += 1; }
            }
        });
        self.stats.nodes += 1;""",
    )
    replace_one(
        search_p,
        """        if self.simulated && boundary {
            self.stats.evaluations += 1;
            return self.estimate(&s);
        }""",
        """        if self.simulated && boundary {
            diag::with_diag(|dd| {
                dd.val_boundary_miss += 1;
                if in_extras2 { dd.extras2_sub_misses += 1; }
            });
            self.stats.evaluations += 1;
            return self.estimate(&s);
        }""",
    )
    replace_one(
        search_p,
        """                std::collections::hash_map::Entry::Occupied(e) => {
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
                }""",
        """                std::collections::hash_map::Entry::Occupied(e) => {
                    diag::with_diag(|dd| {
                        dd.val_boundary_hit += 1;
                        dd.cat_hits[parent_cat] += 1;
                        dd.cat_boundary_hits[parent_cat] += 1;
                        if in_extras2 { dd.extras2_sub_hits += 1; }
                    });
                    self.stats.hits += 1;
                    Ok(*e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    diag::with_diag(|dd| {
                        dd.val_boundary_miss += 1;
                        if in_extras2 { dd.extras2_sub_misses += 1; }
                    });
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    e.insert(v);
                    Ok(v)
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
        """        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            diag::with_diag(|dd| {
                dd.val_interior_hit += 1;
                dd.cat_hits[parent_cat] += 1;
                dd.cat_interior_hits[parent_cat] += 1;
                if in_extras2 { dd.extras2_sub_hits += 1; }
            });
            self.stats.hits += 1;
            return Ok(v);
        }""",
    )
    replace_one(
        search_p,
        """        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
            self.stats.evaluations += usize::from(s.phase != Phase::End);
            if s.phase == Phase::End {
                self.model.afterstate(&s)?
            } else {
                self.estimate(&s)?
            }
        } else {
            let list = s.action_list();
            if list.is_empty() {
                return Err("unresolved deterministic state");
            }
            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                best = best.max(self.value(s, next, depth + 1)?);
            }
            best
        };""",
        """        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
            diag::with_diag(|dd| {
                if s.phase == Phase::End {
                    dd.val_terminal += 1;
                } else {
                    dd.val_boundary_miss += 1;
                }
                if in_extras2 { dd.extras2_sub_misses += 1; }
            });
            self.stats.evaluations += usize::from(s.phase != Phase::End);
            if s.phase == Phase::End {
                self.model.afterstate(&s)?
            } else {
                self.estimate(&s)?
            }
        } else {
            diag::with_diag(|dd| {
                dd.val_interior_miss += 1;
                if in_extras2 { dd.extras2_sub_misses += 1; }
            });
            let list = s.action_list();
            if list.is_empty() {
                return Err("unresolved deterministic state");
            }
            let my_cat = diag::state_cat(&s);
            let is_ex2 = s.pending.is_empty() && s.phase == Phase::Extras && s.extras >= 2;
            diag::with_diag(|dd| {
                dd.inspect_passive_pick(&s);
                if is_ex2 {
                    dd.inspect_extras2_expansion(&s, list.as_slice());
                }
            });
            let next_ex2 = in_extras2 || is_ex2;
            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                best = best.max(self.value(s, next, depth + 1, my_cat, next_ex2)?);
            }
            best
        };""",
    )
    replace_one(
        search_p,
        """        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                high = v;
            }
        }""",
        """        let root_cat = diag::state_cat(s);
        let root_ex2 = s.pending.is_empty() && s.phase == Phase::Extras && s.extras >= 2;
        diag::with_diag(|dd| {
            dd.inspect_passive_pick(s);
            if root_ex2 {
                dd.inspect_extras2_expansion(s, list.as_slice());
            }
        });
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1, root_cat, root_ex2)?;
            if v > high {
                high = v;
            }
        }""",
    )
    replace_one(
        search_p,
        """        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
        """        let root_cat = diag::state_cat(s);
        let root_ex2 = s.pending.is_empty() && s.phase == Phase::Extras && s.extras >= 2;
        diag::with_diag(|dd| {
            dd.inspect_passive_pick(s);
            if root_ex2 {
                dd.inspect_extras2_expansion(s, list.as_slice());
            }
        });
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1, root_cat, root_ex2)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
    )

    # Instrument one_roll.rs
    one_p = dst / "src/one_roll.rs"
    replace_one(
        one_p,
        """                    if child.phase == Phase::End
                        || (child.phase == Phase::Roll && child.pending.is_empty())
                    {
                        self.throws += 1;
                        self.stats.evaluations += usize::from(child.phase != Phase::End);
                        m.sum += if child.phase == Phase::End {
                            self.leaf.model.afterstate(&child)?
                        } else {
                            self.leaf.estimate(&child)?
                        } as f64;
                        m.count += 1;
                        continue;
                    }
                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;""",
        """                    if child.phase == Phase::End
                        || (child.phase == Phase::Roll && child.pending.is_empty())
                    {
                        diag::with_diag(|dd| {
                            dd.throws_total += 1;
                            if child.phase == Phase::End {
                                dd.throws_end += 1;
                            } else {
                                dd.throws_boundary += 1;
                            }
                        });
                        self.throws += 1;
                        self.stats.evaluations += usize::from(child.phase != Phase::End);
                        m.sum += if child.phase == Phase::End {
                            self.leaf.model.afterstate(&child)?
                        } else {
                            self.leaf.estimate(&child)?
                        } as f64;
                        m.count += 1;
                        continue;
                    }
                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);
                    self.throws += 1;
                    let st = &self.leaf.stats;
                    let (cl, bl) = self.leaf.map_lens();
                    diag::with_diag(|dd| {
                        dd.record_throw_search(&child, st.nodes, st.evaluations, enumerate);
                        dd.record_tree(st.nodes);
                        dd.record_map_sizes(cl, bl);
                    });""",
    )
    replace_one(
        one_p,
        "        let mut decision = self.decide(s)?;",
        """        diag::with_diag(|dd| dd.begin_one_roll());
        let mut decision = self.decide(s)?;""",
    )
    replace_one(
        one_p,
        "        let throws = b.throws;",
        """        diag::with_diag(|dd| dd.end_one_roll(b.stats.nodes, b.stats.evaluations));
        let throws = b.throws;""",
    )


def main() -> None:
    diag_src = LAB / "diag_src"
    prepare_diag_src(diag_src)
    diag_exe = LAB / "bin" / f"diag{EXT}"
    print("Building diagnostics binary...", flush=True)
    build_variant(diag_src, diag_exe, example="diag", audit=False)

    print("Running diagnostics (0-Roll 1500g, 1-Roll 10k 32g, 1-Roll 50k 16g)...", flush=True)
    r = sp.run([str(diag_exe), str(MODEL)], text=True, capture_output=True, check=True)
    (LAB / "diag_report.txt").write_text(r.stdout, encoding="utf-8")
    print(r.stdout, flush=True)

    # Verify mean_score matches base.exe on those exact seeds!
    base_exe = LAB / "bin" / f"base{EXT}"
    for mode, n in (("zero", 1500), ("10000nodes", 32), ("50000nodes", 16)):
        rb = sp.run(
            [str(base_exe), str(MODEL), "9006000", str(n), "4", mode, "81006000", "--int16"],
            text=True,
            capture_output=True,
            check=True,
        )
        data = list(csv.DictReader(rb.stdout.splitlines()))
        mean = sum(int(x["score"]) for x in data) / len(data)
        dec = sum(int(x["decisions"]) for x in data)
        nodes = sum(int(x["nodes"]) for x in data)
        check_line = f"MODE={mode} games={n} first=9006000 mean_score={mean:.4f} decisions={dec} nodes={nodes}"
        assert check_line in r.stdout, f"Mismatch vs base.exe!\nExpected: {check_line}"
        print(f"VERIFIED vs base.exe: {check_line}", flush=True)


if __name__ == "__main__":
    main()
