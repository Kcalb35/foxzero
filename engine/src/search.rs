#[path = "one_roll.rs"]
mod one_roll;
use crate::{
    a0::Model,
    solo::{Action, Phase, State},
};
pub use one_roll::{Analysis, Budget};
use rustc_hash::FxHashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Greedy,
    ZeroRoll,
}

#[derive(Default, Debug, PartialEq)]
pub struct Stats {
    pub nodes: usize,
    /// Nonterminal score requests before the cross-roll cache, including repeated leaves.
    pub evaluations: usize,
    pub hits: usize,
    pub depth: usize,
}

#[derive(Debug, PartialEq)]
pub struct Decision {
    pub candidates: Vec<(Action, f32)>,
    pub best: usize,
    pub stats: Stats,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EstSlot {
    key: [u64; 3],
    val: f32,
    _pad: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct EstBucket2([EstSlot; 2]);

/// One model and policy per game. Call reset after every actual throw
/// (including rerolls), state edit or replay jump. Pending rewards alone
/// do not start a new roll cycle.
pub struct Search<'a> {
    model: &'a Model,
    policy: Policy,
    // Compact 32-byte canonical keys for typical states (pending.len <= 6);
    // overflow_cache handles rare longer pending stacks.
    cache: FxHashMap<[u64; 4], f32>,
    overflow_cache: FxHashMap<State, f32>,
    // Settled leaves require no recursion and can use a single entry lookup.
    boundary_scores: FxHashMap<[u64; 3], f32>,
    accumulator: crate::a0::Accumulator,
    // Pure estimates for this immutable model only. Never cache decisions or random samples.
    // 2-way 64-byte cache-line buckets; valid keys set bit 63 of word 2 so zero means empty.
    estimates: Vec<EstBucket2>,
    reuse_estimates: bool,
    estimate_hits: usize,
    simulated: bool,
    deadline: Option<std::time::Instant>,
    stats: Stats,
}

impl<'a> Search<'a> {
    pub fn new(model: &'a Model, policy: Policy) -> Self {
        Self {
            model,
            policy,
            deadline: None,
            cache: FxHashMap::default(),
            overflow_cache: FxHashMap::default(),
            boundary_scores: Default::default(),
            accumulator: Default::default(),
            estimates: Vec::new(),
            reuse_estimates: true,
            estimate_hits: 0,
            simulated: false,
            stats: Stats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.cache.clear();
        if !self.overflow_cache.is_empty() {
            self.overflow_cache.clear();
        }
        self.boundary_scores.clear();
    }

    /// Disable for comparisons. Standalone 0-roll never allocates this table.
    pub fn set_roll_cache(&mut self, enabled: bool) {
        self.reuse_estimates = enabled;
        if !enabled {
            self.estimates = Vec::new();
        }
    }

    fn estimate(&mut self, s: &State) -> Result<f32, &'static str> {
        use std::hash::{Hash, Hasher};
        if self.estimates.is_empty() {
            return Ok(self
                .model
                .cached_score(&crate::a0::encode(s)?, &mut self.accumulator));
        }
        let key = s.estimate_key();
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
        self.estimates[index].0[0] = EstSlot {
            key,
            val: v,
            _pad: 0,
        };
        Ok(v)
    }

    fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        if self.stats.nodes % 32 == 0
            && self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err("deadline");
        }
        self.stats.depth = self.stats.depth.max(depth);
        // Simulated trees are dropped after one throw. Only the score cache
        // spans throws. A boundary never has children, so skipping this TT
        // lookup cannot affect the node budget, traversal, or tie breaking.
        let boundary = s.phase == Phase::Roll && s.pending.is_empty();
        if self.simulated && boundary {
            self.stats.evaluations += 1;
            return self.estimate(&s);
        }
        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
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
        }
        let ikey = if self.policy == Policy::ZeroRoll {
            s.interior_key()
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
        }
        // A pending reward takes precedence even if the next phase is Roll.
        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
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
        };
        if self.policy == Policy::ZeroRoll {
            if let Some(k) = ikey {
                self.cache.insert(k, v);
            } else {
                self.overflow_cache.insert(s, v);
            }
        }
        Ok(v)
    }

    // No candidate vector escapes a simulated throw. Keep the same strict
    // comparison and iteration order as decide, including ties.
    fn best_value(&mut self, s: &State) -> Result<f32, &'static str> {
        self.stats = Stats::default();
        let list = s.action_list();
        if list.is_empty() {
            return Err("expected a decision state");
        }
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                high = v;
            }
        }
        Ok(high)
    }

    /// Evaluate all choices in engine order, keeping the first on ties.
    /// Statistics count only work done by this call.
    pub fn decide(&mut self, s: &State) -> Result<Decision, &'static str> {
        self.stats = Stats::default();
        let list = s.action_list();
        if list.is_empty() {
            return Err("expected a decision state");
        }
        let mut candidates = Vec::with_capacity(list.len());
        let mut best = 0;
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }
        Ok(Decision {
            candidates,
            best,
            stats: std::mem::take(&mut self.stats),
        })
    }
}

/// One-shot reference path with a fresh table for every decision.
pub fn decide(s: &State, model: &Model, policy: Policy) -> Result<Decision, &'static str> {
    Search::new(model, policy).decide(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, Event,
        solo::{Solo, random_game},
    };

    // Reference path uses checked transitions, without a transposition table.
    fn exhaustive(s: &State, net: &Model) -> f32 {
        if let Some(z) = Solo.final_score(s) {
            return z as f32;
        }
        let actions = s.actions();
        if actions.is_empty() {
            assert_eq!(s.phase, Phase::Roll);
            assert!(s.pending.is_empty());
            return net.afterstate(s).unwrap();
        }
        actions
            .into_iter()
            .map(|a| exhaustive(&Solo.advance(s, &Event::Action(a)).unwrap(), net))
            .fold(f32::NEG_INFINITY, f32::max)
    }

    #[test]
    fn est_bucket_layout_and_interior_key() {
        use crate::solo::Bonus;
        assert_eq!(std::mem::size_of::<EstBucket2>(), 64);
        assert_eq!(std::mem::align_of::<EstBucket2>(), 64);

        let mut s = Solo.initial();
        let k0 = s.interior_key().unwrap();
        assert_ne!(k0[3], 0);
        // Pending bonus order and length must stay distinct.
        let mut a = s;
        a.pending.push(Bonus::Yx);
        a.pending.push(Bonus::Bx);
        let mut b = s;
        b.pending.push(Bonus::Bx);
        b.pending.push(Bonus::Yx);
        assert_ne!(a.interior_key().unwrap(), b.interior_key().unwrap());
        assert_ne!(a.interior_key().unwrap(), k0);
        // Full 6-item stack still packs; 7th item falls back to None (overflow_cache).
        for _ in 0..6 {
            s.pending.push(Bonus::Any);
        }
        assert!(s.interior_key().is_some());
        s.pending.push(Bonus::Any);
        assert!(s.interior_key().is_none());
        // Reachable game states all fit and boundary keys stay non-zero.
        for seed in 0..24 {
            for step in random_game(seed).steps {
                let st = step.after;
                let k = st.interior_key().unwrap();
                assert_ne!(k[3], 0);
                if st.pending.is_empty() && st.phase == Phase::Roll {
                    assert_ne!(st.estimate_key()[2], 0);
                }
            }
        }
    }

    #[test]
    fn boundary_key_tracks_visible_dice_and_full_board() {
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
                    s.estimate_key() == other.estimate_key(),
                    crate::a0::encode(&s).unwrap() == crate::a0::encode(&other).unwrap()
                );
            }
        }
        for _ in 0..11 {
            s.orange.push(6);
            s.purple.push(5);
        }
        let mut other = s;
        other.yellow ^= 1 << 15;
        assert_ne!(s.estimate_key(), other.estimate_key());
        other = s;
        other.blue ^= 1 << 10;
        assert_ne!(s.estimate_key(), other.estimate_key());
    }

    #[test]
    fn simulated_max_matches_all_candidates_even_with_score_collisions() {
        let model = Model::from_bytes(include_bytes!("../../models/zero-roll-s101-V74.bin"));
        let mut leaf = Search::new(&model, Policy::ZeroRoll);
        leaf.simulated = true;
        leaf.estimates.resize(1, EstBucket2::default());
        for seed in 0..8 {
            for step in random_game(seed).steps {
                let s = step.after;
                if s.action_list().is_empty() {
                    continue;
                }
                leaf.reset();
                let high = leaf.best_value(&s).unwrap();
                let d = decide(&s, &model, Policy::ZeroRoll).unwrap();
                assert_eq!(high.to_bits(), d.candidates[d.best].1.to_bits());
                assert_eq!(leaf.stats.nodes, d.stats.nodes);
                assert_eq!(leaf.stats.depth, d.stats.depth);
            }
        }
    }

    #[test]
    fn reuses_all_children_until_next_throw() {
        let net = Model::from_bytes(include_bytes!(
            "../../desktop/src-tauri/b3align-s101-V68.bin"
        ));
        let mut search = Search::new(&net, Policy::ZeroRoll);
        let mut continued = 0;
        for step in random_game(42).steps {
            if matches!(step.event, Event::Chance(_)) {
                search.reset();
                assert!(search.cache.is_empty() && search.boundary_scores.is_empty());
            }
            let s = step.after;
            if s.action_list().is_empty() {
                continue;
            }
            let warm = !search.cache.is_empty() || !search.boundary_scores.is_empty();
            let actual = search.decide(&s).unwrap();
            let expected = decide(&s, &net, Policy::ZeroRoll).unwrap();
            assert_eq!(actual.candidates, expected.candidates);
            assert_eq!(actual.best, expected.best);
            if warm {
                continued += 1;
                assert_eq!(actual.stats.hits, actual.candidates.len());
                assert_eq!(actual.stats.nodes, actual.stats.hits);
                assert_eq!(actual.stats.evaluations, 0);
            } else {
                assert_eq!(actual.stats, expected.stats);
            }
        }
        assert!(continued > 0);
    }

    #[test]
    fn zero_roll_matches_checked_tree() {
        let net = Model::from_bytes(include_bytes!(
            "../../desktop/src-tauri/b3align-s101-V68.bin"
        ));
        assert!(decide(&Solo.initial(), &net, Policy::ZeroRoll).is_err());
        let mut pending = false;
        let mut endgame = false;
        for seed in 0..8 {
            for step in random_game(seed).steps {
                let s = step.after;
                if s.actions().is_empty() {
                    continue;
                }
                let last = s.round == 6 && s.passive;
                let reward = s.phase == Phase::Roll && !s.pending.is_empty();
                if !last && !reward && s.phase != Phase::Extras {
                    continue;
                }
                pending |= reward;
                endgame |= last;
                let d = decide(&s, &net, Policy::ZeroRoll).unwrap();
                assert_eq!(d, decide(&s, &net, Policy::ZeroRoll).unwrap());
                if last {
                    assert_eq!(d.stats.evaluations, 0)
                }
                let mut high = f32::NEG_INFINITY;
                let mut best = 0;
                for (i, a) in s.actions().into_iter().enumerate() {
                    let v = exhaustive(&Solo.advance(&s, &Event::Action(a)).unwrap(), &net);
                    assert_eq!(d.candidates[i], (a, v));
                    if v > high {
                        best = i;
                        high = v;
                    }
                }
                assert_eq!(d.best, best);
            }
        }
        assert!(pending && endgame);
    }
}
