//! Compare distinct chance boundaries, not individual orders of collecting
//! the same bonuses. Reuse the comparison through the visible action chain.
use super::{Decision, Net, Tree, Value, boundary};
use crate::{
    rng::FastRng,
    solo::{Phase, State, Throw},
};
use rustc_hash::FxHashMap;

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub width: usize,
    pub samples: usize,
    pub depth: usize,
    pub nodes: u64,
    pub prior: f32,
    /// Number of stratified final passive throws per shortlisted board.
    pub endgame: usize,
}
impl Budget {
    pub const QUICK: Self = Self {
        width: 6,
        samples: 72,
        depth: 1,
        nodes: 32000,
        prior: 4.,
        endgame: 0,
    };
}

struct Draw {
    faces: [u8; 6],
    order: [u8; 6],
    later: u64,
}
fn draws(n: usize, seed: u64) -> Vec<Draw> {
    let mut rng = FastRng::seed_from_u64(seed);
    let mut per_color = [[1, 2, 3, 4, 5, 6]; 6];
    (0..n)
        .map(|i| {
            if i % 6 == 0 {
                for row in &mut per_color {
                    rng.shuffle_6(row);
                }
            }
            let mut order = [0, 1, 2, 3, 4, 5];
            rng.shuffle_6(&mut order);
            Draw {
                faces: per_color.map(|row| row[i % 6]),
                order,
                later: rng.next_u64(),
            }
        })
        .collect()
}

impl Draw {
    fn roll(&self, s: &State, i: usize, exact: bool, perm: &[[u8; 6]; 6]) -> Throw {
        let mut code = i;
        let mut faces = [0; 6];
        for (d, f) in faces.iter_mut().enumerate() {
            if s.pool & (1 << d) == 0 {
                continue;
            }
            *f = if exact {
                // A triangular permutation of base-six digits. Each block
                // of six is balanced and each full Cartesian tuple occurs once.
                let k = if code == i { i % 6 } else { (code + i % 6) % 6 };
                code /= 6;
                perm[d][k]
            } else {
                self.faces[d]
            };
        }
        Throw {
            faces,
            proximity: s.passive.then_some(self.order),
        }
    }
}

struct Arm {
    s: State,
    base: Value,
    score: f64,
    win: f64,
    count: usize,
    exact: bool,
    stopping: Vec<Value>,
}

// At the very last active pick there is no value in saving a reroll
// after accepting a face. V[k] = E[max(accept, V[k-1])]. The comparison
// uses the same constant continuation value for every observed outcome.
fn stopping_value(accept: &[Value], rerolls: u8, premium: f32) -> Value {
    let mut continuation = Value::default();
    for r in 0..=rerolls {
        let mut score = 0.;
        let mut win = 0.;
        for &v in accept {
            let y = if r > 0 && continuation.utility(premium) > v.utility(premium) {
                continuation
            } else {
                v
            };
            score += y.score as f64;
            win += y.win as f64;
        }
        continuation = Value {
            score: (score / accept.len() as f64) as f32,
            win: (win / accept.len() as f64) as f32,
        };
    }
    continuation
}

struct Last<'a> {
    active: Tree<'a>,
    passive: Tree<'a>,
    estimates: FxHashMap<[u64; 3], Value>,
    dice: Vec<Throw>,
    cap: u64,
}
impl<'a> Last<'a> {
    fn new(net: &'a Net, premium: f32, n: usize, seed: u64, cap: u64) -> Self {
        let mut active = Tree::new(net, premium);
        active.collect = true;
        let dice = draws(n, seed)
            .into_iter()
            .map(|d| Throw {
                faces: d.faces,
                proximity: Some(d.order),
            })
            .collect();
        Self {
            active,
            passive: Tree::new(net, premium),
            estimates: Default::default(),
            dice,
            cap,
        }
    }
    fn accept(&mut self, mut s: State, roll: Throw) -> Option<Value> {
        debug_assert!(s.round == 6 && !s.passive && s.attempts == 2);
        // Removing the option to reroll is exactly the accept branch, even
        // if the current throw has no valid take (forced Finish).
        s.rerolls = 0;
        s.apply_valid_roll_fast(&roll);
        self.active.reset();
        self.active.value(&s);
        let premium = self.active.premium;
        let cmp = |a: &(State, Value), b: &(State, Value)| {
            b.1.utility(premium).total_cmp(&a.1.utility(premium))
        };
        let plans = &mut self.active.frontier;
        if plans.len() > 3 {
            plans.select_nth_unstable_by(3, cmp);
            plans.truncate(3);
        }
        let mut best = None;
        let mut high = f32::NEG_INFINITY;
        for &(mut after, _) in plans.iter() {
            debug_assert!(boundary(&after) && after.passive && after.round == 6);
            after.rerolls = 0;
            let key = after.estimate_key();
            let v = if let Some(&v) = self.estimates.get(&key) {
                v
            } else {
                let mut score = 0.;
                let mut win = 0.;
                for t in &self.dice {
                    let mut child = after;
                    child.apply_valid_roll_fast(t);
                    let y = self.passive.value(&child);
                    score += y.score;
                    win += y.win;
                    if self.passive.nodes >= self.cap {
                        return None;
                    }
                }
                let n = self.dice.len() as f32;
                let v = Value {
                    score: score / n,
                    win: win / n,
                };
                self.estimates.insert(key, v);
                v
            };
            if v.utility(premium) > high {
                best = Some(v);
                high = v.utility(premium);
            }
        }
        best
    }
}
impl Arm {
    fn estimate(&self, prior: f32) -> Value {
        let prior = if self.exact { 0. } else { prior as f64 };
        let n = self.count as f64 + prior;
        Value {
            score: ((self.score + self.base.score as f64 * prior) / n) as f32,
            win: ((self.win + self.base.win as f64 * prior) / n) as f32,
        }
    }
}

pub struct Planner<'a> {
    pub base: Tree<'a>,
    pub sim: Tree<'a>,
    budget: Budget,
    refined: FxHashMap<[u64; 3], Value>,
    choices: FxHashMap<[u64; 4], Option<Value>>,
    pub draws: u64,
    pub batches: u64,
    pub stops: u64,
}

impl<'a> Planner<'a> {
    pub fn new(net: &'a Net, premium: f32, budget: Budget) -> Self {
        assert!(budget.depth > 0 && budget.width > 0 && budget.samples > 0 && budget.prior >= 0.);
        let mut base = Tree::new(net, premium);
        base.collect = true;
        Self {
            base,
            sim: Tree::new(net, premium),
            budget,
            refined: Default::default(),
            choices: Default::default(),
            draws: 0,
            batches: 0,
            stops: 0,
        }
    }

    /// Reset at *every* real throw, edit or history change.
    pub fn reset(&mut self) {
        self.base.reset();
        self.refined.clear();
        self.choices.clear();
    }

    // After the first sample, follow this same network's zero-roll policy.
    // Never carry a sampled future outcome across a simulated decision.
    fn rollout(&mut self, mut s: State, first: Throw, mut rng: FastRng) -> Value {
        s.apply_valid_roll_fast(&first);
        for _ in 1..self.budget.depth {
            while s.phase != Phase::End && !boundary(&s) {
                let d = self.sim.decide(&s);
                s.apply_legal_action_fast(d.candidates[d.best].0);
            }
            if s.phase == Phase::End {
                break;
            }
            let roll = s.sample_fast(&mut rng).unwrap();
            s.apply_valid_roll_fast(&roll);
        }
        self.sim.value(&s)
    }

    fn compare(&mut self, seed: u64) {
        let cfg = self.budget;
        let premium = self.base.premium;
        let frontier = &mut self.base.frontier;
        if frontier.len() < 2 {
            return;
        }
        let cmp = |a: &(State, Value), b: &(State, Value)| {
            b.1.utility(premium).total_cmp(&a.1.utility(premium))
        };
        if frontier.len() > cfg.width {
            frontier.select_nth_unstable_by(cfg.width, cmp);
            frontier.truncate(cfg.width);
        }
        frontier.sort_by(cmp);
        let mut arms: Vec<_> = frontier
            .iter()
            .map(|&(s, base)| Arm {
                s,
                base,
                score: 0.,
                win: 0.,
                count: 0,
                exact: false,
                stopping: Vec::new(),
            })
            .collect();
        let mut rng = FastRng::seed_from_u64(seed);
        let mut perm = [[1, 2, 3, 4, 5, 6]; 6];
        for row in &mut perm {
            rng.shuffle_6(row);
        }
        let samples = draws(cfg.samples, rng.next_u64());
        let end = |s: &State| cfg.endgame > 0 && s.round == 6 && !s.passive && s.attempts == 2;
        let mut last = arms.iter().any(|a| end(&a.s)).then(|| {
            Last::new(
                self.base.net,
                premium,
                cfg.endgame,
                rng.next_u64(),
                cfg.nodes.saturating_mul(5),
            )
        });
        self.sim.reset();
        let limit = self.sim.nodes.saturating_add(cfg.nodes);
        let mut next = 6;
        let mut count = 0;
        for (i, draw) in samples.iter().enumerate() {
            if arms.iter().all(|a| a.exact) {
                break;
            }
            for a in &mut arms {
                if a.exact {
                    continue;
                }
                let outcomes = 6usize.pow(a.s.pool.count_ones());
                let enumerate = cfg.depth == 1 && !a.s.passive && outcomes <= cfg.samples;
                let roll = draw.roll(&a.s, i, enumerate, &perm);
                let v = if end(&a.s) {
                    let last = last.as_mut().unwrap();
                    let before = last.active.nodes + last.passive.nodes;
                    let eval = last.active.evaluations;
                    let Some(v) = last.accept(a.s, roll) else {
                        self.stops += 1;
                        return;
                    };
                    self.sim.nodes += last.active.nodes + last.passive.nodes - before;
                    self.sim.evaluations += last.active.evaluations - eval;
                    a.stopping.push(v);
                    v
                } else {
                    self.rollout(a.s, roll, FastRng::seed_from_u64(draw.later))
                };
                self.draws += 1;
                a.score += v.score as f64;
                a.win += v.win as f64;
                a.count += 1;
                a.exact = enumerate && a.count == outcomes;
                if self.sim.nodes
                    >= limit.saturating_add(last.as_ref().map_or(0, |l| l.passive.nodes * 4 / 5))
                {
                    self.stops += 1;
                    // Only completed, paired batches have been published.
                    return;
                }
            }
            count += 1;
            if count == next || count == cfg.samples || arms.iter().all(|a| a.exact) {
                self.batches += 1;
                for a in &mut arms {
                    if !a.stopping.is_empty() {
                        let v = stopping_value(&a.stopping, a.s.rerolls, premium);
                        a.win = v.win as f64 * a.count as f64;
                        a.score = v.score as f64 * a.count as f64;
                    }
                }
                arms.sort_by(|a, b| {
                    b.estimate(cfg.prior)
                        .utility(premium)
                        .total_cmp(&a.estimate(cfg.prior).utility(premium))
                });
                self.refined.clear();
                for a in &arms {
                    self.refined
                        .insert(a.s.estimate_key(), a.estimate(cfg.prior));
                }
                arms.truncate(arms.len().div_ceil(2).max(2));
                next *= 3;
            }
        }
    }

    fn backed(&mut self, s: &State) -> Option<Value> {
        if boundary(s) {
            return self.refined.get(&s.estimate_key()).copied();
        }
        if s.phase == Phase::End {
            return None;
        }
        let key = s.interior_key();
        if let Some(v) = key.and_then(|k| self.choices.get(&k)) {
            return *v;
        }
        let mut best = None;
        let mut high = f32::NEG_INFINITY;
        for &a in s.action_list().as_slice() {
            let mut child = *s;
            child.apply_legal_action_fast(a);
            if let Some(v) = self.backed(&child) {
                let u = v.utility(self.base.premium);
                if u > high {
                    best = Some(v);
                    high = u;
                }
            }
        }
        if let Some(k) = key {
            self.choices.insert(k, best);
        }
        best
    }

    /// Non-finalists retain the fast network estimates for analysis. Only
    /// fully compared finalists are eligible for the searched recommendation.
    pub fn decide(&mut self, s: &State, seed: u64) -> Decision {
        let fresh = self.base.frontier.is_empty();
        let mut d = self.base.decide(s);
        if fresh && d.candidates.len() > 1 {
            self.compare(seed);
        }
        if self.refined.is_empty() {
            return d;
        }
        let mut high = f32::NEG_INFINITY;
        for (i, (a, v)) in d.candidates.iter_mut().enumerate() {
            let mut child = *s;
            child.apply_legal_action_fast(*a);
            if let Some(value) = self.backed(&child) {
                d.refined |= 1 << i;
                *v = value;
                let u = v.utility(self.base.premium);
                if u > high {
                    d.best = i;
                    high = u;
                }
            }
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, solo::Solo};

    #[test]
    fn stopping_compares_against_an_expectation() {
        // The low draw can be rejected for the unconditional value of a
        // fresh draw. It cannot be replaced by a guaranteed success.
        let outcomes = [Value::terminal(280), Value::terminal(281)];
        for k in 0..=7 {
            let v = stopping_value(&outcomes, k, 500.);
            assert_eq!(v.win, 1. - 0.5_f32.powi(k as i32 + 1));
            assert_eq!(v.score, 280. + v.win);
        }
        let risky = [
            Value::terminal(280),
            Value::terminal(282),
            Value::terminal(330),
        ];
        assert!(stopping_value(&risky, 1, 500.).win > stopping_value(&risky, 1, 0.).win);
    }

    #[test]
    fn exact_traversal_and_stratified_sampling() {
        use std::collections::HashSet;
        let ds = draws(216, 41);
        let perm = [[6, 4, 2, 1, 3, 5]; 6];
        let mut s = Solo.initial();
        for pool in 1u8..64 {
            s.pool = pool;
            if pool.count_ones() > 3 {
                continue;
            }
            let n = 6usize.pow(pool.count_ones());
            let mut seen = HashSet::new();
            for (i, d) in ds.iter().take(n).enumerate() {
                let t = d.roll(&s, i, true, &perm);
                s.validate_throw(&t).unwrap();
                assert!(seen.insert(t.faces));
            }
            assert_eq!(seen.len(), n);
        }
        s.pool = 63;
        s.passive = true;
        for block in ds.chunks_exact(6) {
            let mut coverage = [0u8; 6];
            for (i, d) in block.iter().enumerate() {
                let t = d.roll(&s, i, false, &perm);
                s.validate_throw(&t).unwrap();
                for (m, f) in coverage.iter_mut().zip(t.faces) {
                    *m |= 1 << (f - 1);
                }
            }
            assert_eq!(coverage, [63; 6]);
        }
    }
}
