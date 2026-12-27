use crate::{
    a0::Model,
    solo::{Action, Phase, State},
};
use rustc_hash::FxHashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Greedy,
    ZeroRoll,
}

#[derive(Default, Debug, PartialEq)]
pub struct Stats {
    pub nodes: usize,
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

/// One model and policy per game. Call reset after every actual throw
/// (including rerolls), state edit or replay jump. Pending rewards alone
/// do not start a new roll cycle.
pub struct Search<'a> {
    model: &'a Model,
    policy: Policy,
    // Only engine-generated states; collisions still require full State equality.
    cache: FxHashMap<State, f32>,
    stats: Stats,
}

impl<'a> Search<'a> {
    pub fn new(model: &'a Model, policy: Policy) -> Self {
        Self {
            model,
            policy,
            cache: FxHashMap::default(),
            stats: Stats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.cache.clear();
    }

    fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        self.stats.depth = self.stats.depth.max(depth);
        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }
        // A pending reward takes precedence even if the next phase is Roll.
        let v = if self.policy == Policy::Greedy
            || s.phase == Phase::End
            || (s.phase == Phase::Roll && s.pending.is_empty())
        {
            self.stats.evaluations += usize::from(s.phase != Phase::End);
            self.model.afterstate(&s)?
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
            self.cache.insert(s, v);
        }
        Ok(v)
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
    fn reuses_all_children_until_next_throw() {
        let net = Model::from_bytes(include_bytes!(
            "../../desktop/src-tauri/b3align-s101-V68.bin"
        ));
        let mut search = Search::new(&net, Policy::ZeroRoll);
        let mut continued = 0;
        for step in random_game(42).steps {
            if matches!(step.event, Event::Chance(_)) {
                search.reset();
                assert!(search.cache.is_empty());
            }
            let s = step.after;
            if s.action_list().is_empty() {
                continue;
            }
            let warm = !search.cache.is_empty();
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
