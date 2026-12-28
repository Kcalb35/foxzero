use super::*;
use crate::{rng::FastRng, solo::Throw};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub enum Budget {
    Samples(usize),
    /// Stop at a throw boundary once the node threshold is reached.
    Nodes(usize),
    Time(Duration),
}

#[derive(Debug)]
pub struct Analysis {
    pub decision: Decision,
    pub elapsed: Duration,
    pub completed: usize,
    pub throws: usize,
    pub exact: bool,
    pub interrupted: bool,
    /// Nonterminal evaluations served from the cross-roll score table.
    pub estimate_hits: usize,
}

#[derive(Default)]
struct Mean {
    sum: f64,
    count: usize,
    exact: bool,
}

struct Batch<'a, 'm> {
    leaf: Search<'m>,
    means: FxHashMap<[u64; 3], Mean>,
    values: FxHashMap<State, f32>,
    target: usize,
    seed: u64,
    deadline: Option<Instant>,
    node_limit: usize,
    stats: &'a mut Stats,
    throws: usize,
    exact: bool,
}

impl Batch<'_, '_> {
    fn visit(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        self.stats.depth = self.stats.depth.max(depth);
        if let Some(&v) = self.values.get(&s) {
            self.stats.hits += 1;
            return Ok(v);
        }
        let v = if s.phase == Phase::End {
            self.leaf.model.afterstate(&s)?
        } else if s.phase == Phase::Roll && s.pending.is_empty() {
            let total = 6usize.pow(s.pool.count_ones());
            let m = self.means.entry(s.estimate_key()).or_default();
            if !m.exact {
                let enumerate = !s.passive && total <= self.target;
                if enumerate {
                    *m = Mean::default();
                }
                let limit = if enumerate { total } else { self.target };
                for i in m.count..limit {
                    if self.stats.nodes >= self.node_limit
                        || self.deadline.is_some_and(|d| Instant::now() >= d)
                    {
                        return Err("deadline");
                    }
                    // Common random numbers by color across competing afterstates.
                    let mut rng = FastRng::seed_from_u64(self.seed.wrapping_add(i as u64));
                    let mut faces = [0; 6];
                    let mut code = i;
                    for (d, f) in faces.iter_mut().enumerate() {
                        let draw = rng.next_u32_bounded(6);
                        if s.pool & (1 << d) != 0 {
                            *f = 1 + if enumerate {
                                (code % 6) as u8
                            } else {
                                draw as u8
                            };
                            code /= 6;
                        }
                    }
                    let proximity = s.passive.then(|| {
                        let mut order = [0, 1, 2, 3, 4, 5];
                        rng.shuffle_6(&mut order);
                        order
                    });
                    let mut child = s;
                    child.apply_valid_roll_fast(&Throw { faces, proximity });
                    // A throw with no legal pick can settle straight to the horizon.
                    if child.phase == Phase::End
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
                    let st = &self.leaf.stats;
                    self.stats.nodes += st.nodes;
                    self.stats.hits += st.hits;
                    self.stats.evaluations += st.evaluations;
                    self.stats.depth = self.stats.depth.max(depth + st.depth);
                    m.sum += result? as f64;
                    m.count += 1;
                }
                m.exact = enumerate;
            }
            self.exact &= m.exact;
            (m.sum / m.count as f64) as f32
        } else {
            let mut high = f32::NEG_INFINITY;
            for &next in s.action_list().as_slice() {
                high = high.max(self.visit(s, next, depth + 1)?);
            }
            high
        };
        self.values.insert(s, v);
        Ok(v)
    }
}

impl Search<'_> {
    /// Resolve deterministic choices, average over one throw, then maximize
    /// through all pending choices up to the following throw.
    pub fn one_roll(
        &mut self,
        s: &State,
        budget: Budget,
        seed: u64,
    ) -> Result<Analysis, &'static str> {
        let start = Instant::now();
        if self.policy != Policy::ZeroRoll {
            return Err("one_roll requires zero-roll base");
        }
        self.estimate_hits = 0;
        if self.reuse_estimates && self.estimates.is_empty() {
            // 8,192 two-way buckets = 16,384 slots = 512 KiB (L2-resident).
            self.estimates.resize(8192, EstBucket2::default());
        }
        let mut decision = self.decide(s)?;
        let (deadline, limit) = match budget {
            Budget::Time(t) => (Some(start + t), usize::MAX),
            Budget::Samples(n) => (None, n),
            Budget::Nodes(_) => (None, usize::MAX),
        };
        let mut leaf = Search::new(self.model, Policy::ZeroRoll);
        leaf.deadline = deadline;
        leaf.simulated = true;
        leaf.estimates = std::mem::take(&mut self.estimates);
        let mut b = Batch {
            leaf,
            means: Default::default(),
            values: Default::default(),
            target: 1,
            seed,
            deadline,
            node_limit: match budget {
                Budget::Nodes(n) => n,
                _ => usize::MAX,
            },
            stats: &mut decision.stats,
            throws: 0,
            exact: true,
        };
        let mut completed = 0;
        let mut interrupted = false;
        let mut exact = false;
        let mut scratch = decision.candidates.clone();
        'batches: while completed < limit && !exact {
            b.target = if matches!(budget, Budget::Samples(_)) {
                limit
            } else {
                (completed * 2).max(1)
            };
            b.exact = true;
            b.values.clear();
            let mut best = 0;
            let mut high = f32::NEG_INFINITY;
            for (i, (a, v)) in scratch.iter_mut().enumerate() {
                *v = match b.visit(*s, *a, 1) {
                    Ok(x) => x,
                    Err("deadline") => {
                        interrupted = true;
                        break 'batches;
                    }
                    Err(e) => return Err(e),
                };
                if *v > high {
                    best = i;
                    high = *v;
                }
            }
            decision.best = best;
            std::mem::swap(&mut decision.candidates, &mut scratch);
            completed = b.target;
            exact = b.exact;
        }
        let throws = b.throws;
        self.estimates = std::mem::take(&mut b.leaf.estimates);
        let estimate_hits = self.estimate_hits + b.leaf.estimate_hits;
        drop(b);
        Ok(Analysis {
            decision,
            elapsed: start.elapsed(),
            completed,
            throws,
            exact,
            interrupted,
            estimate_hits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Engine, Event,
        solo::{Solo, random_game},
    };
    fn reference(s: &State, model: &Model, rolled: bool) -> Option<f64> {
        if let Some(z) = Solo.final_score(s) {
            return Some(z as f64);
        }
        if s.phase == Phase::Roll && s.pending.is_empty() {
            if rolled {
                return Some(model.afterstate(s).unwrap() as f64);
            }
            if s.passive || s.pool.count_ones() > 2 {
                return None;
            }
            let n = 6usize.pow(s.pool.count_ones());
            let mut sum = 0.;
            for mut k in 0..n {
                let mut faces = [0; 6];
                for (i, f) in faces.iter_mut().enumerate() {
                    if s.pool & (1 << i) != 0 {
                        *f = (k % 6 + 1) as u8;
                        k /= 6;
                    }
                }
                let c = Solo
                    .advance(
                        s,
                        &Event::Chance(Throw {
                            faces,
                            proximity: None,
                        }),
                    )
                    .unwrap();
                sum += reference(&c, model, true)?;
            }
            return Some(sum / n as f64);
        }
        let mut best = f64::NEG_INFINITY;
        for a in s.actions() {
            best = best.max(reference(
                &Solo.advance(s, &Event::Action(a)).unwrap(),
                model,
                rolled,
            )?);
        }
        Some(best)
    }
    #[test]
    fn fixed_node_replay() {
        let net = Model::from_bytes(include_bytes!("../../models/zero-roll-s101-V74.bin"));
        compare_node_replay(&net);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            compare_node_replay(&net.into_int16().unwrap());
        }
    }

    fn compare_node_replay(net: &Model) {
        let mut a = Search::new(net, Policy::ZeroRoll);
        let mut b = Search::new(net, Policy::ZeroRoll);
        b.set_roll_cache(false);
        let mut hits = 0;
        let mut changed = false;
        for step in random_game(19).steps {
            if matches!(step.event, Event::Chance(_)) {
                a.reset();
                b.reset();
            }
            let s = step.after;
            if s.actions().len() < 2 {
                continue;
            }
            let x = a.one_roll(&s, Budget::Nodes(6000), 123).unwrap();
            let y = b.one_roll(&s, Budget::Nodes(6000), 123).unwrap();
            assert_eq!(x.decision, y.decision);
            assert_eq!(x.throws, y.throws);
            hits += x.estimate_hits;
            assert_eq!(y.estimate_hits, 0);
            changed |= x.completed > 0 && x.throws > 0;
        }
        assert!(changed && hits > 0);
    }

    #[test]
    fn checked_expectation_and_sampling() {
        let net = Model::from_bytes(include_bytes!("../../models/zero-roll-s101-V74.bin"));
        let mut tree = Search::new(&net, Policy::ZeroRoll);
        for seed in 0..100 {
            for step in random_game(seed).steps {
                let s = step.after;
                if s.actions().len() < 2 || s.passive || s.pool.count_ones() > 3 {
                    continue;
                }
                let Some(v) = reference(&s, &net, false) else {
                    continue;
                };
                tree.reset();
                let d = tree.one_roll(&s, Budget::Samples(36), 3).unwrap();
                if d.throws == 0 {
                    continue;
                }
                assert!(d.exact);
                assert!((d.decision.candidates[d.decision.best].1 as f64 - v).abs() < 0.001);
                let zero = tree.decide(&s).unwrap();
                let short = tree.one_roll(&s, Budget::Time(Duration::ZERO), 3).unwrap();
                assert_eq!(short.decision.candidates, zero.candidates);
                assert_eq!(short.completed, 0);
                let mut avg = vec![0.; s.actions().len()];
                for i in 0..512 {
                    let x = tree.one_roll(&s, Budget::Samples(5), i * 100).unwrap();
                    assert_eq!(
                        x.decision,
                        tree.one_roll(&s, Budget::Samples(5), i * 100)
                            .unwrap()
                            .decision
                    );
                    for (sum, (_, q)) in avg.iter_mut().zip(x.decision.candidates) {
                        *sum += q as f64 / 512.;
                    }
                }
                for ((a, q), mean) in d.decision.candidates.into_iter().zip(avg) {
                    let expected =
                        reference(&Solo.advance(&s, &Event::Action(a)).unwrap(), &net, false)
                            .unwrap();
                    assert!((q as f64 - expected).abs() < 0.001);
                    assert!((mean - expected).abs() < 2.0, "{mean} {expected}");
                }
                return;
            }
        }
        panic!("no small chance tree")
    }
}
