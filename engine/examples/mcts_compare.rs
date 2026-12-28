mod common;
use foxzero::{
    Engine,
    a0::Model,
    rng::{FastRng, GameStreams},
    search::{Budget, Policy, Search},
    solo::{Action, Phase, Solo, State},
};
use rustc_hash::FxHashMap;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
struct Node {
    s: State,
    rolls: u8,
    v: f32,
    n: u32,
    sum: f64,
    first: usize,
    len: usize,
}
#[derive(Clone, Copy)]
struct Edge {
    a: Action,
    child: usize,
}
struct Tree<'m> {
    model: &'m Model,
    rng: FastRng,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    chance: FxHashMap<(usize, State), usize>,
    evals: usize,
    actions: usize,
    throws: usize,
    sims: usize,
    horizon: u8,
    c: f64,
}
fn boundary(s: &State) -> bool {
    s.phase == Phase::Roll && s.pending.is_empty()
}
impl<'m> Tree<'m> {
    fn new(model: &'m Model, s: State, seed: u64, horizon: u8, c: f64) -> Self {
        let mut t = Self {
            model,
            rng: FastRng::seed_from_u64(seed),
            nodes: Vec::new(),
            edges: Vec::new(),
            chance: FxHashMap::default(),
            evals: 0,
            actions: 0,
            throws: 0,
            sims: 0,
            horizon,
            c,
        };
        t.push(s, 0);
        t
    }
    fn push(&mut self, s: State, rolls: u8) -> usize {
        self.evals += usize::from(s.phase != Phase::End);
        let v = self.model.afterstate(&s).unwrap();
        assert!(v.is_finite());
        let i = self.nodes.len();
        self.nodes.push(Node {
            s,
            rolls,
            v,
            n: 0,
            sum: 0.,
            first: 0,
            len: 0,
        });
        i
    }
    fn expand(&mut self, i: usize) -> f32 {
        let node = self.nodes[i];
        let list = node.s.action_list();
        assert!(!list.is_empty());
        let first = self.edges.len();
        let mut best = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let mut s = node.s;
            s.apply_legal_action_fast(a);
            self.actions += 1;
            let child = self.push(s, node.rolls);
            best = best.max(self.nodes[child].v);
            self.edges.push(Edge { a, child });
        }
        self.nodes[i].first = first;
        self.nodes[i].len = list.len();
        best
    }
    fn simulate(&mut self, i: usize, depth: usize) -> f64 {
        assert!(depth < 128);
        let node = self.nodes[i];
        let v = if node.s.phase == Phase::End || (boundary(&node.s) && node.rolls >= self.horizon) {
            node.v as f64
        } else if boundary(&node.s) {
            let mut s = node.s;
            let t = s.sample_fast(&mut self.rng).unwrap();
            s.apply_valid_roll_fast(&t);
            self.throws += 1;
            let child = if let Some(&j) = self.chance.get(&(i, s)) {
                j
            } else {
                let j = self.push(s, node.rolls + 1);
                self.chance.insert((i, s), j);
                j
            };
            self.simulate(child, depth + 1)
        } else if node.len == 0 {
            self.expand(i) as f64
        } else {
            let log = (node.n as f64 + 1.).ln();
            let mut best = f64::NEG_INFINITY;
            let mut chosen = 0;
            for edge in &self.edges[node.first..node.first + node.len] {
                let child = self.nodes[edge.child];
                // Value-guided UCT: one virtual model observation. All legal actions remain available.
                let score = (child.sum + child.v as f64) / (child.n as f64 + 1.)
                    + self.c * (log / (child.n as f64 + 1.)).sqrt();
                if score > best {
                    best = score;
                    chosen = edge.child;
                }
            }
            self.actions += 1;
            self.simulate(chosen, depth + 1)
        };
        self.nodes[i].n += 1;
        self.nodes[i].sum += v;
        v
    }
    fn choose(&mut self, budget: Budget, start: Instant) -> Action {
        self.expand(0);
        loop {
            let stop = match budget {
                Budget::Nodes(n) => self.actions >= n,
                Budget::Time(t) => start.elapsed() >= t,
                _ => unreachable!(),
            };
            if stop && self.sims > 0 {
                break;
            }
            self.simulate(0, 0);
            self.sims += 1;
        }
        let root = self.nodes[0];
        let edges = &self.edges[root.first..root.first + root.len];
        // Robust child: maximum visits, tie by backed-up value then original action order.
        let mut best = 0;
        let mut high = (0u32, f64::NEG_INFINITY);
        for (i, edge) in edges.iter().enumerate() {
            let ch = self.nodes[edge.child];
            let key = (ch.n, (ch.sum + ch.v as f64) / (ch.n as f64 + 1.));
            if key > high {
                best = i;
                high = key;
            }
        }
        edges[best].a
    }
}
fn play(
    model: &Model,
    mode: &str,
    budget: Budget,
    seed: u64,
    search_seed: u64,
    horizon: u8,
    c: f64,
) {
    let mut rng = FastRng::seed_from_u64(search_seed);
    let env = GameStreams::new(seed).env.next_u64();
    let mut counts = [[0; 2]; 7];
    let mut s = Solo.initial();
    let mut old = Search::new(model, Policy::ZeroRoll);
    let (
        mut ns,
        mut maxns,
        mut decisions,
        mut nonforced,
        mut nodes,
        mut evals,
        mut throws,
        mut sims,
        mut alloc,
    ) = (
        0u128, 0u128, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize,
    );
    let mut hash = 0u64;
    for _ in 0..foxzero::sim::MAX_STEPS {
        if s.phase == Phase::End {
            break;
        }
        if boundary(&s) {
            let i = &mut counts[s.round as usize][s.passive as usize];
            let t = common::roll(&s, env, *i);
            *i += 1;
            s.apply_valid_roll_fast(&t);
            old.reset();
            continue;
        }
        let start = Instant::now();
        let list = s.action_list();
        assert!(!list.is_empty());
        let a = if mode == "zero" || list.len() == 1 {
            let d = old.decide(&s).unwrap();
            nodes += d.stats.nodes;
            evals += d.stats.evaluations;
            d.candidates[d.best].0
        } else if mode == "expectimax" {
            nonforced += 1;
            let d = old.one_roll(&s, budget, rng.next_u64()).unwrap();
            nodes += d.decision.stats.nodes;
            evals += d.decision.stats.evaluations;
            throws += d.throws;
            d.decision.candidates[d.decision.best].0
        } else {
            nonforced += 1;
            let mut t = Tree::new(model, s, rng.next_u64(), horizon, c);
            let a = t.choose(budget, start);
            nodes += t.actions;
            evals += t.evals;
            throws += t.throws;
            sims += t.sims;
            alloc += t.nodes.len();
            a
        };
        let dt = start.elapsed().as_nanos();
        ns += dt;
        maxns = maxns.max(dt);
        decisions += 1;
        assert!(list.as_slice().contains(&a));
        let pos = list.as_slice().iter().position(|&x| x == a).unwrap();
        hash = hash.wrapping_mul(1099511628211) ^ (pos as u64 + 1);
        s.apply_legal_action_fast(a);
    }
    println!(
        "{seed},{},{decisions},{nonforced},{ns},{maxns},{nodes},{evals},{throws},{sims},{alloc},{hash}",
        Solo.final_score(&s).unwrap()
    );
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(
        a.len(),
        9,
        "mcts_compare MODEL FIRST N THREADS zero|expectimax|mcts 50000nodes|5ms HORIZON UCT_C"
    );
    let model = Model::load(&a[1]).into_int16().unwrap();
    let first: u64 = a[2].parse().unwrap();
    let n: usize = a[3].parse().unwrap();
    let workers: usize = a[4].parse().unwrap();
    let mode = &a[5];
    assert!(matches!(mode.as_str(), "zero" | "expectimax" | "mcts"));
    let budget = if let Some(x) = a[6].strip_suffix("nodes") {
        Budget::Nodes(x.parse().unwrap())
    } else {
        Budget::Time(Duration::from_millis(
            a[6].strip_suffix("ms").unwrap().parse().unwrap(),
        ))
    };
    let horizon: u8 = a[7].parse().unwrap();
    let c: f64 = a[8].parse().unwrap();
    assert!(horizon > 0 && c > 0.);
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    println!(
        "seed,score,decisions,nonforced,ns,max_ns,nodes,evals,throws,sims,allocated,choice_hash"
    );
    thread::scope(|scope| {
        for _ in 0..workers {
            let model = &model;
            let next = &next;
            scope.spawn(move || {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= n {
                        break;
                    }
                    let seed = first + j as u64;
                    play(model, mode, budget, seed, seed + 72000000, horizon, c);
                }
            });
        }
    });
    eprintln!(
        "mode={mode} budget={} horizon={horizon} c={c} games={n} wall_s={:.6}",
        a[6],
        start.elapsed().as_secs_f64()
    );
}
