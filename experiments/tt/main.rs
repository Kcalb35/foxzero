mod common;
use foxzero::{
    Engine,
    a0::Model,
    rng::GameStreams,
    search::{Decision, Policy, Search, Stats},
    solo::{Action, Phase, Solo, State},
};
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::{
    hash::{BuildHasher, Hash},
    time::Instant,
};
type Key = (u64, u64, u64, u64);
fn hash<K: Hash>(k: &K) -> u64 {
    FxBuildHasher.hash_one(k)
}
trait Table {
    type K: Copy;
    fn reset(&mut self);
    fn probe(&self, s: &State) -> (Self::K, Option<f32>);
    fn put(&mut self, k: Self::K, v: f32);
    fn bytes(&self) -> usize;
}
fn map_bytes<T>(cap: usize) -> usize {
    if cap == 0 {
        0
    } else {
        cap.next_power_of_two() * (size_of::<T>() + 1) + 16
    }
}
impl Table for FxHashMap<Key, f32> {
    type K = Option<Key>;
    fn reset(&mut self) {
        self.clear()
    }
    fn probe(&self, s: &State) -> (Self::K, Option<f32>) {
        let k = s.experiment_key();
        (k, k.and_then(|x| self.get(&x).copied()))
    }
    fn put(&mut self, k: Self::K, v: f32) {
        if let Some(k) = k {
            self.insert(k, v);
        }
    }
    fn bytes(&self) -> usize {
        map_bytes::<(Key, f32)>(self.capacity())
    }
}
type Pre = hashbrown::HashTable<(Key, f32)>;
impl Table for Pre {
    type K = Option<(Key, u64)>;
    fn reset(&mut self) {
        self.clear()
    }
    fn probe(&self, s: &State) -> (Self::K, Option<f32>) {
        let k = s.experiment_key().map(|x| (x, hash(&x)));
        (
            k,
            k.and_then(|(x, h)| self.find(h, |e| e.0 == x).map(|e| e.1)),
        )
    }
    fn put(&mut self, k: Self::K, v: f32) {
        if let Some((k, h)) = k {
            self.insert_unique(h, (k, v), |e| hash(&e.0));
        }
    }
    fn bytes(&self) -> usize {
        map_bytes::<(Key, f32)>(self.capacity())
    }
}
trait Pack: Copy + Eq + Hash {
    fn key(s: &State) -> Option<Self>;
}
impl Pack for State {
    fn key(s: &State) -> Option<Self> {
        Some(*s)
    }
}
impl Pack for Key {
    fn key(s: &State) -> Option<Self> {
        s.experiment_key()
    }
}
#[derive(Clone, Copy)]
struct Entry<K> {
    key: K,
    value: f32,
    tag: u32,
}
struct Fixed<K> {
    bins: Vec<[Entry<K>; 4]>,
    tag: u32,
}
impl<K: Pack> Fixed<K> {
    fn new(n: usize) -> Self {
        assert!(n >= 4 && n.is_power_of_two());
        Self {
            bins: vec![
                [Entry {
                    key: K::key(&Solo.initial()).unwrap(),
                    value: 0.,
                    tag: 0
                }; 4];
                n / 4
            ],
            tag: 1,
        }
    }
}
impl<K: Pack> Table for Fixed<K> {
    type K = Option<(K, usize)>;
    fn reset(&mut self) {
        self.tag = self.tag.wrapping_add(1);
        if self.tag == 0 {
            for e in self.bins.iter_mut().flatten() {
                e.tag = 0
            }
            self.tag = 1
        }
    }
    fn probe(&self, s: &State) -> (Self::K, Option<f32>) {
        let Some(k) = K::key(s) else {
            return (None, None);
        };
        // The low Fx bits cluster for nearby packed board states.
        let h = hash(&k);
        #[cfg(not(feature = "raw"))]
        let h = {
            let h = (h ^ (h >> 32)).wrapping_mul(0xd6e8feb86659fd93);
            h ^ (h >> 32)
        };
        let i = h as usize & (self.bins.len() - 1);
        (
            Some((k, i)),
            self.bins[i]
                .iter()
                .find(|e| e.tag == self.tag && e.key == k)
                .map(|e| e.value),
        )
    }
    fn put(&mut self, k: Self::K, v: f32) {
        if let Some((key, i)) = k {
            let b = &mut self.bins[i];
            b.rotate_right(1);
            b[0] = Entry {
                key,
                value: v,
                tag: self.tag,
            };
        }
    }
    fn bytes(&self) -> usize {
        self.bins.len() * size_of::<[Entry<K>; 4]>()
    }
}
fn value<T: Table>(
    t: &mut T,
    m: &Model,
    mut s: State,
    a: Action,
    depth: usize,
    stats: &mut Stats,
) -> f32 {
    s.apply_legal_action_fast(a);
    stats.nodes += 1;
    stats.depth = stats.depth.max(depth);
    let (k, v) = t.probe(&s);
    if let Some(v) = v {
        stats.hits += 1;
        return v;
    }
    let v = if s.phase == Phase::End || (s.phase == Phase::Roll && s.pending.is_empty()) {
        stats.evaluations += usize::from(s.phase != Phase::End);
        m.afterstate(&s).unwrap()
    } else {
        let list = s.action_list();
        assert!(!list.is_empty());
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            high = high.max(value(t, m, s, a, depth + 1, stats))
        }
        high
    };
    t.put(k, v);
    v
}
fn decide<T: Table>(t: &mut T, m: &Model, s: &State) -> Decision {
    let list = s.action_list();
    let mut candidates = Vec::with_capacity(list.len());
    let mut best = 0;
    let mut high = f32::NEG_INFINITY;
    let mut stats = Stats::default();
    for &a in list.as_slice() {
        let v = value(t, m, *s, a, 1, &mut stats);
        if v > high {
            high = v;
            best = candidates.len()
        }
        candidates.push((a, v))
    }
    Decision {
        candidates,
        best,
        stats,
    }
}
const POSITION: &str = r#"{"round":5,"passive":true,"phase":"Pick","attempts":0,"dice":[6,1,5,1,6,5],"pool":0,"tray":42,"used":0,"rerolls":3,"extras":3,"pending":[],"yellow":4717,"blue":1615,"green":4,"orange":[2,5,1,5],"purple":[6,4,5,6,4]}"#;
#[derive(Default)]
struct Metrics {
    times: Vec<u64>,
    nodes: usize,
    eval: usize,
    peak: usize,
    total: u64,
}
impl Metrics {
    fn record(&mut self, start: Instant, d: &Decision, bytes: usize) {
        self.times.push(start.elapsed().as_nanos() as u64);
        self.nodes += d.stats.nodes;
        self.eval += d.stats.evaluations;
        self.peak = self.peak.max(bytes)
    }
    fn report(&mut self, name: &str) {
        self.times.sort_unstable();
        let n = self.times.len();
        println!(
            "{name},{n},{:.1},{},{},{},{},{},{},{:.3}",
            self.times.iter().sum::<u64>() as f64 / n as f64,
            self.times[n / 2],
            self.times[(99 * n).div_ceil(100) - 1],
            self.times[n - 1],
            self.nodes,
            self.eval,
            self.peak,
            self.total as f64 / 1e6
        )
    }
}
fn check(a: &Decision, b: &Decision) {
    assert_eq!(a.best, b.best);
    assert_eq!(a.candidates.len(), b.candidates.len());
    for ((x, u), (y, v)) in a.candidates.iter().zip(&b.candidates) {
        assert_eq!(x, y);
        assert_eq!(u.to_bits(), v.to_bits())
    }
}
type Trace = Vec<(usize, Vec<(Action, u32)>)>;
fn game<T: Table>(
    m: &Model,
    seed: u64,
    mut table: Option<&mut T>,
    r: &mut Metrics,
) -> (i32, Trace) {
    let env = GameStreams::new(seed).env.next_u64();
    let mut counts = [[0; 2]; 7];
    let mut s = Solo.initial();
    let mut trace = vec![];
    let mut base = Search::new(m, Policy::ZeroRoll);
    let start = Instant::now();
    for _ in 0..foxzero::sim::MAX_STEPS {
        if let Some(z) = Solo.final_score(&s) {
            r.total += start.elapsed().as_nanos() as u64;
            return (z, trace);
        }
        if s.phase == Phase::Roll && s.pending.is_empty() {
            let n = &mut counts[s.round as usize][s.passive as usize];
            let roll = common::roll(&s, env, *n);
            *n += 1;
            s.apply_valid_roll_fast(&roll);
            if let Some(t) = table.as_deref_mut() {
                t.reset()
            } else {
                base.reset()
            }
            continue;
        }
        let now = Instant::now();
        let d = if let Some(t) = table.as_deref_mut() {
            let d = decide(t, m, &s);
            r.record(now, &d, t.bytes());
            d
        } else {
            let d = base.decide(&s).unwrap();
            r.record(
                now,
                &d,
                map_bytes::<(State, f32)>(base.experiment_capacity()),
            );
            d
        };
        s.apply_legal_action_fast(d.candidates[d.best].0);
        trace.push((
            d.best,
            d.candidates
                .into_iter()
                .map(|(a, v)| (a, v.to_bits()))
                .collect(),
        ));
    }
    panic!()
}
fn main() {
    let m = Model::load("desktop/src-tauri/b3align-s101-V68.bin");
    let s: State = serde_json::from_str(POSITION).unwrap();
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let cap = args[2].parse().unwrap();
    let mut full = Fixed::<State>::new(cap);
    let mut packed = Fixed::<Key>::new(cap);
    if args.get(3).is_some_and(|a| a == "audit") {
        return audit(&m, n, &mut full, &mut packed);
    }
    let names = ["base", "key", "pre", "full4", "key4"];
    let mut rows: [Metrics; 5] = Default::default();
    let reference = Search::new(&m, Policy::ZeroRoll).decide(&s).unwrap();
    println!("mode,count,mean_ns,median_ns,p99_ns,max_ns,nodes,eval,peak_table_bytes,game_ms");
    for j in 0..12 {
        for k in 0..5 {
            let i = (j + k) % 5;
            let r = &mut rows[i];
            macro_rules! stress {
                ($t:expr) => {{
                    let t = $t;
                    t.reset();
                    let now = Instant::now();
                    let d = decide(t, &m, &s);
                    if j > 0 {
                        r.record(now, &d, t.bytes())
                    }
                    d
                }};
            }
            let d = match i {
                0 => {
                    let mut b = Search::new(&m, Policy::ZeroRoll);
                    let now = Instant::now();
                    let d = b.decide(&s).unwrap();
                    if j > 0 {
                        r.record(now, &d, map_bytes::<(State, f32)>(b.experiment_capacity()))
                    }
                    d
                }
                1 => stress!(&mut FxHashMap::default()),
                2 => stress!(&mut Pre::new()),
                3 => stress!(&mut full),
                _ => stress!(&mut packed),
            };
            check(&reference, &d);
        }
    }
    for i in 0..5 {
        rows[i].report(names[i])
    }
    let mut rows: [Metrics; 5] = Default::default();
    let mut score = 0;
    let mut candidates = 0;
    for j in 0..n {
        if j % 1000 == 999 {
            eprintln!("game {}", j + 1)
        }
        let seed = 9000000 + j as u64;
        let mut first = None;
        for k in 0..5 {
            let i = (j + k) % 5;
            let r = &mut rows[i];
            let result = match i {
                0 => game::<Pre>(&m, seed, None, r),
                1 => game(&m, seed, Some(&mut FxHashMap::default()), r),
                2 => game(&m, seed, Some(&mut Pre::new()), r),
                3 => game(&m, seed, Some(&mut full), r),
                _ => game(&m, seed, Some(&mut packed), r),
            };
            if let Some(expected) = &first {
                assert_eq!(expected, &result, "{seed} {i}")
            } else {
                score += result.0;
                candidates += result.1.iter().map(|x| x.1.len()).sum::<usize>();
                first = Some(result)
            }
        }
    }
    if n > 0 {
        for i in 0..5 {
            rows[i].report(names[i])
        }
        println!("games={n} cap={cap} score_sum={score} candidates={candidates}")
    }
}

// Separate, untimed pass. Check even non-winning branches and every eviction redo.
struct Audit<'a, T>(&'a mut T, &'a Search<'a>);
impl<T: Table> Table for Audit<'_, T> {
    type K = (T::K, u32);
    fn reset(&mut self) {
        self.0.reset()
    }
    fn probe(&self, s: &State) -> (Self::K, Option<f32>) {
        let (k, v) = self.0.probe(s);
        let bits = self.1.expected(s);
        if let Some(v) = v {
            assert_eq!(v.to_bits(), bits)
        }
        ((k, bits), v)
    }
    fn put(&mut self, (k, bits): Self::K, v: f32) {
        assert_eq!(bits, v.to_bits());
        self.0.put(k, v)
    }
    fn bytes(&self) -> usize {
        self.0.bytes()
    }
}
fn audit(m: &Model, n: usize, full: &mut Fixed<State>, packed: &mut Fixed<Key>) {
    let mut eval = 0;
    for seed in 9000000..9000000 + n as u64 {
        let env = GameStreams::new(seed).env.next_u64();
        let mut counts = [[0; 2]; 7];
        let mut s = Solo.initial();
        let mut base = Search::new(m, Policy::ZeroRoll);
        let mut key = FxHashMap::default();
        let mut pre = Pre::new();
        while Solo.final_score(&s).is_none() {
            if s.phase == Phase::Roll && s.pending.is_empty() {
                let n = &mut counts[s.round as usize][s.passive as usize];
                let roll = common::roll(&s, env, *n);
                *n += 1;
                s.apply_valid_roll_fast(&roll);
                base.reset();
                full.reset();
                packed.reset();
                key.reset();
                pre.reset();
                continue;
            }
            let d = base.decide(&s).unwrap();
            eval += d.stats.evaluations;
            check(&d, &decide(&mut Audit(&mut key, &base), m, &s));
            check(&d, &decide(&mut Audit(&mut pre, &base), m, &s));
            check(&d, &decide(&mut Audit(full, &base), m, &s));
            check(&d, &decide(&mut Audit(packed, &base), m, &s));
            s.apply_legal_action_fast(d.candidates[d.best].0);
        }
        if seed % 1000 == 999 {
            println!("audit through {seed} eval={eval}")
        }
    }
}
