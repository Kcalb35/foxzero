use foxzero::{
    a0::{Model, encode},
    search::{Policy, Search},
    solo::{Action, Phase, State},
};
use rustc_hash::FxHashMap as HashMap;
use std::time::Instant;

const POSITION: &str = r#"{"round":5,"passive":true,"phase":"Pick","attempts":0,"dice":[6,1,5,1,6,5],"pool":0,"tray":42,"used":0,"rerolls":3,"extras":3,"pending":[],"yellow":4717,"blue":1615,"green":4,"orange":[2,5,1,5],"purple":[6,4,5,6,4]}"#;

// Time non-overlapping operations on this fixed tree separately from the
// uninstrumented benchmark. This position has no terminal leaves.
#[derive(Default)]
struct Profile {
    ns: [u64; 6],
    cache: HashMap<State, f32>,
}
impl Profile {
    fn value(&mut self, mut s: State, a: Action, model: &Model) -> f32 {
        macro_rules! measure {
            ($i:expr,$e:expr) => {{
                let t = Instant::now();
                let result = $e;
                self.ns[$i] += t.elapsed().as_nanos() as u64;
                result
            }};
        }
        measure!(0, s.apply_legal_action_fast(a));
        if let Some(v) = measure!(1, self.cache.get(&s).copied()) {
            return v;
        }
        let value = if s.phase == Phase::Roll && s.pending.is_empty() {
            let x = measure!(3, encode(&s).unwrap());
            measure!(4, model.score(&x))
        } else {
            let list = measure!(2, s.action_list());
            assert!(!list.is_empty());
            list.as_slice()
                .iter()
                .map(|&next| self.value(s, next, model))
                .fold(f32::NEG_INFINITY, f32::max)
        };
        measure!(5, self.cache.insert(s, value));
        value
    }
}

fn main() {
    let net = Model::load(&std::env::args().nth(1).unwrap());
    let s: State = serde_json::from_str(POSITION).unwrap();
    s.check_invariants().unwrap();
    let bench = || {
        let mut search = Search::new(&net, Policy::ZeroRoll);
        let start = Instant::now();
        let result = search.decide(&s).unwrap();
        (start.elapsed().as_micros(), result)
    };
    let (_, reference) = bench();
    println!("{:?}", reference);
    let mut times = Vec::new();
    for _ in 0..11 {
        let (us, result) = bench();
        assert_eq!(reference, result);
        times.push(us);
    }
    times.sort_unstable();
    println!("us {times:?}");
    for _ in 0..3 {
        let mut p = Profile::default();
        for &(a, v) in &reference.candidates {
            assert_eq!(p.value(s, a, &net).to_bits(), v.to_bits());
        }
        println!(
            "apply/get/list/encode/score/insert us {:?}",
            p.ns.map(|v| v / 1000)
        );
    }
}
