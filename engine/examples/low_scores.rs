mod common;
use foxzero::{
    Engine, Event,
    a0::Model,
    rng::{FastRng, GameStreams},
    search::{Budget, Policy, Search},
    sim::count_foxes,
    solo::{Action, Phase, Solo, State},
};
use serde_json::json;

#[derive(Clone, Copy)]
struct Position {
    s: State,
    counts: [[u64; 2]; 7],
}
impl Position {
    fn next(&mut self, env: u64, tree: &mut Search) -> Vec<serde_json::Value> {
        let mut rolls = vec![];
        while self.s.phase == Phase::Roll && self.s.pending.is_empty() {
            let n = &mut self.counts[self.s.round as usize][self.s.passive as usize];
            let t = common::roll(&self.s, env, *n);
            rolls.push(json!(t));
            *n += 1;
            self.s = Solo.advance(&self.s, &Event::Chance(t)).unwrap();
            tree.reset();
        }
        rolls
    }
    fn finish(mut self, a: Action, env: u64, net: &Model) -> State {
        let mut tree = Search::new(net, Policy::ZeroRoll);
        self.s.apply_legal_action_fast(a);
        loop {
            while self.s.phase == Phase::Roll && self.s.pending.is_empty() {
                let n = &mut self.counts[self.s.round as usize][self.s.passive as usize];
                let t = common::roll(&self.s, env, *n);
                *n += 1;
                self.s.apply_valid_roll_fast(&t);
                tree.reset();
            }
            if self.s.phase == Phase::End {
                return self.s;
            }
            let d = tree.decide(&self.s).unwrap();
            self.s.apply_legal_action_fast(d.candidates[d.best].0);
        }
    }
}
fn main() {
    let net = Model::load("models/zero-roll-s101-V74.bin");
    let mut changes = vec![];
    let mut probes = vec![];
    for seed in [9000056u64, 9000115] {
        let env = GameStreams::new(seed).env.next_u64();
        for mode in ["zero", "1000ms"] {
            let csv = std::fs::read_to_string(format!("docs/data/phase5b/phase5b-{mode}.csv")).unwrap();
            let fields: Vec<_> = csv
                .lines()
                .find(|r| r.starts_with(&format!("{seed},")))
                .unwrap()
                .split(',')
                .collect();
            let choices = fields.last().unwrap();
            let mut pos = Position {
                s: Solo.initial(),
                counts: [[0; 2]; 7],
            };
            let mut tree = Search::new(&net, Policy::ZeroRoll);
            let mut rng = FastRng::seed_from_u64(81000000 + seed - 9000000);
            let mut steps = vec![];
            let mut count = 0;
            loop {
                let rolls = pos.next(env, &mut tree);
                let s = pos.s;
                if s.phase == Phase::End {
                    assert_eq!(
                        Solo.final_score(&s).unwrap(),
                        fields[1].parse::<i32>().unwrap()
                    );
                    assert_eq!(steps.len() * 2, choices.len());
                    assert_eq!(count, fields[11].parse::<usize>().unwrap());
                    println!(
                        "{}",
                        json!({"seed":seed,"mode":mode,"steps":steps,"end":s,"rolls":rolls,"score":s.scores(),"foxes":count_foxes(&s)})
                    );
                    break;
                }
                let i = steps.len();
                let idx = usize::from_str_radix(&choices[2 * i..2 * i + 2], 16).unwrap();
                let d = tree.decide(&s).unwrap();
                let (a, v) = d.candidates[idx];
                let (b, w) = d.candidates[d.best];
                let k = if d.candidates.len() > 1 {
                    rng.next_u64()
                } else {
                    0
                };
                if a != b {
                    count += 1;
                    changes.push((seed, i + 1, pos, a, b, k));
                }
                if mode == "1000ms" && s.round == 6 && (s.phase == Phase::Pick || i == 38) {
                    let actions = d
                        .candidates
                        .iter()
                        .map(|&(x, q)| json!([x, q, pos.finish(x, env, &net).scores()]))
                        .collect::<Vec<_>>();
                    println!("{}", json!({"seed":seed,"n":i+1,"options":actions}));
                    if (seed == 9000056 && [33, 34, 36].contains(&(i + 1)))
                        || (seed == 9000115 && [35, 36].contains(&(i + 1)))
                    {
                        probes.push((seed, i + 1, pos, a, k));
                    }
                }
                let alt = if a != b {
                    Some([
                        pos.finish(a, env, &net).scores(),
                        pos.finish(b, env, &net).scores(),
                    ])
                } else {
                    None
                };
                pos.s = Solo.advance(&s, &Event::Action(a)).unwrap();
                steps.push(json!({"n":i+1,"state":s,"rolls":rolls,"action":a,"zero":b,"q":v,"max":w,"after":pos.s.scores(),"foxes":count_foxes(&pos.s),"alt":alt}));
            }
        }
    }
    std::thread::scope(|scope| {
        for (seed, n, pos, a, k) in probes {
            let model = &net;
            scope.spawn(move || {
                let mut tree = Search::new(model, Policy::ZeroRoll);
                let ans = tree
                    .one_roll(&pos.s, Budget::Time(std::time::Duration::from_secs(1)), k)
                    .unwrap();
                let mut candidates = ans.decision.candidates;
                candidates.sort_by(|x, y| y.1.total_cmp(&x.1));
                let mut results = vec![];
                for (x, q) in candidates.into_iter().take(3) {
                    let mut scores = vec![];
                    for j in 0..4096 {
                        let env = GameStreams::new(4300000000 + j).env.next_u64();
                        scores.push(Solo.final_score(&pos.finish(x, env, model)).unwrap());
                    }
                    results.push(json!([x, q, scores]));
                }
                println!("{}", json!({"seed":seed,"n":n,"actual":a,"probes":results}));
            });
        }
        for (seed, n, pos, a, b, key) in changes {
            let model = &net;
            scope.spawn(move || {
                let mut tree = Search::new(model, Policy::ZeroRoll);
                let mut estimates = vec![];
                for r in 0..5 {
                    let analysis = tree
                        .one_roll(
                            &pos.s,
                            Budget::Time(std::time::Duration::from_secs(1)),
                            key.wrapping_add(r * 100000000),
                        )
                        .unwrap();
                    let d = analysis.decision;
                    let q = |x| d.candidates.iter().find(|p| p.0 == x).unwrap().1;
                    estimates.push(json!([
                        analysis.completed,
                        q(a),
                        q(b),
                        d.candidates[d.best].0,
                        analysis.exact
                    ]));
                }
                let mut samples = vec![];
                for j in 0..2048 {
                    let env = GameStreams::new(4200000000 + j).env.next_u64();
                    samples.push(
                        [a, b].map(|x| Solo.final_score(&pos.finish(x, env, model)).unwrap()),
                    );
                }
                println!(
                    "{}",
                    json!({"seed":seed,"n":n,"estimates":estimates,"samples":samples})
                );
            });
        }
    });
}
