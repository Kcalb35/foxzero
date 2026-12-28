//! Batch self-play, parity checks and fixed-seed evaluation.
mod common;
use foxzero::{
    Engine,
    reach::{self, Budget, Net, Planner, Tree, boundary, encode},
    rng::{FastRng, GameStreams},
    solo::{Phase, Solo},
};
use serde_json::json;
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

#[derive(Default)]
struct Batch {
    rows: Vec<u8>,
    pairs: Vec<u8>,
    results: String,
    n: usize,
    decisions: usize,
    multi: usize,
    roll_count: usize,
    z: usize,
    won: usize,
    ns: u64,
    evals: u64,
    nodes: u64,
    draws: u64,
    stops: u64,
    batches: u64,
}

struct Config {
    margin: bool,
    premium: f32,
    train: bool,
    eps: u32,
    deviation: u32,
    budget: Option<Budget>,
    search: u64,
    paired: u32,
}

// An auxiliary training target only. Both branches are evaluated with an
// independent synthetic throw. Never touch the environment RNG, and never
// allow these values to change the action on the actual trajectory.
struct Fork<'a> {
    tree: Tree<'a>,
    premium: f32,
    margin: bool,
}
impl Fork<'_> {
    fn record(
        &mut self,
        main: &mut Tree,
        current: &foxzero::solo::State,
        rng: &mut FastRng,
        game: u64,
        out: &mut Vec<u8>,
    ) {
        let f = main.alternatives();
        if f.len() < 2 {
            return;
        }
        let cmp = |a: &(_, foxzero::reach::Value), b: &(_, foxzero::reach::Value)| {
            b.1.utility(self.premium)
                .total_cmp(&a.1.utility(self.premium))
        };
        let n = f.len().min(7);
        if f.len() > n {
            f.select_nth_unstable_by(n, cmp);
        }
        let short = &mut f[..n];
        short.sort_by(cmp);
        let first = if short[0].0 == *current { 1 } else { 0 };
        let j = first + rng.next_u32_bounded((n - first) as u32) as usize;
        let other = if short[j].0 == *current {
            short[0].0
        } else {
            short[j].0
        };
        if other == *current {
            return;
        }
        let mut faces = [0; 6];
        for v in &mut faces {
            *v = rng.next_u32_bounded(6) as u8 + 1;
        }
        let mut order = [0, 1, 2, 3, 4, 5];
        rng.shuffle_6(&mut order);
        self.tree.reset();
        for mut s in [*current, other] {
            out.extend_from_slice(&reach::features(&s, self.margin));
            let roll = foxzero::solo::Throw {
                faces: std::array::from_fn(|i| if s.pool & (1 << i) != 0 { faces[i] } else { 0 }),
                proximity: s.passive.then_some(order),
            };
            s.apply_valid_roll_fast(&roll);
            let v = self.tree.evaluate(&s);
            out.extend_from_slice(&v.score.to_le_bytes());
            out.extend_from_slice(&v.win.to_le_bytes());
        }
        out.extend_from_slice(&game.to_le_bytes());
    }
}

impl Batch {
    fn game(
        &mut self,
        seed: u64,
        cfg: &Config,
        tree: &mut Option<Tree>,
        search: &mut Option<Planner>,
        fork: &mut Option<Fork>,
        stream: u64,
    ) {
        use std::fmt::Write;
        let mut streams = GameStreams::new(seed);
        let mut random = FastRng::seed_from_u64(stream);
        let mut search_key = 0;
        let env = streams.env.next_u64();
        let rng = &mut streams.policy;
        let mut s = Solo.initial();
        let mut rolls = [[0; 2]; 7];
        let mut steps = 0;
        let mut free = 0;
        let mut ns = 0u64;
        let mut peak = 0u64;
        let mut turn = 0;
        let mut history = Vec::with_capacity(32);
        let mut deviate = cfg.deviation > 0 && rng.next_u32_bounded(100) < cfg.deviation;
        let at = if deviate {
            rng.next_u32_bounded(27)
        } else {
            u32::MAX
        };
        let mut dead = 0;
        let mut trace = Vec::new();
        for _ in 0..foxzero::sim::MAX_STEPS {
            if s.phase == Phase::End {
                break;
            }
            if boundary(&s) {
                if cfg.train && !deviate {
                    history.push(reach::features(&s, cfg.margin));
                    if let Some(sampler) = fork {
                        if random.next_u32_bounded(100) < cfg.paired {
                            sampler.record(
                                tree.as_mut().unwrap(),
                                &s,
                                &mut random,
                                seed,
                                &mut self.pairs,
                            );
                        }
                    }
                }
                if !cfg.train && dead == 0 && encode(&s)[reach::LIVE] == 0 {
                    dead = s.round;
                }
                if let Some(tree) = tree {
                    tree.reset();
                }
                if let Some(p) = search {
                    search_key = random.next_u64();
                    p.reset();
                }
                let n = &mut rolls[s.round as usize][s.passive as usize];
                let t = common::roll(&s, env, *n);
                *n += 1;
                self.roll_count += 1;
                s.apply_valid_roll_fast(&t);
                continue;
            }
            let start = Instant::now();
            let list = s.action_list();
            let actions = list.as_slice();
            let mut i = 0;
            if actions.len() > 1 {
                free += 1;
                i = if tree.is_none() || (cfg.eps > 0 && rng.next_u32_bounded(100) < cfg.eps) {
                    rng.next_u32_bounded(actions.len() as u32) as usize
                } else {
                    let j = if let Some(p) = search {
                        p.decide(&s, search_key).best
                    } else {
                        tree.as_mut().unwrap().decide(&s).best
                    };
                    if turn == at && deviate {
                        deviate = false;
                        let k = rng.next_u32_bounded(actions.len() as u32 - 1) as usize;
                        k + (k >= j) as usize
                    } else {
                        j
                    }
                };
                turn += 1;
            }
            let time = start.elapsed().as_nanos() as u64;
            ns += time;
            peak = peak.max(time);
            if !cfg.train {
                trace.push(time);
            }
            steps += 1;
            s.apply_legal_action_fast(actions[i]);
        }
        let z = Solo.final_score(&s).unwrap();
        let score = z as usize;
        assert!(
            score <= 280 || dead == 0,
            "seed {seed}, false prune R{dead}"
        );
        for x in history {
            assert!(
                score <= 280 || x[reach::LIVE] != 0,
                "seed {seed}, false prune"
            );
            self.rows.extend_from_slice(&x);
            self.rows.extend_from_slice(&(z as u16).to_le_bytes());
            self.rows.extend_from_slice(&seed.to_le_bytes());
        }
        let [y, b, g, o, p, f] = s.scores();
        write!(&mut self.results,"{seed},{score},{y},{b},{g},{o},{p},{f},{},{},{},{},{},{dead},{steps},{free},{ns},{peak},",
            s.yellow,s.blue,s.green,s.orange.len(),s.purple.len()).unwrap();
        for (i, t) in trace.iter().enumerate() {
            if i != 0 {
                self.results.push('|');
            }
            write!(&mut self.results, "{t}").unwrap();
        }
        self.results.push('\n');
        self.n += 1;
        self.z += score;
        self.won += (z > 280) as usize;
        self.decisions += steps;
        self.multi += free;
        self.ns += ns;
    }
}

// Reuse only real returns from archived training games. Reconstruct visible
// chance boundaries and verify a byte-for-byte round trip through A0.
fn import(path: &str, out: &str) {
    let mut file = BufWriter::new(File::create_new(out).unwrap());
    let data = std::fs::read(path).unwrap();
    let (rows, tail) = data.as_chunks::<170>();
    assert!(tail.is_empty());
    let mut n = 0;
    for r in rows {
        if r[7] != 1 || r[136..160].iter().any(|&v| v != 0) {
            continue;
        }
        let one = |x: &[u8]| x.iter().position(|&v| v == 1).unwrap() as u8;
        let bits = |x: &[u8]| x.iter().rev().fold(0u16, |acc, &v| (acc << 1) | v as u16);
        let mut s = Solo.initial();
        s.round = one(&r[..6]) + 1;
        s.passive = r[6] == 1;
        s.attempts = r[11];
        s.pool = 0;
        for d in 0..6 {
            let k = 13 + 10 * d;
            s.dice[d] = one(&r[k..k + 7]);
            s.pool |= r[k + 7] << d;
            s.tray |= r[k + 8] << d;
            s.used |= r[k + 9] << d;
        }
        s.yellow = bits(&r[73..89]);
        s.blue = bits(&r[89..100]);
        s.green = one(&r[100..112]);
        for &v in &r[112..123] {
            if v != 0 {
                s.orange.push(v);
            }
        }
        for &v in &r[123..134] {
            if v != 0 {
                s.purple.push(v);
            }
        }
        s.rerolls = r[134];
        s.extras = r[135];
        assert_eq!(&foxzero::a0::encode(&s).unwrap(), &r[..160]);
        let x = reach::features(&s, true);
        let z = u16::from_le_bytes([r[160], r[161]]);
        assert!(z <= 280 || x[reach::LIVE] != 0);
        file.write_all(&x).unwrap();
        file.write_all(&r[160..]).unwrap();
        n += 1;
    }
    file.flush().unwrap();
    println!("{n}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    reach::prepare();
    if args[1] == "import" {
        return import(&args[2], &args[3]);
    }
    let net = (args[1] != "-").then(|| Net::from_bytes(&std::fs::read(&args[1]).unwrap()));
    if args[2] == "check" {
        let data = std::fs::read(&args[3]).unwrap();
        let (rows, tail) = data.as_chunks::<256>();
        assert!(tail.is_empty());
        for x in rows {
            let v = net.as_ref().unwrap().predict(x);
            println!("{} {}", v.score, v.win);
        }
        return;
    }
    let path = &args[2];
    let base = args[3].parse::<u64>().unwrap();
    let games = args[4].parse::<usize>().unwrap();
    let threads = args[5].parse::<usize>().unwrap();
    let cfg = Config {
        margin: net.as_ref().is_some_and(|m| m.margin),
        premium: args[6].parse().unwrap(),
        train: args[7] == "train",
        eps: args[8].parse().unwrap(),
        deviation: args[9].parse().unwrap(),
        paired: if args.get(10).is_some_and(|s| s == "fork") {
            args[11].parse().unwrap()
        } else {
            0
        },
        budget: (args.len() > 10 && args[10] != "fork").then(|| Budget {
            width: args[10].parse().unwrap(),
            samples: args[11].parse().unwrap(),
            depth: args[12].parse().unwrap(),
            nodes: args[13].parse().unwrap(),
            prior: args[14].parse().unwrap(),
            endgame: args.get(16).map(|v| v.parse().unwrap()).unwrap_or(0),
        }),
        search: args
            .get(if args.get(10).is_some_and(|s| s == "fork") {
                12
            } else {
                15
            })
            .map(|v| v.parse().unwrap())
            .unwrap_or(97000000000u64),
    };
    assert!(threads > 0 && games > 0 && cfg.eps <= 100 && cfg.deviation <= 100);
    assert!(
        cfg.paired == 0
            || (cfg.paired <= 100 && cfg.train && net.is_some() && cfg.budget.is_none())
    );
    assert!(
        cfg.train || (args[7] == "eval" && net.is_some() && cfg.eps == 0 && cfg.deviation == 0)
    );
    let mut csv = BufWriter::new(File::create_new(format!("{path}.csv")).unwrap());
    writeln!(
        csv,
        "seed,score,y,b,g,o,p,fox,ygrid,bgrid,green,orange,purple,dead,steps,multi,ns,peak_ns,times"
    )
    .unwrap();
    let mut file = cfg
        .train
        .then(|| BufWriter::new(File::create_new(format!("{path}.rows")).unwrap()));
    let mut total = Batch::default();
    let mut rows = 0;
    let mut pairs = 0;
    let mut pair_file = (cfg.paired > 0)
        .then(|| BufWriter::new(File::create_new(format!("{path}.pairs")).unwrap()));
    let start = Instant::now();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|k| {
                let cfg = &cfg;
                let net = &net;
                scope.spawn(move || {
                    let mut part = Batch::default();
                    let mut tree = net.as_ref().map(|net| Tree::new(net, cfg.premium));
                    let mut fork = (cfg.paired > 0).then(|| {
                        tree.as_mut().unwrap().collect_boundaries();
                        Fork {
                            tree: Tree::new(net.as_ref().unwrap(), cfg.premium),
                            premium: cfg.premium,
                            margin: cfg.margin,
                        }
                    });
                    let mut planner = cfg
                        .budget
                        .map(|b| Planner::new(net.as_ref().unwrap(), cfg.premium, b));
                    for i in games * k / threads..games * (k + 1) / threads {
                        part.game(
                            base + i as u64,
                            cfg,
                            &mut tree,
                            &mut planner,
                            &mut fork,
                            cfg.search + i as u64,
                        );
                    }
                    if let Some(t) = tree {
                        part.evals = t.evaluations;
                        part.nodes = t.nodes;
                    }
                    if let Some(f) = fork {
                        part.evals += f.tree.evaluations;
                        part.nodes += f.tree.nodes;
                    }
                    if let Some(p) = planner {
                        part.evals = p.base.evaluations + p.sim.evaluations;
                        part.nodes = p.base.nodes + p.sim.nodes;
                        part.stops = p.stops;
                        part.batches = p.batches;
                        part.draws = p.draws;
                    }
                    part
                })
            })
            .collect();
        for h in handles {
            let p = h.join().unwrap();
            csv.write_all(p.results.as_bytes()).unwrap();
            if let Some(f) = &mut file {
                f.write_all(&p.rows).unwrap();
            }
            rows += p.rows.len() / 266;
            if let Some(f) = &mut pair_file {
                f.write_all(&p.pairs).unwrap();
            }
            pairs += p.pairs.len() / 536;
            total.n += p.n;
            total.z += p.z;
            total.won += p.won;
            total.decisions += p.decisions;
            total.multi += p.multi;
            total.ns += p.ns;
            total.roll_count += p.roll_count;
            total.evals += p.evals;
            total.nodes += p.nodes;
            total.stops += p.stops;
            total.batches += p.batches;
            total.draws += p.draws;
        }
    });
    csv.flush().unwrap();
    if let Some(f) = &mut pair_file {
        f.flush().unwrap();
    }
    if let Some(f) = &mut file {
        f.flush().unwrap();
    }
    assert_eq!(total.n, games);
    println!(
        "{}",
        json!({"version":if cfg.margin {reach::MARGIN_VERSION} else {reach::VERSION},"seed":base,"games":games,"rows":rows,
        "mean":total.z as f64/games as f64,"win":total.won as f64/games as f64,
        "steps":total.decisions,"multi":total.multi,"rolls":total.roll_count,"nodes":total.nodes,"pairs":pairs,
        "stops":total.stops,"batches":total.batches,"draws":total.draws,
        "evals":total.evals,"us":total.ns as f64/1000./total.decisions as f64,"seconds":start.elapsed().as_secs_f64()})
    );
}
