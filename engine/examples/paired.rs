mod common;
use foxzero::{
    Engine,
    a0::Model,
    rng::GameStreams,
    search::{Policy, Search, Stats, decide},
    solo::{Phase, Solo},
};
use std::{thread, time::Instant};

#[derive(Default)]
struct Game {
    z: i32,
    choices: String,
    times: Vec<u64>,
    stats: Stats,
    opening: f32,
}

fn play(seed: u64, net: &Model, policy: Policy, reuse: bool) -> Game {
    let env = GameStreams::new(seed).env.next_u64();
    let mut counts = [[0; 2]; 7];
    let mut s = Solo.initial();
    let mut g = Game::default();
    let mut search = reuse.then(|| Search::new(net, policy));
    for _ in 0..foxzero::sim::MAX_STEPS {
        if let Some(z) = Solo.final_score(&s) {
            g.z = z;
            return g;
        }
        if s.phase == Phase::Roll && s.pending.is_empty() {
            let n = &mut counts[s.round as usize][s.passive as usize];
            let t = common::roll(&s, env, *n);
            *n += 1;
            s.apply_valid_roll_fast(&t);
            if let Some(tree) = &mut search {
                tree.reset();
            }
            continue;
        }
        let start = Instant::now();
        let d = match &mut search {
            Some(tree) => tree.decide(&s),
            None => decide(&s, net, policy),
        }
        .unwrap();
        g.times.push(start.elapsed().as_nanos() as u64);
        let (a, v) = d.candidates[d.best];
        if g.times.len() == 1 {
            g.opening = v;
        }
        use std::fmt::Write;
        write!(g.choices, "{:02x}", d.best).unwrap();
        g.stats.nodes += d.stats.nodes;
        g.stats.evaluations += d.stats.evaluations;
        g.stats.hits += d.stats.hits;
        g.stats.depth = g.stats.depth.max(d.stats.depth);
        s.apply_legal_action_fast(a);
    }
    panic!("step limit: {seed}")
}

fn run(net: &Model, policy: Policy, seed: u64, n: usize, threads: usize, reuse: bool) -> Vec<Game> {
    let start = Instant::now();
    let games: Vec<Game> = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|i| {
                scope.spawn(move || {
                    (i * n / threads..(i + 1) * n / threads)
                        .map(|j| play(seed + j as u64, net, policy, reuse))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    let seconds = start.elapsed().as_secs_f64();
    let mut times: Vec<u64> = games.iter().flat_map(|g| g.times.iter().copied()).collect();
    times.sort_unstable();
    let count = times.len();
    let sum = |f: fn(&Game) -> usize| games.iter().map(f).sum::<usize>();
    eprintln!(
        "{}",
        serde_json::json!({
            "reuse":reuse,"policy":format!("{policy:?}"),"seconds":seconds,"decisions":count,
            "mean_ns":times.iter().sum::<u64>() as f64/count as f64,
            "p50_95_99_max_ns":([50,95,99,100]).map(|p|times[(count*p).div_ceil(100)-1]),
            "nodes":sum(|g|g.stats.nodes),"hits":sum(|g|g.stats.hits),"eval":sum(|g|g.stats.evaluations),
            "depth":games.iter().map(|g|g.stats.depth).max(),
            "opening_mse":games.iter().map(|g|(g.opening as f64-g.z as f64).powi(2)).sum::<f64>()/n as f64
        })
    );
    games
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        (5..=6).contains(&args.len()),
        "paired MODEL SEED GAMES THREADS [--fresh|--reuse]"
    );
    let net = Model::load(&args[1]);
    let seed = args[2].parse().unwrap();
    let n = args[3].parse().unwrap();
    let threads = args[4].parse().unwrap();
    assert!(threads > 0 && n > 1);
    if let Some(mode) = args.get(5) {
        assert!(matches!(mode.as_str(), "--fresh" | "--reuse"));
        let games = run(&net, Policy::ZeroRoll, seed, n, threads, mode == "--reuse");
        println!("seed,zero_roll,zero_choices");
        for (i, g) in games.iter().enumerate() {
            println!("{},{},{}", seed + i as u64, g.z, g.choices);
        }
        return;
    }
    let base = run(&net, Policy::Greedy, seed, n, threads, false);
    let zero = run(&net, Policy::ZeroRoll, seed, n, threads, true);
    println!("seed,greedy,zero_roll,greedy_choices,zero_choices");
    let mut delta = Vec::new();
    for (i, (a, b)) in base.iter().zip(&zero).enumerate() {
        println!(
            "{},{},{},{},{}",
            seed + i as u64,
            a.z,
            b.z,
            a.choices,
            b.choices
        );
        delta.push((b.z - a.z) as f64);
    }
    let mean = delta.iter().sum::<f64>() / n as f64;
    let half = 1.96
        * (delta.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ((n - 1) as f64 * n as f64))
            .sqrt();
    let score = |games: &[Game]| games.iter().map(|g| g.z as f64).sum::<f64>() / n as f64;
    eprintln!(
        "n={n} greedy={} zero={} delta={mean} CI95=[{},{}]",
        score(&base),
        score(&zero),
        mean - half,
        mean + half
    );
}
