mod common;
use foxzero::{
    Engine,
    a0::Model,
    rng::{FastRng, GameStreams},
    search::{Budget, Policy, Search},
    solo::{Phase, Solo},
};
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let num = |i: usize| args[i].parse::<usize>().unwrap();
    assert!(
        args.len() >= 7
            && args[7..]
                .iter()
                .all(|s| matches!(s.as_str(), "--int16" | "--no-roll-cache")),
        "expectimax MODEL FIRST N THREADS greedy|zero|10ms|32samp|50000nodes SEARCH_SEED [--int16] [--no-roll-cache]"
    );
    let model = Model::load(&args[1]);
    let model = if args[7..].iter().any(|s| s == "--int16") {
        model.into_int16().expect("INT16 unavailable")
    } else {
        model
    };
    let reuse = !args[7..].iter().any(|s| s == "--no-roll-cache");
    let first = num(2);
    let n = num(3);
    let workers = num(4);
    let mode = &args[5];
    let base = num(6);
    let budget = match mode.as_str() {
        "zero" | "greedy" => None,
        m if m.ends_with("ms") => Some(Budget::Time(Duration::from_millis(
            m.trim_end_matches("ms").parse().unwrap(),
        ))),
        m if m.ends_with("nodes") => {
            Some(Budget::Nodes(m.trim_end_matches("nodes").parse().unwrap()))
        }
        m => Some(Budget::Samples(
            m.strip_suffix("samp").unwrap().parse().unwrap(),
        )),
    };
    assert!(n > 0 && workers > 0);
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    println!(
        "seed,score,decisions,ns,max_ns,over_ns,fallback,exact,throws,nodes,eval,changed,completed,interrupted,choices"
    );
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= n {
                        break;
                    }
                    play(&model, mode, budget, first + j, base + j, reuse);
                }
            });
        }
    });
    eprintln!("{mode} {}s", start.elapsed().as_secs_f64());
}

fn play(
    model: &Model,
    mode: &str,
    budget: Option<Budget>,
    game: usize,
    search_seed: usize,
    reuse: bool,
) {
    let seed = game as u64;
    let mut rng = FastRng::seed_from_u64(search_seed as u64);
    let env = GameStreams::new(seed).env.next_u64();
    let mut counts = [[0; 2]; 7];
    let mut s = Solo.initial();
    let mut tree = Search::new(
        model,
        if mode == "greedy" {
            Policy::Greedy
        } else {
            Policy::ZeroRoll
        },
    );
    tree.set_roll_cache(reuse);
    let mut times = vec![];
    let (mut over, mut fallback, mut exact, mut throws) = (0, 0, 0, 0);
    let (mut nodes, mut eval, mut changed, mut completed, mut interrupted) = (0, 0, 0, 0, 0);
    let mut choices = String::new();
    for _ in 0..foxzero::sim::MAX_STEPS {
        if s.phase == Phase::End {
            break;
        }
        if s.phase == Phase::Roll && s.pending.is_empty() {
            let i = &mut counts[s.round as usize][s.passive as usize];
            let t = common::roll(&s, env, *i);
            *i += 1;
            s.apply_valid_roll_fast(&t);
            tree.reset();
            continue;
        }
        let now = Instant::now();
        let d = if let Some(b) = budget.filter(|_| s.action_list().len() > 1) {
            let a = tree.one_roll(&s, b, rng.next_u64()).unwrap();
            times.push(now.elapsed().as_nanos());
            if let Budget::Time(t) = b {
                over += times.last().unwrap().saturating_sub(t.as_nanos());
            }
            fallback += usize::from(a.completed == 0);
            exact += usize::from(a.exact);
            completed += a.completed;
            interrupted += usize::from(a.interrupted);
            throws += a.throws;
            changed += usize::from(a.decision.best != tree.decide(&s).unwrap().best);
            a.decision
        } else {
            let d = tree.decide(&s).unwrap();
            times.push(now.elapsed().as_nanos());
            d
        };
        nodes += d.stats.nodes;
        eval += d.stats.evaluations;
        use std::fmt::Write;
        write!(choices, "{:02x}", d.best).unwrap();
        s.apply_legal_action_fast(d.candidates[d.best].0);
    }
    println!(
        "{seed},{},{},{},{},{over},{fallback},{exact},{throws},{nodes},{eval},{changed},{completed},{interrupted},{choices}",
        Solo.final_score(&s).unwrap(),
        times.len(),
        times.iter().sum::<u128>(),
        times.iter().max().unwrap()
    );
}
