use foxzero::sim::{BatchConfig, replay_seed, run_batch};
use foxzero::solo::{Log, Solo, State, Undo, random_game};
use std::{env, fs};

const RATING_LABELS: [&str; 9] = [
    "Try harder! (<140)",
    "Not bad... (140-159)",
    "Pretty good (160-179)",
    "Great result! (180-199)",
    "Hats off! (200-219)",
    "Impressive! (220-239)",
    "What a genius! (240-259)",
    "Are you Einstein? (260-280)",
    "You're so clever! (>280)",
];

fn print_log(log: &Log, score: i32) {
    for (i, step) in log.steps.iter().enumerate() {
        let s = &step.after;
        println!(
            "{} {:?} => round {} {:?} {:?}",
            i + 1,
            step.event,
            s.round,
            s.phase,
            s.scores()
        );
    }
    println!(
        "yellow blue green orange purple foxes: {:?} total={score}",
        log.state().scores()
    );
}

fn parse_threads(raw: &str) -> Result<usize, Box<dyn std::error::Error>> {
    if raw == "auto" {
        Ok(std::thread::available_parallelism()?.get())
    } else {
        let t: usize = raw.parse()?;
        if t == 0 {
            return Err("--threads must be >= 1 or auto".into());
        }
        Ok(t)
    }
}

fn run_bench_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = BatchConfig {
        games: 100_000,
        base_seed: 0,
        threads: 1,
        audit: false,
        undo_stride: 1,
    };
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--games" => {
                i += 1;
                cfg.games = args.get(i).ok_or("missing value for --games")?.parse()?;
            }
            "--threads" => {
                i += 1;
                cfg.threads = parse_threads(args.get(i).ok_or("missing value for --threads")?)?;
            }
            "--seed" => {
                i += 1;
                cfg.base_seed = args.get(i).ok_or("missing value for --seed")?.parse()?;
            }
            "--undo-stride" => {
                i += 1;
                cfg.undo_stride = args
                    .get(i)
                    .ok_or("missing value for --undo-stride")?
                    .parse()?;
            }
            "--audit" => cfg.audit = true,
            "--json" => as_json = true,
            flag => return Err(format!("unknown bench flag: {flag}").into()),
        }
        i += 1;
    }

    let report = run_batch(&cfg).map_err(|f| {
        format!(
            "simulation failed at seed={} step={} kind={:?}: {}\nhint: foxzero replay-seed {}",
            f.seed, f.step, f.kind, f.detail, f.seed
        )
    })?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!(
        "State size={} bytes, Undo size={} bytes",
        std::mem::size_of::<State>(),
        std::mem::size_of::<Undo>()
    );
    println!(
        "games={} base_seed={} threads={} audit={} undo_stride={} elapsed={:.4}s",
        report.games,
        report.base_seed,
        report.threads,
        report.audit,
        report.undo_stride,
        report.duration_secs
    );
    println!(
        "throughput: {:.0} games/s | {:.0} decisions/s | {:.0} steps/s",
        report.games_per_sec, report.decisions_per_sec, report.steps_per_sec
    );
    println!(
        "volume: total_decisions={} (avg {:.2}) | total_rolls={} (avg {:.2}) | total_steps={} (avg {:.2})",
        report.total_decisions,
        report.avg_decisions,
        report.total_rolls,
        report.avg_rolls,
        report.total_steps,
        report.avg_steps
    );
    println!(
        "score: mean={:.4} (95% CI [{:.4}, {:.4}], SE {:.4}) std={:.4}",
        report.mean_score, report.ci95_low, report.ci95_high, report.std_error, report.std_dev
    );
    println!(
        "percentiles: min={} p5={} p25={} p50={} p75={} p95={} p99={} max={}",
        report.min_score,
        report.p5,
        report.p25,
        report.p50,
        report.p75,
        report.p95,
        report.p99,
        report.max_score
    );
    let cm = report.category_means;
    println!(
        "categories: yellow={:.2} blue={:.2} green={:.2} orange={:.2} purple={:.2} foxes_pts={:.2} (avg_foxes={:.3})",
        cm[0], cm[1], cm[2], cm[3], cm[4], cm[5], report.avg_foxes
    );
    println!(
        "resources: avg_rerolls_used={:.3} avg_extras_used={:.3} avg_forced_passes={:.3}",
        report.avg_rerolls_used, report.avg_extras_used, report.avg_forced_passes
    );
    println!("ratings:");
    for (label, &count) in RATING_LABELS.iter().zip(&report.rating_counts) {
        let pct = if report.games > 0 {
            count as f64 * 100.0 / report.games as f64
        } else {
            0.0
        };
        println!("  {label:<28} {count:>8} ({pct:>6.3}%)");
    }
    if report.audit {
        println!(
            "audit: games_audited={} undo_steps_verified={} failures=0",
            report.games_audited, report.undo_steps_verified
        );
    }
    Ok(())
}

fn run_replay_seed_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let seed: u64 = args.first().ok_or("missing SEED for replay-seed")?.parse()?;
    let mut out_path: Option<&str> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("missing value for --out")?);
            }
            flag => return Err(format!("unknown replay-seed flag: {flag}").into()),
        }
        i += 1;
    }
    let log = replay_seed(seed).map_err(|f| {
        format!(
            "replay-seed failed at seed={} step={} kind={:?}: {}",
            f.seed, f.step, f.kind, f.detail
        )
    })?;
    let score = log.verify(&Solo).map_err(|e| format!("{e:?}"))?;
    if let Some(path) = out_path {
        let file = fs::File::create_new(path)?;
        serde_json::to_writer(file, &log)?;
    }
    print_log(&log, score);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("record") if args.len() == 3 => {
            let log = random_game(args[1].parse()?);
            let file = fs::File::create_new(&args[2])?;
            serde_json::to_writer(file, &log)?;
            let score = log.verify(&Solo).map_err(|e| format!("{e:?}"))?;
            print_log(&log, score);
        }
        Some("replay") if args.len() == 2 => {
            let log: Log = serde_json::from_slice(&fs::read(&args[1])?)?;
            let score = log.verify(&Solo).map_err(|e| format!("{e:?}"))?;
            print_log(&log, score);
        }
        Some("bench") => run_bench_cli(&args[1..])?,
        Some("replay-seed") => run_replay_seed_cli(&args[1..])?,
        _ => {
            return Err(
                "usage: foxzero record SEED FILE | replay FILE | bench [FLAGS] | replay-seed SEED [--out FILE]"
                    .into(),
            );
        }
    }
    Ok(())
}
