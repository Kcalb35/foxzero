use foxzero::{
    Engine,
    a0::{Features, Model, encode},
    rng::GameStreams,
    search::{Policy, Search},
    solo::{Action, Phase, Solo, State, Throw},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

mod common;
use common::roll;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Eval,
    Train,
    TrainDeviate { max_choice: u32 },
}

#[derive(Default)]
struct Batch {
    trace: Option<Vec<foxzero::Event<Action, Throw>>>,
    rows: Vec<u8>,
    scores: Vec<u16>,
    depth: usize,
    roll_ends: usize,
    decisions: usize,
    recorded: usize,
    greedy_games: usize,
    greedy_score_sum: u64,
    greedy_recorded: usize,
    deviate_games: usize,
    deviate_score_sum: u64,
    deviate_recorded: usize,
    deviated_games: usize,
    evaluations: usize,
    probes: Option<Vec<u8>>,
    round_sum: [f64; 6],
    round_n: [usize; 6],
    scores_by_area: [i64; 6],
    resources: [usize; 3],
}
impl Batch {
    fn game(
        &mut self,
        seed: u64,
        model: Option<&Model>,
        epsilon: u32,
        mode: Mode,
        zero_roll: bool,
        one: Option<(usize, u64)>,
    ) {
        let mut search = zero_roll
            .then(|| Search::new(model.expect("0-roll requires weights"), Policy::ZeroRoll));
        let mut streams = GameStreams::new(seed);
        let mut search_rng = one.map(|(_, k)| foxzero::rng::FastRng::seed_from_u64(k));
        let env = streams.env.next_u64();
        let mut s = Solo.initial();
        let mut samples = Vec::new();
        let mut counts = [[0; 2]; 7];
        let mut history = Vec::new();
        let mut seen = [false; 6];
        let (is_deviate_game, mut target_choice, mut recording) = match mode {
            Mode::Eval => (false, None, false),
            Mode::Train => (false, None, true),
            Mode::TrainDeviate { max_choice } => {
                let is_dev = model.is_some()
                    && epsilon > 0
                    && streams.policy.next_u32_bounded(100) < epsilon;
                if is_dev {
                    let target = streams.policy.next_u32_bounded(max_choice) as usize;
                    (true, Some(target), false)
                } else {
                    (false, None, true)
                }
            }
        };
        let mut choice_idx = 0usize;
        let mut deviated = false;
        for _ in 0..foxzero::sim::MAX_STEPS {
            if let Some(z) = Solo.final_score(&s) {
                self.scores.push(z as u16);
                for (sum, value) in self.scores_by_area.iter_mut().zip(s.scores()) {
                    *sum += i64::from(value);
                }
                self.resources[0] += foxzero::sim::count_foxes(&s) as usize;
                self.recorded += samples.len();
                if matches!(mode, Mode::TrainDeviate { .. }) {
                    if is_deviate_game {
                        self.deviate_games += 1;
                        self.deviate_score_sum += z as u64;
                        self.deviate_recorded += samples.len();
                        self.deviated_games += usize::from(deviated);
                    } else {
                        self.greedy_games += 1;
                        self.greedy_score_sum += z as u64;
                        self.greedy_recorded += samples.len();
                    }
                }
                for x in samples {
                    let x: Features = x;
                    self.rows.extend_from_slice(&x);
                    self.rows.extend_from_slice(&(z as u16).to_le_bytes());
                    self.rows.extend_from_slice(&seed.to_le_bytes());
                }
                return;
            }
            if s.phase == Phase::Roll && s.pending.is_empty() {
                let n = &mut counts[s.round as usize][s.passive as usize];
                let t = roll(&s, env, *n);
                *n += 1;
                s.apply_valid_roll_fast(&t);
                if let Some(tree) = &mut search {
                    tree.reset();
                }
                if let Some(trace) = &mut self.trace {
                    trace.push(foxzero::Event::Chance(t));
                }
                self.roll_ends += usize::from(s.phase == Phase::End);
                continue;
            }
            let list = s.action_list();
            let actions = list.as_slice();
            self.decisions += 1;
            let mut choice = 0;
            let mut best = f32::NEG_INFINITY;
            let features = |state: &State| {
                encode(state).unwrap_or_else(|err| {
                    let dump = format!("{err} seed={seed} {state:?} {history:?}");
                    std::fs::write(format!("failure-{seed}.txt"), &dump).unwrap();
                    panic!("{dump}")
                })
            };
            if let Some(tree) = &mut search {
                let d = if let Some((nodes, _)) = one.filter(|_| actions.len() > 1) {
                    tree.one_roll(
                        &s,
                        foxzero::search::Budget::Nodes(nodes),
                        search_rng.as_mut().unwrap().next_u64(),
                    )
                    .unwrap()
                    .decision
                } else {
                    tree.decide(&s).unwrap()
                };
                choice = d.best;
                best = d.candidates[choice].1;
                self.evaluations += d.stats.evaluations;
            } else if let Some(net) = model {
                for (i, &action) in actions.iter().enumerate() {
                    let undo = s.apply_action_undoable(action, false).unwrap();
                    if let Some(rows) = self.probes.as_mut() {
                        rows.push(i as u8);
                        rows.extend_from_slice(&features(&s));
                        rows.extend_from_slice(&Solo.final_score(&s).unwrap_or(-1).to_le_bytes());
                    }
                    let value = match Solo.final_score(&s) {
                        Some(z) => z as f32,
                        None => {
                            self.evaluations += 1;
                            net.score(&features(&s))
                        }
                    };
                    s.undo(&undo);
                    if value > best {
                        choice = i;
                        best = value;
                    }
                }
            }
            match mode {
                Mode::Eval | Mode::Train => {
                    if model.is_none()
                        || (epsilon > 0 && streams.policy.next_u32_bounded(100) < epsilon)
                    {
                        choice = streams.policy.next_u32_bounded(actions.len() as u32) as usize;
                    }
                }
                Mode::TrainDeviate { .. } => {
                    if model.is_none() {
                        choice = streams.policy.next_u32_bounded(actions.len() as u32) as usize;
                    } else if actions.len() > 1 {
                        if target_choice == Some(choice_idx) {
                            let pick = streams.policy.next_u32_bounded((actions.len() - 1) as u32)
                                as usize;
                            choice = if pick >= choice { pick + 1 } else { pick };
                            target_choice = None;
                            recording = true;
                            deviated = true;
                        }
                        choice_idx += 1;
                    }
                }
            }
            let a = actions[choice];
            let r = s.round as usize - 1;
            if model.is_some()
                && !seen[r]
                && !s.passive
                && s.phase == Phase::Pick
                && s.pending.is_empty()
                && s.attempts == 0
            {
                seen[r] = true;
                self.round_sum[r] += best as f64;
                self.round_n[r] += 1;
            }
            self.resources[1] += usize::from(a == Action::RollAgain);
            self.resources[2] +=
                usize::from(s.phase == Phase::Extras && matches!(a, Action::Take(..)));
            s.apply_legal_action_fast(a);
            if let Some(trace) = &mut self.trace {
                trace.push(foxzero::Event::Action(a));
            }
            self.depth = self.depth.max(s.pending.len());
            if recording && s.phase != Phase::End {
                samples.push(features(&s));
            }
            history.push(a);
        }
        panic!("step limit {seed}")
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let int16 = args.iter().any(|s| s == "--int16");
    let model = (args[1] != "-").then(|| {
        let m = Model::load(&args[1]);
        if int16 {
            m.into_int16().expect("INT16 unavailable")
        } else {
            m
        }
    });
    if args[2] == "trace" {
        let seed = args[3].parse().unwrap();
        let mut b = Batch {
            trace: Some(vec![]),
            ..Default::default()
        };
        b.game(seed, model.as_ref(), 0, Mode::Eval, false, None);
        let out = File::create_new(&args[4]).unwrap();
        serde_json::to_writer(
            out,
            &serde_json::json!({
                "seed":seed, "score":b.scores[0], "events":b.trace
            }),
        )
        .unwrap();
        return;
    }
    if args[2] == "candidates" {
        let mut b = Batch {
            probes: Some(Vec::new()),
            ..Default::default()
        };
        for seed in 9000000..9000100 {
            b.game(seed, model.as_ref(), 0, Mode::Eval, false, None);
        }
        std::fs::write(&args[3], b.probes.unwrap()).unwrap();
        return;
    }
    if args[2] == "check" {
        let net = model.unwrap();
        let data = std::fs::read(&args[3]).unwrap();
        let (rows, tail) = data.as_chunks::<160>();
        assert!(tail.is_empty());
        for row in rows {
            println!("{}", net.score(row));
        }
        return;
    }
    let one = args.iter().position(|s| s == "--one-roll").map(|i| {
        (
            args[i + 1].parse::<usize>().unwrap(),
            args[i + 2].parse::<u64>().unwrap(),
        )
    });
    let zero_roll = one.is_some() || args.iter().any(|s| s == "--zero-roll");
    let prefix = &args[2];
    let base: u64 = args[3].parse().unwrap();
    let games: usize = args[4].parse().unwrap();
    let epsilon: u32 = args[5].parse().unwrap();
    let threads: usize = args[6].parse().unwrap();
    let mode = match args[7].as_str() {
        "eval" => Mode::Eval,
        "train" => Mode::Train,
        "train-deviate" => {
            let max_choice: u32 = args
                .get(8)
                .filter(|s| !s.starts_with("--"))
                .map(|s| s.parse().unwrap())
                .unwrap_or(40);
            assert!(max_choice > 0);
            Mode::TrainDeviate { max_choice }
        }
        other => panic!("unknown mode {other}"),
    };
    assert!(threads > 0 && games > 0 && epsilon <= 100);
    let start = Instant::now();
    let mut scores = BufWriter::new(File::create(format!("{prefix}.scores")).unwrap());
    let mut rows = (mode != Mode::Eval)
        .then(|| BufWriter::new(File::create(format!("{prefix}.rows")).unwrap()));
    let mut roll_ends = 0;
    let mut stats = Batch::default();
    let (mut depth, mut decisions, mut evaluations) = (0, 0, 0);
    let net = model.as_ref();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut batch = Batch::default();
                    for i in games * t / threads..games * (t + 1) / threads {
                        batch.game(
                            base + i as u64,
                            net,
                            epsilon,
                            mode,
                            zero_roll,
                            one.map(|(n, k)| (n, k + i as u64)),
                        );
                    }
                    batch
                })
            })
            .collect();
        for h in handles {
            let b = h.join().unwrap();
            for i in 0..6 {
                stats.round_sum[i] += b.round_sum[i];
                stats.round_n[i] += b.round_n[i];
                stats.scores_by_area[i] += b.scores_by_area[i];
            }
            for i in 0..3 {
                stats.resources[i] += b.resources[i];
            }
            roll_ends += b.roll_ends;
            depth = depth.max(b.depth);
            decisions += b.decisions;
            evaluations += b.evaluations;
            stats.recorded += b.recorded;
            stats.greedy_games += b.greedy_games;
            stats.greedy_score_sum += b.greedy_score_sum;
            stats.greedy_recorded += b.greedy_recorded;
            stats.deviate_games += b.deviate_games;
            stats.deviate_score_sum += b.deviate_score_sum;
            stats.deviate_recorded += b.deviate_recorded;
            stats.deviated_games += b.deviated_games;
            for score in b.scores {
                scores.write_all(&score.to_le_bytes()).unwrap();
            }
            if let Some(writer) = &mut rows {
                writer.write_all(&b.rows).unwrap();
            }
        }
    });
    if let Some(writer) = &mut rows {
        writer.flush().unwrap();
    }
    scores.flush().unwrap();
    let mut output = serde_json::json!({
        "rules":Solo::RULES,"seed":base,"games":games,"epsilon_pct":epsilon,
        "threads":threads,"mode":args[7],"zero_roll":zero_roll,"one_roll":one,"int16":int16,"roll_ends":roll_ends,"max_depth":depth,
        "decisions":decisions,"recorded":stats.recorded,"evaluations":evaluations,
        "seconds":start.elapsed().as_secs_f64(),
        "round_sum":stats.round_sum,"round_n":stats.round_n,
        "area_sum":stats.scores_by_area,"resource_sum":stats.resources
    });
    if let Mode::TrainDeviate { max_choice } = mode {
        let obj = output.as_object_mut().unwrap();
        obj.insert("max_choice".into(), max_choice.into());
        obj.insert("greedy_games".into(), stats.greedy_games.into());
        obj.insert("greedy_score_sum".into(), stats.greedy_score_sum.into());
        obj.insert("greedy_recorded".into(), stats.greedy_recorded.into());
        obj.insert("deviate_games".into(), stats.deviate_games.into());
        obj.insert("deviate_score_sum".into(), stats.deviate_score_sum.into());
        obj.insert("deviate_recorded".into(), stats.deviate_recorded.into());
        obj.insert("deviated_games".into(), stats.deviated_games.into());
    }
    println!("{output}");
}
