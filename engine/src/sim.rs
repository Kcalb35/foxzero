use crate::rng::GameStreams;
use crate::solo::{Action, ActionList, Log, Phase, Solo, State, Throw, random_game};
use crate::{Engine, Event};
use serde::Serialize;
use std::time::Instant;

pub const MAX_STEPS: usize = 256;
pub const MAX_SCORE: usize = 624;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GameSummary {
    pub seed: u64,
    pub total_score: i32,
    pub scores: [i32; 6],
    pub foxes: u8,
    pub steps: u16,
    pub decisions: u16,
    pub rolls: u16,
    pub rerolls_used: u8,
    pub extras_used: u8,
    pub forced_passes: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FailureKind {
    StepLimitExceeded,
    InvariantViolation,
    DuplicateBonus,
    ResourceConservation,
    IllegalGeneratedAction,
    DuplicateGeneratedAction,
    EmptyActionList,
    UndoMismatch,
    AdvanceMismatch,
    ReplayVerification,
    InvalidTerminalState,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SimFailure {
    pub seed: u64,
    pub step: usize,
    pub kind: FailureKind,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BatchConfig {
    pub games: usize,
    pub base_seed: u64,
    pub threads: usize,
    pub audit: bool,
    pub undo_stride: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BatchReport {
    pub games: usize,
    pub base_seed: u64,
    pub threads: usize,
    pub audit: bool,
    pub undo_stride: usize,
    pub duration_secs: f64,
    pub games_per_sec: f64,
    pub decisions_per_sec: f64,
    pub steps_per_sec: f64,
    pub total_decisions: u64,
    pub total_rolls: u64,
    pub total_steps: u64,
    pub avg_decisions: f64,
    pub avg_rolls: f64,
    pub avg_steps: f64,
    pub mean_score: f64,
    pub std_dev: f64,
    pub std_error: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub min_score: i32,
    pub p5: i32,
    pub p25: i32,
    pub p50: i32,
    pub p75: i32,
    pub p95: i32,
    pub p99: i32,
    pub max_score: i32,
    pub category_means: [f64; 6],
    pub avg_foxes: f64,
    pub avg_rerolls_used: f64,
    pub avg_extras_used: f64,
    pub avg_forced_passes: f64,
    /// Official solo rating counts:
    /// `<140`, `140-159`, `160-179`, `180-199`, `200-219`, `220-239`, `240-259`, `260-280`, `>280`.
    pub rating_counts: [u64; 9],
    pub games_audited: u64,
    pub undo_steps_verified: u64,
}

#[inline]
fn full(bits: u16, mask: u16) -> bool {
    bits & mask == mask
}

#[inline]
pub fn count_foxes(s: &State) -> u8 {
    (full(s.yellow, 0xf000) as u8)
        + (full(s.blue, 0x780) as u8)
        + ((s.green >= 7) as u8)
        + ((s.orange.len() >= 8) as u8)
        + ((s.purple.len() >= 7) as u8)
}

/// 29-bit mask of all bonus sources earned so far (excluding the initial free reroll).
#[inline]
pub fn bonus_triggers(s: &State) -> u32 {
    let mut m = 0u32;
    if s.round >= 2 {
        m |= 1 << 0;
    }
    if s.round >= 3 {
        m |= 1 << 1;
    }
    if s.round >= 4 {
        m |= 1 << 2;
    }
    if full(s.yellow, 0x000f) {
        m |= 1 << 3;
    }
    if full(s.yellow, 0x00f0) {
        m |= 1 << 4;
    }
    if full(s.yellow, 0x0f00) {
        m |= 1 << 5;
    }
    if full(s.yellow, 0x8421) {
        m |= 1 << 6;
    }
    if full(s.blue, 0x0007) {
        m |= 1 << 7;
    }
    if full(s.blue, 0x0078) {
        m |= 1 << 8;
    }
    if full(s.blue, 0x0088) {
        m |= 1 << 9;
    }
    if full(s.blue, 0x0111) {
        m |= 1 << 10;
    }
    if full(s.blue, 0x0222) {
        m |= 1 << 11;
    }
    if full(s.blue, 0x0444) {
        m |= 1 << 12;
    }
    if s.green >= 4 {
        m |= 1 << 13;
    }
    if s.green >= 6 {
        m |= 1 << 14;
    }
    if s.green >= 9 {
        m |= 1 << 15;
    }
    if s.green >= 10 {
        m |= 1 << 16;
    }
    let olen = s.orange.len();
    if olen >= 3 {
        m |= 1 << 17;
    }
    if olen >= 5 {
        m |= 1 << 18;
    }
    if olen >= 6 {
        m |= 1 << 19;
    }
    if olen >= 10 {
        m |= 1 << 20;
    }
    let plen = s.purple.len();
    if plen >= 3 {
        m |= 1 << 21;
    }
    if plen >= 4 {
        m |= 1 << 22;
    }
    if plen >= 5 {
        m |= 1 << 23;
    }
    if plen >= 6 {
        m |= 1 << 24;
    }
    if plen >= 8 {
        m |= 1 << 25;
    }
    if plen >= 9 {
        m |= 1 << 26;
    }
    if plen >= 10 {
        m |= 1 << 27;
    }
    if plen >= 11 {
        m |= 1 << 28;
    }
    m
}

#[inline]
pub fn earned_rerolls(mask: u32) -> u32 {
    const REROLL_BITS: u32 = (1 << 1) | (1 << 9) | (1 << 16) | (1 << 17) | (1 << 21) | (1 << 25);
    (mask & REROLL_BITS).count_ones()
}

#[inline]
pub fn earned_extras(mask: u32) -> u32 {
    const EXTRA_BITS: u32 =
        (1 << 0) | (1 << 6) | (1 << 12) | (1 << 13) | (1 << 19) | (1 << 23) | (1 << 28);
    (mask & EXTRA_BITS).count_ones()
}

#[inline]
fn fail(seed: u64, step: usize, kind: FailureKind, detail: impl Into<String>) -> SimFailure {
    SimFailure {
        seed,
        step,
        kind,
        detail: detail.into(),
    }
}

/// Zero-allocation fast uniform random rollout using independent env/policy streams.
pub fn simulate_game(seed: u64) -> Result<GameSummary, SimFailure> {
    let mut streams = GameStreams::new(seed);
    let mut state = Solo.initial();
    let mut steps = 0u16;
    let mut decisions = 0u16;
    let mut rolls = 0u16;
    let mut rerolls_used = 0u8;
    let mut extras_used = 0u8;
    let mut forced_passes = 0u8;
    let mut actions = ActionList::new();

    while state.phase != Phase::End {
        if usize::from(steps) >= MAX_STEPS {
            return Err(fail(
                seed,
                usize::from(steps) + 1,
                FailureKind::StepLimitExceeded,
                format!("exceeded {MAX_STEPS} steps"),
            ));
        }
        if let Some(t) = state.sample_fast(&mut streams.env) {
            state.apply_valid_roll_and_fill(&t, &mut actions);
            rolls += 1;
        } else {
            debug_assert_eq!(actions.as_slice(), state.action_list().as_slice());
            if actions.is_empty() {
                return Err(fail(
                    seed,
                    usize::from(steps) + 1,
                    FailureKind::EmptyActionList,
                    format!("no legal actions in state {state:?}"),
                ));
            }
            let idx = streams.policy.next_u32_bounded(actions.len() as u32) as usize;
            let a = actions[idx];
            if state.pending.is_empty() {
                match (state.phase, a) {
                    (Phase::Pick, Action::RollAgain) => rerolls_used += 1,
                    (Phase::Pick, Action::Finish) => forced_passes += 1,
                    (Phase::Extras, Action::Take(..)) => extras_used += 1,
                    _ => (),
                }
            }
            state.apply_legal_action_and_fill(a, &mut actions);
            decisions += 1;
        }
        steps += 1;
    }

    let scores = state.scores();
    let total_score: i32 = scores.iter().sum();
    Ok(GameSummary {
        seed,
        total_score,
        scores,
        foxes: count_foxes(&state),
        steps,
        decisions,
        rolls,
        rerolls_used,
        extras_used,
        forced_passes,
    })
}

fn check_monotonic(seed: u64, step: usize, before: &State, after: &State) -> Result<(), SimFailure> {
    if (before.yellow & !after.yellow) != 0 {
        return Err(fail(
            seed,
            step,
            FailureKind::InvariantViolation,
            format!("yellow lost bits: {:#x} -> {:#x}", before.yellow, after.yellow),
        ));
    }
    if (before.blue & !after.blue) != 0 {
        return Err(fail(
            seed,
            step,
            FailureKind::InvariantViolation,
            format!("blue lost bits: {:#x} -> {:#x}", before.blue, after.blue),
        ));
    }
    if after.green < before.green {
        return Err(fail(
            seed,
            step,
            FailureKind::InvariantViolation,
            format!("green decreased: {} -> {}", before.green, after.green),
        ));
    }
    if after.orange.len() < before.orange.len()
        || (0..before.orange.len()).any(|i| before.orange.get(i) != after.orange.get(i))
    {
        return Err(fail(
            seed,
            step,
            FailureKind::InvariantViolation,
            format!("orange prefix mutated: {:?} -> {:?}", before.orange, after.orange),
        ));
    }
    if after.purple.len() < before.purple.len()
        || (0..before.purple.len()).any(|i| before.purple.get(i) != after.purple.get(i))
    {
        return Err(fail(
            seed,
            step,
            FailureKind::InvariantViolation,
            format!("purple prefix mutated: {:?} -> {:?}", before.purple, after.purple),
        ));
    }
    Ok(())
}

/// Full invariant, bonus-conservation, action-legality, and optional execute/undo audit.
pub fn audit_game(seed: u64, check_undo: bool) -> Result<(GameSummary, u64), SimFailure> {
    let mut streams = GameStreams::new(seed);
    let mut state = Solo.initial();
    let mut steps = 0usize;
    let mut decisions = 0u16;
    let mut rolls = 0u16;
    let mut passive_rolls = 0u8;
    let mut rerolls_used = 0u8;
    let mut extras_used = 0u8;
    let mut forced_passes = 0u8;
    let mut undo_steps_verified = 0u64;
    let mut prev_triggers = bonus_triggers(&state);

    if let Err(err) = state.check_invariants() {
        return Err(fail(seed, 0, FailureKind::InvariantViolation, err));
    }

    while state.phase != Phase::End {
        if steps >= MAX_STEPS {
            return Err(fail(
                seed,
                steps + 1,
                FailureKind::StepLimitExceeded,
                format!("exceeded {MAX_STEPS} steps"),
            ));
        }
        let step_no = steps + 1;
        let before = state;
        if let Err(err) = before.check_invariants() {
            return Err(fail(seed, step_no, FailureKind::InvariantViolation, err));
        }

        let event: Event<Action, Throw> = if let Some(t) = before.sample_fast(&mut streams.env) {
            if !before.action_list().is_empty() {
                return Err(fail(
                    seed,
                    step_no,
                    FailureKind::IllegalGeneratedAction,
                    "roll state unexpectedly exposes actions",
                ));
            }
            if let Err(err) = before.validate_throw(&t) {
                return Err(fail(seed, step_no, FailureKind::IllegalGeneratedAction, err));
            }
            rolls += 1;
            if t.proximity.is_some() {
                passive_rolls += 1;
            }
            Event::Chance(t)
        } else {
            let actions = before.action_list();
            if actions.is_empty() {
                return Err(fail(
                    seed,
                    step_no,
                    FailureKind::EmptyActionList,
                    format!("no legal actions in {before:?}"),
                ));
            }
            if actions.as_slice() != before.actions().as_slice() {
                return Err(fail(
                    seed,
                    step_no,
                    FailureKind::IllegalGeneratedAction,
                    "action_list() diverged from actions()",
                ));
            }
            for i in 0..actions.len() {
                let a = actions[i];
                if !before.is_legal(a) {
                    return Err(fail(
                        seed,
                        step_no,
                        FailureKind::IllegalGeneratedAction,
                        format!("generated action {a:?} failed is_legal"),
                    ));
                }
                for j in (i + 1)..actions.len() {
                    if a == actions[j] {
                        return Err(fail(
                            seed,
                            step_no,
                            FailureKind::DuplicateGeneratedAction,
                            format!("duplicate action {a:?}"),
                        ));
                    }
                }
            }
            let idx = streams.policy.next_u32_bounded(actions.len() as u32) as usize;
            let a = actions[idx];
            if before.pending.is_empty() {
                match (before.phase, a) {
                    (Phase::Pick, Action::RollAgain) => rerolls_used += 1,
                    (Phase::Pick, Action::Finish) => forced_passes += 1,
                    (Phase::Extras, Action::Take(..)) => extras_used += 1,
                    _ => (),
                }
            }
            decisions += 1;
            Event::Action(a)
        };

        let undo = state
            .apply_event_undoable(&event, false)
            .map_err(|err| fail(seed, step_no, FailureKind::IllegalGeneratedAction, err))?;
        let after = state;

        if check_undo {
            match Solo.advance(&before, &event) {
                Ok(expected) if expected == after => (),
                other => {
                    return Err(fail(
                        seed,
                        step_no,
                        FailureKind::AdvanceMismatch,
                        format!("Solo::advance mismatch: {other:?} vs {after:?}"),
                    ));
                }
            }
            state.undo(&undo);
            if state != before {
                return Err(fail(
                    seed,
                    step_no,
                    FailureKind::UndoMismatch,
                    format!("undo did not restore state: {state:?} vs {before:?}"),
                ));
            }
            let undo2 = state
                .apply_event_undoable(&event, false)
                .map_err(|err| fail(seed, step_no, FailureKind::UndoMismatch, err))?;
            if state != after || undo2 != undo {
                return Err(fail(
                    seed,
                    step_no,
                    FailureKind::UndoMismatch,
                    "re-apply after undo diverged",
                ));
            }
            undo_steps_verified += 1;
        }

        if let Err(err) = state.check_invariants() {
            return Err(fail(seed, step_no, FailureKind::InvariantViolation, err));
        }
        check_monotonic(seed, step_no, &before, &state)?;

        let new_triggers = bonus_triggers(&state);
        if (prev_triggers & !new_triggers) != 0 {
            return Err(fail(
                seed,
                step_no,
                FailureKind::DuplicateBonus,
                format!("bonus trigger cleared: {prev_triggers:#x} -> {new_triggers:#x}"),
            ));
        }
        prev_triggers = new_triggers;

        let expected_rerolls = 1 + earned_rerolls(new_triggers);
        let expected_extras = earned_extras(new_triggers);
        if state.phase == Phase::End {
            if state.rerolls != 0 || u32::from(rerolls_used) > expected_rerolls {
                return Err(fail(
                    seed,
                    step_no,
                    FailureKind::ResourceConservation,
                    format!(
                        "end rerolls mismatch: left={} used={} earned={expected_rerolls}",
                        state.rerolls, rerolls_used
                    ),
                ));
            }
        } else if u32::from(state.rerolls) + u32::from(rerolls_used) != expected_rerolls {
            return Err(fail(
                seed,
                step_no,
                FailureKind::ResourceConservation,
                format!(
                    "rerolls mismatch: left={} used={} expected={expected_rerolls}",
                    state.rerolls, rerolls_used
                ),
            ));
        }
        if u32::from(state.extras) + u32::from(extras_used) != expected_extras {
            return Err(fail(
                seed,
                step_no,
                FailureKind::ResourceConservation,
                format!(
                    "extras mismatch: left={} used={} expected={expected_extras}",
                    state.extras, extras_used
                ),
            ));
        }

        steps += 1;
    }

    let scores = state.scores();
    let total_score: i32 = scores.iter().sum();
    if passive_rolls != 6
        || Solo.final_score(&state) != Some(total_score)
        || !state.action_list().is_empty()
        || state.sample_fast(&mut streams.env).is_some()
    {
        return Err(fail(
            seed,
            steps,
            FailureKind::InvalidTerminalState,
            format!("invalid terminal state: passive_rolls={passive_rolls} state={state:?}"),
        ));
    }

    Ok((
        GameSummary {
            seed,
            total_score,
            scores,
            foxes: count_foxes(&state),
            steps: steps as u16,
            decisions,
            rolls,
            rerolls_used,
            extras_used,
            forced_passes,
        },
        undo_steps_verified,
    ))
}

/// Re-run a seed with full audit + undo verification and return a verified `Log`.
pub fn replay_seed(seed: u64) -> Result<Log, SimFailure> {
    let (summary, _) = audit_game(seed, true)?;
    let log = random_game(seed);
    match log.verify(&Solo) {
        Ok(score) if score == summary.total_score => Ok(log),
        other => Err(fail(
            seed,
            log.steps.len(),
            FailureKind::ReplayVerification,
            format!(
                "replay verify mismatch: {other:?} vs expected {}",
                summary.total_score
            ),
        )),
    }
}

struct Accumulator {
    hist: [u64; MAX_SCORE + 1],
    games: u64,
    score_sum: i128,
    score_sq_sum: u128,
    cat_sums: [i128; 6],
    foxes_sum: u64,
    decisions_sum: u64,
    rolls_sum: u64,
    steps_sum: u64,
    rerolls_sum: u64,
    extras_sum: u64,
    forced_passes_sum: u64,
    games_audited: u64,
    undo_steps_verified: u64,
    min_score: i32,
    max_score: i32,
}

impl Accumulator {
    fn new() -> Self {
        Self {
            hist: [0; MAX_SCORE + 1],
            games: 0,
            score_sum: 0,
            score_sq_sum: 0,
            cat_sums: [0; 6],
            foxes_sum: 0,
            decisions_sum: 0,
            rolls_sum: 0,
            steps_sum: 0,
            rerolls_sum: 0,
            extras_sum: 0,
            forced_passes_sum: 0,
            games_audited: 0,
            undo_steps_verified: 0,
            min_score: i32::MAX,
            max_score: i32::MIN,
        }
    }

    #[inline]
    fn record(&mut self, s: &GameSummary, audited: bool, undo_steps: u64) {
        self.hist[s.total_score as usize] += 1;
        self.games += 1;
        let ts = s.total_score as i128;
        self.score_sum += ts;
        self.score_sq_sum += (s.total_score as u128) * (s.total_score as u128);
        for (dst, &v) in self.cat_sums.iter_mut().zip(&s.scores) {
            *dst += v as i128;
        }
        self.foxes_sum += u64::from(s.foxes);
        self.decisions_sum += u64::from(s.decisions);
        self.rolls_sum += u64::from(s.rolls);
        self.steps_sum += u64::from(s.steps);
        self.rerolls_sum += u64::from(s.rerolls_used);
        self.extras_sum += u64::from(s.extras_used);
        self.forced_passes_sum += u64::from(s.forced_passes);
        if audited {
            self.games_audited += 1;
            self.undo_steps_verified += undo_steps;
        }
        if s.total_score < self.min_score {
            self.min_score = s.total_score;
        }
        if s.total_score > self.max_score {
            self.max_score = s.total_score;
        }
    }

    fn merge(&mut self, other: Self) {
        if other.games == 0 {
            return;
        }
        for (dst, src) in self.hist.iter_mut().zip(other.hist) {
            *dst += src;
        }
        self.games += other.games;
        self.score_sum += other.score_sum;
        self.score_sq_sum += other.score_sq_sum;
        for (dst, src) in self.cat_sums.iter_mut().zip(other.cat_sums) {
            *dst += src;
        }
        self.foxes_sum += other.foxes_sum;
        self.decisions_sum += other.decisions_sum;
        self.rolls_sum += other.rolls_sum;
        self.steps_sum += other.steps_sum;
        self.rerolls_sum += other.rerolls_sum;
        self.extras_sum += other.extras_sum;
        self.forced_passes_sum += other.forced_passes_sum;
        self.games_audited += other.games_audited;
        self.undo_steps_verified += other.undo_steps_verified;
        if other.min_score < self.min_score {
            self.min_score = other.min_score;
        }
        if other.max_score > self.max_score {
            self.max_score = other.max_score;
        }
    }

    fn percentile(&self, p: u32) -> i32 {
        if self.games == 0 {
            return 0;
        }
        let target = ((self.games as u128 * p as u128 + 99) / 100).max(1) as u64;
        let mut cum = 0u64;
        for (score, &count) in self.hist.iter().enumerate() {
            cum += count;
            if cum >= target {
                return score as i32;
            }
        }
        self.max_score
    }

    fn rating_counts(&self) -> [u64; 9] {
        let mut buckets = [0u64; 9];
        for (score, &count) in self.hist.iter().enumerate() {
            let idx = match score {
                0..=139 => 0,
                140..=159 => 1,
                160..=179 => 2,
                180..=199 => 3,
                200..=219 => 4,
                220..=239 => 5,
                240..=259 => 6,
                260..=280 => 7,
                _ => 8,
            };
            buckets[idx] += count;
        }
        buckets
    }
}

fn run_chunk(
    base_seed: u64,
    start: usize,
    end: usize,
    audit: bool,
    undo_stride: usize,
) -> Result<Accumulator, SimFailure> {
    let mut acc = Accumulator::new();
    for offset in start..end {
        let seed = base_seed.wrapping_add(offset as u64);
        if audit {
            let check_undo = undo_stride > 0 && (offset % undo_stride == 0);
            let (summary, undo_steps) = audit_game(seed, check_undo)?;
            acc.record(&summary, true, undo_steps);
        } else {
            let summary = simulate_game(seed)?;
            acc.record(&summary, false, 0);
        }
    }
    Ok(acc)
}

/// Execute a batch of complete games across `cfg.threads` worker threads.
pub fn run_batch(cfg: &BatchConfig) -> Result<BatchReport, SimFailure> {
    let threads = cfg.threads.max(1).min(cfg.games.max(1));
    let start_time = Instant::now();
    let results: Vec<Result<Accumulator, SimFailure>> = if threads == 1 || cfg.games == 0 {
        vec![run_chunk(
            cfg.base_seed,
            0,
            cfg.games,
            cfg.audit,
            cfg.undo_stride,
        )]
    } else {
        let chunk = cfg.games.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let start = t * chunk;
                if start >= cfg.games {
                    break;
                }
                let end = (start + chunk).min(cfg.games);
                handles.push(scope.spawn(move || {
                    run_chunk(cfg.base_seed, start, end, cfg.audit, cfg.undo_stride)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    let duration_secs = start_time.elapsed().as_secs_f64();

    let mut acc = Accumulator::new();
    let mut first_err: Option<SimFailure> = None;
    for res in results {
        match res {
            Ok(part) => acc.merge(part),
            Err(e) => {
                if first_err
                    .as_ref()
                    .is_none_or(|prev| e.seed < prev.seed)
                {
                    first_err = Some(e);
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }

    let n = acc.games as f64;
    let inv_n = if acc.games > 0 { 1.0 / n } else { 0.0 };
    let mean_score = acc.score_sum as f64 * inv_n;
    let variance = if acc.games > 1 {
        let n_u = acc.games as u128;
        let sum_u = acc.score_sum as u128;
        let num = (n_u * acc.score_sq_sum).saturating_sub(sum_u * sum_u);
        (num as f64) / ((n_u * (n_u - 1)) as f64)
    } else {
        0.0
    };
    let std_dev = variance.max(0.0).sqrt();
    let std_error = if acc.games > 0 {
        std_dev / n.sqrt()
    } else {
        0.0
    };
    let z = 1.959_963_984_540_054;
    let inv_t = if duration_secs > 0.0 {
        1.0 / duration_secs
    } else {
        0.0
    };

    Ok(BatchReport {
        games: cfg.games,
        base_seed: cfg.base_seed,
        threads,
        audit: cfg.audit,
        undo_stride: cfg.undo_stride,
        duration_secs,
        games_per_sec: acc.games as f64 * inv_t,
        decisions_per_sec: acc.decisions_sum as f64 * inv_t,
        steps_per_sec: acc.steps_sum as f64 * inv_t,
        total_decisions: acc.decisions_sum,
        total_rolls: acc.rolls_sum,
        total_steps: acc.steps_sum,
        avg_decisions: acc.decisions_sum as f64 * inv_n,
        avg_rolls: acc.rolls_sum as f64 * inv_n,
        avg_steps: acc.steps_sum as f64 * inv_n,
        mean_score,
        std_dev,
        std_error,
        ci95_low: mean_score - z * std_error,
        ci95_high: mean_score + z * std_error,
        min_score: if acc.games > 0 { acc.min_score } else { 0 },
        p5: acc.percentile(5),
        p25: acc.percentile(25),
        p50: acc.percentile(50),
        p75: acc.percentile(75),
        p95: acc.percentile(95),
        p99: acc.percentile(99),
        max_score: if acc.games > 0 { acc.max_score } else { 0 },
        category_means: acc.cat_sums.map(|c| c as f64 * inv_n),
        avg_foxes: acc.foxes_sum as f64 * inv_n,
        avg_rerolls_used: acc.rerolls_sum as f64 * inv_n,
        avg_extras_used: acc.extras_sum as f64 * inv_n,
        avg_forced_passes: acc.forced_passes_sum as f64 * inv_n,
        rating_counts: acc.rating_counts(),
        games_audited: acc.games_audited,
        undo_steps_verified: acc.undo_steps_verified,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_matches_random_game() {
        for seed in 0..200 {
            let summary = simulate_game(seed).unwrap();
            let log = random_game(seed);
            let score = log.verify(&Solo).unwrap();
            assert_eq!(summary.total_score, score);
            assert_eq!(usize::from(summary.steps), log.steps.len());
            assert_eq!(summary.scores, log.state().scores());
        }
    }

    #[test]
    fn single_and_multithread_identical() {
        let base = BatchConfig {
            games: 1000,
            base_seed: 42,
            threads: 1,
            audit: false,
            undo_stride: 1,
        };
        let multi = BatchConfig { threads: 4, ..base };
        let r1 = run_batch(&base).unwrap();
        let r4 = run_batch(&multi).unwrap();
        assert_eq!(r1.total_decisions, r4.total_decisions);
        assert_eq!(r1.total_rolls, r4.total_rolls);
        assert_eq!(r1.total_steps, r4.total_steps);
        assert_eq!(r1.mean_score, r4.mean_score);
        assert_eq!(r1.std_dev, r4.std_dev);
        assert_eq!(r1.min_score, r4.min_score);
        assert_eq!(r1.p5, r4.p5);
        assert_eq!(r1.p25, r4.p25);
        assert_eq!(r1.p50, r4.p50);
        assert_eq!(r1.p75, r4.p75);
        assert_eq!(r1.p95, r4.p95);
        assert_eq!(r1.p99, r4.p99);
        assert_eq!(r1.max_score, r4.max_score);
        assert_eq!(r1.category_means, r4.category_means);
        assert_eq!(r1.rating_counts, r4.rating_counts);
    }

    #[test]
    fn audit_with_undo_clean() {
        let cfg = BatchConfig {
            games: 1000,
            base_seed: 100,
            threads: 4,
            audit: true,
            undo_stride: 1,
        };
        let report = run_batch(&cfg).unwrap();
        assert_eq!(report.games_audited, 1000);
        assert_eq!(report.undo_steps_verified, report.total_steps);
        assert!(report.undo_steps_verified > 0);
    }

    #[test]
    fn replay_seed_roundtrip() {
        let log = replay_seed(42).unwrap();
        let json = serde_json::to_vec(&log).unwrap();
        let decoded: Log = serde_json::from_slice(&json).unwrap();
        assert_eq!(decoded.verify(&Solo), log.verify(&Solo));
    }
}
