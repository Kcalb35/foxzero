use foxzero::rng::GameStreams;
use foxzero::solo::{
    Action::{self, *},
    Bonus::{self, *},
    BonusStack, Log,
    Mark::{self, *},
    Phase::*,
    Solo, State, Throw, Track,
};
use foxzero::{Engine, Event, Failure};

fn assert_rejected(s: &State, e: &Event<Action, Throw>) {
    if let Event::Action(a) = e {
        assert!(!s.is_legal(*a), "expected illegal: {a:?} in {s:?}");
        assert!(
            !s.action_list().contains(a),
            "action_list unexpectedly contained {a:?} in {s:?}"
        );
    }
    assert!(
        Solo.advance(s, e).is_err(),
        "Solo::advance accepted {e:?} in {s:?}"
    );
    assert!(
        Solo.interactive(s, e).is_err(),
        "Solo::interactive accepted {e:?} in {s:?}"
    );
    let mut copy = *s;
    assert!(
        copy.apply_event_undoable(e, false).is_err(),
        "apply_event_undoable accepted {e:?} in {s:?}"
    );
    assert_eq!(copy, *s, "rejected event mutated state for {e:?}");
}

fn roll_active(s: &State, faces: [u8; 6]) -> State {
    Solo.advance(
        s,
        &Event::Chance(Throw {
            faces,
            proximity: None,
        }),
    )
    .unwrap()
}

fn make_passive_roll_state(round: u8) -> State {
    State {
        round,
        passive: true,
        phase: Roll,
        attempts: 0,
        dice: [0; 6],
        pool: 63,
        tray: 0,
        used: 0,
        rerolls: 2,
        extras: 2,
        pending: BonusStack::EMPTY,
        yellow: 0x1248,
        blue: 0,
        green: 0,
        orange: Track::EMPTY,
        purple: Track::EMPTY,
    }
}

fn all_valid_marks() -> Vec<Mark> {
    let mut marks = Vec::with_capacity(40);
    for i in 0..16u8 {
        if !matches!(i, 3 | 6 | 9 | 12) {
            marks.push(Yellow(i));
        }
    }
    for v in 2..=12u8 {
        marks.push(Blue(v));
    }
    marks.push(Green);
    for v in 1..=6u8 {
        marks.push(Orange(v));
    }
    for v in 1..=6u8 {
        marks.push(Purple(v));
    }
    marks
}

fn action_universe() -> Vec<Action> {
    let mut marks = all_valid_marks();
    marks.extend([
        Yellow(3),
        Yellow(16),
        Yellow(255),
        Blue(0),
        Blue(1),
        Blue(13),
        Blue(255),
        Orange(0),
        Orange(7),
        Orange(255),
        Purple(0),
        Purple(7),
        Purple(255),
    ]);
    let mut actions = Vec::with_capacity(marks.len() * 8 + 2);
    for &m in &marks {
        for d in 0..=6u8 {
            actions.push(Take(d, m));
        }
        actions.push(Fill(m));
    }
    actions.push(RollAgain);
    actions.push(Finish);
    actions
}

#[test]
fn phase_violations() {
    let init = Solo.initial();
    for a in [
        Take(0, Yellow(0)),
        Take(3, Orange(1)),
        Fill(Green),
        RollAgain,
        Finish,
    ] {
        assert_rejected(&init, &Event::Action(a));
    }

    let pick = roll_active(&init, [3, 2, 1, 4, 5, 6]);
    assert_rejected(
        &pick,
        &Event::Chance(Throw {
            faces: [1; 6],
            proximity: None,
        }),
    );

    let mut extras = pick;
    extras.phase = Extras;
    extras.pool = 0;
    extras.tray = 0b000111;
    extras.extras = 1;
    assert_rejected(
        &extras,
        &Event::Chance(Throw {
            faces: [1; 6],
            proximity: None,
        }),
    );

    let mut pending_roll = init;
    pending_roll.round = 4;
    pending_roll.pending.push(Any);
    assert_rejected(
        &pending_roll,
        &Event::Chance(Throw {
            faces: [1; 6],
            proximity: None,
        }),
    );

    let mut end = make_passive_roll_state(6);
    end.phase = End;
    end.pool = 0;
    end.tray = 0b000111;
    end.rerolls = 0;
    end.extras = 0;
    for a in [Take(0, Yellow(0)), Fill(Green), RollAgain, Finish] {
        assert_rejected(&end, &Event::Action(a));
    }
    assert_rejected(
        &end,
        &Event::Chance(Throw {
            faces: [1; 6],
            proximity: Some([0, 1, 2, 3, 4, 5]),
        }),
    );

    // Replay::push atomicity for Illegal and AfterEnd.
    let mut log = Log::new(&Solo);
    assert_eq!(
        log.push(&Solo, Event::Action(RollAgain)),
        Err(Failure::Illegal(1, "illegal action"))
    );
    assert!(log.steps.is_empty());

    let mut finished_log = foxzero::solo::random_game(7);
    let len_before = finished_log.steps.len();
    assert_eq!(
        finished_log.push(&Solo, Event::Action(Finish)),
        Err(Failure::AfterEnd(len_before + 1))
    );
    assert_eq!(finished_log.steps.len(), len_before);
}

#[test]
fn pending_bonus_violations() {
    let mut s = Solo.initial();
    s.pending.push(Yx);
    assert_rejected(&s, &Event::Action(Fill(Blue(2))));
    assert_rejected(&s, &Event::Action(Fill(Green)));
    assert_rejected(&s, &Event::Action(Fill(Orange(6))));
    assert_rejected(&s, &Event::Action(Fill(Purple(6))));
    assert_rejected(&s, &Event::Action(Take(0, Yellow(0))));
    assert_rejected(&s, &Event::Action(RollAgain));
    assert_rejected(&s, &Event::Action(Finish));
    // Pre-crossed yellow stars.
    for star in [3, 6, 9, 12] {
        assert_rejected(&s, &Event::Action(Fill(Yellow(star))));
    }
    // Already-filled yellow.
    s.yellow |= 1 << 0;
    assert_rejected(&s, &Event::Action(Fill(Yellow(0))));

    // Bx rejects non-blue and filled blue.
    let mut bx = Solo.initial();
    bx.blue |= 1 << (5 - 2);
    bx.pending.push(Bx);
    assert_rejected(&bx, &Event::Action(Fill(Yellow(0))));
    assert_rejected(&bx, &Event::Action(Fill(Blue(5))));

    // Round 4 Any rejects Orange(1..=5) and Purple(1..=5), and full tracks.
    let mut any = Solo.initial();
    any.round = 4;
    any.pending.push(Any);
    for v in 1..=5 {
        assert_rejected(&any, &Event::Action(Fill(Orange(v))));
        assert_rejected(&any, &Event::Action(Fill(Purple(v))));
    }
    any.green = 11;
    any.orange = [6; 11].into();
    any.purple = [6; 11].into();
    assert_rejected(&any, &Event::Action(Fill(Green)));
    assert_rejected(&any, &Event::Action(Fill(Orange(6))));
    assert_rejected(&any, &Event::Action(Fill(Purple(6))));

    // LIFO: top bonus is Bx, lower bonus is Yx.
    let mut stack = Solo.initial();
    stack.pending.push(Yx);
    stack.pending.push(Bx);
    assert_rejected(&stack, &Event::Action(Fill(Yellow(0))));
    assert!(stack.is_legal(Fill(Blue(2))));

    // Pending Fixed(Orange(5)) rejects other marks.
    let mut fixed = Solo.initial();
    fixed.pending.push(Bonus::Fixed(Orange(5)));
    assert_rejected(&fixed, &Event::Action(Fill(Orange(4))));
    assert_rejected(&fixed, &Event::Action(Fill(Orange(6))));
    assert_rejected(&fixed, &Event::Action(Fill(Green)));
}

#[test]
fn active_pick_violations() {
    let mut s = roll_active(&Solo.initial(), [3, 2, 1, 4, 5, 6]);
    s.pool = 0b111110; // Yellow die (0) not in pool.
    s.tray = 0b000001;
    s.green = 2; // Threshold is 3.
    s.purple = [5].into();
    s.yellow |= 1 << 0;
    s.blue |= 1 << (8 - 2);
    s.rerolls = 0;

    // Die not in pool.
    assert_rejected(&s, &Event::Action(Take(0, Yellow(13))));
    // Color mismatches.
    assert_rejected(&s, &Event::Action(Take(1, Orange(2))));
    assert_rejected(&s, &Event::Action(Take(2, Purple(1))));
    assert_rejected(&s, &Event::Action(Take(3, Green)));
    assert_rejected(&s, &Event::Action(Take(4, Blue(8))));
    // Yellow wrong value / occupied / star.
    assert_rejected(&s, &Event::Action(Take(5, Yellow(0))));
    assert_rejected(&s, &Event::Action(Take(5, Yellow(3))));
    assert_rejected(&s, &Event::Action(Take(5, Yellow(2))));
    // Blue must use blue + white = 2 + 6 = 8 (occupied too), not solo faces.
    assert_rejected(&s, &Event::Action(Take(1, Blue(2))));
    assert_rejected(&s, &Event::Action(Take(1, Blue(6))));
    assert_rejected(&s, &Event::Action(Take(1, Blue(8))));
    assert_rejected(&s, &Event::Action(Take(5, Blue(6))));
    // Green below threshold.
    assert_rejected(&s, &Event::Action(Take(2, Green)));
    // Orange fabricated value.
    assert_rejected(&s, &Event::Action(Take(3, Orange(3))));
    assert_rejected(&s, &Event::Action(Take(5, Orange(4))));
    // Purple non-increasing (<= 5).
    assert_rejected(&s, &Event::Action(Take(4, Purple(5))));
    // Finish rejected when legal Take exists.
    assert_rejected(&s, &Event::Action(Finish));
    // RollAgain rejected when rerolls == 0.
    assert_rejected(&s, &Event::Action(RollAgain));
}

#[test]
fn passive_pick_violations() {
    let base = make_passive_roll_state(2);
    let s = Solo
        .advance(
            &base,
            &Event::Chance(Throw {
                faces: [1, 2, 3, 4, 5, 6],
                proximity: Some([0, 1, 2, 3, 4, 5]),
            }),
        )
        .unwrap();
    assert_eq!(s.tray, 0b000111);
    // Reroll forbidden in passive even with rerolls > 0.
    assert_rejected(&s, &Event::Action(RollAgain));
    // Off-platter die forbidden while platter has legal takes.
    assert_rejected(&s, &Event::Action(Take(3, Orange(4))));
    assert_rejected(&s, &Event::Action(Take(4, Purple(5))));
    assert_rejected(&s, &Event::Action(Take(5, Orange(6))));
    // Wrong mark on platter die.
    assert_rejected(&s, &Event::Action(Take(0, Yellow(1))));
    assert_rejected(&s, &Event::Action(Take(1, Blue(2))));
    // Finish forbidden when legal take exists.
    assert_rejected(&s, &Event::Action(Finish));

    // Fallback: platter completely unusable, off-platter has legal takes.
    let mut fb = s;
    fb.yellow = 0xffff;
    fb.blue = 0x7ff;
    fb.green = 11;
    assert_rejected(&fb, &Event::Action(Take(0, Yellow(5))));
    assert_rejected(&fb, &Event::Action(Take(1, Blue(8))));
    assert_rejected(&fb, &Event::Action(Take(2, Green)));
    assert_rejected(&fb, &Event::Action(Finish));
    assert_rejected(&fb, &Event::Action(RollAgain));
    assert!(fb.is_legal(Take(3, Orange(4))));
}

#[test]
fn extras_phase_violations() {
    let mut s = State {
        round: 3,
        passive: false,
        phase: Extras,
        attempts: 3,
        dice: [3, 2, 1, 4, 5, 6],
        pool: 0,
        tray: 0b111111,
        used: 0b001001, // yellow (0) and orange (3) already used
        rerolls: 2,
        extras: 1,
        pending: BonusStack::EMPTY,
        yellow: 0x1248,
        blue: 0,
        green: 2, // threshold 3
        orange: Track::EMPTY,
        purple: [5].into(),
    };
    assert_rejected(&s, &Event::Action(RollAgain));
    assert_rejected(&s, &Event::Action(Fill(Green)));
    // Already-used dice.
    assert_rejected(&s, &Event::Action(Take(0, Yellow(0))));
    assert_rejected(&s, &Event::Action(Take(3, Orange(4))));
    // Wrong sum/threshold/purple-order in Extras.
    assert_rejected(&s, &Event::Action(Take(1, Blue(2))));
    assert_rejected(&s, &Event::Action(Take(2, Green)));
    assert_rejected(&s, &Event::Action(Take(4, Purple(5))));
    // Legal extra action.
    assert!(s.is_legal(Take(5, Orange(6))));
    assert!(s.is_legal(Finish));

    // When extras == 0, all Take actions are rejected.
    s.extras = 0;
    assert_rejected(&s, &Event::Action(Take(5, Orange(6))));
    assert_rejected(&s, &Event::Action(Take(1, Blue(8))));
}

#[test]
fn out_of_bounds_and_malformed_inputs() {
    let states = [
        Solo.initial(),
        roll_active(&Solo.initial(), [3, 2, 1, 4, 5, 6]),
        {
            let mut p = Solo.initial();
            p.pending.push(Any);
            p
        },
        {
            let mut e = roll_active(&Solo.initial(), [3, 2, 1, 4, 5, 6]);
            e.phase = Extras;
            e.pool = 0;
            e.extras = 1;
            e
        },
    ];
    let bad_marks = [
        Yellow(16),
        Yellow(255),
        Blue(0),
        Blue(1),
        Blue(13),
        Blue(255),
        Orange(0),
        Orange(7),
        Orange(255),
        Purple(0),
        Purple(7),
        Purple(255),
    ];
    for s in &states {
        for d in [6u8, 7, 255] {
            assert_rejected(s, &Event::Action(Take(d, Green)));
            assert_rejected(s, &Event::Action(Take(d, Yellow(0))));
        }
        for &m in &bad_marks {
            assert_rejected(s, &Event::Action(Fill(m)));
            for d in [0u8, 1, 5, 6, 255] {
                assert_rejected(s, &Event::Action(Take(d, m)));
            }
        }
    }
}

#[test]
fn illegal_throw_violations_and_atomicity() {
    let active = Solo.initial();
    // Active throw with proximity.
    assert_rejected(
        &active,
        &Event::Chance(Throw {
            faces: [1; 6],
            proximity: Some([0, 1, 2, 3, 4, 5]),
        }),
    );
    // Out-of-range faces, including late die (atomicity).
    for bad in [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 0],
        [1, 2, 3, 4, 5, 7],
        [1, 2, 3, 4, 5, 255],
    ] {
        assert_rejected(
            &active,
            &Event::Chance(Throw {
                faces: bad,
                proximity: None,
            }),
        );
    }

    // Non-zero face on locked die.
    let mut partial = active;
    partial.pool = 0b110010;
    partial.tray = 0b001100;
    partial.dice = [3, 1, 2, 4, 5, 6];
    partial.attempts = 1;
    assert_rejected(
        &partial,
        &Event::Chance(Throw {
            faces: [1, 2, 0, 0, 3, 4],
            proximity: None,
        }),
    );
    assert_rejected(
        &partial,
        &Event::Chance(Throw {
            faces: [0, 0, 0, 0, 3, 4],
            proximity: None,
        }),
    );

    // Passive throws.
    let passive = make_passive_roll_state(1);
    assert_rejected(
        &passive,
        &Event::Chance(Throw {
            faces: [1; 6],
            proximity: None,
        }),
    );
    for bad_prox in [
        [0, 0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4, 6],
        [255, 1, 2, 3, 4, 5],
    ] {
        assert_rejected(
            &passive,
            &Event::Chance(Throw {
                faces: [1; 6],
                proximity: Some(bad_prox),
            }),
        );
    }
}

fn check_universe(state: &State, universe: &[Action]) {
    let legal = state.action_list();
    for &a in universe {
        if legal.contains(&a) {
            assert!(state.is_legal(a), "is_legal false for legal {a:?} in {state:?}");
            let mut copy = *state;
            let u = copy.apply_action_undoable(a, false).unwrap();
            let expected = Solo.advance(state, &Event::Action(a)).unwrap();
            assert_eq!(copy, expected);
            copy.undo(&u);
            assert_eq!(copy, *state, "undo mismatch for {a:?}");
        } else {
            assert_rejected(state, &Event::Action(a));
        }
    }
}

#[test]
fn exhaustive_action_universe_across_reachable_states() {
    let universe = action_universe();
    assert!(universe.len() > 300);

    let mut seen_roll = false;
    let mut seen_active_pick = false;
    let mut seen_passive_platter = false;
    let mut seen_extras_with_tokens = false;
    let mut seen_pending = false;
    let mut seen_end = false;

    for seed in 0..60u64 {
        let mut streams = GameStreams::new(seed);
        let mut state = Solo.initial();
        let mut steps = 0usize;
        while state.phase != End {
            assert!(steps < 256);
            if !state.pending.is_empty() {
                seen_pending = true;
            } else {
                match state.phase {
                    Roll => seen_roll = true,
                    Pick if !state.passive => seen_active_pick = true,
                    Pick => seen_passive_platter = true,
                    Extras if state.extras > 0 => seen_extras_with_tokens = true,
                    _ => (),
                }
            }
            check_universe(&state, &universe);

            if let Some(t) = state.sample_fast(&mut streams.env) {
                state.apply_valid_roll_fast(&t);
            } else {
                let actions = state.action_list();
                let idx = streams.policy.next_u32_bounded(actions.len() as u32) as usize;
                state.apply_legal_action_fast(actions[idx]);
            }
            steps += 1;
        }
        seen_end = true;
        check_universe(&state, &universe);
    }

    // Also sweep a constructed passive fallback state across the full universe.
    let mut fallback = Solo
        .advance(
            &make_passive_roll_state(4),
            &Event::Chance(Throw {
                faces: [1, 2, 3, 4, 5, 6],
                proximity: Some([0, 1, 2, 3, 4, 5]),
            }),
        )
        .unwrap();
    fallback.yellow = 0xffff;
    fallback.blue = 0x7ff;
    fallback.green = 11;
    check_universe(&fallback, &universe);

    assert!(seen_roll);
    assert!(seen_active_pick);
    assert!(seen_passive_platter);
    assert!(seen_extras_with_tokens);
    assert!(seen_pending);
    assert!(seen_end);
}
