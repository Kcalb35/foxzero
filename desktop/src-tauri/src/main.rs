#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
use foxzero::{
    reach::{Decision, Net, Planner, Tree, INTERACTIVE, PREMIUM, SESSION_SEED},
    rng::FastRng,
    solo::{Action, Solo, State, Throw},
    Engine, Event,
};
use serde_json::{json, Value};
type Move = Event<Action, Throw>;
static MODEL: std::sync::LazyLock<Net> =
    std::sync::LazyLock::new(|| Net::from_bytes(include_bytes!("../../../models/reach-280.bin")));

struct Analysis {
    events: Vec<Move>,
    planner: Planner<'static>,
    prepared: bool,
}

impl Analysis {
    fn decide(
        &mut self,
        s: &State,
        events: &[Move],
        first: Option<State>,
        key: u64,
    ) -> Option<Decision> {
        if !matches!(events.strip_prefix(self.events.as_slice()),
            Some(rest) if rest.iter().all(|e| matches!(e, Event::Action(_))))
        {
            self.planner.reset();
            self.prepared = false;
        }
        self.events.clear();
        self.events.extend_from_slice(events);
        match s.action_list().len() {
            0 => return None,
            // Interactive play exposes forced fills. They must not consume
            // the search that belongs to the first real choice on this roll.
            1 => return Some(Tree::new(&MODEL, PREMIUM).decide(s)),
            _ => (),
        }
        if !self.prepared {
            // Reconstruct the same shortlist after loading or undoing to
            // the middle of a chain. Replay never supplies a future throw.
            if let Some(root) = first.filter(|r| r != s) {
                self.planner.decide(&root, key);
            }
            self.prepared = true;
        }
        Some(self.planner.decide(s, key))
    }
}

thread_local! {
    static ANALYSIS: std::cell::RefCell<Analysis> = std::cell::RefCell::new(Analysis {
        events: Vec::new(),
        planner: Planner::new(&MODEL, PREMIUM, INTERACTIVE),
        prepared:false,
    });
}

fn snapshot(s: &State) -> Value {
    let mut v = json!(s);
    v["scores"] = json!(s.scores());
    v["actions"] = json!(s.actions());
    v["foxes"] = json!([
        s.yellow & 0xf000 == 0xf000,
        s.blue & 0x780 == 0x780,
        s.green >= 7,
        s.orange.len() >= 8,
        s.purple.len() >= 7
    ]
    .into_iter()
    .filter(|x| *x)
    .count());
    v
}
// Expand forced single-choice fills so engine traces match interactive desktop steps.
#[tauri::command]
fn migrate(events: Vec<Move>) -> Result<Vec<Move>, String> {
    if events.len() > 256 {
        return Err("invalid history".into());
    }
    let mut state = Solo.initial();
    let mut out = vec![];
    for e in events {
        state = Solo.interactive(&state, &e)?;
        out.push(e);
        while let [Action::Fill(m)] = state.actions().as_slice() {
            let fill = Event::Action(Action::Fill(*m));
            state = Solo.interactive(&state, &fill)?;
            out.push(fill);
        }
    }
    Ok(out)
}
#[tauri::command]
fn play(mut events: Vec<Move>, roll: bool) -> Result<Value, String> {
    if events.len() > 256 {
        return Err("invalid history".into());
    }
    let mut s = Solo.initial();
    let mut history = vec![];
    let mut regular = vec![];
    let mut spent = [0, 0];
    let mut random = FastRng::seed_from_u64(SESSION_SEED);
    let mut key = 0;
    let mut first = None;
    for (i, e) in events.iter().enumerate() {
        match e {
            Event::Action(Action::RollAgain) => spent[0] += 1,
            Event::Action(Action::Take(..)) if s.phase == foxzero::solo::Phase::Extras => {
                spent[1] += 1
            }
            Event::Action(Action::Take(..)) => regular.push(i),
            _ => (),
        }
        history.push((s.round, s.passive));
        s = Solo.interactive(&s, e)?;
        if matches!(e, Event::Chance(_)) {
            first = None;
            key = random.next_u64();
        }
        if first.is_none() && s.action_list().len() > 1 {
            first = Some(s);
        }
    }
    if roll {
        let e = Event::Chance(s.sample(&mut rand::rng()).ok_or("cannot roll")?);
        history.push((s.round, s.passive));
        s = Solo.interactive(&s, &e)?;
        events.push(e);
        first = None;
        key = random.next_u64();
    }
    let mut previews = vec![];
    let decision = ANALYSIS.with_borrow_mut(|analysis| analysis.decide(&s, &events, first, key));
    let mut estimates = vec![];
    let mut probabilities = vec![];
    let mut ranking = vec![];
    let mut refined = vec![];
    if let Some(d) = decision {
        for (i, (_, v)) in d.candidates.iter().enumerate() {
            estimates.push(v.score);
            probabilities.push(v.win);
            ranking.push(i);
            refined.push(d.refined & (1 << i) != 0);
        }
        ranking.sort_by(|&a, &b| {
            (b == d.best)
                .cmp(&(a == d.best))
                .then_with(|| refined[b].cmp(&refined[a]))
                .then_with(|| {
                    d.candidates[b]
                        .1
                        .utility(PREMIUM)
                        .total_cmp(&d.candidates[a].1.utility(PREMIUM))
                })
        });
    }
    for a in s.actions() {
        let next = Solo.interactive(&s, &Event::Action(a))?;
        previews.push(next.scores().iter().sum::<i32>());
    }
    Ok(
        json!({"regular":regular,"spent":spent,"s":snapshot(&s),"events":events,"history":history,"previews":previews,"estimates":estimates,
        "probabilities":probabilities,"ranking":ranking,"refined":refined}),
    )
}
fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![play, migrate])
        .run(tauri::generate_context!())
        .expect("desktop startup failed");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn autoplay_to_end() {
        for seed in 0..10 {
            let mut rng = FastRng::seed_from_u64(seed);
            let mut random = FastRng::seed_from_u64(SESSION_SEED);
            let mut key = 0;
            let mut planner = Planner::new(&MODEL, PREMIUM, INTERACTIVE);
            let mut state = Solo.initial();
            let mut events = vec![];
            while Solo.final_score(&state).is_none() {
                let view = play(events.clone(), false).unwrap();
                let event = if let Some(t) = state.sample_fast(&mut rng) {
                    key = random.next_u64();
                    planner.reset();
                    Event::Chance(t)
                } else {
                    let d = if state.action_list().len() == 1 {
                        Tree::new(&MODEL, PREMIUM).decide(&state)
                    } else {
                        planner.decide(&state, key)
                    };
                    assert_eq!(view["ranking"][0], json!(d.best));
                    assert_eq!(
                        view["probabilities"],
                        json!(d.candidates.iter().map(|(_, v)| v.win).collect::<Vec<_>>())
                    );
                    let values: Vec<_> = d.candidates.iter().map(|(_, v)| v.score).collect();
                    assert_eq!(view["estimates"], json!(values));
                    assert_eq!(
                        view["s"]["actions"],
                        json!(d.candidates.iter().map(|(a, _)| a).collect::<Vec<_>>())
                    );
                    Event::Action(d.candidates[d.best].0)
                };
                state = Solo.interactive(&state, &event).unwrap();
                events.push(event);
            }
            assert_eq!(play(events, false).unwrap()["s"], snapshot(&state));
        }
    }
    #[test]
    fn resume() {
        for seed in 0..20 {
            let game = foxzero::solo::random_game(seed);
            let mut events = vec![];
            for step in game.steps {
                let v = play(migrate(events.clone()).unwrap(), false).unwrap();
                if let Event::Action(ref a) = step.event {
                    let idx = v["s"]["actions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .position(|x| *x == json!(a))
                        .unwrap();
                    let mut moves = migrate(events.clone()).unwrap();
                    moves.push(step.event.clone());
                    let placed = play(moves, false).unwrap();
                    let score: i64 = placed["s"]["scores"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_i64().unwrap())
                        .sum();
                    assert_eq!(v["previews"][idx], score);
                }
                events.push(step.event);
                let saved = serde_json::to_string(&events).unwrap();
                assert_eq!(
                    play(
                        migrate(serde_json::from_str(&saved).unwrap()).unwrap(),
                        false
                    )
                    .unwrap()["s"],
                    snapshot(&step.after)
                );
            }
        }
    }
}
