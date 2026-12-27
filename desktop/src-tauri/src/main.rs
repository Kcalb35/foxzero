#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
use foxzero::{
    search::{Policy, Search},
    solo::{Action, Solo, State, Throw},
    Engine, Event,
};
use serde_json::{json, Value};
type Move = Event<Action, Throw>;
static MODEL: std::sync::LazyLock<foxzero::a0::Model> = std::sync::LazyLock::new(|| {
    foxzero::a0::Model::from_bytes(include_bytes!("../../../models/zero-roll-s101-V74.bin"))
});

// Reuse only for an uninterrupted sequence of actions on the same throw.
struct Analysis {
    events: Vec<Move>,
    tree: Search<'static>,
}

impl Analysis {
    fn estimates(&mut self, s: &State, events: &[Move]) -> Result<Vec<f32>, String> {
        if !matches!(events.strip_prefix(self.events.as_slice()),
            Some(rest) if rest.iter().all(|e| matches!(e, Event::Action(_))))
        {
            self.tree.reset();
        }
        self.events.clear();
        self.events.extend_from_slice(events);
        if s.action_list().is_empty() {
            return Ok(Vec::new());
        }
        let d = self.tree.decide(s)?;
        Ok(d.candidates.into_iter().map(|(_, v)| v).collect())
    }
}

thread_local! {
    static ANALYSIS: std::cell::RefCell<Analysis> = std::cell::RefCell::new(Analysis {
        events: Vec::new(),
        tree: Search::new(&MODEL, Policy::ZeroRoll),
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
    }
    if roll {
        let e = Event::Chance(s.sample(&mut rand::rng()).ok_or("cannot roll")?);
        history.push((s.round, s.passive));
        s = Solo.interactive(&s, &e)?;
        events.push(e);
    }
    let mut previews = vec![];
    let estimates = ANALYSIS.with_borrow_mut(|analysis| analysis.estimates(&s, &events))?;
    for a in s.actions() {
        let next = Solo.interactive(&s, &Event::Action(a))?;
        previews.push(next.scores().iter().sum::<i32>());
    }
    Ok(
        json!({"regular":regular,"spent":spent,"s":snapshot(&s),"events":events,"history":history,"previews":previews,"estimates":estimates}),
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
            let mut rng = foxzero::rng::FastRng::seed_from_u64(seed);
            let mut state = Solo.initial();
            let mut events = vec![];
            while Solo.final_score(&state).is_none() {
                let view = play(events.clone(), false).unwrap();
                let event = if let Some(t) = state.sample_fast(&mut rng) {
                    Event::Chance(t)
                } else {
                    let d = foxzero::search::decide(&state, &MODEL, Policy::ZeroRoll).unwrap();
                    let values: Vec<_> = d.candidates.iter().map(|(_, v)| *v).collect();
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
