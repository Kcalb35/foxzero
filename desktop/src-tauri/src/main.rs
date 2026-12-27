#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
use foxzero::{
    solo::{Action, Solo, State, Throw},
    Engine, Event,
};
use serde_json::{json, Value};
type Move = Event<Action, Throw>;
static MODEL: std::sync::LazyLock<foxzero::a0::Model> =
    std::sync::LazyLock::new(|| foxzero::a0::Model::from_bytes(include_bytes!("../b3align-s101-V68.bin")));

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
    let mut estimates = vec![];
    for a in s.actions() {
        // The desktop exposes forced fills. The value model sees the settled state.
        let settled = Solo.advance(&s, &Event::Action(a))?;
        estimates.push(MODEL.afterstate(&settled)?);
        let next = Solo.interactive(&s, &Event::Action(a))?;
        previews.push(next.scores().iter().sum::<i32>());
    }
    Ok(
        json!({"regular":regular,"spent":spent,"s":snapshot(&s),"events":events,"history":history,"previews":previews,"estimates":estimates}),
    )
}
#[tauri::command]
fn review(seed: u32) -> Result<Vec<Value>, String> {
    let raw = match seed {
        9002980 => include_str!("../b3a-9002980.json"),
        9007356 => include_str!("../b3a-9007356.json"),
        9008409 => include_str!("../b3a-9008409.json"),
        9008958 => include_str!("../b3a-9008958.json"),
        _ => return Err("未知复盘".into()),
    };
    let mut record: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    let events =
        migrate(serde_json::from_value(record["events"].take()).map_err(|e| e.to_string())?)?;
    let mut frames = Vec::with_capacity(events.len() + 1);
    for i in 0..=events.len() {
        frames.push(play(events[..i].to_vec(), false)?);
    }
    let end = &frames[events.len()]["s"];
    let total: i64 = end["scores"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .sum();
    if record["seed"] != seed || end["phase"] != "End" || record["score"] != total {
        return Err("复盘校验失败".into());
    }
    Ok(frames)
}
fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![play, migrate, review])
        .run(tauri::generate_context!())
        .expect("desktop startup failed");
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn archived_games_match_model() {
        for seed in [9002980, 9007356, 9008409, 9008958] {
            let frames = review(seed).unwrap();
            let last = &frames.last().unwrap()["s"];
            println!(
                "{seed} {} steps {} foxes {} scores",
                frames.len() - 1,
                last["foxes"],
                last["scores"]
            );
            for (i, pair) in frames.windows(2).enumerate() {
                let v = &pair[0];
                let a = &pair[1]["events"][i]["action"];
                if !a.is_null() {
                    let idx = v["s"]["actions"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .position(|x| x == a)
                        .unwrap();
                    let score = v["estimates"][idx].as_f64().unwrap();
                    assert!(v["estimates"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|x| x.as_f64().unwrap() <= score));
                    if seed == 9002980 {
                        println!("{} {} {:.1}", i + 1, a, score);
                    }
                }
            }
        }
    }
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
                    let options = state.actions();
                    let mut best = f64::NEG_INFINITY;
                    let mut choice = 0;
                    for (i, a) in options.iter().enumerate() {
                        let score = view["estimates"][i].as_f64().unwrap();
                        let mut copy = state;
                        copy.apply_legal_action_fast(*a);
                        assert!((score - MODEL.afterstate(&copy).unwrap() as f64).abs() < 0.0001);
                        if score > best {
                            best = score;
                            choice = i;
                        }
                    }
                    Event::Action(options[choice])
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
