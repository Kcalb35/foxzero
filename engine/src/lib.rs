use serde::{Deserialize, Serialize};

/// Random outcomes are explicit inputs. Replay never consults an RNG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event<A, R> {
    Action(A),
    Chance(R),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replay<S, A, R> {
    pub version: u32,
    pub rules: String,
    pub initial: S,
    pub steps: Vec<Step<S, A, R>>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step<S, A, R> {
    pub event: Event<A, R>,
    pub after: S,
}

pub trait Engine {
    const RULES: &'static str;
    type State: Clone + Eq;
    type Action;
    type Outcome;
    type Error;
    fn initial(&self) -> Self::State;
    /// Include all forced transitions in the resulting state.
    fn advance(
        &self,
        state: &Self::State,
        event: &Event<Self::Action, Self::Outcome>,
    ) -> Result<Self::State, Self::Error>;
    fn final_score(&self, state: &Self::State) -> Option<i32>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum Failure<E> {
    Version,
    Rules,
    Initial,
    AfterEnd(usize),
    Illegal(usize, E),
    Diverged(usize),
    Incomplete,
}

impl<S: Clone + Eq, A, R> Replay<S, A, R> {
    pub fn new<G: Engine<State = S, Action = A, Outcome = R>>(game: &G) -> Self {
        Self {
            version: 1,
            rules: G::RULES.into(),
            initial: game.initial(),
            steps: vec![],
        }
    }

    pub fn state(&self) -> &S {
        self.steps.last().map_or(&self.initial, |s| &s.after)
    }

    /// Append to a trusted recording. Verify imported logs before using their snapshots.
    pub fn push<G: Engine<State = S, Action = A, Outcome = R>>(
        &mut self,
        game: &G,
        event: Event<A, R>,
    ) -> Result<(), Failure<G::Error>> {
        self.header(game)?;
        let n = self.steps.len() + 1;
        if game.final_score(self.state()).is_some() {
            return Err(Failure::AfterEnd(n));
        }
        let after = game
            .advance(self.state(), &event)
            .map_err(|e| Failure::Illegal(n, e))?;
        self.steps.push(Step { event, after });
        Ok(())
    }

    fn header<G: Engine<State = S, Action = A, Outcome = R>>(
        &self,
        game: &G,
    ) -> Result<(), Failure<G::Error>> {
        if self.version != 1 {
            return Err(Failure::Version);
        }
        if self.rules != G::RULES {
            return Err(Failure::Rules);
        }
        if self.initial != game.initial() {
            return Err(Failure::Initial);
        }
        Ok(())
    }

    /// Recompute from the engine's initial state. Error indices start at one.
    pub fn verify<G: Engine<State = S, Action = A, Outcome = R>>(
        &self,
        game: &G,
    ) -> Result<i32, Failure<G::Error>> {
        self.header(game)?;
        let mut state = game.initial();
        for (i, step) in self.steps.iter().enumerate() {
            if game.final_score(&state).is_some() {
                return Err(Failure::AfterEnd(i + 1));
            }
            state = game
                .advance(&state, &step.event)
                .map_err(|e| Failure::Illegal(i + 1, e))?;
            if state != step.after {
                return Err(Failure::Diverged(i + 1));
            }
        }
        game.final_score(&state).ok_or(Failure::Incomplete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture;
    impl Engine for Fixture {
        const RULES: &'static str = "fixture/v1";
        type State = u8;
        type Action = ();
        type Outcome = u8;
        type Error = ();
        fn initial(&self) -> u8 {
            0
        }
        fn advance(&self, s: &u8, e: &Event<(), u8>) -> Result<u8, ()> {
            match (*s, e) {
                (0, Event::Chance(v @ 1..=6)) => Ok(*v),
                (1..=6, Event::Action(())) => Ok(s + 10),
                _ => Err(()),
            }
        }
        fn final_score(&self, s: &u8) -> Option<i32> {
            (*s > 10).then_some(*s as i32)
        }
    }
    #[test]
    fn round_trip() {
        for v in 1..=6 {
            let mut log = Replay::new(&Fixture);
            log.push(&Fixture, Event::Chance(v)).unwrap();
            log.push(&Fixture, Event::Action(())).unwrap();
            let bytes = serde_json::to_vec(&log).unwrap();
            let decoded: Replay<u8, (), u8> = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(decoded.verify(&Fixture), Ok(10 + v as i32));
            assert_eq!(
                log.push(&Fixture, Event::Action(())),
                Err(Failure::AfterEnd(3))
            );
        }
    }
    #[test]
    fn illegal_is_atomic() {
        let mut log = Replay::new(&Fixture);
        for e in [Event::Chance(7), Event::Action(())] {
            assert_eq!(log.push(&Fixture, e), Err(Failure::Illegal(1, ())));
            assert!(log.steps.is_empty());
        }
        assert_eq!(log.verify(&Fixture), Err(Failure::Incomplete));
    }
    #[test]
    fn rejects_corruption() {
        let mut log = Replay::new(&Fixture);
        log.push(&Fixture, Event::Chance(4)).unwrap();
        log.steps[0].after = 5;
        assert_eq!(log.verify(&Fixture), Err(Failure::Diverged(1)));
        log.initial = 1;
        assert_eq!(log.verify(&Fixture), Err(Failure::Initial));
        log.rules.clear();
        assert_eq!(log.verify(&Fixture), Err(Failure::Rules));
        log.version = 9;
        assert_eq!(log.verify(&Fixture), Err(Failure::Version));
    }
}
pub mod a0;
pub mod reach;
pub mod rng;
pub mod search;
pub mod sim;
pub mod solo;
