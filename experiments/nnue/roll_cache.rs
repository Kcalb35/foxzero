use super::*;
use std::cell::RefCell;
use std::hash::{Hash, Hasher};

#[derive(Default)]
struct Table {
    slots: Vec<Option<(State, f32)>>,
    hits: usize,
}
thread_local! {static TABLE:RefCell<Table>=Default::default();}

// Each worker starts a fresh table before its game, bound to that game's one model.
pub fn begin(size: usize) {
    assert!(size == 0 || size.is_power_of_two());
    TABLE.with_borrow_mut(|t| {
        *t = Table {
            slots: vec![None; size],
            hits: 0,
        }
    });
}
pub fn hits() -> usize {
    TABLE.with_borrow(|t| t.hits)
}

pub(super) fn lookup(
    s: &State,
    eval: impl FnOnce() -> Result<f32, &'static str>,
) -> Result<f32, &'static str> {
    TABLE.with_borrow_mut(|t| {
        if t.slots.is_empty() {
            return eval();
        }
        let mut key = *s;
        // Match encode(): only the faces awaiting a roll are invisible.
        if key.phase == Phase::Roll {
            for i in 0..6 {
                if key.pool & (1 << i) != 0 {
                    key.dice[i] = 0;
                }
            }
        }
        let mut h = rustc_hash::FxHasher::default();
        key.hash(&mut h);
        let index = (h.finish() as usize) & (t.slots.len() - 1);
        if let Some((k, v)) = t.slots[index]
            && k == key
        {
            t.hits += 1;
            return Ok(v);
        }
        let v = eval()?;
        t.slots[index] = Some((key, v));
        Ok(v)
    })
}
