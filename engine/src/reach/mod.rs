//! Single-network policy over settled chance boundaries.
mod layout;
mod net;
mod planner;
pub use planner::{Budget, Planner};
mod tree;
use crate::solo::{Phase, State};
pub use net::{Net, Value};
use std::sync::LazyLock;
pub use tree::{Decision, Tree};

static TABLES: LazyLock<layout::Tables> = LazyLock::new(layout::Tables::new);
pub type Features = [u8; 256];
pub const VERSION: &str = "REACH001";
pub const MARGIN_VERSION: &str = "REACH002";
pub const LIVE: usize = 191;
/// Default interactive profile. The premium changes decisions, never the
/// reported score or the rules. Search randomness is separate from play.
pub const PREMIUM: f32 = 800.;
pub const SESSION_SEED: u64 = 97000000000;
pub const INTERACTIVE: Budget = Budget {
    width: 6,
    samples: 96,
    depth: 1,
    nodes: 36000,
    prior: 4.,
    endgame: 0,
};

pub fn prepare() {
    LazyLock::force(&TABLES);
}

#[inline]
fn flags(x: &mut [u8], mut bits: u64) {
    while bits != 0 {
        x[bits.trailing_zeros() as usize] = 16;
        bits &= bits - 1;
    }
}
#[inline]
pub fn boundary(s: &State) -> bool {
    s.phase == Phase::Roll && s.pending.is_empty()
}

/// Only defined at a chance boundary. Binary features use 16 for true.
/// Inputs are divided by 16 once, including non-binary features.
pub fn encode(s: &State) -> Features {
    features(s, false)
}
pub fn features(s: &State, margin: bool) -> Features {
    assert!(boundary(s));
    let tab = &*TABLES;
    let mut x = [0; 256];
    for d in 0..6 {
        let v = if s.pool & (1 << d) != 0 { 0 } else { s.dice[d] };
        x[d * 7 + v as usize] = 16;
    }
    x[42 + if s.passive { 3 } else { s.attempts as usize }] = 16;
    x[45 + s.round as usize] = 16;
    x[51 + s.pool.count_ones() as usize] = 16;
    x[58..58 + s.rerolls as usize].fill(16);
    x[65..65 + s.extras as usize].fill(16);
    flags(&mut x[72..84], layout::compact(s.yellow as usize) as u64);
    flags(&mut x[84..95], s.blue as u64);
    let ids = [
        s.yellow as usize,
        s.blue as usize,
        s.green as usize,
        s.orange.len(),
        s.purple.len(),
    ];
    for i in 2..5 {
        x[95 + 12 * (i - 2) + ids[i]] = 16;
    }
    x[131 + s.purple.last().unwrap_or(6) as usize % 6] = 16;
    let a: [layout::Area; 5] = std::array::from_fn(|i| tab.t[i][ids[i]]);
    // The paid cost is cells minus all credits already earned. Future
    // regular picks cannot outnumber either the pool or the attempts left.
    let left = (6 - s.round) * 4
        + 1
        + if s.passive {
            0
        } else {
            (3 - s.attempts).min(s.pool.count_ones() as u8)
        };
    let remaining = left + s.extras + (s.round < 2) as u8 + (s.round < 4) as u8;
    let budget = remaining as i8 + a.iter().map(|v| v.cost).sum::<i8>();
    x[137 + (26 - budget).clamp(0, 5) as usize] = 16;
    let paid = std::array::from_fn(|i| {
        let gifts = a.iter().map(|v| v.gifts[i]).sum::<u8>();
        x[143 + i] = 5 * gifts;
        let n = a[i].cells.saturating_sub(gifts);
        x[148 + i] = 2 * n;
        n
    });
    let orange: u8 = s
        .orange
        .iter()
        .zip([1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 3])
        .map(|(v, m)| v * m)
        .sum();
    let purple = s.purple.iter().sum::<u8>();
    let loss = [a[3].score - orange, a[4].score - purple];
    for (i, v) in [a[0].score, a[1].score, a[2].score, orange, purple]
        .into_iter()
        .enumerate()
    {
        x[153 + i] = v;
    }
    x[158..160].copy_from_slice(&loss);
    for (i, m) in [15, 240, 3840, 61440, 0x8421, 0x1111, 0x2222, 0x4444, 0x8888]
        .into_iter()
        .enumerate()
    {
        x[160 + i] = 4 * (m & !s.yellow).count_ones() as u8;
    }
    for (i, m) in [7, 120, 0x780, 0x88, 0x111, 0x222, 0x444]
        .into_iter()
        .enumerate()
    {
        x[169 + i] = 4 * (m & !s.blue).count_ones() as u8;
    }
    for i in 0..2 {
        for j in 0..6 {
            x[176 + i * 6 + j] = 16 * (loss[i] >= 3 * (j as u8 + 1)) as u8;
        }
    }
    x[188] = left;
    x[189] = remaining;
    let (plans, live) = tab.viable(ids, paid, budget, loss);
    x[190] = plans.count_ones() as u8;
    x[LIVE] = 16 * live as u8;
    if margin {
        tab.margins(&mut x, plans, budget, loss);
    } else {
        flags(&mut x[192..], plans);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, solo::Solo};
    #[test]
    fn no_hidden_faces() {
        let mut s = Solo.initial();
        let x = encode(&s);
        assert_ne!(x[LIVE], 0);
        s.dice = [1, 2, 3, 4, 5, 6];
        assert_eq!(x, encode(&s));
    }

    #[test]
    fn strict_threshold_and_missed_opportunities() {
        assert_eq!(Value::terminal(280).win, 0.);
        assert_eq!(Value::terminal(281).win, 1.);
        let mut s = Solo.initial();
        for margin in [false, true] {
            let x = features(&s, margin);
            assert_ne!(x[LIVE], 0);
            assert_eq!(x[137], 16);
            assert_eq!(x[188], 24);
            if margin {
                assert!(x[176] > x[182] && x[182] > 0);
            }
        }
        // Even perfect future faces cannot recover a loss of four picks.
        s.round = 2;
        s.extras = 1;
        assert_eq!(encode(&s)[LIVE], 0);
        s.round = 6;
        s.attempts = 1;
        s.pool = 4;
        s.dice = [1, 2, 0, 3, 4, 5];
        assert_eq!(encode(&s)[188], 2);
        let mut other = s;
        other.dice[2] = 6;
        assert_eq!(features(&s, true), features(&other, true));
        other.dice[5] = 6;
        assert_ne!(features(&s, true), features(&other, true));
    }
}
