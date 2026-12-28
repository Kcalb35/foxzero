//! Necessary conditions for a strict win. A layout fixes both grids and the
//! three track lengths, but not the orange/purple faces. We relax the order of
//! rewards, let every remaining roll succeed and give unknown faces sixes.
//! Failing this test is conclusive. Passing it says nothing about probability.
use crate::{
    Engine,
    solo::{Bonus, Mark, Solo, State, mark_rewards},
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Area {
    pub cells: u8,
    pub score: u8,
    pub fox: u8,
    pub gifts: [u8; 5],
    pub extra: u8,
    pub cost: i8,
}

pub(super) fn areas(color: usize) -> Vec<Area> {
    let mut tab = vec![Area::default(); [65536, 2048, 12, 12, 12][color]];
    for i in 0..tab.len() {
        let mut s = Solo.initial();
        let mut a = Area::default();
        let mut add = |s: &State, m| {
            a.cells += 1;
            let mut rewards = [Bonus::Any; 2];
            let n = mark_rewards(s, m, &mut rewards);
            for b in &rewards[..n] {
                match b {
                    Bonus::Extra => a.extra += 1,
                    Bonus::Reroll => (),
                    Bonus::Yx => a.gifts[0] += 1,
                    Bonus::Bx => a.gifts[1] += 1,
                    Bonus::Fixed(Mark::Green) => a.gifts[2] += 1,
                    Bonus::Fixed(Mark::Orange(_)) => a.gifts[3] += 1,
                    Bonus::Fixed(Mark::Purple(_)) => a.gifts[4] += 1,
                    _ => unreachable!(),
                }
            }
        };
        if color < 2 {
            let fixed = if color == 0 { s.yellow } else { 0 };
            if i as u16 & fixed != fixed {
                continue;
            }
            let mut mask = i as u16 ^ fixed;
            while mask != 0 {
                let bit = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                if color == 0 {
                    s.yellow |= 1 << bit;
                    add(&s, Mark::Yellow(bit));
                } else {
                    s.blue |= 1 << bit;
                    add(&s, Mark::Blue(bit + 2));
                }
            }
        } else {
            for _ in 0..i {
                let m = match color {
                    2 => {
                        s.green += 1;
                        Mark::Green
                    }
                    3 => {
                        s.orange.push(6);
                        Mark::Orange(6)
                    }
                    _ => {
                        s.purple.push(6);
                        Mark::Purple(6)
                    }
                };
                add(&s, m);
            }
        }
        a.score = s.scores()[color] as u8;
        a.fox = crate::sim::count_foxes(&s);
        a.cost = a.cells as i8 - a.extra as i8 - a.gifts.iter().sum::<u8>() as i8;
        tab[i] = a;
    }
    tab
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    pub grid: [usize; 2],
    pub track: [usize; 3],
    pub paid: [i8; 5],
    pub cost: i8,
    pub points: [u8; 5],
    pub fox: u8,
}

impl Plan {
    fn score(&self, orange_lost: u8, purple_lost: u8) -> u16 {
        let mut v = self.points;
        v[3] = v[3].saturating_sub(orange_lost);
        v[4] = v[4].saturating_sub(purple_lost);
        v.iter().map(|&x| x as u16).sum::<u16>() + self.fox as u16 * *v.iter().min().unwrap() as u16
    }
}

fn catalog(t: &[Vec<Area>; 5]) -> Vec<Plan> {
    // Group equivalent boards before crossing them with the three tracks.
    let groups = |color: usize| {
        let mut map = BTreeMap::<_, Vec<usize>>::new();
        for (i, a) in t[color].iter().enumerate() {
            if color == 0 && i & 0x1248 != 0x1248 {
                continue;
            }
            map.entry((a.cost, a.score, a.fox)).or_default().push(i);
        }
        map
    };
    let y = groups(0);
    let b = groups(1);
    let mut plans = vec![];
    for g in 0..12 {
        for o in 0..12 {
            for p in 0..12 {
                let last = [t[2][g], t[3][o], t[4][p]];
                let cost: i8 = last.iter().map(|x| x.cost).sum();
                let sum: u16 = last.iter().map(|x| x.score as u16).sum();
                let min = last.iter().map(|x| x.score).min().unwrap();
                let fox: u8 = last.iter().map(|x| x.fox).sum();
                if sum + 116 + 5 * min as u16 <= 280 {
                    continue;
                }
                for (&(yc, ys, yf), ym) in &y {
                    for (&(bc, bs, bf), bm) in &b {
                        let c = cost + yc + bc;
                        if c > 26 {
                            break;
                        }
                        let f = fox + yf + bf;
                        if sum + ys as u16 + bs as u16 + f as u16 * min.min(ys).min(bs) as u16
                            <= 280
                        {
                            continue;
                        }
                        for &yellow in ym {
                            for &blue in bm {
                                let a = [t[0][yellow], t[1][blue], last[0], last[1], last[2]];
                                let paid = std::array::from_fn(|i| {
                                    a[i].cells as i8
                                        - a.iter().map(|v| v.gifts[i] as i8).sum::<i8>()
                                });
                                plans.push(Plan {
                                    grid: [yellow, blue],
                                    track: [g, o, p],
                                    paid,
                                    cost: c,
                                    points: a.map(|v| v.score),
                                    fox: f,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    plans.sort_by_key(|q| std::cmp::Reverse(q.score(0, 0)));
    // Give each feasible budget explicit channels in the first word. All
    // other layouts still participate in the global feasibility test.
    let mut used = [0; 27];
    plans.sort_by_cached_key(|q| {
        let k = q.cost as usize;
        used[k] += 1;
        let n = match k {
            26 => 44,
            25 => 13,
            _ => 7,
        };
        used[k] > n
    });
    plans
}

pub(super) struct Tables {
    pub t: [Vec<Area>; 5],
    // One bit per layout. Each row contains all layouts that satisfy a
    // single constraint. Intersecting rows replaces thousands of comparisons.
    masks: Vec<u64>,
    words: usize,
    margin: Vec<[u8; 64]>,
    pub plans: Vec<Plan>,
}
const BLUE: usize = 4096;
const TRACK: usize = BLUE + 2048;
const PAID: usize = TRACK + 36;
const BUDGET: usize = PAID + 5 * 16;
const LOSS: usize = BUDGET + 3;
const ROWS: usize = LOSS + 81 * 56;

pub(super) fn compact(y: usize) -> usize {
    (y & 7) | ((y & 0x30) >> 1) | ((y & 0x180) >> 2) | ((y & 0xc00) >> 3) | ((y & 0xe000) >> 4)
}
impl Tables {
    pub fn new() -> Self {
        let t = std::array::from_fn(areas);
        let plans = catalog(&t);
        let mut margin = vec![[0; 64]; 81 * 56];
        for (i, plan) in plans.iter().take(64).enumerate() {
            for (loss, row) in margin.iter_mut().enumerate() {
                row[i] = plan
                    .score((loss / 56) as u8, (loss % 56) as u8)
                    .saturating_sub(280) as u8;
            }
        }
        let words = plans.len().div_ceil(64);
        let mut masks = vec![0u64; ROWS * words];
        for (index, q) in plans.iter().enumerate() {
            let mut set = |row| masks[row * words + index / 64] |= 1u64 << (index % 64);
            for (board, base) in [(compact(q.grid[0]), 0), (q.grid[1], BLUE)] {
                let mut m = board;
                loop {
                    set(base + m);
                    if m == 0 {
                        break;
                    }
                    m = (m - 1) & board;
                }
            }
            for (i, &len) in q.track.iter().enumerate() {
                for k in 0..=len {
                    set(TRACK + 12 * i + k);
                }
            }
            for i in 0..5 {
                // If an area finishes full a future gift can be wasted there.
                // Never reject a plan on the assumption it must be used.
                let full = match i {
                    0 => q.grid[0] == 65535,
                    1 => q.grid[1] == 2047,
                    _ => q.track[i - 2] == 11,
                };
                for n in 0..16 {
                    if full || n as i8 <= q.paid[i] {
                        set(PAID + 16 * i + n);
                    }
                }
            }
            for n in 24..=26 {
                if n >= q.cost {
                    set(BUDGET + n as usize - 24);
                }
            }
            for a in 0..=80 {
                if q.score(a, 0) <= 280 {
                    break;
                }
                for b in 0..=55 {
                    if q.score(a, b) <= 280 {
                        break;
                    }
                    set(LOSS + 56 * a as usize + b as usize);
                }
            }
        }
        Self {
            t,
            masks,
            words,
            margin,
            plans,
        }
    }

    /// Optimistic score margins in 64 representative layouts. The global
    /// necessary test above still uses the complete catalog. The extra
    /// channels measure robustness to further lost points or a missed pick.
    pub fn margins(&self, x: &mut super::Features, plans: u64, budget: i8, loss: [u8; 2]) {
        let mut bits = plans;
        let mut high = 0;
        let mut spare = 0;
        let reserve = if budget >= 25 {
            self.masks[(BUDGET + budget as usize - 25) * self.words]
        } else {
            0
        };
        let scores = &self.margin[loss[0] as usize * 56 + loss[1] as usize];
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            let v = scores[i];
            high = high.max(v);
            if (reserve >> i) & 1 != 0 {
                spare = spare.max(v);
            }
            x[192 + i] = v;
            bits &= bits - 1;
        }
        for (i, v) in [high, spare].into_iter().enumerate() {
            let k = 176 + 6 * i;
            x[k] = v;
            for (j, t) in [1, 5, 10, 20, 30].into_iter().enumerate() {
                x[k + 1 + j] = 16 * (v >= t) as u8;
            }
        }
    }

    pub fn viable(&self, ids: [usize; 5], paid: [u8; 5], budget: i8, loss: [u8; 2]) -> (u64, bool) {
        if budget < 24 {
            return (0, false);
        }
        let [y, b, g, o, p] = ids;
        let [a, c, d, e, f] = paid.map(usize::from);
        let rows = [
            compact(y),
            BLUE + b,
            TRACK + g,
            TRACK + 12 + o,
            TRACK + 24 + p,
            PAID + a,
            PAID + 16 + c,
            PAID + 32 + d,
            PAID + 48 + e,
            PAID + 64 + f,
            BUDGET + budget.min(26) as usize - 24,
            LOSS + 56 * loss[0] as usize + loss[1] as usize,
        ]
        .map(|r| r * self.words);
        let mut top = 0;
        for k in 0..self.words {
            let mut mask =
                self.masks[rows[0] + k] & self.masks[rows[1] + k] & self.masks[rows[11] + k];
            if mask == 0 {
                continue;
            }
            for &r in &rows[2..11] {
                mask &= self.masks[r + k];
            }
            if mask != 0 {
                if k == 0 {
                    top = mask;
                }
                return (top, true);
            }
        }
        (top, false)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn relaxed_layout_counts() {
        let tab = &*super::super::TABLES;
        assert_eq!(
            [24, 25, 26].map(|c| tab.plans.iter().filter(|p| p.cost == c).count()),
            [7, 396, 9529]
        );
        assert_eq!(tab.plans.len(), 9932);
        for q in &tab.plans {
            let [y, b] = q.grid;
            let [g, o, p] = q.track;
            assert!(
                tab.viable(
                    [y, b, g, o, p],
                    q.paid.map(|x| x.max(0) as u8),
                    q.cost,
                    [0, 0]
                )
                .1
            );
        }
    }
}
