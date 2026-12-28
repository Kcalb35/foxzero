from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ENGINE,
    EXT,
    LAB,
    build_variant,
    copy_engine,
    format_bench_rows,
    run_bench,
    run_cargo_test,
    sha256_file,
)


def replace_one(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"{path.name}: expected 1 match for:\n{old}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")


# Shared rule trait + SmallBonusStack + SearchState40 / SearchState32 (zero rule duplication!)
PENDING_SHARED_CODE = r'''
/// Common interface so `State` and compact `SearchState*` share one rule engine.
pub(crate) trait PendingQueue: Copy + Eq {
    fn is_empty(&self) -> bool;
    fn len(&self) -> usize;
    fn last_raw(&self) -> Option<u8>;
    fn push_raw(&mut self, raw: u8) -> bool;
    fn pop_raw(&mut self) -> Option<u8>;
}

impl PendingQueue for BonusStack {
    #[inline]
    fn is_empty(&self) -> bool {
        BonusStack::is_empty(self)
    }
    #[inline]
    fn len(&self) -> usize {
        BonusStack::len(self)
    }
    #[inline]
    fn last_raw(&self) -> Option<u8> {
        (self.len > 0).then(|| self.items[(self.len - 1) as usize])
    }
    #[inline]
    fn push_raw(&mut self, raw: u8) -> bool {
        if (self.len as usize) >= 16 {
            return false;
        }
        BonusStack::push_raw(self, raw);
        true
    }
    #[inline]
    fn pop_raw(&mut self) -> Option<u8> {
        BonusStack::pop_raw(self)
    }
}

/// Shift-register pending stack packing up to 5 bonus codes (`raw + 1` in 1..=45)
/// into 30 bits of a `u32`. Top of stack lives in bits 0..6.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub(crate) struct SmallBonusStack(u32);

impl SmallBonusStack {
    #[inline]
    pub(crate) fn from_bonus_stack(b: &BonusStack) -> Option<Self> {
        if b.len > 4 {
            return None;
        }
        let mut bits = 0u32;
        for i in 0..b.len as usize {
            bits = (bits << 6) | (b.items[i] as u32 + 1);
        }
        Some(Self(bits))
    }

    #[inline]
    pub(crate) fn to_bonus_stack(self) -> BonusStack {
        let mut out = BonusStack::EMPTY;
        let mut tmp = [0u8; 5];
        let mut n = 0usize;
        let mut v = self.0;
        while v != 0 {
            tmp[n] = (v & 0x3f) as u8 - 1;
            n += 1;
            v >>= 6;
        }
        for i in (0..n).rev() {
            out.push_raw(tmp[i]);
        }
        out
    }
}

impl PendingQueue for SmallBonusStack {
    #[inline]
    fn is_empty(&self) -> bool {
        self.0 == 0
    }
    #[inline]
    fn len(&self) -> usize {
        if self.0 == 0 {
            0
        } else {
            ((32 - self.0.leading_zeros() + 5) / 6) as usize
        }
    }
    #[inline]
    fn last_raw(&self) -> Option<u8> {
        (self.0 != 0).then(|| (self.0 & 0x3f) as u8 - 1)
    }
    #[inline]
    fn push_raw(&mut self, raw: u8) -> bool {
        if (self.0 >> 24) != 0 {
            return false;
        }
        self.0 = (self.0 << 6) | (raw as u32 + 1);
        true
    }
    #[inline]
    fn pop_raw(&mut self) -> Option<u8> {
        if self.0 == 0 {
            return None;
        }
        let raw = (self.0 & 0x3f) as u8 - 1;
        self.0 >>= 6;
        Some(raw)
    }
}

/// Shared board/rule view trait so transition, reward, and action-list helpers exist once.
pub(crate) trait BoardAccess {
    type Q: PendingQueue;
    fn round(&self) -> u8;
    fn set_round(&mut self, v: u8);
    fn passive(&self) -> bool;
    fn set_passive(&mut self, v: bool);
    fn phase(&self) -> Phase;
    fn set_phase(&mut self, v: Phase);
    fn attempts(&self) -> u8;
    fn set_attempts(&mut self, v: u8);
    fn die(&self, d: usize) -> u8;
    fn set_die(&mut self, d: usize, v: u8);
    fn pool(&self) -> u8;
    fn set_pool(&mut self, v: u8);
    fn tray(&self) -> u8;
    fn set_tray(&mut self, v: u8);
    fn used(&self) -> u8;
    fn set_used(&mut self, v: u8);
    fn rerolls(&self) -> u8;
    fn set_rerolls(&mut self, v: u8);
    fn extras(&self) -> u8;
    fn set_extras(&mut self, v: u8);
    fn pending(&self) -> &Self::Q;
    fn pending_mut(&mut self) -> &mut Self::Q;
    fn yellow(&self) -> u16;
    fn set_yellow(&mut self, v: u16);
    fn blue(&self) -> u16;
    fn set_blue(&mut self, v: u16);
    fn green(&self) -> u8;
    fn set_green(&mut self, v: u8);
    fn orange(&self) -> Track;
    fn orange_mut(&mut self) -> &mut Track;
    fn purple(&self) -> Track;
    fn purple_mut(&mut self) -> &mut Track;
}

impl BoardAccess for State {
    type Q = BonusStack;
    #[inline] fn round(&self) -> u8 { self.round }
    #[inline] fn set_round(&mut self, v: u8) { self.round = v; }
    #[inline] fn passive(&self) -> bool { self.passive }
    #[inline] fn set_passive(&mut self, v: bool) { self.passive = v; }
    #[inline] fn phase(&self) -> Phase { self.phase }
    #[inline] fn set_phase(&mut self, v: Phase) { self.phase = v; }
    #[inline] fn attempts(&self) -> u8 { self.attempts }
    #[inline] fn set_attempts(&mut self, v: u8) { self.attempts = v; }
    #[inline] fn die(&self, d: usize) -> u8 { self.dice[d] }
    #[inline] fn set_die(&mut self, d: usize, v: u8) { self.dice[d] = v; }
    #[inline] fn pool(&self) -> u8 { self.pool }
    #[inline] fn set_pool(&mut self, v: u8) { self.pool = v; }
    #[inline] fn tray(&self) -> u8 { self.tray }
    #[inline] fn set_tray(&mut self, v: u8) { self.tray = v; }
    #[inline] fn used(&self) -> u8 { self.used }
    #[inline] fn set_used(&mut self, v: u8) { self.used = v; }
    #[inline] fn rerolls(&self) -> u8 { self.rerolls }
    #[inline] fn set_rerolls(&mut self, v: u8) { self.rerolls = v; }
    #[inline] fn extras(&self) -> u8 { self.extras }
    #[inline] fn set_extras(&mut self, v: u8) { self.extras = v; }
    #[inline] fn pending(&self) -> &BonusStack { &self.pending }
    #[inline] fn pending_mut(&mut self) -> &mut BonusStack { &mut self.pending }
    #[inline] fn yellow(&self) -> u16 { self.yellow }
    #[inline] fn set_yellow(&mut self, v: u16) { self.yellow = v; }
    #[inline] fn blue(&self) -> u16 { self.blue }
    #[inline] fn set_blue(&mut self, v: u16) { self.blue = v; }
    #[inline] fn green(&self) -> u8 { self.green }
    #[inline] fn set_green(&mut self, v: u8) { self.green = v; }
    #[inline] fn orange(&self) -> Track { self.orange }
    #[inline] fn orange_mut(&mut self) -> &mut Track { &mut self.orange }
    #[inline] fn purple(&self) -> Track { self.purple }
    #[inline] fn purple_mut(&mut self) -> &mut Track { &mut self.purple }
}

#[inline]
fn board_allowed<B: BoardAccess>(b: &B, m: Mark) -> bool {
    match m {
        Yellow(i) => i < 16 && Y[i as usize] != 0 && (b.yellow() & (1 << i)) == 0,
        Blue(v) => (2..=12).contains(&v) && (b.blue() & (1 << (v - 2))) == 0,
        Green => b.green() < 11,
        Orange(v) => (1..=6).contains(&v) && b.orange().len() < 11,
        Purple(v) => {
            (1..=6).contains(&v)
                && b.purple().len() < 11
                && b.purple().last().is_none_or(|p| p == 6 || p < v)
        }
    }
}

#[inline]
fn board_single_choice<B: BoardAccess>(s: &B, b: Bonus) -> ChoiceCount {
    match b {
        Yx => {
            let bits = !s.yellow() & !0x1248;
            match bits.count_ones() {
                0 => ChoiceCount::None,
                1 => ChoiceCount::One(Yellow(bits.trailing_zeros() as u8)),
                _ => ChoiceCount::Many,
            }
        }
        Bx => {
            let bits = 0x07ffu16 & !s.blue();
            match bits.count_ones() {
                0 => ChoiceCount::None,
                1 => ChoiceCount::One(Blue(bits.trailing_zeros() as u8 + 2)),
                _ => ChoiceCount::Many,
            }
        }
        Any => {
            let y_open = !s.yellow() & !0x1248;
            let b_open = 0x07ffu16 & !s.blue();
            let g = s.green() < 11;
            let o = s.orange().len() < 11;
            let p = s.purple().len() < 11;
            let total = y_open.count_ones() + b_open.count_ones() + u32::from(g) + u32::from(o) + u32::from(p);
            match total {
                0 => ChoiceCount::None,
                1 => {
                    if y_open != 0 {
                        ChoiceCount::One(Yellow(y_open.trailing_zeros() as u8))
                    } else if b_open != 0 {
                        ChoiceCount::One(Blue(b_open.trailing_zeros() as u8 + 2))
                    } else if g {
                        ChoiceCount::One(Green)
                    } else if o {
                        ChoiceCount::One(Orange(6))
                    } else {
                        ChoiceCount::One(Purple(6))
                    }
                }
                _ => ChoiceCount::Many,
            }
        }
        Fixed(m) => {
            if board_allowed(s, m) {
                ChoiceCount::One(m)
            } else {
                ChoiceCount::None
            }
        }
        Extra | Reroll => ChoiceCount::None,
    }
}

#[inline]
fn board_mark_rewards<B: BoardAccess>(s: &B, m: Mark, buf: &mut [Bonus; 2]) -> usize {
    let mut count = 0;
    match m {
        Yellow(i) => {
            let row = i / 4;
            if row < 3 && full(s.yellow(), 15 << (row * 4)) {
                push_reward(
                    buf,
                    &mut count,
                    [Bx, Fixed(Orange(4)), Fixed(Green)][row as usize],
                );
            }
            if i % 5 == 0 && full(s.yellow(), 0x8421) {
                push_reward(buf, &mut count, Extra);
            }
        }
        Blue(v) => {
            let bit = 1u16 << (v - 2);
            for (mask, b) in [
                (7, Fixed(Orange(5))),
                (0x78, Yx),
                (0x88, Reroll),
                (0x111, Fixed(Green)),
                (0x222, Fixed(Purple(6))),
                (0x444, Extra),
            ] {
                if bit & mask != 0 && full(s.blue(), mask) {
                    push_reward(buf, &mut count, b);
                }
            }
        }
        Green => match s.green() {
            4 => push_reward(buf, &mut count, Extra),
            6 => push_reward(buf, &mut count, Bx),
            9 => push_reward(buf, &mut count, Fixed(Purple(6))),
            10 => push_reward(buf, &mut count, Reroll),
            _ => (),
        },
        Orange(_) => match s.orange().len() {
            3 => push_reward(buf, &mut count, Reroll),
            5 => push_reward(buf, &mut count, Yx),
            6 => push_reward(buf, &mut count, Extra),
            10 => push_reward(buf, &mut count, Fixed(Purple(6))),
            _ => (),
        },
        Purple(_) => match s.purple().len() {
            3 | 8 => push_reward(buf, &mut count, Reroll),
            4 => push_reward(buf, &mut count, Bx),
            5 | 11 => push_reward(buf, &mut count, Extra),
            6 => push_reward(buf, &mut count, Yx),
            9 => push_reward(buf, &mut count, Fixed(Green)),
            10 => push_reward(buf, &mut count, Fixed(Orange(6))),
            _ => (),
        },
    }
    count
}

#[inline]
fn board_mark<B: BoardAccess>(s: &mut B, m: Mark) -> bool {
    match m {
        Yellow(i) => s.set_yellow(s.yellow() | (1 << i)),
        Blue(v) => s.set_blue(s.blue() | (1 << (v - 2))),
        Green => s.set_green(s.green() + 1),
        Orange(v) => s.orange_mut().push(v),
        Purple(v) => s.purple_mut().push(v),
    }
    let mut rewards = [Any; 2];
    let count = board_mark_rewards(s, m, &mut rewards);
    for &reward in rewards[..count].iter().rev() {
        match reward {
            Extra => s.set_extras(s.extras() + 1),
            Reroll => s.set_rerolls(s.rerolls() + 1),
            b => {
                let raw = encode_bonus(b).expect("invalid bonus");
                if !s.pending_mut().push_raw(raw) {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn board_finish_pick<B: BoardAccess>(s: &mut B) {
    s.set_attempts(s.attempts() + 1);
    if s.passive() || s.attempts() == 3 || s.pool() == 0 {
        s.set_tray(s.tray() | s.pool());
        s.set_pool(0);
        s.set_phase(Extras);
    } else {
        s.set_phase(Roll);
    }
}

#[inline]
fn board_finish_turn<B: BoardAccess>(s: &mut B) -> bool {
    if s.passive() && s.round() == 6 {
        s.set_phase(End);
        s.set_rerolls(0);
        return true;
    }
    let passive = !s.passive();
    s.set_passive(passive);
    if !passive {
        let r = s.round() + 1;
        s.set_round(r);
        match r {
            2 => s.set_extras(s.extras() + 1),
            3 => s.set_rerolls(s.rerolls() + 1),
            4 => {
                if !s.pending_mut().push_raw(0) {
                    return false;
                }
            }
            _ => (),
        }
    }
    s.set_phase(Roll);
    s.set_attempts(0);
    s.set_used(0);
    s.set_pool(ALL);
    s.set_tray(0);
    for d in 0..6 {
        s.set_die(d, 0);
    }
    true
}

#[inline]
fn board_has_any_take<B: BoardAccess>(s: &B, mask: u8) -> bool {
    let yellow_open = !s.yellow() & !0x1248;
    let blue_sum = s.die(1).saturating_add(s.die(5));
    if (mask & ((1 << 1) | (1 << 5))) != 0 && board_allowed(s, Blue(blue_sum)) {
        return true;
    }
    let g_req = GREEN.get(s.green() as usize).copied();
    let o_ok = s.orange().len() < 11;
    let p_len_ok = s.purple().len() < 11;
    let p_last = s.purple().last();
    let purple_ok = |v: u8| p_len_ok && (1..=6).contains(&v) && p_last.is_none_or(|p| p == 6 || p < v);
    if (mask & 1) != 0 {
        let v = s.die(0);
        if (1..=6).contains(&v) && (YELLOW_MASK[v as usize] & yellow_open) != 0 {
            return true;
        }
    }
    if (mask & 4) != 0 && g_req.is_some_and(|n| s.die(2) >= n) {
        return true;
    }
    if (mask & 8) != 0 && o_ok && (1..=6).contains(&s.die(3)) {
        return true;
    }
    if (mask & 16) != 0 && purple_ok(s.die(4)) {
        return true;
    }
    if (mask & 32) != 0 {
        let v = s.die(5);
        if ((1..=6).contains(&v) && (YELLOW_MASK[v as usize] & yellow_open) != 0)
            || g_req.is_some_and(|n| v >= n)
            || (o_ok && (1..=6).contains(&v))
            || purple_ok(v)
        {
            return true;
        }
    }
    false
}

#[inline]
fn board_forced_finish<B: BoardAccess>(s: &B) -> bool {
    match s.phase() {
        Pick => {
            (s.passive() || s.rerolls() == 0)
                && !board_has_any_take(s, if s.passive() { s.tray() } else { s.pool() })
                && !(s.passive() && board_has_any_take(s, ALL ^ s.tray()))
        }
        Extras => s.extras() == 0 || !board_has_any_take(s, ALL ^ s.used()),
        Roll | End => false,
    }
}

#[inline]
pub(crate) fn board_apply_and_settle<B: BoardAccess>(s: &mut B, a: Action) -> bool {
    let ok = match a {
        Fill(m) => {
            s.pending_mut().pop_raw();
            board_mark(s, m)
        }
        RollAgain => {
            s.set_rerolls(s.rerolls() - 1);
            s.set_phase(Roll);
            true
        }
        Finish if s.phase() == Pick => {
            board_finish_pick(s);
            true
        }
        Finish => board_finish_turn(s),
        Take(d, m) => {
            if s.phase() == Extras {
                s.set_used(s.used() | (1 << d));
                s.set_extras(s.extras() - 1);
            } else {
                if !s.passive() {
                    s.set_pool(s.pool() & !(1 << d));
                    let chosen = s.die(d as usize);
                    for i in 0..6 {
                        if s.pool() & (1 << i) != 0 && s.die(i) < chosen {
                            s.set_pool(s.pool() & !(1 << i));
                            s.set_tray(s.tray() | (1 << i));
                        }
                    }
                }
                board_finish_pick(s);
            }
            board_mark(s, m)
        }
    };
    if !ok {
        return false;
    }
    loop {
        if let Some(raw) = s.pending().last_raw() {
            match board_single_choice(s, decode_bonus(raw)) {
                ChoiceCount::Many => return true,
                ChoiceCount::One(m) => {
                    s.pending_mut().pop_raw();
                    if !board_mark(s, m) {
                        return false;
                    }
                }
                ChoiceCount::None => {
                    s.pending_mut().pop_raw();
                }
            }
            continue;
        }
        if board_forced_finish(s) {
            if s.phase() == Pick {
                board_finish_pick(s);
            } else if !board_finish_turn(s) {
                return false;
            }
            continue;
        }
        break;
    }
    true
}

pub(crate) fn board_fill_actions<B: BoardAccess>(s: &B, out: &mut ActionList) {
    out.clear();
    if let Some(raw) = s.pending().last_raw() {
        let b = decode_bonus(raw);
        if matches!(b, Any | Yx) {
            let mut bits = !s.yellow() & !0x1248;
            while bits != 0 {
                let i = bits.trailing_zeros() as u8;
                out.push(Fill(Yellow(i)));
                bits &= bits - 1;
            }
        }
        if matches!(b, Any | Bx) {
            let mut bits = 0x07ffu16 & !s.blue();
            while bits != 0 {
                let idx = bits.trailing_zeros() as u8;
                out.push(Fill(Blue(idx + 2)));
                bits &= bits - 1;
            }
        }
        match b {
            Any => {
                if s.green() < 11 { out.push(Fill(Green)); }
                if s.orange().len() < 11 { out.push(Fill(Orange(6))); }
                if s.purple().len() < 11 { out.push(Fill(Purple(6))); }
            }
            Fixed(m) if board_allowed(s, m) => out.push(Fill(m)),
            _ => (),
        }
        return;
    }
    let push_takes = |mask: u8, out: &mut ActionList| {
        let yellow_open = !s.yellow() & !0x1248;
        let blue_mark = Blue(s.die(1).saturating_add(s.die(5)));
        let blue_ok = board_allowed(s, blue_mark);
        let g_req = GREEN.get(s.green() as usize).copied();
        let o_ok = s.orange().len() < 11;
        let p_len_ok = s.purple().len() < 11;
        let p_last = s.purple().last();
        if (mask & 1) != 0 {
            let v = s.die(0);
            if (1..=6).contains(&v) {
                let mut bits = YELLOW_MASK[v as usize] & yellow_open;
                while bits != 0 {
                    let i = bits.trailing_zeros() as u8;
                    out.push(Take(0, Yellow(i)));
                    bits &= bits - 1;
                }
            }
        }
        if (mask & 2) != 0 && blue_ok { out.push(Take(1, blue_mark)); }
        if (mask & 4) != 0 && g_req.is_some_and(|n| s.die(2) >= n) { out.push(Take(2, Green)); }
        if (mask & 8) != 0 && o_ok {
            let v = s.die(3);
            if (1..=6).contains(&v) { out.push(Take(3, Orange(v))); }
        }
        if (mask & 16) != 0 && p_len_ok {
            let v = s.die(4);
            if (1..=6).contains(&v) && p_last.is_none_or(|p| p == 6 || p < v) { out.push(Take(4, Purple(v))); }
        }
        if (mask & 32) != 0 {
            let v = s.die(5);
            if (1..=6).contains(&v) {
                let mut bits = YELLOW_MASK[v as usize] & yellow_open;
                while bits != 0 {
                    let i = bits.trailing_zeros() as u8;
                    out.push(Take(5, Yellow(i)));
                    bits &= bits - 1;
                }
            }
            if blue_ok { out.push(Take(5, blue_mark)); }
            if g_req.is_some_and(|n| v >= n) { out.push(Take(5, Green)); }
            if o_ok && (1..=6).contains(&v) { out.push(Take(5, Orange(v))); }
            if p_len_ok && (1..=6).contains(&v) && p_last.is_none_or(|p| p == 6 || p < v) { out.push(Take(5, Purple(v))); }
        }
    };
    match s.phase() {
        Pick => {
            push_takes(if s.passive() { s.tray() } else { s.pool() }, out);
            if s.passive() && out.is_empty() {
                push_takes(ALL ^ s.tray(), out);
            }
            let has_take = !out.is_empty();
            if !s.passive() && s.rerolls() > 0 {
                out.push(RollAgain);
            }
            if !has_take {
                out.push(Finish);
            }
        }
        Extras => {
            if s.extras() > 0 {
                push_takes(ALL ^ s.used(), out);
            }
            out.push(Finish);
        }
        Roll | End => (),
    }
}
'''

SEARCH_STATE_40 = r'''
/// 40-byte search state sharing all rules with `State` via `BoardAccess`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SearchState {
    orange: Track,            // 8
    purple: Track,            // 8
    pending: SmallBonusStack, // 4
    yellow: u16,              // 2
    blue: u16,                // 2
    dice: [u8; 6],            // 6
    pool: u8,                 // 1
    tray: u8,                 // 1
    used: u8,                 // 1
    green: u8,                // 1
    rerolls: u8,              // 1
    extras: u8,               // 1
    // bits 0..3 round, 3 passive, 4..6 phase, 6..8 attempts
    meta: u8,                 // 1
    _pad: [u8; 3],            // 3 -> total 40 bytes
}

impl std::hash::Hash for SearchState {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        h.write_u64(self.orange.0 | ((self.yellow as u64) << 48));
        h.write_u64(self.purple.0 | ((self.blue as u64) << 48));
        let [a, b, c, d, e, f] = self.dice;
        h.write_u64(u64::from_le_bytes([a, b, c, d, e, f, self.pool, self.tray]));
        h.write_u64(u64::from_le_bytes([
            self.used, self.green, self.rerolls, self.extras, self.meta, 0, 0, 0,
        ]) ^ ((self.pending.0 as u64) << 32));
    }
}

impl SearchState {
    #[inline]
    pub(crate) fn from_state(s: &State) -> Option<Self> {
        let pending = SmallBonusStack::from_bonus_stack(&s.pending)?;
        Some(Self {
            orange: s.orange,
            purple: s.purple,
            pending,
            yellow: s.yellow,
            blue: s.blue,
            dice: s.dice,
            pool: s.pool,
            tray: s.tray,
            used: s.used,
            green: s.green,
            rerolls: s.rerolls,
            extras: s.extras,
            meta: (s.round & 7) | ((s.passive as u8) << 3) | ((s.phase as u8) << 4) | ((s.attempts & 3) << 6),
            _pad: [0; 3],
        })
    }

    #[inline]
    pub(crate) fn to_state(self) -> State {
        let phase = match (self.meta >> 4) & 3 {
            0 => Roll,
            1 => Pick,
            2 => Extras,
            _ => End,
        };
        State {
            round: self.meta & 7,
            passive: (self.meta & 8) != 0,
            phase,
            attempts: (self.meta >> 6) & 3,
            dice: self.dice,
            pool: self.pool,
            tray: self.tray,
            used: self.used,
            rerolls: self.rerolls,
            extras: self.extras,
            pending: self.pending.to_bonus_stack(),
            yellow: self.yellow,
            blue: self.blue,
            green: self.green,
            orange: self.orange,
            purple: self.purple,
        }
    }

    #[inline]
    pub(crate) fn estimate_key(&self) -> [u64; 4] {
        self.to_state().estimate_key()
    }
}

impl BoardAccess for SearchState {
    type Q = SmallBonusStack;
    #[inline] fn round(&self) -> u8 { self.meta & 7 }
    #[inline] fn set_round(&mut self, v: u8) { self.meta = (self.meta & !7) | (v & 7); }
    #[inline] fn passive(&self) -> bool { (self.meta & 8) != 0 }
    #[inline] fn set_passive(&mut self, v: bool) { self.meta = (self.meta & !8) | ((v as u8) << 3); }
    #[inline] fn phase(&self) -> Phase {
        match (self.meta >> 4) & 3 {
            0 => Roll,
            1 => Pick,
            2 => Extras,
            _ => End,
        }
    }
    #[inline] fn set_phase(&mut self, v: Phase) { self.meta = (self.meta & !0x30) | ((v as u8) << 4); }
    #[inline] fn attempts(&self) -> u8 { (self.meta >> 6) & 3 }
    #[inline] fn set_attempts(&mut self, v: u8) { self.meta = (self.meta & !0xc0) | ((v & 3) << 6); }
    #[inline] fn die(&self, d: usize) -> u8 { self.dice[d] }
    #[inline] fn set_die(&mut self, d: usize, v: u8) { self.dice[d] = v; }
    #[inline] fn pool(&self) -> u8 { self.pool }
    #[inline] fn set_pool(&mut self, v: u8) { self.pool = v; }
    #[inline] fn tray(&self) -> u8 { self.tray }
    #[inline] fn set_tray(&mut self, v: u8) { self.tray = v; }
    #[inline] fn used(&self) -> u8 { self.used }
    #[inline] fn set_used(&mut self, v: u8) { self.used = v; }
    #[inline] fn rerolls(&self) -> u8 { self.rerolls }
    #[inline] fn set_rerolls(&mut self, v: u8) { self.rerolls = v; }
    #[inline] fn extras(&self) -> u8 { self.extras }
    #[inline] fn set_extras(&mut self, v: u8) { self.extras = v; }
    #[inline] fn pending(&self) -> &SmallBonusStack { &self.pending }
    #[inline] fn pending_mut(&mut self) -> &mut SmallBonusStack { &mut self.pending }
    #[inline] fn yellow(&self) -> u16 { self.yellow }
    #[inline] fn set_yellow(&mut self, v: u16) { self.yellow = v; }
    #[inline] fn blue(&self) -> u16 { self.blue }
    #[inline] fn set_blue(&mut self, v: u16) { self.blue = v; }
    #[inline] fn green(&self) -> u8 { self.green }
    #[inline] fn set_green(&mut self, v: u8) { self.green = v; }
    #[inline] fn orange(&self) -> Track { self.orange }
    #[inline] fn orange_mut(&mut self) -> &mut Track { &mut self.orange }
    #[inline] fn purple(&self) -> Track { self.purple }
    #[inline] fn purple_mut(&mut self) -> &mut Track { &mut self.purple }
}
'''

SEARCH_STATE_32 = r'''
/// 32-byte search state sharing all rules with `State` via `BoardAccess`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SearchState {
    orange: Track,            // 8
    purple: Track,            // 8
    pending: SmallBonusStack, // 4
    yellow: u16,              // 2
    blue: u16,                // 2
    // bits 0..24 dice (4b x 6), 24..30 pool, 30..36 tray, 36..42 used,
    // 42..46 green, 46..49 round, 49 passive, 50..52 phase, 52..54 attempts,
    // 54..59 rerolls, 59..64 extras
    flags: u64,               // 8 -> total 32 bytes
}

impl std::hash::Hash for SearchState {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        h.write_u64(self.orange.0 | ((self.yellow as u64) << 48));
        h.write_u64(self.purple.0 | ((self.blue as u64) << 48));
        h.write_u64(self.flags);
        h.write_u32(self.pending.0);
    }
}

impl SearchState {
    #[inline]
    pub(crate) fn from_state(s: &State) -> Option<Self> {
        if s.rerolls >= 32 || s.extras >= 32 {
            return None;
        }
        let pending = SmallBonusStack::from_bonus_stack(&s.pending)?;
        let d = s.dice;
        let flags = (d[0] as u64)
            | ((d[1] as u64) << 4)
            | ((d[2] as u64) << 8)
            | ((d[3] as u64) << 12)
            | ((d[4] as u64) << 16)
            | ((d[5] as u64) << 20)
            | ((s.pool as u64) << 24)
            | ((s.tray as u64) << 30)
            | ((s.used as u64) << 36)
            | ((s.green as u64) << 42)
            | ((s.round as u64) << 46)
            | ((s.passive as u64) << 49)
            | ((s.phase as u64) << 50)
            | ((s.attempts as u64) << 52)
            | ((s.rerolls as u64) << 54)
            | ((s.extras as u64) << 59);
        Some(Self {
            orange: s.orange,
            purple: s.purple,
            pending,
            yellow: s.yellow,
            blue: s.blue,
            flags,
        })
    }

    #[inline]
    pub(crate) fn to_state(self) -> State {
        State {
            round: self.round(),
            passive: self.passive(),
            phase: self.phase(),
            attempts: self.attempts(),
            dice: [
                self.die(0), self.die(1), self.die(2),
                self.die(3), self.die(4), self.die(5),
            ],
            pool: self.pool(),
            tray: self.tray(),
            used: self.used(),
            rerolls: self.rerolls(),
            extras: self.extras(),
            pending: self.pending.to_bonus_stack(),
            yellow: self.yellow,
            blue: self.blue,
            green: self.green(),
            orange: self.orange,
            purple: self.purple,
        }
    }

    #[inline]
    pub(crate) fn estimate_key(&self) -> [u64; 4] {
        self.to_state().estimate_key()
    }
}

impl BoardAccess for SearchState {
    type Q = SmallBonusStack;
    #[inline] fn round(&self) -> u8 { ((self.flags >> 46) & 7) as u8 }
    #[inline] fn set_round(&mut self, v: u8) { self.flags = (self.flags & !(7 << 46)) | ((v as u64 & 7) << 46); }
    #[inline] fn passive(&self) -> bool { (self.flags & (1 << 49)) != 0 }
    #[inline] fn set_passive(&mut self, v: bool) { self.flags = (self.flags & !(1 << 49)) | ((v as u64) << 49); }
    #[inline] fn phase(&self) -> Phase {
        match (self.flags >> 50) & 3 {
            0 => Roll,
            1 => Pick,
            2 => Extras,
            _ => End,
        }
    }
    #[inline] fn set_phase(&mut self, v: Phase) { self.flags = (self.flags & !(3 << 50)) | ((v as u64 & 3) << 50); }
    #[inline] fn attempts(&self) -> u8 { ((self.flags >> 52) & 3) as u8 }
    #[inline] fn set_attempts(&mut self, v: u8) { self.flags = (self.flags & !(3 << 52)) | ((v as u64 & 3) << 52); }
    #[inline] fn die(&self, d: usize) -> u8 { ((self.flags >> (d * 4)) & 0xf) as u8 }
    #[inline] fn set_die(&mut self, d: usize, v: u8) {
        let shift = d * 4;
        self.flags = (self.flags & !(0xf << shift)) | ((v as u64 & 0xf) << shift);
    }
    #[inline] fn pool(&self) -> u8 { ((self.flags >> 24) & 0x3f) as u8 }
    #[inline] fn set_pool(&mut self, v: u8) { self.flags = (self.flags & !(0x3f << 24)) | ((v as u64 & 0x3f) << 24); }
    #[inline] fn tray(&self) -> u8 { ((self.flags >> 30) & 0x3f) as u8 }
    #[inline] fn set_tray(&mut self, v: u8) { self.flags = (self.flags & !(0x3f << 30)) | ((v as u64 & 0x3f) << 30); }
    #[inline] fn used(&self) -> u8 { ((self.flags >> 36) & 0x3f) as u8 }
    #[inline] fn set_used(&mut self, v: u8) { self.flags = (self.flags & !(0x3f << 36)) | ((v as u64 & 0x3f) << 36); }
    #[inline] fn rerolls(&self) -> u8 { ((self.flags >> 54) & 0x1f) as u8 }
    #[inline] fn set_rerolls(&mut self, v: u8) { self.flags = (self.flags & !(0x1f << 54)) | ((v as u64 & 0x1f) << 54); }
    #[inline] fn extras(&self) -> u8 { ((self.flags >> 59) & 0x1f) as u8 }
    #[inline] fn set_extras(&mut self, v: u8) { self.flags = (self.flags & !(0x1f << 59)) | ((v as u64 & 0x1f) << 59); }
    #[inline] fn pending(&self) -> &SmallBonusStack { &self.pending }
    #[inline] fn pending_mut(&mut self) -> &mut SmallBonusStack { &mut self.pending }
    #[inline] fn yellow(&self) -> u16 { self.yellow }
    #[inline] fn set_yellow(&mut self, v: u16) { self.yellow = v; }
    #[inline] fn blue(&self) -> u16 { self.blue }
    #[inline] fn set_blue(&mut self, v: u16) { self.blue = v; }
    #[inline] fn green(&self) -> u8 { ((self.flags >> 42) & 0xf) as u8 }
    #[inline] fn set_green(&mut self, v: u8) { self.flags = (self.flags & !(0xf << 42)) | ((v as u64 & 0xf) << 42); }
    #[inline] fn orange(&self) -> Track { self.orange }
    #[inline] fn orange_mut(&mut self) -> &mut Track { &mut self.orange }
    #[inline] fn purple(&self) -> Track { self.purple }
    #[inline] fn purple_mut(&mut self) -> &mut Track { &mut self.purple }
}
'''


def apply_search_state(src: Path, size: int) -> None:
    solo_p = src / "src/solo.rs"
    state_code = SEARCH_STATE_40 if size == 40 else SEARCH_STATE_32
    solo_s = solo_p.read_text(encoding="utf-8")
    solo_s += "\n" + PENDING_SHARED_CODE + "\n" + state_code
    solo_p.write_text(solo_s, encoding="utf-8")
    # Also add size test in solo.rs tests
    replace_one(
        solo_p,
        "        assert_eq!(std::mem::size_of::<BonusStack>(), 17);",
        f"        assert_eq!(std::mem::size_of::<BonusStack>(), 17);\n"
        f"        assert_eq!(std::mem::size_of::<SearchState>(), {size});\n"
        f"        assert_eq!(std::mem::size_of::<SmallBonusStack>(), 4);\n"
        f"        let s0 = Solo.initial();\n"
        f"        assert_eq!(SearchState::from_state(&s0).unwrap().to_state(), s0);",
    )

    search_p = src / "src/search.rs"
    replace_one(
        search_p,
        "    solo::{Action, Phase, State},",
        "    solo::{Action, BoardAccess, PendingQueue, Phase, SearchState, State, board_apply_and_settle, board_fill_actions},",
    )
    replace_one(
        search_p,
        "    cache: FxHashMap<State, f32>,",
        """    cache: FxHashMap<SearchState, f32>,
    fallback_cache: FxHashMap<State, f32>,""",
    )
    replace_one(
        search_p,
        "            cache: FxHashMap::default(),",
        """            cache: FxHashMap::default(),
            fallback_cache: FxHashMap::default(),""",
    )
    replace_one(
        search_p,
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.boundary_scores.clear();
    }""",
        """    pub fn reset(&mut self) {
        self.cache.clear();
        self.fallback_cache.clear();
        self.boundary_scores.clear();
    }""",
    )
    replace_one(
        search_p,
        """    fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        if self.stats.nodes % 32 == 0
            && self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err("deadline");
        }
        self.stats.depth = self.stats.depth.max(depth);
        // Simulated trees are dropped after one throw. Only the score cache
        // spans throws. A boundary never has children, so skipping this TT
        // lookup cannot affect the node budget, traversal, or tie breaking.
        let boundary = s.phase == Phase::Roll && s.pending.is_empty();
        if self.simulated && boundary {
            self.stats.evaluations += 1;
            return self.estimate(&s);
        }
        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            return match self.boundary_scores.entry(s.estimate_key()) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    Ok(*e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    e.insert(v);
                    Ok(v)
                }
            };
        }
        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }
        // A pending reward takes precedence even if the next phase is Roll.
        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
            self.stats.evaluations += usize::from(s.phase != Phase::End);
            if s.phase == Phase::End {
                self.model.afterstate(&s)?
            } else {
                self.estimate(&s)?
            }
        } else {
            let list = s.action_list();
            if list.is_empty() {
                return Err("unresolved deterministic state");
            }
            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                best = best.max(self.value(s, next, depth + 1)?);
            }
            best
        };
        if self.policy == Policy::ZeroRoll {
            self.cache.insert(s, v);
        }
        Ok(v)
    }""",
        """    fn value_compact(&mut self, mut s: SearchState, a: Action, depth: usize) -> Result<f32, &'static str> {
        let mut fallback = s;
        if !board_apply_and_settle(&mut s, a) {
            let mut full = fallback.to_state();
            return self.value_full(full, a, depth);
        }
        self.stats.nodes += 1;
        if self.stats.nodes % 32 == 0
            && self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err("deadline");
        }
        self.stats.depth = self.stats.depth.max(depth);
        let phase = s.phase();
        let boundary = phase == Phase::Roll && s.pending().is_empty();
        if self.simulated && boundary {
            self.stats.evaluations += 1;
            return self.estimate(&s.to_state());
        }
        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            let full = s.to_state();
            return match self.boundary_scores.entry(full.estimate_key()) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    Ok(*e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&full)?, &mut self.accumulator);
                    e.insert(v);
                    Ok(v)
                }
            };
        }
        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }
        let v = if self.policy == Policy::Greedy || phase == Phase::End || boundary {
            self.stats.evaluations += usize::from(phase != Phase::End);
            let full = s.to_state();
            if phase == Phase::End {
                self.model.afterstate(&full)?
            } else {
                self.estimate(&full)?
            }
        } else {
            let mut list = crate::solo::ActionList::new();
            board_fill_actions(&s, &mut list);
            if list.is_empty() {
                return Err("unresolved deterministic state");
            }
            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                best = best.max(self.value_compact(s, next, depth + 1)?);
            }
            best
        };
        if self.policy == Policy::ZeroRoll {
            self.cache.insert(s, v);
        }
        Ok(v)
    }

    fn value_full(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        if self.stats.nodes % 32 == 0
            && self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err("deadline");
        }
        self.stats.depth = self.stats.depth.max(depth);
        let boundary = s.phase == Phase::Roll && s.pending.is_empty();
        if self.simulated && boundary {
            self.stats.evaluations += 1;
            return self.estimate(&s);
        }
        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            return match self.boundary_scores.entry(s.estimate_key()) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    Ok(*e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    e.insert(v);
                    Ok(v)
                }
            };
        }
        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.fallback_cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }
        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
            self.stats.evaluations += usize::from(s.phase != Phase::End);
            if s.phase == Phase::End {
                self.model.afterstate(&s)?
            } else {
                self.estimate(&s)?
            }
        } else {
            let list = s.action_list();
            if list.is_empty() {
                return Err("unresolved deterministic state");
            }
            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                best = best.max(self.value_full(s, next, depth + 1)?);
            }
            best
        };
        if self.policy == Policy::ZeroRoll {
            self.fallback_cache.insert(s, v);
        }
        Ok(v)
    }

    fn value(&mut self, s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        if let Some(cs) = SearchState::from_state(&s) {
            self.value_compact(cs, a, depth)
        } else {
            self.value_full(s, a, depth)
        }
    }""",
    )
    replace_one(
        search_p,
        "let warm = !search.cache.is_empty() || !search.boundary_scores.is_empty();",
        "let warm = !search.cache.is_empty() || !search.fallback_cache.is_empty() || !search.boundary_scores.is_empty();",
    )
    replace_one(
        search_p,
        "assert!(search.cache.is_empty() && search.boundary_scores.is_empty());",
        "assert!(search.cache.is_empty() && search.fallback_cache.is_empty() && search.boundary_scores.is_empty());",
    )


def apply_fast_step(src: Path) -> None:
    solo_p = src / "src/solo.rs"
    # Reorder has_any_take to check cheap orange/green/blue conditions cleanly and avoid slice indexing
    replace_one(
        solo_p,
        """    #[inline]
    fn has_any_take(&self, mask: u8) -> bool {
        let yellow_open = !self.yellow & !0x1248;
        let blue_sum = self.dice[1].saturating_add(self.dice[5]);
        if (mask & ((1 << 1) | (1 << 5))) != 0 && self.allowed(Blue(blue_sum)) {
            return true;
        }
        let g_req = GREEN.get(self.green as usize).copied();
        let o_ok = self.orange.len() < 11;
        let p_len_ok = self.purple.len() < 11;
        let p_last = self.purple.last();
        let purple_ok = |v: u8| p_len_ok && (1..=6).contains(&v) && p_last.is_none_or(|p| p == 6 || p < v);

        if (mask & 1) != 0 {
            let v = self.dice[0];
            if (1..=6).contains(&v) && (YELLOW_MASK[v as usize] & yellow_open) != 0 {
                return true;
            }
        }
        if (mask & 4) != 0 && g_req.is_some_and(|n| self.dice[2] >= n) {
            return true;
        }
        if (mask & 8) != 0 && o_ok && (1..=6).contains(&self.dice[3]) {
            return true;
        }
        if (mask & 16) != 0 && purple_ok(self.dice[4]) {
            return true;
        }
        if (mask & 32) != 0 {
            let v = self.dice[5];
            if ((1..=6).contains(&v) && (YELLOW_MASK[v as usize] & yellow_open) != 0)
                || g_req.is_some_and(|n| v >= n)
                || (o_ok && (1..=6).contains(&v))
                || purple_ok(v)
            {
                return true;
            }
        }
        false
    }""",
        """    #[inline]
    fn has_any_take(&self, mask: u8) -> bool {
        if mask == 0 {
            return false;
        }
        let o_ok = self.orange.len() < 11;
        // Fast path: if orange or white is available and orange isn't full, a legal take always exists.
        if o_ok && ((mask & 8) != 0 || (mask & 32) != 0) {
            let v = if (mask & 8) != 0 { self.dice[3] } else { self.dice[5] };
            if (1..=6).contains(&v) {
                return true;
            }
        }
        if (mask & ((1 << 1) | (1 << 5))) != 0 {
            let blue_sum = self.dice[1].wrapping_add(self.dice[5]);
            if (2..=12).contains(&blue_sum) && (self.blue & (1 << (blue_sum - 2))) == 0 {
                return true;
            }
        }
        if (mask & 4) != 0 && self.green < 11 && self.dice[2] >= GREEN[self.green as usize] {
            return true;
        }
        let yellow_open = !self.yellow & !0x1248;
        if (mask & 1) != 0 {
            let v = self.dice[0];
            if (1..=6).contains(&v) && (YELLOW_MASK[v as usize] & yellow_open) != 0 {
                return true;
            }
        }
        let p_len_ok = self.purple.len() < 11;
        if (mask & 16) != 0 && p_len_ok {
            let v = self.dice[4];
            if (1..=6).contains(&v) && self.purple.last().is_none_or(|p| p == 6 || p < v) {
                return true;
            }
        }
        if (mask & 32) != 0 {
            let v = self.dice[5];
            if ((1..=6).contains(&v) && (YELLOW_MASK[v as usize] & yellow_open) != 0)
                || (self.green < 11 && v >= GREEN[self.green as usize])
                || (p_len_ok && (1..=6).contains(&v) && self.purple.last().is_none_or(|p| p == 6 || p < v))
            {
                return true;
            }
        }
        false
    }""",
    )
    # Fast path in settle: check forced_finish via Extras first (90% of transitions after pick/extra).
    replace_one(
        solo_p,
        """            if self.forced_finish() {
                self.apply_unchecked(Finish);
                continue;
            }""",
        """            match self.phase {
                Extras => {
                    if self.extras == 0 || !self.has_any_take(ALL ^ self.used) {
                        self.finish_turn();
                        continue;
                    }
                }
                Pick => {
                    if (self.passive || self.rerolls == 0)
                        && !self.has_any_take(if self.passive { self.tray } else { self.pool })
                        && !(self.passive && self.has_any_take(ALL ^ self.tray))
                    {
                        self.finish_pick();
                        continue;
                    }
                }
                Roll | End => (),
            }""",
    )
    # Fast path in apply_unchecked Take for active pick loop: iterate only set bits in self.pool.
    replace_one(
        solo_p,
        """                        for i in 0..6 {
                            if self.pool & (1 << i) != 0 && self.dice[i] < chosen {
                                self.pool &= !(1 << i);
                                self.tray |= 1 << i;
                            }
                        }
                    }
                    self.finish_pick();
                }
                self.mark(m);""",
        """                        let mut rem = self.pool;
                        while rem != 0 {
                            let i = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            if self.dice[i] < chosen {
                                let bit = 1u8 << i;
                                self.pool &= !bit;
                                self.tray |= bit;
                            }
                        }
                    }
                    self.finish_pick();
                }
                self.mark(m);""",
    )


def main() -> None:
    ab_dir = LAB / "ab/state"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    base_sha = sha256_file(base_exe)

    specs = [
        ("search_state_40", lambda s: apply_search_state(s, 40)),
        ("search_state_32", lambda s: apply_search_state(s, 32)),
        ("fast_step", apply_fast_step),
    ]
    exes = [("base", base_exe)]
    aexes = [("base", base_audit)]
    for name, fn in specs:
        src = ab_dir / f"src_{name}"
        copy_engine(src, ENGINE)
        fn(src)
        print(f"Testing {name}...", flush=True)
        run_cargo_test(src, build_dir=stage)
        exe = bin_dir / f"{name}{EXT}"
        aexe = bin_dir / f"{name}_audit{EXT}"
        build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
        build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
        assert sha256_file(exe) != base_sha
        exes.append((name, exe))
        aexes.append((name, aexe))

    report = ["# Group C: Compact SearchState & Fast Step A/B (INT16, V74)\n"]
    for label, mode, n, rounds in [
        ("INT16 zero (1000g, 1t)", "zero", 250, 4),
        ("INT16 50000nodes (12g, 1t)", "50000nodes", 3, 4),
    ]:
        res = run_bench(exes, mode=mode, n=n, rounds=rounds, threads=1, precision="int", first=9002000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    for label, mode, n, rounds, thr in [
        ("Audit INT16 zero (500g)", "zero", 250, 2, 1),
        ("Audit INT16 50000nodes (8g)", "50000nodes", 4, 2, 4),
    ]:
        res = run_bench(aexes, mode=mode, n=n, rounds=rounds, threads=thr, precision="int", audit=True, first=9000000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_state.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
