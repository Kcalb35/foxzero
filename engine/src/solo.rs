use crate::rng::{FastRng, GameStreams};
use crate::{Engine, Event, Replay};
use rand::{Rng, seq::SliceRandom};
use serde::de::{SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::ops::Deref;

const ALL: u8 = 63;
pub(crate) const Y: [u8; 16] = [3, 6, 5, 0, 2, 1, 0, 5, 1, 0, 2, 4, 0, 3, 4, 6];
const YELLOW_MASK: [u16; 7] = [
    0,
    (1 << 5) | (1 << 8),   // 1
    (1 << 4) | (1 << 10),  // 2
    (1 << 0) | (1 << 13),  // 3
    (1 << 11) | (1 << 14), // 4
    (1 << 2) | (1 << 7),   // 5
    (1 << 1) | (1 << 15),  // 6
];
pub(crate) const GREEN: [u8; 11] = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 6];
const TRACK_DATA_MASK: u64 = (1u64 << 44) - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mark {
    Yellow(u8),
    Blue(u8),
    Green,
    Orange(u8),
    Purple(u8),
}
use Mark::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Bonus {
    Any,
    Yx,
    Bx,
    Fixed(Mark),
    Extra,
    Reroll,
}
use Bonus::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    Take(u8, Mark),
    Fill(Mark),
    RollAgain,
    Finish,
}
use Action::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    Roll,
    Pick,
    Extras,
    End,
}
use Phase::*;

/// Compact 8-byte track storing up to 11 die values (`1..=6`) as 4-bit nibbles
/// with the length in bits `44..48`. Unused bits are always kept zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Track(u64);

impl Track {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub(crate) fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub fn len(self) -> usize {
        (self.0 >> 44) as usize
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(self, idx: usize) -> Option<u8> {
        (idx < self.len()).then(|| ((self.0 >> (idx * 4)) & 0xf) as u8)
    }

    #[inline]
    pub fn last(self) -> Option<u8> {
        let len = self.len();
        (len > 0).then(|| ((self.0 >> ((len - 1) * 4)) & 0xf) as u8)
    }

    #[inline]
    pub fn push(&mut self, v: u8) {
        let len = self.len();
        assert!(len < 11 && (1..=6).contains(&v), "invalid track push");
        self.0 = (self.0 & TRACK_DATA_MASK) | ((v as u64) << (len * 4)) | (((len + 1) as u64) << 44);
    }

    #[inline]
    pub fn pop(&mut self) -> Option<u8> {
        let len = self.len();
        if len == 0 {
            return None;
        }
        let idx = len - 1;
        let v = ((self.0 >> (idx * 4)) & 0xf) as u8;
        let clear = !(0xfu64 << (idx * 4)) & TRACK_DATA_MASK;
        self.0 = (self.0 & clear) | ((idx as u64) << 44);
        Some(v)
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len() {
            return;
        }
        let keep = if new_len == 0 {
            0
        } else {
            (1u64 << (new_len * 4)) - 1
        };
        self.0 = (self.0 & keep) | ((new_len as u64) << 44);
    }

    #[inline]
    pub fn iter(self) -> TrackIter {
        TrackIter {
            track: self,
            idx: 0,
            len: self.len(),
        }
    }

    pub fn from_slice(xs: &[u8]) -> Self {
        let mut t = Self::EMPTY;
        for &v in xs {
            t.push(v);
        }
        t
    }
}

pub struct TrackIter {
    track: Track,
    idx: usize,
    len: usize,
}

impl Iterator for TrackIter {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.idx >= self.len {
            return None;
        }
        let v = ((self.track.0 >> (self.idx * 4)) & 0xf) as u8;
        self.idx += 1;
        Some(v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for TrackIter {}

impl IntoIterator for Track {
    type Item = u8;
    type IntoIter = TrackIter;

    #[inline]
    fn into_iter(self) -> TrackIter {
        self.iter()
    }
}

impl fmt::Debug for Track {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<const N: usize> PartialEq<[u8; N]> for Track {
    fn eq(&self, other: &[u8; N]) -> bool {
        self.len() == N && self.iter().zip(other.iter().copied()).all(|(a, b)| a == b)
    }
}

impl PartialEq<&[u8]> for Track {
    fn eq(&self, other: &&[u8]) -> bool {
        self.len() == other.len() && self.iter().zip(other.iter().copied()).all(|(a, b)| a == b)
    }
}

impl<const N: usize> From<[u8; N]> for Track {
    fn from(xs: [u8; N]) -> Self {
        Self::from_slice(&xs)
    }
}

impl Serialize for Track {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for v in self.iter() {
            seq.serialize_element(&v)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for Track {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TrackVisitor;
        impl<'de> Visitor<'de> for TrackVisitor {
            type Value = Track;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence of up to 11 die values in 1..=6")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Track, A::Error> {
                let mut t = Track::EMPTY;
                while let Some(v) = seq.next_element::<u8>()? {
                    if t.len() >= 11 {
                        return Err(serde::de::Error::invalid_length(
                            12,
                            &"at most 11 track entries",
                        ));
                    }
                    if !(1..=6).contains(&v) {
                        return Err(serde::de::Error::custom("track value out of range 1..=6"));
                    }
                    t.push(v);
                }
                Ok(t)
            }
        }
        deserializer.deserialize_seq(TrackVisitor)
    }
}

#[inline]
fn encode_bonus(b: Bonus) -> Option<u8> {
    match b {
        Any => Some(0),
        Yx => Some(1),
        Bx => Some(2),
        Extra => Some(3),
        Reroll => Some(4),
        Fixed(Yellow(i)) if i < 16 => Some(5 + i),
        Fixed(Blue(v)) if (2..=12).contains(&v) => Some(21 + (v - 2)),
        Fixed(Green) => Some(32),
        Fixed(Orange(v)) if (1..=6).contains(&v) => Some(33 + (v - 1)),
        Fixed(Purple(v)) if (1..=6).contains(&v) => Some(39 + (v - 1)),
        _ => None,
    }
}

#[inline]
fn decode_bonus(raw: u8) -> Bonus {
    match raw {
        0 => Any,
        1 => Yx,
        2 => Bx,
        3 => Extra,
        4 => Reroll,
        5..=20 => Fixed(Yellow(raw - 5)),
        21..=31 => Fixed(Blue(raw - 21 + 2)),
        32 => Fixed(Green),
        33..=38 => Fixed(Orange(raw - 33 + 1)),
        39..=44 => Fixed(Purple(raw - 39 + 1)),
        _ => panic!("invalid bonus byte {raw}"),
    }
}

/// Compact 17-byte stack of up to 16 pending bonuses.
/// Tail bytes `items[len..]` are always kept zeroed for canonical equality/hashing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BonusStack {
    items: [u8; 16],
    len: u8,
}

impl BonusStack {
    pub const EMPTY: Self = Self {
        items: [0; 16],
        len: 0,
    };

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn last(&self) -> Option<Bonus> {
        (self.len > 0).then(|| decode_bonus(self.items[(self.len - 1) as usize]))
    }

    #[inline]
    pub fn push(&mut self, b: Bonus) {
        let raw = encode_bonus(b).expect("invalid bonus");
        self.push_raw(raw);
    }

    #[inline]
    pub fn pop(&mut self) -> Option<Bonus> {
        self.pop_raw().map(decode_bonus)
    }

    #[inline]
    pub(crate) fn push_raw(&mut self, raw: u8) {
        debug_assert!(raw <= 44);
        assert!((self.len as usize) < 16, "bonus stack overflow");
        self.items[self.len as usize] = raw;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn pop_raw(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let idx = self.len as usize;
        let raw = self.items[idx];
        self.items[idx] = 0;
        Some(raw)
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        let len = self.len as usize;
        if new_len >= len {
            return;
        }
        self.items[new_len..len].fill(0);
        self.len = new_len as u8;
    }

    #[inline]
    pub fn contains(&self, b: &Bonus) -> bool {
        let Some(raw) = encode_bonus(*b) else {
            return false;
        };
        self.items[..self.len as usize].contains(&raw)
    }

    #[inline]
    pub fn iter(&self) -> BonusStackIter<'_> {
        BonusStackIter {
            slice: &self.items[..self.len as usize],
            idx: 0,
        }
    }
}

pub struct BonusStackIter<'a> {
    slice: &'a [u8],
    idx: usize,
}

impl Iterator for BonusStackIter<'_> {
    type Item = Bonus;

    #[inline]
    fn next(&mut self) -> Option<Bonus> {
        let &raw = self.slice.get(self.idx)?;
        self.idx += 1;
        Some(decode_bonus(raw))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.slice.len() - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for BonusStackIter<'_> {}

impl fmt::Debug for BonusStack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl Serialize for BonusStack {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for b in self.iter() {
            seq.serialize_element(&b)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for BonusStack {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BonusStackVisitor;
        impl<'de> Visitor<'de> for BonusStackVisitor {
            type Value = BonusStack;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence of up to 16 pending bonuses")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<BonusStack, A::Error> {
                let mut stack = BonusStack::EMPTY;
                while let Some(b) = seq.next_element::<Bonus>()? {
                    if stack.len() >= 16 {
                        return Err(serde::de::Error::invalid_length(
                            17,
                            &"at most 16 pending bonuses",
                        ));
                    }
                    let Some(raw) = encode_bonus(b) else {
                        return Err(serde::de::Error::custom("invalid mark in fixed bonus"));
                    };
                    stack.push_raw(raw);
                }
                Ok(stack)
            }
        }
        deserializer.deserialize_seq(BonusStackVisitor)
    }
}

/// Stack-allocated list of legal actions (maximum reachable count is 26).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionList {
    items: [Action; 32],
    len: u8,
}

impl ActionList {
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: [Finish; 32],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, a: Action) {
        debug_assert!((self.len as usize) < 32);
        self.items[self.len as usize] = a;
        self.len += 1;
    }

    #[inline]
    pub fn as_slice(&self) -> &[Action] {
        &self.items[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<Action> {
        self.as_slice().to_vec()
    }
}

impl Default for ActionList {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for ActionList {
    type Target = [Action];

    #[inline]
    fn deref(&self) -> &[Action] {
        self.as_slice()
    }
}

pub struct ActionListIter {
    items: [Action; 32],
    idx: usize,
    len: usize,
}

impl Iterator for ActionListIter {
    type Item = Action;

    #[inline]
    fn next(&mut self) -> Option<Action> {
        if self.idx >= self.len {
            return None;
        }
        let a = self.items[self.idx];
        self.idx += 1;
        Some(a)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ActionListIter {}

impl IntoIterator for ActionList {
    type Item = Action;
    type IntoIter = ActionListIter;

    #[inline]
    fn into_iter(self) -> ActionListIter {
        ActionListIter {
            items: self.items,
            idx: 0,
            len: self.len as usize,
        }
    }
}

impl<'a> IntoIterator for &'a ActionList {
    type Item = &'a Action;
    type IntoIter = std::slice::Iter<'a, Action>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    pub round: u8,
    pub passive: bool,
    pub phase: Phase,
    pub attempts: u8,
    /// Yellow, blue, green, orange, purple, white.
    pub dice: [u8; 6],
    pub pool: u8,
    pub tray: u8,
    pub used: u8,
    pub rerolls: u8,
    pub extras: u8,
    pub pending: BonusStack,
    pub yellow: u16,
    pub blue: u16,
    pub green: u8,
    pub orange: Track,
    pub purple: Track,
}

// Feed fixed-size groups to the hasher instead of mixing each byte separately.
// No struct padding or native layout participates in the key.
impl std::hash::Hash for State {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        let [a, b, c, d, e, f] = self.dice;
        h.write_u64(u64::from_le_bytes([a, b, c, d, e, f, self.pool, self.tray]));
        h.write_u64(u64::from_le_bytes([
            self.round,
            self.passive as u8,
            self.phase as u8,
            self.attempts,
            self.used,
            self.rerolls,
            self.extras,
            self.green,
        ]));
        h.write_u64(self.orange.0);
        h.write_u64(self.purple.0);
        h.write_u32(self.yellow as u32 | ((self.blue as u32) << 16));
        h.write_u8(self.pending.len);
        if !self.pending.is_empty() {
            h.write(&self.pending.items);
        }
    }
}

impl State {
    /// Only for a settled, nonterminal roll boundary. Packs both 48-bit tracks,
    /// color boards, masked visible dice nibbles, masks, and counters into 24 bytes.
    /// Bit 63 of word 2 is always set as a non-zero occupied sentinel.
    #[inline]
    pub(crate) fn estimate_key(&self) -> [u64; 3] {
        debug_assert!(
            self.pending.is_empty()
                && self.phase == Phase::Roll
                && self.pool < 64
                && self.tray < 64
                && self.used < 64
                && self.round < 8
                && self.attempts < 4
                && self.blue < 2048
                && self.green < 16
                && self.rerolls < 32
                && self.extras < 32
        );
        const NIBBLE_MASKS: [u64; 64] = {
            let mut table = [0u64; 64];
            let mut i = 0;
            while i < 64 {
                let mut j = 0;
                while j < 6 {
                    if i & (1 << j) == 0 {
                        table[i] |= 0xfu64 << (4 * j);
                    }
                    j += 1;
                }
                i += 1;
            }
            table
        };
        let d = self.dice;
        let packed_dice = (d[0] as u64)
            | ((d[1] as u64) << 4)
            | ((d[2] as u64) << 8)
            | ((d[3] as u64) << 12)
            | ((d[4] as u64) << 16)
            | ((d[5] as u64) << 20);
        let w0 = self.orange.0 | ((self.yellow as u64) << 48);
        let w1 = self.purple.0
            | ((self.blue as u64) << 48)
            | ((self.green as u64) << 59)
            | ((self.passive as u64) << 63);
        let w2 = (packed_dice & NIBBLE_MASKS[self.pool as usize])
            | ((self.pool as u64) << 24)
            | ((self.tray as u64) << 30)
            | ((self.used as u64) << 36)
            | ((self.round as u64) << 42)
            | ((self.attempts as u64) << 45)
            | ((self.rerolls as u64) << 47)
            | ((self.extras as u64) << 52)
            | (1u64 << 63);
        [w0, w1, w2]
    }

    /// Canonical 32-byte key for interior transposition-table entries when `pending.len <= 6`.
    /// Bit 63 of word 3 is always set as a non-zero sentinel.
    #[inline]
    pub(crate) fn interior_key(&self) -> Option<[u64; 4]> {
        let plen = self.pending.len as usize;
        if plen > 6 || self.rerolls >= 32 || self.extras >= 32 {
            return None;
        }
        debug_assert!(
            self.pool < 64
                && self.tray < 64
                && self.used < 64
                && self.round < 8
                && self.attempts < 4
                && self.blue < 2048
                && self.green < 16
        );
        let [a, b, c, d, e, f] = self.dice;
        let w0 = self.orange.0 | ((self.yellow as u64) << 48);
        let w1 = self.purple.0
            | ((self.blue as u64) << 48)
            | ((self.green as u64) << 59)
            | ((self.passive as u64) << 63);
        let w2 = u64::from_le_bytes([a, b, c, d, e, f, self.pool, self.tray]);
        let mut w3 = (self.round as u64)
            | ((self.phase as u64) << 3)
            | ((self.attempts as u64) << 5)
            | ((plen as u64) << 7)
            | ((self.used as u64) << 10)
            | ((self.rerolls as u64) << 16)
            | ((self.extras as u64) << 21)
            | (1u64 << 63);
        for i in 0..plen {
            w3 |= (self.pending.items[i] as u64) << (26 + 6 * i);
        }
        Some([w0, w1, w2, w3])
    }
}

/// Delta record for exact in-place undo of a single state transition (including chains and settle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Undo {
    prev_round: u8,
    prev_passive: bool,
    prev_phase: Phase,
    prev_attempts: u8,
    prev_pool: u8,
    prev_tray: u8,
    prev_used: u8,
    prev_rerolls: u8,
    prev_extras: u8,
    prev_dice: [u8; 6],
    pub yellow_added: u16,
    pub blue_added: u16,
    pub green_added: u8,
    pub orange_added: u8,
    pub purple_added: u8,
    pending_min_orig_len: u8,
    pending_popped_count: u8,
    pending_popped: [u8; 16],
}

impl Undo {
    #[inline]
    fn begin(s: &State) -> Self {
        Self {
            prev_round: s.round,
            prev_passive: s.passive,
            prev_phase: s.phase,
            prev_attempts: s.attempts,
            prev_pool: s.pool,
            prev_tray: s.tray,
            prev_used: s.used,
            prev_rerolls: s.rerolls,
            prev_extras: s.extras,
            prev_dice: s.dice,
            yellow_added: 0,
            blue_added: 0,
            green_added: 0,
            orange_added: 0,
            purple_added: 0,
            pending_min_orig_len: s.pending.len,
            pending_popped_count: 0,
            pending_popped: [0; 16],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Throw {
    pub faces: [u8; 6],
    pub proximity: Option<[u8; 6]>,
}

pub struct Solo;
pub type Log = Replay<State, Action, Throw>;

#[inline]
fn full(bits: u16, mask: u16) -> bool {
    bits & mask == mask
}

#[inline]
fn bonus_matches(b: Bonus, m: Mark) -> bool {
    match b {
        Any => matches!(m, Yellow(_) | Blue(_) | Green | Orange(6) | Purple(6)),
        Yx => matches!(m, Yellow(_)),
        Bx => matches!(m, Blue(_)),
        Fixed(x) => m == x,
        Extra | Reroll => false,
    }
}

enum ChoiceCount {
    None,
    One(Mark),
    Many,
}

#[inline]
fn push_reward(buf: &mut [Bonus; 2], count: &mut usize, b: Bonus) {
    buf[*count] = b;
    *count += 1;
}

pub(crate) fn mark_rewards(s: &State, m: Mark, buf: &mut [Bonus; 2]) -> usize {
    let mut count = 0;
    match m {
        Yellow(i) => {
            let row = i / 4;
            if row < 3 && full(s.yellow, 15 << (row * 4)) {
                push_reward(
                    buf,
                    &mut count,
                    [Bx, Fixed(Orange(4)), Fixed(Green)][row as usize],
                );
            }
            if i % 5 == 0 && full(s.yellow, 0x8421) {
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
                if bit & mask != 0 && full(s.blue, mask) {
                    push_reward(buf, &mut count, b);
                }
            }
        }
        Green => match s.green {
            4 => push_reward(buf, &mut count, Extra),
            6 => push_reward(buf, &mut count, Bx),
            9 => push_reward(buf, &mut count, Fixed(Purple(6))),
            10 => push_reward(buf, &mut count, Reroll),
            _ => (),
        },
        Orange(_) => match s.orange.len() {
            3 => push_reward(buf, &mut count, Reroll),
            5 => push_reward(buf, &mut count, Yx),
            6 => push_reward(buf, &mut count, Extra),
            10 => push_reward(buf, &mut count, Fixed(Purple(6))),
            _ => (),
        },
        Purple(_) => match s.purple.len() {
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

impl State {
    pub fn scores(&self) -> [i32; 6] {
        let mut yellow = 0;
        for (i, v) in [10, 14, 16, 20].into_iter().enumerate() {
            if full(self.yellow, 0x1111 << i) {
                yellow += v;
            }
        }
        let blue = [0, 1, 2, 4, 7, 11, 16, 22, 29, 37, 46, 56][self.blue.count_ones() as usize];
        let g = i32::from(self.green);
        let orange: i32 = self
            .orange
            .iter()
            .zip([1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 3])
            .map(|(x, m)| i32::from(x) * m)
            .sum();
        let purple: i32 = self.purple.iter().map(i32::from).sum();
        let foxes = (full(self.yellow, 0xf000) as i32)
            + (full(self.blue, 0x780) as i32)
            + ((g >= 7) as i32)
            + ((self.orange.len() >= 8) as i32)
            + ((self.purple.len() >= 7) as i32);
        let green = g * (g + 1) / 2;
        let min_area = yellow.min(blue).min(green).min(orange).min(purple);
        [yellow, blue, green, orange, purple, foxes * min_area]
    }

    #[inline]
    fn allowed(&self, m: Mark) -> bool {
        match m {
            Yellow(i) => i < 16 && Y[i as usize] != 0 && (self.yellow & (1 << i)) == 0,
            Blue(v) => (2..=12).contains(&v) && (self.blue & (1 << (v - 2))) == 0,
            Green => self.green < 11,
            Orange(v) => (1..=6).contains(&v) && self.orange.len() < 11,
            Purple(v) => {
                (1..=6).contains(&v)
                    && self.purple.len() < 11
                    && self.purple.last().is_none_or(|p| p == 6 || p < v)
            }
        }
    }

    #[inline]
    fn die_matches_mark(&self, d: u8, m: Mark) -> bool {
        if d >= 6 || !self.allowed(m) {
            return false;
        }
        let v = self.dice[d as usize];
        match m {
            Yellow(i) => (d == 0 || d == 5) && Y[i as usize] == v,
            Blue(sum) => (d == 1 || d == 5) && self.dice[1].saturating_add(self.dice[5]) == sum,
            Green => (d == 2 || d == 5) && GREEN.get(self.green as usize).is_some_and(|&n| v >= n),
            Orange(x) => (d == 3 || d == 5) && x == v,
            Purple(x) => (d == 4 || d == 5) && x == v,
        }
    }

    #[inline]
    fn is_legal_take(&self, d: u8, m: Mark, mask: u8) -> bool {
        d < 6 && (mask & (1 << d)) != 0 && self.die_matches_mark(d, m)
    }

    #[inline]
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
    }

    fn push_choices(&self, b: Bonus, out: &mut ActionList) {
        if matches!(b, Any | Yx) {
            let mut bits = !self.yellow & !0x1248;
            while bits != 0 {
                let i = bits.trailing_zeros() as u8;
                out.push(Fill(Yellow(i)));
                bits &= bits - 1;
            }
        }
        if matches!(b, Any | Bx) {
            let mut bits = 0x07ffu16 & !self.blue;
            while bits != 0 {
                let idx = bits.trailing_zeros() as u8;
                out.push(Fill(Blue(idx + 2)));
                bits &= bits - 1;
            }
        }
        match b {
            Any => {
                if self.green < 11 {
                    out.push(Fill(Green));
                }
                if self.orange.len() < 11 {
                    out.push(Fill(Orange(6)));
                }
                if self.purple.len() < 11 {
                    out.push(Fill(Purple(6)));
                }
            }
            Fixed(m) if self.allowed(m) => out.push(Fill(m)),
            _ => (),
        }
    }

    #[inline]
    fn single_choice(&self, b: Bonus) -> ChoiceCount {
        match b {
            Yx => {
                let bits = !self.yellow & !0x1248;
                match bits.count_ones() {
                    0 => ChoiceCount::None,
                    1 => ChoiceCount::One(Yellow(bits.trailing_zeros() as u8)),
                    _ => ChoiceCount::Many,
                }
            }
            Bx => {
                let bits = 0x07ffu16 & !self.blue;
                match bits.count_ones() {
                    0 => ChoiceCount::None,
                    1 => ChoiceCount::One(Blue(bits.trailing_zeros() as u8 + 2)),
                    _ => ChoiceCount::Many,
                }
            }
            Any => {
                let y_open = !self.yellow & !0x1248;
                let b_open = 0x07ffu16 & !self.blue;
                let g = self.green < 11;
                let o = self.orange.len() < 11;
                let p = self.purple.len() < 11;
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
                if self.allowed(m) {
                    ChoiceCount::One(m)
                } else {
                    ChoiceCount::None
                }
            }
            Extra | Reroll => ChoiceCount::None,
        }
    }

    fn push_takes(&self, mask: u8, out: &mut ActionList) {
        let yellow_open = !self.yellow & !0x1248;
        let blue_mark = Blue(self.dice[1].saturating_add(self.dice[5]));
        let blue_ok = self.allowed(blue_mark);
        let g_req = GREEN.get(self.green as usize).copied();
        let o_ok = self.orange.len() < 11;
        let p_len_ok = self.purple.len() < 11;
        let p_last = self.purple.last();

        if (mask & 1) != 0 {
            let v = self.dice[0];
            if (1..=6).contains(&v) {
                let mut bits = YELLOW_MASK[v as usize] & yellow_open;
                while bits != 0 {
                    let i = bits.trailing_zeros() as u8;
                    out.push(Take(0, Yellow(i)));
                    bits &= bits - 1;
                }
            }
        }
        if (mask & 2) != 0 && blue_ok {
            out.push(Take(1, blue_mark));
        }
        if (mask & 4) != 0 && g_req.is_some_and(|n| self.dice[2] >= n) {
            out.push(Take(2, Green));
        }
        if (mask & 8) != 0 && o_ok {
            let v = self.dice[3];
            if (1..=6).contains(&v) {
                out.push(Take(3, Orange(v)));
            }
        }
        if (mask & 16) != 0 && p_len_ok {
            let v = self.dice[4];
            if (1..=6).contains(&v) && p_last.is_none_or(|p| p == 6 || p < v) {
                out.push(Take(4, Purple(v)));
            }
        }
        if (mask & 32) != 0 {
            let v = self.dice[5];
            if (1..=6).contains(&v) {
                let mut bits = YELLOW_MASK[v as usize] & yellow_open;
                while bits != 0 {
                    let i = bits.trailing_zeros() as u8;
                    out.push(Take(5, Yellow(i)));
                    bits &= bits - 1;
                }
            }
            if blue_ok {
                out.push(Take(5, blue_mark));
            }
            if g_req.is_some_and(|n| v >= n) {
                out.push(Take(5, Green));
            }
            if o_ok && (1..=6).contains(&v) {
                out.push(Take(5, Orange(v)));
            }
            if p_len_ok && (1..=6).contains(&v) && p_last.is_none_or(|p| p == 6 || p < v) {
                out.push(Take(5, Purple(v)));
            }
        }
    }

    pub fn fill_actions(&self, out: &mut ActionList) {
        out.clear();
        if let Some(b) = self.pending.last() {
            self.push_choices(b, out);
            return;
        }
        match self.phase {
            Pick => {
                self.push_takes(if self.passive { self.tray } else { self.pool }, out);
                if self.passive && out.is_empty() {
                    self.push_takes(ALL ^ self.tray, out);
                }
                let has_take = !out.is_empty();
                if !self.passive && self.rerolls > 0 {
                    out.push(RollAgain);
                }
                if !has_take {
                    out.push(Finish);
                }
            }
            Extras => {
                if self.extras > 0 {
                    self.push_takes(ALL ^ self.used, out);
                }
                out.push(Finish);
            }
            Roll | End => (),
        }
    }

    pub fn action_list(&self) -> ActionList {
        let mut out = ActionList::new();
        self.fill_actions(&mut out);
        out
    }

    pub fn actions(&self) -> Vec<Action> {
        self.action_list().to_vec()
    }

    pub fn is_legal(&self, a: Action) -> bool {
        if let Some(b) = self.pending.last() {
            return matches!(a, Fill(m) if self.allowed(m) && bonus_matches(b, m));
        }
        match (self.phase, a) {
            (Pick, Take(d, m)) => {
                if self.passive {
                    let mask = if self.has_any_take(self.tray) {
                        self.tray
                    } else {
                        ALL ^ self.tray
                    };
                    self.is_legal_take(d, m, mask)
                } else {
                    self.is_legal_take(d, m, self.pool)
                }
            }
            (Pick, RollAgain) => !self.passive && self.rerolls > 0,
            (Pick, Finish) => {
                if self.passive {
                    !self.has_any_take(self.tray) && !self.has_any_take(ALL ^ self.tray)
                } else {
                    !self.has_any_take(self.pool)
                }
            }
            (Extras, Take(d, m)) => self.extras > 0 && self.is_legal_take(d, m, ALL ^ self.used),
            (Extras, Finish) => true,
            _ => false,
        }
    }

    fn apply_rewards(&mut self, rewards: &[Bonus]) {
        for &reward in rewards.iter().rev() {
            match reward {
                Extra => self.extras += 1,
                Reroll => self.rerolls += 1,
                b => self.pending.push(b),
            }
        }
    }

    fn mark(&mut self, m: Mark) {
        match m {
            Yellow(i) => self.yellow |= 1 << i,
            Blue(v) => self.blue |= 1 << (v - 2),
            Green => self.green += 1,
            Orange(v) => self.orange.push(v),
            Purple(v) => self.purple.push(v),
        }
        let mut rewards = [Any; 2];
        let count = mark_rewards(self, m, &mut rewards);
        self.apply_rewards(&rewards[..count]);
    }

    fn mark_tracked(&mut self, m: Mark, undo: &mut Undo) {
        match m {
            Yellow(i) => {
                let bit = 1u16 << i;
                debug_assert_eq!(self.yellow & bit, 0);
                self.yellow |= bit;
                undo.yellow_added |= bit;
            }
            Blue(v) => {
                let bit = 1u16 << (v - 2);
                debug_assert_eq!(self.blue & bit, 0);
                self.blue |= bit;
                undo.blue_added |= bit;
            }
            Green => {
                self.green += 1;
                undo.green_added += 1;
            }
            Orange(v) => {
                self.orange.push(v);
                undo.orange_added += 1;
            }
            Purple(v) => {
                self.purple.push(v);
                undo.purple_added += 1;
            }
        }
        let mut rewards = [Any; 2];
        let count = mark_rewards(self, m, &mut rewards);
        self.apply_rewards(&rewards[..count]);
    }

    #[inline]
    fn pending_pop_tracked(&mut self, undo: &mut Undo) -> Option<Bonus> {
        let raw = self.pending.pop_raw()?;
        if self.pending.len < undo.pending_min_orig_len {
            undo.pending_min_orig_len = self.pending.len;
            undo.pending_popped[undo.pending_popped_count as usize] = raw;
            undo.pending_popped_count += 1;
        }
        Some(decode_bonus(raw))
    }

    fn finish_pick(&mut self) {
        self.attempts += 1;
        if self.passive || self.attempts == 3 || self.pool == 0 {
            self.tray |= self.pool;
            self.pool = 0;
            self.phase = Extras;
        } else {
            self.phase = Roll;
        }
    }

    fn finish_turn(&mut self) {
        if self.passive && self.round == 6 {
            self.phase = End;
            self.rerolls = 0;
            return;
        }
        self.passive = !self.passive;
        if !self.passive {
            self.round += 1;
            match self.round {
                2 => self.extras += 1,
                3 => self.rerolls += 1,
                4 => self.pending.push(Any),
                _ => (),
            }
        }
        self.phase = Roll;
        self.attempts = 0;
        self.used = 0;
        self.pool = ALL;
        self.tray = 0;
        self.dice = [0; 6];
    }

    fn apply_unchecked(&mut self, a: Action) {
        match a {
            Fill(m) => {
                self.pending.pop();
                self.mark(m);
            }
            RollAgain => {
                self.rerolls -= 1;
                self.phase = Roll;
            }
            Finish if self.phase == Pick => self.finish_pick(),
            Finish => self.finish_turn(),
            Take(d, m) => {
                if self.phase == Extras {
                    self.used |= 1 << d;
                    self.extras -= 1;
                } else {
                    if !self.passive {
                        self.pool &= !(1 << d);
                        let chosen = self.dice[d as usize];
                        for i in 0..6 {
                            if self.pool & (1 << i) != 0 && self.dice[i] < chosen {
                                self.pool &= !(1 << i);
                                self.tray |= 1 << i;
                            }
                        }
                    }
                    self.finish_pick();
                }
                self.mark(m);
            }
        }
    }

    fn apply_unchecked_tracked(&mut self, a: Action, undo: &mut Undo) {
        match a {
            Fill(m) => {
                self.pending_pop_tracked(undo);
                self.mark_tracked(m, undo);
            }
            RollAgain => {
                self.rerolls -= 1;
                self.phase = Roll;
            }
            Finish if self.phase == Pick => self.finish_pick(),
            Finish => self.finish_turn(),
            Take(d, m) => {
                if self.phase == Extras {
                    self.used |= 1 << d;
                    self.extras -= 1;
                } else {
                    if !self.passive {
                        self.pool &= !(1 << d);
                        let chosen = self.dice[d as usize];
                        for i in 0..6 {
                            if self.pool & (1 << i) != 0 && self.dice[i] < chosen {
                                self.pool &= !(1 << i);
                                self.tray |= 1 << i;
                            }
                        }
                    }
                    self.finish_pick();
                }
                self.mark_tracked(m, undo);
            }
        }
    }

    #[inline]
    fn forced_finish(&self) -> bool {
        match self.phase {
            Pick => {
                (self.passive || self.rerolls == 0)
                    && !self.has_any_take(if self.passive { self.tray } else { self.pool })
                    && !(self.passive && self.has_any_take(ALL ^ self.tray))
            }
            Extras => self.extras == 0 || !self.has_any_take(ALL ^ self.used),
            Roll | End => false,
        }
    }

    fn settle(&mut self, manual: bool) {
        loop {
            if let Some(b) = self.pending.last() {
                match self.single_choice(b) {
                    ChoiceCount::Many => return,
                    ChoiceCount::One(m) => {
                        if manual {
                            return;
                        }
                        self.pending.pop();
                        self.mark(m);
                    }
                    ChoiceCount::None => {
                        self.pending.pop();
                    }
                }
                continue;
            }
            if self.forced_finish() {
                self.apply_unchecked(Finish);
                continue;
            }
            break;
        }
    }

    fn settle_and_fill_actions(&mut self, out: &mut ActionList) {
        loop {
            if let Some(b) = self.pending.last() {
                match self.single_choice(b) {
                    ChoiceCount::Many => {
                        out.clear();
                        self.push_choices(b, out);
                        return;
                    }
                    ChoiceCount::One(m) => {
                        self.pending.pop();
                        self.mark(m);
                    }
                    ChoiceCount::None => {
                        self.pending.pop();
                    }
                }
                continue;
            }
            match self.phase {
                Pick => {
                    out.clear();
                    self.push_takes(if self.passive { self.tray } else { self.pool }, out);
                    if self.passive && out.is_empty() {
                        self.push_takes(ALL ^ self.tray, out);
                    }
                    let has_take = !out.is_empty();
                    if !self.passive && self.rerolls > 0 {
                        out.push(RollAgain);
                    }
                    if !has_take {
                        if out.is_empty() {
                            self.finish_pick();
                            continue;
                        }
                        out.push(Finish);
                    }
                    return;
                }
                Extras => {
                    if self.extras == 0 {
                        self.finish_turn();
                        continue;
                    }
                    out.clear();
                    self.push_takes(ALL ^ self.used, out);
                    if out.is_empty() {
                        self.finish_turn();
                        continue;
                    }
                    out.push(Finish);
                    return;
                }
                Roll | End => {
                    out.clear();
                    return;
                }
            }
        }
    }

    fn settle_tracked(&mut self, manual: bool, undo: &mut Undo) {
        loop {
            if let Some(b) = self.pending.last() {
                match self.single_choice(b) {
                    ChoiceCount::Many => return,
                    ChoiceCount::One(m) => {
                        if manual {
                            return;
                        }
                        self.pending_pop_tracked(undo);
                        self.mark_tracked(m, undo);
                    }
                    ChoiceCount::None => {
                        self.pending_pop_tracked(undo);
                    }
                }
                continue;
            }
            if self.forced_finish() {
                self.apply_unchecked_tracked(Finish, undo);
                continue;
            }
            break;
        }
    }

    pub fn validate_throw(&self, t: &Throw) -> Result<(), &'static str> {
        if self.phase != Roll || !self.pending.is_empty() || self.passive != t.proximity.is_some() {
            return Err("unexpected throw");
        }
        for (i, &v) in t.faces.iter().enumerate() {
            if self.pool & (1 << i) != 0 {
                if !(1..=6).contains(&v) {
                    return Err("invalid face");
                }
            } else if v != 0 {
                return Err("locked die");
            }
        }
        if let Some(order) = t.proximity {
            let mut seen = 0u8;
            for d in order {
                if d >= 6 || (seen & (1 << d)) != 0 {
                    return Err("invalid proximity");
                }
                seen |= 1 << d;
            }
            if seen != ALL {
                return Err("invalid proximity");
            }
        }
        Ok(())
    }

    fn apply_roll_unchecked(&mut self, t: &Throw) {
        for (i, &v) in t.faces.iter().enumerate() {
            if self.pool & (1 << i) != 0 {
                self.dice[i] = v;
            }
        }
        if let Some(mut order) = t.proximity {
            order.sort_by_key(|&d| self.dice[d as usize]);
            for &d in &order[..3] {
                self.tray |= 1 << d;
            }
            self.pool = 0;
        }
        self.phase = Pick;
    }

    /// Atomically validate and apply an action in-place, returning an exact delta `Undo`.
    pub fn apply_action_undoable(&mut self, a: Action, manual: bool) -> Result<Undo, &'static str> {
        if !self.is_legal(a) {
            return Err("illegal action");
        }
        let mut undo = Undo::begin(self);
        self.apply_unchecked_tracked(a, &mut undo);
        self.settle_tracked(manual, &mut undo);
        Ok(undo)
    }

    /// Atomically validate and apply a dice throw in-place, returning an exact delta `Undo`.
    pub fn apply_roll_undoable(&mut self, t: &Throw, manual: bool) -> Result<Undo, &'static str> {
        self.validate_throw(t)?;
        let mut undo = Undo::begin(self);
        self.apply_roll_unchecked(t);
        self.settle_tracked(manual, &mut undo);
        Ok(undo)
    }

    /// Atomically validate and apply an event in-place, returning an exact delta `Undo`.
    pub fn apply_event_undoable(
        &mut self,
        e: &Event<Action, Throw>,
        manual: bool,
    ) -> Result<Undo, &'static str> {
        match e {
            Event::Action(a) => self.apply_action_undoable(*a, manual),
            Event::Chance(t) => self.apply_roll_undoable(t, manual),
        }
    }

    /// Restore this state exactly to its snapshot before the matching `apply_*_undoable` call.
    pub fn undo(&mut self, u: &Undo) {
        self.round = u.prev_round;
        self.passive = u.prev_passive;
        self.phase = u.prev_phase;
        self.attempts = u.prev_attempts;
        self.pool = u.prev_pool;
        self.tray = u.prev_tray;
        self.used = u.prev_used;
        self.rerolls = u.prev_rerolls;
        self.extras = u.prev_extras;
        self.dice = u.prev_dice;
        self.yellow ^= u.yellow_added;
        self.blue ^= u.blue_added;
        self.green -= u.green_added;
        if u.orange_added > 0 {
            self.orange
                .truncate(self.orange.len() - u.orange_added as usize);
        }
        if u.purple_added > 0 {
            self.purple
                .truncate(self.purple.len() - u.purple_added as usize);
        }
        self.pending.truncate(u.pending_min_orig_len as usize);
        for i in (0..u.pending_popped_count as usize).rev() {
            self.pending.push_raw(u.pending_popped[i]);
        }
    }

    /// Fast in-place step for simulation when `a` was drawn from `self.action_list()`.
    #[inline]
    pub fn apply_legal_action_fast(&mut self, a: Action) {
        debug_assert!(self.is_legal(a));
        self.apply_unchecked(a);
        self.settle(false);
    }

    /// Fast in-place step for simulation when `t` was produced by `self.sample_fast()`.
    #[inline]
    pub fn apply_valid_roll_fast(&mut self, t: &Throw) {
        debug_assert!(self.validate_throw(t).is_ok());
        self.apply_roll_unchecked(t);
        self.settle(false);
    }

    /// Fast in-place action step fused with populating `out` for the next decision.
    #[inline]
    pub fn apply_legal_action_and_fill(&mut self, a: Action, out: &mut ActionList) {
        debug_assert!(self.is_legal(a));
        self.apply_unchecked(a);
        self.settle_and_fill_actions(out);
    }

    /// Fast in-place roll step fused with populating `out` for the next decision.
    #[inline]
    pub fn apply_valid_roll_and_fill(&mut self, t: &Throw, out: &mut ActionList) {
        debug_assert!(self.validate_throw(t).is_ok());
        self.apply_roll_unchecked(t);
        self.settle_and_fill_actions(out);
    }

    pub fn sample(&self, rng: &mut impl Rng) -> Option<Throw> {
        if self.phase != Roll || !self.pending.is_empty() {
            return None;
        }
        let mut faces = [0; 6];
        for (i, x) in faces.iter_mut().enumerate() {
            if self.pool & (1 << i) != 0 {
                *x = rng.random_range(1..=6);
            }
        }
        let proximity = self.passive.then(|| {
            let mut order = [0, 1, 2, 3, 4, 5];
            order.shuffle(rng);
            order
        });
        Some(Throw { faces, proximity })
    }

    #[inline]
    pub fn sample_fast(&self, rng: &mut FastRng) -> Option<Throw> {
        if self.phase != Roll || !self.pending.is_empty() {
            return None;
        }
        let mut faces = [0; 6];
        for (i, x) in faces.iter_mut().enumerate() {
            if self.pool & (1 << i) != 0 {
                *x = (rng.next_u32_bounded(6) + 1) as u8;
            }
        }
        let proximity = self.passive.then(|| {
            let mut order = [0, 1, 2, 3, 4, 5];
            rng.shuffle_6(&mut order);
            order
        });
        Some(Throw { faces, proximity })
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        if !(1..=6).contains(&self.round) {
            return Err(format!("round out of bounds: {}", self.round));
        }
        if (self.pool & !ALL) != 0 || (self.tray & !ALL) != 0 || (self.used & !ALL) != 0 {
            return Err(format!(
                "die masks out of bounds: pool={} tray={} used={}",
                self.pool, self.tray, self.used
            ));
        }
        if (self.pool & self.tray) != 0 {
            return Err(format!(
                "pool and tray overlap: pool={} tray={}",
                self.pool, self.tray
            ));
        }
        if self.rerolls > 7 {
            return Err(format!("rerolls out of bounds: {}", self.rerolls));
        }
        if self.extras > 7 {
            return Err(format!("extras out of bounds: {}", self.extras));
        }
        if (self.yellow & 0x1248) != 0x1248 {
            return Err(format!("yellow missing pre-crossed stars: {:#x}", self.yellow));
        }
        if (self.blue & !0x7ff) != 0 {
            return Err(format!("blue bits out of bounds: {:#x}", self.blue));
        }
        if self.green > 11 {
            return Err(format!("green out of bounds: {}", self.green));
        }
        if self.orange.len() > 11 {
            return Err(format!("orange len out of bounds: {}", self.orange.len()));
        }
        for v in self.orange.iter() {
            if !(1..=6).contains(&v) {
                return Err(format!("orange value out of bounds: {v}"));
            }
        }
        if self.purple.len() > 11 {
            return Err(format!("purple len out of bounds: {}", self.purple.len()));
        }
        let mut prev = None;
        for v in self.purple.iter() {
            if !(1..=6).contains(&v) {
                return Err(format!("purple value out of bounds: {v}"));
            }
            if let Some(p) = prev
                && p != 6
                && v <= p
            {
                return Err(format!("purple sequence invalid: {p} -> {v}"));
            }
            prev = Some(v);
        }
        if self.pending.len() > 16 {
            return Err(format!("pending len out of bounds: {}", self.pending.len()));
        }
        if self.dice.iter().any(|&v| v > 6) {
            return Err(format!("dice face out of bounds: {:?}", self.dice));
        }
        match self.phase {
            Roll => {
                if self.passive {
                    if self.attempts != 0
                        || self.pool != ALL
                        || self.tray != 0
                        || self.used != 0
                        || self.dice != [0; 6]
                    {
                        return Err(format!("invalid passive Roll state: {self:?}"));
                    }
                } else {
                    if self.attempts >= 3 || self.pool == 0 || self.used != 0 {
                        return Err(format!("invalid active Roll state: {self:?}"));
                    }
                    if (self.attempts > 0 || self.dice != [0; 6])
                        && self.dice.iter().any(|&v| !(1..=6).contains(&v))
                    {
                        return Err(format!("unrolled die in active Roll state: {:?}", self.dice));
                    }
                }
            }
            Pick => {
                if self.used != 0 || self.dice.iter().any(|&v| !(1..=6).contains(&v)) {
                    return Err(format!("invalid Pick dice/used state: {self:?}"));
                }
                if self.passive {
                    if self.attempts != 0 || self.pool != 0 || self.tray.count_ones() != 3 {
                        return Err(format!("invalid passive Pick state: {self:?}"));
                    }
                } else if self.attempts >= 3 || self.pool == 0 {
                    return Err(format!("invalid active Pick state: {self:?}"));
                }
            }
            Extras => {
                if self.pool != 0 || self.dice.iter().any(|&v| !(1..=6).contains(&v)) {
                    return Err(format!("invalid Extras state: {self:?}"));
                }
                if self.passive {
                    if self.attempts != 1 || self.tray.count_ones() != 3 {
                        return Err(format!("invalid passive Extras state: {self:?}"));
                    }
                } else if self.attempts > 3 {
                    return Err(format!("invalid active Extras attempts: {}", self.attempts));
                }
            }
            End => {
                if self.round != 6
                    || !self.passive
                    || self.rerolls != 0
                    || !self.pending.is_empty()
                    || self.pool != 0
                    || self.tray.count_ones() != 3
                {
                    return Err(format!("invalid End state: {self:?}"));
                }
            }
        }
        let s = self.scores();
        let total: i32 = s.iter().sum();
        if s.iter().any(|&x| x < 0) || total > 624 {
            return Err(format!("score out of bounds: {s:?} total={total}"));
        }
        Ok(())
    }
}

impl Solo {
    /// Pause even for a forced mark so a human can place it on the sheet.
    pub fn interactive(&self, s: &State, e: &Event<Action, Throw>) -> Result<State, &'static str> {
        self.step(s, e, true)
    }

    fn step(
        &self,
        s: &State,
        e: &Event<Action, Throw>,
        manual: bool,
    ) -> Result<State, &'static str> {
        let mut next = *s;
        match e {
            Event::Action(a) if s.is_legal(*a) => next.apply_unchecked(*a),
            Event::Chance(t) => {
                next.validate_throw(t)?;
                next.apply_roll_unchecked(t);
            }
            _ => return Err("illegal action"),
        }
        next.settle(manual);
        Ok(next)
    }
}

impl Engine for Solo {
    const RULES: &'static str = "solo/v1";
    type State = State;
    type Action = Action;
    type Outcome = Throw;
    type Error = &'static str;

    fn initial(&self) -> State {
        State {
            round: 1,
            passive: false,
            phase: Roll,
            attempts: 0,
            dice: [0; 6],
            pool: ALL,
            tray: 0,
            used: 0,
            rerolls: 1,
            extras: 0,
            pending: BonusStack::EMPTY,
            yellow: 0x1248,
            blue: 0,
            green: 0,
            orange: Track::EMPTY,
            purple: Track::EMPTY,
        }
    }

    fn advance(&self, s: &State, e: &Event<Action, Throw>) -> Result<State, Self::Error> {
        self.step(s, e, false)
    }

    fn final_score(&self, s: &State) -> Option<i32> {
        (s.phase == End).then(|| s.scores().iter().sum())
    }
}

pub fn random_game(seed: u64) -> Log {
    let mut streams = GameStreams::new(seed);
    let mut log = Log::new(&Solo);
    while log.state().phase != End {
        assert!(log.steps.len() < 256, "loop at seed {seed}");
        let s = log.state();
        let e = if let Some(t) = s.sample_fast(&mut streams.env) {
            Event::Chance(t)
        } else {
            let a = s.action_list();
            let idx = streams.policy.next_u32_bounded(a.len() as u32) as usize;
            Event::Action(a[idx])
        };
        log.push(&Solo, e).unwrap();
    }
    log
}

#[cfg(test)]
mod tests {
    use super::*;

    fn act(s: &State, a: Action) -> State {
        Solo.advance(s, &Event::Action(a)).unwrap()
    }

    fn roll(s: &State, faces: [u8; 6]) -> State {
        Solo.advance(
            s,
            &Event::Chance(Throw {
                faces,
                proximity: None,
            }),
        )
        .unwrap()
    }

    #[test]
    fn yellow_mask_matches_table() {
        for v in 1..=6u8 {
            for i in 0..16usize {
                assert_eq!((YELLOW_MASK[v as usize] >> i) & 1, u16::from(Y[i] == v));
            }
        }
        assert_eq!(YELLOW_MASK[0], 0);
    }

    #[test]
    fn state_is_compact_copy() {
        assert!(std::mem::size_of::<State>() <= 64);
        assert_eq!(std::mem::size_of::<Track>(), 8);
        assert_eq!(std::mem::size_of::<BonusStack>(), 17);
    }

    #[test]
    fn track_and_bonus_stack_roundtrip() {
        let mut t = Track::EMPTY;
        for v in [3, 1, 6, 4, 2, 5, 6, 1, 2, 3, 6] {
            t.push(v);
        }
        assert_eq!(t.len(), 11);
        assert_eq!(t.last(), Some(6));
        let json = serde_json::to_string(&t).unwrap();
        assert_eq!(json, "[3,1,6,4,2,5,6,1,2,3,6]");
        let decoded: Track = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, t);
        assert!(serde_json::from_str::<Track>("[1,2,3,4,5,6,1,2,3,4,5,6]").is_err());
        assert!(serde_json::from_str::<Track>("[0]").is_err());
        assert!(serde_json::from_str::<Track>("[7]").is_err());
        t.truncate(2);
        assert_eq!(t, [3, 1]);
        assert_eq!(t, Track::from([3, 1]));

        let mut stack = BonusStack::EMPTY;
        for b in [
            Any,
            Yx,
            Bx,
            Fixed(Yellow(15)),
            Fixed(Blue(12)),
            Fixed(Green),
            Fixed(Orange(6)),
            Fixed(Purple(1)),
        ] {
            stack.push(b);
        }
        let sjson = serde_json::to_string(&stack).unwrap();
        let sdec: BonusStack = serde_json::from_str(&sjson).unwrap();
        assert_eq!(sdec, stack);
        stack.truncate(3);
        let mut expected = BonusStack::EMPTY;
        expected.push(Any);
        expected.push(Yx);
        expected.push(Bx);
        assert_eq!(stack, expected);
        assert!(serde_json::from_str::<BonusStack>("[{\"Fixed\":{\"Blue\":1}}]").is_err());
        assert!(serde_json::from_str::<BonusStack>("[{\"Fixed\":{\"Yellow\":16}}]").is_err());
    }

    #[test]
    fn locked_blue_and_reroll() {
        let s = roll(&Solo.initial(), [1, 3, 2, 3, 4, 5]);
        let s = act(&s, Take(1, Blue(8)));
        assert_eq!((s.pool, s.tray), (0b111000, 5));
        let s = roll(&s, [0, 0, 0, 1, 2, 3]);
        let s = act(&s, RollAgain);
        assert_eq!((s.attempts, s.rerolls), (1, 0));
        assert!(
            Solo.advance(
                &s,
                &Event::Chance(Throw {
                    faces: [1; 6],
                    proximity: None
                })
            )
            .is_err()
        );
        let s = roll(&s, [0, 0, 0, 4, 5, 6]);
        assert!(s.actions().contains(&Take(5, Blue(9))));
        assert!(!s.actions().contains(&RollAgain));
    }

    #[test]
    fn chain_and_diagonal() {
        let mut s = Solo.initial();
        s.yellow |= (1 << 8) | (1 << 11) | 1 | (1 << 5) | (1 << 15);
        s.green = 5;
        s.blue = 3;
        s.mark(Yellow(10));
        let mut human = s;
        human.settle(true);
        assert_eq!(human.green, 5);
        assert_eq!(human.actions(), [Fill(Green)]);
        for m in [Green, Blue(4), Orange(5)] {
            if m == Orange(5) {
                assert!(human.orange.is_empty());
                assert_eq!(human.actions(), [Fill(m)]);
            }
            human = Solo.interactive(&human, &Event::Action(Fill(m))).unwrap();
        }
        s.settle(false);
        assert_eq!((s.green, s.extras), (6, 1));
        assert!(s.actions().contains(&Fill(Blue(4))));
        let mut undo_s = s;
        let u = undo_s.apply_action_undoable(Fill(Blue(4)), false).unwrap();
        let after = undo_s;
        undo_s.undo(&u);
        assert_eq!(undo_s, s);
        let s = act(&s, Fill(Blue(4)));
        assert_eq!(s, after);
        assert_eq!(s, human);
        assert_eq!(s.orange, [5]);
        assert_eq!(s.extras, 1);
    }

    #[test]
    fn full_scores_and_foxes() {
        let mut s = Solo.initial();
        s.yellow = 65535;
        s.blue = 2047;
        s.green = 11;
        s.orange = [6; 11].into();
        s.purple = [6; 11].into();
        assert_eq!(s.scores(), [60, 56, 66, 96, 66, 280]);
        s.yellow = Solo.initial().yellow;
        assert_eq!(s.scores()[5], 0);
    }

    #[test]
    fn tie_and_fallback() {
        let mut s = Solo.initial();
        s.finish_turn();
        let t = Throw {
            faces: [2; 6],
            proximity: Some([2, 1, 0, 5, 4, 3]),
        };
        let mut s = Solo.advance(&s, &Event::Chance(t)).unwrap();
        assert_eq!(s.tray, 7);
        assert!(!s.actions().contains(&RollAgain));
        assert!(!s.actions().contains(&Take(3, Orange(2))));
        s.yellow = 65535;
        s.blue = 2047;
        s.green = 11;
        assert!(s.actions().contains(&Take(3, Orange(2))));
    }

    #[test]
    fn last_turn() {
        let mut s = Solo.initial();
        s.round = 6;
        s.finish_turn();
        s.extras = 2;
        let s = Solo
            .advance(
                &s,
                &Event::Chance(Throw {
                    faces: [6, 3, 6, 6, 6, 4],
                    proximity: Some([5, 1, 3, 0, 2, 4]),
                }),
            )
            .unwrap();
        let s = act(&s, Take(5, Yellow(14)));
        let s = act(&s, Take(5, Orange(4)));
        assert!(!s.actions().iter().any(|a| matches!(a, Take(5, _))));
        let s = act(&s, Take(1, Blue(7)));
        assert_eq!(Solo.final_score(&s), Some(5));
        assert_eq!(s.rerolls, 0);
    }

    #[test]
    fn purple_and_green() {
        let mut s = Solo.initial();
        s.green = 4;
        s.purple = [5].into();
        let mut s = roll(&s, [1, 1, 4, 4, 5, 6]);
        assert!(!s.actions().contains(&Take(2, Green)));
        assert!(s.actions().contains(&Take(5, Green)));
        assert!(!s.actions().contains(&Take(4, Purple(5))));
        s.purple.push(6);
        assert!(s.allowed(Purple(1)));
    }

    #[test]
    fn no_legal_pick_consumes_attempt() {
        let mut s = Solo.initial();
        s.pool = 4;
        s.green = 4;
        s.rerolls = 0;
        let s = roll(&s, [0, 0, 1, 0, 0, 0]);
        assert_eq!(s.attempts, 1);
        assert_eq!(s.phase, Roll);
    }

    #[test]
    fn replay_many() {
        for seed in 0..300 {
            let log = random_game(seed);
            let copy: Log = serde_json::from_slice(&serde_json::to_vec(&log).unwrap()).unwrap();
            assert_eq!(
                copy.verify(&Solo).unwrap(),
                log.state().scores().iter().sum::<i32>()
            );
            assert_eq!(
                copy.steps
                    .iter()
                    .filter(|step| matches!(
                        step.event,
                        Event::Chance(Throw {
                            proximity: Some(_),
                            ..
                        })
                    ))
                    .count(),
                6
            );
            assert!(
                copy.steps
                    .iter()
                    .any(|step| step.after.pending.contains(&Any))
            );
        }
    }
}
