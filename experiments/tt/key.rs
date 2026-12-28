// Appended only to the isolated copy of solo.rs. Longer stacks bypass caching.
impl State {
    pub fn experiment_key(&self) -> Option<(u64, u64, u64, u64)> {
        let n = self.pending.len();
        if n > 4 {
            return None;
        }
        let [a, b, c, d, e, f] = self.dice;
        debug_assert!(self.dice.iter().all(|&v| v <= 6));
        let p = &self.pending.items;
        Some((
            self.orange.0 | (self.yellow as u64) << 48,
            self.purple.0 | (self.blue as u64) << 48,
            u64::from_le_bytes([
                a | b << 4,
                c | d << 4,
                e | f << 4,
                self.pool,
                self.tray,
                self.used,
                self.rerolls,
                self.extras,
            ]),
            u64::from_le_bytes([
                self.green,
                self.round,
                self.attempts,
                self.phase as u8 | (self.passive as u8) << 2 | (n as u8) << 3,
                p[0],
                p[1],
                p[2],
                p[3],
            ]),
        ))
    }
}
