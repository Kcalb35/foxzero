use rand::RngCore;

#[inline]
pub fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fast deterministic Xoshiro256++ PRNG for simulation and replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    pub fn seed_from_u64(mut seed: u64) -> Self {
        Self {
            s: [
                splitmix64(&mut seed),
                splitmix64(&mut seed),
                splitmix64(&mut seed),
                splitmix64(&mut seed),
            ],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Unbiased Lemire bounded integer in `0..bound`.
    #[inline]
    pub fn next_u32_bounded(&mut self, bound: u32) -> u32 {
        debug_assert!(bound > 0);
        let mut x = self.next_u32();
        let mut m = (x as u64) * (bound as u64);
        let mut l = m as u32;
        if l < bound {
            let t = bound.wrapping_neg() % bound;
            while l < t {
                x = self.next_u32();
                m = (x as u64) * (bound as u64);
                l = m as u32;
            }
        }
        (m >> 32) as u32
    }

    #[inline]
    pub fn shuffle_6(&mut self, arr: &mut [u8; 6]) {
        for i in (1..6).rev() {
            let j = self.next_u32_bounded((i + 1) as u32) as usize;
            arr.swap(i, j);
        }
    }
}

impl RngCore for FastRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        FastRng::next_u32(self)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        FastRng::next_u64(self)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let mut chunks = dest.chunks_exact_mut(8);
        for chunk in &mut chunks {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let bytes = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&bytes[..rem.len()]);
        }
    }
}

/// Independent environment and policy RNG streams derived from a single game seed.
#[derive(Debug, Clone, Copy)]
pub struct GameStreams {
    pub env: FastRng,
    pub policy: FastRng,
}

impl GameStreams {
    pub fn new(seed: u64) -> Self {
        let mut e = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut p = seed ^ 0xD1B5_4A32_D192_ED03;
        Self {
            env: FastRng::seed_from_u64(splitmix64(&mut e)),
            policy: FastRng::seed_from_u64(splitmix64(&mut p)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn determinism_and_stream_independence() {
        let mut a = GameStreams::new(42);
        let mut b = GameStreams::new(42);
        assert_eq!(a.env, b.env);
        assert_eq!(a.policy, b.policy);
        assert_ne!(a.env, a.policy);
        for _ in 0..100 {
            assert_eq!(a.env.next_u64(), b.env.next_u64());
            assert_eq!(a.policy.next_u64(), b.policy.next_u64());
        }
        let c = GameStreams::new(43);
        assert_ne!(a.env, c.env);
        assert_ne!(a.policy, c.policy);
    }

    #[test]
    fn bounded_and_shuffle_invariants() {
        let mut rng = FastRng::seed_from_u64(12345);
        for bound in [1u32, 2, 3, 6, 7, 13, 26] {
            for _ in 0..500 {
                let v = rng.next_u32_bounded(bound);
                assert!(v < bound);
            }
        }
        for _ in 0..500 {
            let mut order = [0, 1, 2, 3, 4, 5];
            rng.shuffle_6(&mut order);
            order.sort();
            assert_eq!(order, [0, 1, 2, 3, 4, 5]);
        }
    }

    #[test]
    fn fill_bytes_matches_stream() {
        let mut a = FastRng::seed_from_u64(7);
        let mut b = FastRng::seed_from_u64(7);
        let mut buf = [0u8; 11];
        a.fill_bytes(&mut buf);
        assert_eq!(&buf[..8], &b.next_u64().to_le_bytes());
        assert_eq!(&buf[8..], &b.next_u64().to_le_bytes()[..3]);
    }
}
