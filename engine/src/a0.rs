use crate::solo::{Bonus::*, Mark::*, Phase, State};

pub type Features = [u8; 160];

pub fn encode(s: &State) -> Result<Features, &'static str> {
    const NIBBLE: [[u8; 4]; 16] = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 1, 0],
        [0, 1, 1, 0],
        [1, 1, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 1],
        [1, 1, 0, 1],
        [0, 0, 1, 1],
        [1, 0, 1, 1],
        [0, 1, 1, 1],
        [1, 1, 1, 1],
    ];
    let mut x = [0; 160];
    x[s.round as usize - 1] = 1;
    x[6] = s.passive as u8;
    x[7 + s.phase as usize] = 1;
    x[11] = s.attempts;
    x[12] = 6 - s.round;
    let hide = if s.phase == Phase::Roll { s.pool } else { 0 };
    for d in 0..6 {
        let i = 13 + 10 * d;
        let pool = (s.pool >> d) & 1;
        let face = if (hide >> d) & 1 != 0 { 0 } else { s.dice[d] };
        x[i + face as usize] = 1;
        x[i + 7] = pool;
        x[i + 8] = (s.tray >> d) & 1;
        x[i + 9] = (s.used >> d) & 1;
    }
    let y = s.yellow as usize;
    x[73..77].copy_from_slice(&NIBBLE[y & 0xf]);
    x[77..81].copy_from_slice(&NIBBLE[(y >> 4) & 0xf]);
    x[81..85].copy_from_slice(&NIBBLE[(y >> 8) & 0xf]);
    x[85..89].copy_from_slice(&NIBBLE[(y >> 12) & 0xf]);
    let b = s.blue as usize;
    x[89..93].copy_from_slice(&NIBBLE[b & 0xf]);
    x[93..97].copy_from_slice(&NIBBLE[(b >> 4) & 0xf]);
    x[97..100].copy_from_slice(&NIBBLE[(b >> 8) & 0x7][..3]);
    x[100 + s.green as usize] = 1;
    let mut raw = s.orange.raw();
    let len = (raw >> 44) as usize;
    for i in 0..len {
        x[112 + i] = (raw & 0xf) as u8;
        raw >>= 4;
    }
    let mut raw = s.purple.raw();
    let len = (raw >> 44) as usize;
    for i in 0..len {
        x[123 + i] = (raw & 0xf) as u8;
        raw >>= 4;
    }
    x[134] = s.rerolls;
    x[135] = s.extras;
    if !s.pending.is_empty() {
        let n = s.pending.len();
        if n > 3 {
            return Err("reward stack overflow");
        }
        for (i, b) in s.pending.iter().enumerate() {
            let offset = match b {
                Any => 0,
                Yx => 1,
                Bx => 2,
                Fixed(Green) => 3,
                Fixed(Orange(v @ 4..=6)) => v as usize,
                Fixed(Purple(6)) => 7,
                _ => return Err("unknown reward"),
            };
            x[136 + 8 * (n - 1 - i) + offset] = 1;
        }
    }
    Ok(x)
}

#[cfg(target_arch = "x86_64")]
#[path = "nnue.rs"]
mod nnue;

// File layout: "A0160v01" magic then three (input-major weights, biases) pairs, LE f32.
pub struct Model {
    w: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    quantized: Option<Box<nnue::Net>>,
}

// A search owns this accumulator for the lifetime of one immutable model.
// Reuse only a matching prefix: subtracting changed rows would reorder FP32 sums.
#[derive(Default)]
pub(crate) struct Accumulator {
    #[cfg(target_arch = "x86_64")]
    delta: nnue::Acc,
    #[cfg(target_arch = "x86_64")]
    prefix: Option<([u8; 64], [f32; 128])>,
}

impl Model {
    pub fn load(path: &str) -> Self {
        Self::from_bytes(&std::fs::read(path).unwrap())
    }
    pub fn from_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), 8 + 24769 * 4);
        assert!(
            &bytes[..8] == b"A0160v01",
            "unsupported model magic: {:?}",
            &bytes[..8]
        );
        let w: Vec<_> = bytes[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert!(w.iter().all(|v| v.is_finite()));
        Self {
            w,
            #[cfg(target_arch = "x86_64")]
            quantized: None,
        }
    }
    /// Select once before creating searches. Never silently switch precision.
    pub fn into_int16(self) -> Result<Self, &'static str> {
        #[cfg(target_arch = "x86_64")]
        {
            let net = nnue::Net::new(&self.w)?;
            Ok(Self {
                quantized: Some(Box::new(net)),
                ..self
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        Err("INT16 requires x86-64 AVX2")
    }
    pub fn afterstate(&self, state: &State) -> Result<f32, &'static str> {
        use crate::{Engine, solo::Solo};
        match Solo.final_score(state) {
            Some(z) => Ok(z as f32),
            None => Ok(self.score(&encode(state)?)),
        }
    }
    pub fn score(&self, x: &Features) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if let Some(q) = &self.quantized {
            return q.run(x, &mut Default::default());
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection includes OS support for AVX registers.
            return unsafe { self.sparse_score(x, None) };
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx") {
            // SAFETY: runtime detection includes OS support for AVX registers.
            return unsafe { self.score_avx(x) };
        }
        self.score_inner(x)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    fn score_avx(&self, x: &Features) -> f32 {
        self.score_inner(x)
    }

    pub(crate) fn cached_score(&self, x: &Features, _acc: &mut Accumulator) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if let Some(q) = &self.quantized {
            return q.run(x, &mut _acc.delta);
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU and OS support checked above.
            return unsafe { self.sparse_score(x, Some(_acc)) };
        }
        self.score(x)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn sparse_score(&self, x: &Features, mut acc: Option<&mut Accumulator>) -> f32 {
        use std::arch::x86_64::*;
        let w = &self.w;
        let mut a = [0.; 128];
        let prefix: &[u8; 64] = x[..64].try_into().unwrap();
        let cached = acc
            .as_ref()
            .and_then(|c| c.prefix.as_ref())
            .filter(|(key, _)| key == prefix);
        let start = if let Some((_, sums)) = cached {
            a = *sums;
            64
        } else {
            a.copy_from_slice(&w[20480..20608]);
            0
        };
        // Scan 32 features at once and add active rows in ascending order.
        for block in start / 32..5 {
            let base = block * 32;
            // SAFETY: five complete 32-byte blocks in Features, no alignment required.
            let bytes = unsafe { _mm256_loadu_si256(x.as_ptr().add(base).cast()) };
            let mut mask =
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, _mm256_setzero_si256())) as u32);
            if block == 2
                && start == 0
                && let Some(c) = acc.as_mut()
            {
                c.prefix = Some((*prefix, a));
            }
            while mask != 0 {
                let i = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;

                let v = x[i] as f32
                    / match i {
                        11 => 3.,
                        12 | 112..=135 => 6.,
                        _ => 1.,
                    };
                let row = &w[i * 128..][..128];
                for j in 0..128 {
                    a[j] += v * row[j];
                }
            }
        }
        let mut b = [0.; 32];
        b.copy_from_slice(&w[24704..24736]);
        for base in (0..128).step_by(8) {
            // SAFETY: base <= 120, no alignment required.
            let vals = unsafe { _mm256_loadu_ps(a.as_ptr().add(base)) };
            // Match the portable loop's skip condition (v <= 0).
            let mut mask =
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(vals, _mm256_setzero_ps())) as u32;
            while mask != 0 {
                let i = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let row = &w[20608 + i * 32..][..32];
                for j in 0..32 {
                    b[j] += a[i] * row[j];
                }
            }
        }
        let mut y = w[24768];
        for i in 0..32 {
            y += b[i].max(0.) * w[24736 + i];
        }
        y * 100.
    }

    // Vectorize independent output units without changing accumulation order.
    #[inline(always)]
    fn score_inner(&self, x: &Features) -> f32 {
        let w = &self.w;
        let mut a = [0f32; 128];
        a.copy_from_slice(&w[20480..20608]);
        for (i, &raw) in x.iter().enumerate() {
            if raw == 0 {
                continue;
            }
            let v = raw as f32
                / match i {
                    11 => 3.,
                    12 | 112..=135 => 6.,
                    _ => 1.,
                };
            let row = &w[i * 128..][..128];
            for j in 0..128 {
                a[j] += v * row[j];
            }
        }
        let mut b = [0f32; 32];
        b.copy_from_slice(&w[24704..24736]);
        for (i, &v) in a.iter().enumerate() {
            if v <= 0. {
                continue;
            }
            let row = &w[20608 + i * 32..][..32];
            for j in 0..32 {
                b[j] += v * row[j];
            }
        }
        let mut y = w[24768];
        for i in 0..32 {
            y += b[i].max(0.) * w[24736 + i];
        }
        y * 100.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, solo::Solo};

    #[test]
    fn dispatched_score_matches_portable_bits() {
        let model = Model::from_bytes(include_bytes!(
            "../../desktop/src-tauri/b3align-s101-V68.bin"
        ));
        for seed in 0..32 {
            for step in crate::solo::random_game(seed).steps {
                let x = encode(&step.after).unwrap();
                assert_eq!(model.score(&x).to_bits(), model.score_inner(&x).to_bits());
            }
        }
    }

    #[test]
    fn incremental_matches_full_score() {
        let model = Model::from_bytes(include_bytes!("../../models/zero-roll-s101-V74.bin"));
        let mut acc = Accumulator::default();
        for seed in 0..16 {
            for step in crate::solo::random_game(seed).steps {
                let mut x = encode(&step.after).unwrap();
                for i in [159, 64, 63, 0, 112, 135, 136] {
                    x[i] ^= 1;
                    assert_eq!(
                        model.cached_score(&x, &mut acc).to_bits(),
                        model.score_inner(&x).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn integer_rejects_unsafe_weights() {
        let mut model = Model::from_bytes(include_bytes!("../../models/zero-roll-s101-V74.bin"));
        model.w[0] = 100.;
        assert!(model.into_int16().is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn integer_delta_matches_fresh() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let model = Model::from_bytes(include_bytes!("../../models/zero-roll-s101-V74.bin"))
            .into_int16()
            .unwrap();
        let mut acc = Accumulator::default();
        for seed in 0..16 {
            for step in crate::solo::random_game(seed).steps {
                let x = encode(&step.after).unwrap();
                assert_eq!(
                    model.cached_score(&x, &mut acc).to_bits(),
                    model.score(&x).to_bits()
                );
            }
        }
    }

    #[test]
    fn double_lines_chain_and_undo() {
        use crate::solo::Action::Fill;
        let mut s = Solo.initial();
        s.pending.push(Any);
        s.yellow |= 3;
        for v in [2, 4, 5, 7, 8, 10, 11] {
            s.blue |= 1 << (v - 2);
        }
        for _ in 0..4 {
            s.orange.push(1);
        }
        let before = s;
        let mut undos = Vec::new();
        for m in [Blue(6), Yellow(2), Blue(3)] {
            undos.push(s.apply_action_undoable(Fill(m), false).unwrap());
        }
        let x = encode(&s).unwrap();
        assert_eq!(s.pending.len(), 3);
        assert_eq!((x[137], x[151], x[155]), (1, 1, 1));
        for u in undos.iter().rev() {
            s.undo(u);
        }
        assert_eq!(s, before);
    }
    #[test]
    fn slots_and_mask() {
        let mut s = Solo.initial();
        s.dice = [6; 6];
        s.pool = 1;
        s.used = 32;
        s.extras = 2;
        s.purple.push(6);
        let x = encode(&s).unwrap();
        assert_eq!((x[72], x[123], x[135]), (1, 6, 2));
        assert_eq!(x[13], 1);
        assert_eq!(x[29], 1);
        assert_eq!(x[136..], [0; 24]);
        for (n, b) in [Fixed(Green), Fixed(Purple(6)), Yx].into_iter().enumerate() {
            s.pending.push(b);
            assert_eq!(encode(&s).unwrap()[136..].iter().sum::<u8>(), n as u8 + 1);
        }
        let x = encode(&s).unwrap();
        assert_eq!((x[137], x[151], x[155]), (1, 1, 1));
        s.pending.push(Any);
        assert!(encode(&s).is_err());
    }
    #[test]
    fn relu_magic_and_math() {
        let make = |b1_0: f32, w2_00: f32, b2_0: f32, w3_0: f32, b3: f32| {
            let mut w = vec![0f32; 24769];
            w[20480] = b1_0;
            w[20608] = w2_00;
            w[24704] = b2_0;
            w[24736] = w3_0;
            w[24768] = b3;
            let mut bytes = Vec::with_capacity(8 + 24769 * 4);
            bytes.extend_from_slice(b"A0160v01");
            for v in w {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Model::from_bytes(&bytes)
        };
        let x = [0u8; 160];
        let m_neg = make(-1.0, 1.5, -0.5, 2.0, 0.25);
        assert!((m_neg.score(&x) - 25.0).abs() < 1e-4);

        let m_pos = make(1.2, 1.5, -0.3, 2.0, 0.25);
        let expected = ((1.2f32 * 1.5 - 0.3) * 2.0 + 0.25) * 100.0;
        assert!((m_pos.score(&x) - expected).abs() < 1e-4);
    }
    #[test]
    #[should_panic(expected = "unsupported model magic")]
    fn unknown_magic_panics() {
        let mut bytes = vec![0u8; 8 + 24769 * 4];
        bytes[..8].copy_from_slice(b"A0160s01");
        let _ = Model::from_bytes(&bytes);
    }
}
