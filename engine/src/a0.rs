use crate::solo::{Bonus::*, Mark::*, Phase, State};

pub type Features = [u8; 160];

pub fn encode(s: &State) -> Result<Features, &'static str> {
    let mut x = [0; 160];
    x[s.round as usize - 1] = 1;
    x[6] = s.passive as u8;
    x[7 + s.phase as usize] = 1;
    x[11] = s.attempts;
    x[12] = 6 - s.round;
    for d in 0..6 {
        let i = 13 + 10 * d;
        let pool = (s.pool >> d) & 1;
        let face = if pool == 1 && s.phase == Phase::Roll {
            0
        } else {
            s.dice[d]
        };
        x[i + face as usize] = 1;
        x[i + 7] = pool;
        x[i + 8] = (s.tray >> d) & 1;
        x[i + 9] = (s.used >> d) & 1;
    }
    for i in 0..16 {
        x[73 + i] = ((s.yellow >> i) & 1) as u8;
    }
    for i in 0..11 {
        x[89 + i] = ((s.blue >> i) & 1) as u8;
    }
    x[100 + s.green as usize] = 1;
    for (start, track) in [(112, s.orange), (123, s.purple)] {
        for (i, v) in track.iter().enumerate() {
            x[start + i] = v;
        }
    }
    x[134] = s.rerolls;
    x[135] = s.extras;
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
    Ok(x)
}

// File layout: "A0160v01" magic then three (input-major weights, biases) pairs, LE f32.
pub struct Model {
    w: Vec<f32>,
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
        Self { w }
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
