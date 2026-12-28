use super::Features;
use std::arch::x86_64::*;

pub struct Net {
    w: Vec<[i16; 128]>,
    bias: [i16; 128],
    packed: Vec<i16>,
    b: [i32; 32],
    out: [i32; 32],
    end: i64,
}
pub struct Acc {
    x: Features,
    a: [i16; 128],
}
impl Default for Acc {
    fn default() -> Self {
        Self {
            x: [0; 160],
            a: [0; 128],
        }
    }
}

impl Net {
    pub fn new(w: &[f32], bits: u32) -> Self {
        assert!(is_x86_feature_detected!("avx2"));
        let mut n = Self {
            w: vec![[0; 128]; 160],
            bias: [0; 128],
            packed: vec![0; 4096],
            b: [0; 32],
            out: [0; 32],
            end: (w[24768] as f64 * OUTPUT).round() as i64,
        };
        for j in 0..128 {
            n.bias[j] = (w[20480 + j] * S).round() as i16;
            let mut bound = i32::from(n.bias[j]).abs();
            for i in 0..160 {
                let d = match i {
                    11 => 3,
                    12 | 112..=135 => 6,
                    _ => 1,
                };
                let v = (w[i * 128 + j] * S / d as f32).round() as i32;
                n.w[i][j] = i16::try_from(v).unwrap();
                bound += v.abs() * if i == 134 || i == 135 { 16 } else { d };
            }
            assert!(bound <= 32767, "first {j} {bound}");
        }
        let mut ymax = n.end.abs() as i128;
        for j in 0..32 {
            let peak = (0..128)
                .map(|i| w[20608 + i * 32 + j].abs())
                .fold(0f32, f32::max);
            let scale = (((1 << (bits - 1)) - 1) as f32 / peak).min(2048.);
            n.b[j] = (w[24704 + j] * scale * S).round() as i32;
            let mut bound = i64::from(n.b[j]).abs();
            for i in 0..128 {
                let v = (w[20608 + i * 32 + j] * scale).round() as i16;
                n.packed[i / 2 * 64 + 2 * j + i % 2] = v;
                bound += 32767 * i64::from(v).abs();
            }
            assert!(bound < i32::MAX as i64, "second {j} {bound}");
            n.out[j] = (w[24736 + j] as f64 * OUTPUT / (scale * S) as f64).round() as i32;
            ymax += bound as i128 * i128::from(n.out[j]).abs();
        }
        assert!(ymax < i64::MAX as i128);
        n
    }
    pub fn run(&self, x: &Features, c: &mut Acc) -> f32 {
        assert!(x[134] <= 16 && x[135] <= 16);
        unsafe { self.eval(x, c) }
    }
    #[target_feature(enable = "avx2")]
    unsafe fn eval(&self, x: &Features, c: &mut Acc) -> f32 {
        unsafe {
            for base in (0..160).step_by(32) {
                let u = _mm256_loadu_si256(x.as_ptr().add(base).cast());
                let v = _mm256_loadu_si256(c.x.as_ptr().add(base).cast());
                let mut mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(u, v)) as u32);
                while mask != 0 {
                    let i = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = x[i] as i16 - c.x[i] as i16;
                    let row = &self.w[i];
                    for j in 0..128 {
                        c.a[j] = c.a[j].wrapping_add(row[j].wrapping_mul(d));
                    }
                }
            }
            c.x = *x;
            let mut b = self.b;
            for i in (0..128).step_by(2) {
                let lo = (c.a[i] + self.bias[i]).max(0) as i32;
                let hi = (c.a[i + 1] + self.bias[i + 1]).max(0) as i32;
                let pair = lo | (hi << 16);
                if pair == 0 {
                    continue;
                }
                let v = _mm256_set1_epi32(pair);
                for j in (0..32).step_by(8) {
                    let p = b.as_mut_ptr().add(j).cast();
                    let w = _mm256_loadu_si256(self.packed.as_ptr().add(i * 32 + 2 * j).cast());
                    _mm256_storeu_si256(
                        p,
                        _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_madd_epi16(v, w)),
                    );
                }
            }
            let mut y = self.end;
            for j in 0..32 {
                y += i64::from(b[j].max(0)) * i64::from(self.out[j]);
            }
            y as f32 * (100. / OUTPUT as f32)
        }
    }
}
const S: f32 = 1024.;
const OUTPUT: f64 = 1099511627776.;
