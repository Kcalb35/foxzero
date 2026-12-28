use super::{Features, LIVE, VERSION};
#[derive(Default)]
pub(super) struct Prefix(Option<([u8; 64], [f32; 128])>);

#[derive(Default, Clone, Copy, Debug)]
pub struct Value {
    pub score: f32,
    pub win: f32,
}
impl Value {
    pub fn terminal(score: i32) -> Self {
        Self {
            score: score as f32,
            win: (score > 280) as u8 as f32,
        }
    }
    pub fn utility(self, premium: f32) -> f32 {
        self.score + premium * self.win
    }
}

/// Input-major FP32 matrices. The eight outputs are mean and seven logits.
pub struct Net {
    pub margin: bool,
    a: Vec<[f32; 128]>,
    ab: [f32; 128],
    b: Vec<[f32; 64]>,
    bb: [f32; 64],
    c: Vec<[f32; 32]>,
    cb: [f32; 32],
    d: Vec<[f32; 8]>,
    db: [f32; 8],
}
fn vector<const N: usize>(data: &mut &[u8]) -> [f32; N] {
    std::array::from_fn(|_| {
        let (head, tail) = data.split_first_chunk().unwrap();
        *data = tail;
        let v = f32::from_le_bytes(*head);
        assert!(v.is_finite());
        v
    })
}
impl Net {
    pub fn from_bytes(data: &[u8]) -> Self {
        super::prepare();
        let margin = data.starts_with(super::MARGIN_VERSION.as_bytes());
        let mut data = data
            .strip_prefix(
                if margin {
                    super::MARGIN_VERSION
                } else {
                    VERSION
                }
                .as_bytes(),
            )
            .expect("bad reach version");
        let n = Self {
            margin,
            a: (0..256).map(|_| vector(&mut data)).collect(),
            ab: vector(&mut data),
            b: (0..128).map(|_| vector(&mut data)).collect(),
            bb: vector(&mut data),
            c: (0..64).map(|_| vector(&mut data)).collect(),
            cb: vector(&mut data),
            d: (0..32).map(|_| vector(&mut data)).collect(),
            db: vector(&mut data),
        };
        assert!(data.is_empty());
        n
    }
    #[inline]
    pub fn predict(&self, x: &Features) -> Value {
        self.cached(x, &mut Prefix::default())
    }
    #[inline]
    pub(super) fn cached(&self, x: &Features, _prefix: &mut Prefix) -> Value {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: CPU support checked at runtime. No raw pointers escape.
            return unsafe { self.avx(x, _prefix) };
        }
        let mut a = self.ab;
        for (i, &v) in x.iter().enumerate() {
            if v != 0 {
                axpy(&mut a, &self.a[i], v as f32 / 16.);
            }
        }
        self.finish(&a, x)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx(&self, x: &Features, prefix: &mut Prefix) -> Value {
        use std::arch::x86_64::*;
        let key: &[u8; 64] = x[..64].try_into().unwrap();
        let (mut a, skip) = if let Some((_, a)) = prefix.0.as_ref().filter(|(p, _)| p == key) {
            (*a, 64)
        } else {
            (self.ab, 0)
        };
        for base in (skip..256).step_by(32) {
            // SAFETY: each chunk contains 32 bytes, unaligned loads allowed.
            let v = unsafe { _mm256_loadu_si256(x.as_ptr().add(base).cast()) };
            let mut mask =
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())) as u32);
            while mask != 0 {
                let i = base + mask.trailing_zeros() as usize;
                axpy(&mut a, &self.a[i], x[i] as f32 / 16.);
                mask &= mask - 1;
            }
            if base == 32 {
                prefix.0 = Some((*key, a));
            }
        }
        // Build one activation mask per 32 inputs instead of branching on
        // each neuron. Set bits are consumed in the original summation order.
        macro_rules! sparse {
            ($input:ident,$w:ident,$bias:ident) => {{
                let mut out = self.$bias;
                for i in (0..$input.len()).step_by(32) {
                    let mut mask = 0u32;
                    for k in 0..4 {
                        // SAFETY: all input arrays have length divisible by 32.
                        let block = unsafe { _mm256_loadu_ps($input.as_ptr().add(i + k * 8)) };
                        let test = _mm256_cmp_ps::<_CMP_GT_OQ>(block, _mm256_setzero_ps());
                        mask |= (_mm256_movemask_ps(test) as u32) << (k * 8);
                    }
                    while mask != 0 {
                        let j = i + mask.trailing_zeros() as usize;
                        axpy(&mut out, &self.$w[j], $input[j]);
                        mask &= mask - 1;
                    }
                }
                out
            }};
        }
        let b = sparse!(a, b, bb);
        let c = sparse!(b, c, cb);
        let d = sparse!(c, d, db);
        Self::output(d, x)
    }
    #[inline(always)]
    fn finish(&self, a: &[f32; 128], x: &Features) -> Value {
        let b = layer(a, &self.b, self.bb);
        let c = layer(&b, &self.c, self.cb);
        let d = layer(&c, &self.d, self.db);
        Self::output(d, x)
    }
    #[inline(always)]
    fn output(d: [f32; 8], x: &Features) -> Value {
        Value {
            score: 250. + 50. * d[0],
            win: if x[LIVE] == 0 {
                0.
            } else {
                1. / (1. + (-d[4]).exp())
            },
        }
    }
}

#[inline(always)]
fn axpy<const N: usize>(a: &mut [f32; N], w: &[f32; N], v: f32) {
    for j in 0..N {
        a[j] += w[j] * v;
    }
}
#[inline(always)]
fn layer<const N: usize>(x: &[f32], w: &[[f32; N]], mut a: [f32; N]) -> [f32; N] {
    for (&v, row) in x.iter().zip(w) {
        if v > 0. {
            axpy(&mut a, row, v);
        }
    }
    a
}
