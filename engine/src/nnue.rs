use super::Features;
use std::arch::x86_64::*;

#[repr(C, align(32))]
struct Align32<T>(T);

fn box_zeroed<T>() -> Box<T> {
    let layout = std::alloc::Layout::new::<T>();
    assert!(layout.size() > 0);
    // SAFETY: only instantiated for plain integer array wrappers where all-zero is valid.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<T>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

pub(super) struct Net {
    w: Box<Align32<[[i16; 128]; 160]>>,
    bias: Align32<[i16; 128]>,
    packed: Box<Align32<[i16; 4096]>>,
    b: Align32<[i32; 32]>,
    out: Align32<[i32; 32]>,
    end: i64,
}

pub(super) struct Acc {
    x: Align32<Features>,
    a: Align32<[i16; 128]>,
    ready: bool,
}

impl Default for Acc {
    fn default() -> Self {
        Self {
            x: Align32([0; 160]),
            a: Align32([0; 128]),
            ready: false,
        }
    }
}

impl Net {
    pub(super) fn new(w: &[f32]) -> Result<Self, &'static str> {
        if !is_x86_feature_detected!("avx2") {
            return Err("INT16 requires AVX2");
        }
        if w[24768].abs() >= 8388608. {
            return Err("INT16 output bias overflow");
        }
        let mut n = Self {
            w: box_zeroed(),
            bias: Align32([0; 128]),
            packed: box_zeroed(),
            b: Align32([0; 32]),
            out: Align32([0; 32]),
            end: (w[24768] as f64 * OUTPUT).round() as i64,
        };
        for j in 0..128 {
            n.bias.0[j] = i16::try_from((w[20480 + j] * S).round() as i32)
                .map_err(|_| "INT16 bias overflow")?;
            let mut bound = i32::from(n.bias.0[j]).abs();
            for i in 0..160 {
                let d = match i {
                    11 => 3,
                    12 | 112..=135 => 6,
                    _ => 1,
                };
                let v = (w[i * 128 + j] * S / d as f32).round() as i32;
                n.w.0[i][j] = i16::try_from(v).map_err(|_| "INT16 weight overflow")?;
                bound += v.abs() * if i == 134 || i == 135 { 16 } else { d };
            }
            if bound > 32767 {
                return Err("INT16 first layer bound exceeded");
            }
        }
        let mut ymax = n.end.abs() as i128;
        for j in 0..32 {
            let peak = (0..128)
                .map(|i| w[20608 + i * 32 + j].abs())
                .fold(0f32, f32::max);
            let scale = (32767.0 / peak).min(2048.);
            n.b.0[j] = (w[24704 + j] * scale * S).round() as i32;
            let mut bound = i64::from(n.b.0[j]).abs();
            for i in 0..128 {
                let v = (w[20608 + i * 32 + j] * scale).round() as i16;
                n.packed.0[i / 2 * 64 + 2 * j + i % 2] = v;
                bound += 32767 * i64::from(v).abs();
            }
            if bound >= i32::MAX as i64 {
                return Err("INT16 second layer bound exceeded");
            }
            let out = (w[24736 + j] as f64 * OUTPUT / (scale * S) as f64).round();
            if out.abs() > i32::MAX as f64 {
                return Err("INT16 output weight overflow");
            }
            n.out.0[j] = out as i32;
            ymax += bound as i128 * i128::from(n.out.0[j]).abs();
        }
        if ymax >= i64::MAX as i128 {
            return Err("INT16 output bound exceeded");
        }
        Ok(n)
    }

    pub(super) fn run(&self, x: &Features, c: &mut Acc) -> f32 {
        assert!(x[134] <= 16 && x[135] <= 16);
        // SAFETY: construction requires AVX2. Only engine-encoded inputs enter this path.
        unsafe { self.eval(x, c) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn eval(&self, x: &Features, c: &mut Acc) -> f32 {
        // Keep L1 accumulators in 8 YMM registers across all sparse deltas, fuse
        // ReLU with building a 64-bit non-zero pair mask, keep L2 in 4 YMM
        // registers, and finish L3 in AVX2.
        unsafe {
            if !c.ready {
                c.a.0 = self.bias.0;
                c.ready = true;
            }
            let ap = c.a.0.as_mut_ptr();
            let mut a0 = _mm256_load_si256(ap.cast());
            let mut a1 = _mm256_load_si256(ap.add(16).cast());
            let mut a2 = _mm256_load_si256(ap.add(32).cast());
            let mut a3 = _mm256_load_si256(ap.add(48).cast());
            let mut a4 = _mm256_load_si256(ap.add(64).cast());
            let mut a5 = _mm256_load_si256(ap.add(80).cast());
            let mut a6 = _mm256_load_si256(ap.add(96).cast());
            let mut a7 = _mm256_load_si256(ap.add(112).cast());

            let xp = x.as_ptr();
            let cxp = c.x.0.as_ptr();
            for base in (0..160).step_by(32) {
                let u = _mm256_loadu_si256(xp.add(base).cast());
                let v = _mm256_load_si256(cxp.add(base).cast());
                let mut mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(u, v)) as u32);
                while mask != 0 {
                    let i = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = x[i] as i16 - c.x.0[i] as i16;
                    let dv = _mm256_set1_epi16(d);
                    let rp = self.w.0[i].as_ptr();
                    a0 = _mm256_add_epi16(a0, _mm256_mullo_epi16(_mm256_load_si256(rp.cast()), dv));
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(16).cast()), dv),
                    );
                    a2 = _mm256_add_epi16(
                        a2,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(32).cast()), dv),
                    );
                    a3 = _mm256_add_epi16(
                        a3,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(48).cast()), dv),
                    );
                    a4 = _mm256_add_epi16(
                        a4,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(64).cast()), dv),
                    );
                    a5 = _mm256_add_epi16(
                        a5,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(80).cast()), dv),
                    );
                    a6 = _mm256_add_epi16(
                        a6,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(96).cast()), dv),
                    );
                    a7 = _mm256_add_epi16(
                        a7,
                        _mm256_mullo_epi16(_mm256_load_si256(rp.add(112).cast()), dv),
                    );
                }
            }
            _mm256_store_si256(ap.cast(), a0);
            _mm256_store_si256(ap.add(16).cast(), a1);
            _mm256_store_si256(ap.add(32).cast(), a2);
            _mm256_store_si256(ap.add(48).cast(), a3);
            _mm256_store_si256(ap.add(64).cast(), a4);
            _mm256_store_si256(ap.add(80).cast(), a5);
            _mm256_store_si256(ap.add(96).cast(), a6);
            _mm256_store_si256(ap.add(112).cast(), a7);
            c.x.0 = *x;

            let zero = _mm256_setzero_si256();
            let r0 = _mm256_max_epi16(a0, zero);
            let r1 = _mm256_max_epi16(a1, zero);
            let r2 = _mm256_max_epi16(a2, zero);
            let r3 = _mm256_max_epi16(a3, zero);
            let r4 = _mm256_max_epi16(a4, zero);
            let r5 = _mm256_max_epi16(a5, zero);
            let r6 = _mm256_max_epi16(a6, zero);
            let r7 = _mm256_max_epi16(a7, zero);
            let mut act = Align32([0i32; 64]);
            let actp = act.0.as_mut_ptr();
            _mm256_store_si256(actp.cast(), r0);
            _mm256_store_si256(actp.add(8).cast(), r1);
            _mm256_store_si256(actp.add(16).cast(), r2);
            _mm256_store_si256(actp.add(24).cast(), r3);
            _mm256_store_si256(actp.add(32).cast(), r4);
            _mm256_store_si256(actp.add(40).cast(), r5);
            _mm256_store_si256(actp.add(48).cast(), r6);
            _mm256_store_si256(actp.add(56).cast(), r7);

            let mut nnz = 0u64;
            macro_rules! mask_of {
                ($r:expr, $shift:expr) => {{
                    let eq = _mm256_cmpeq_epi32($r, zero);
                    let m = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq)) & 0xff) as u64;
                    nnz |= m << $shift;
                }};
            }
            mask_of!(r0, 0);
            mask_of!(r1, 8);
            mask_of!(r2, 16);
            mask_of!(r3, 24);
            mask_of!(r4, 32);
            mask_of!(r5, 40);
            mask_of!(r6, 48);
            mask_of!(r7, 56);

            let bp = self.b.0.as_ptr();
            let mut b0 = _mm256_load_si256(bp.cast());
            let mut b1 = _mm256_load_si256(bp.add(8).cast());
            let mut b2 = _mm256_load_si256(bp.add(16).cast());
            let mut b3 = _mm256_load_si256(bp.add(24).cast());
            let pp = self.packed.0.as_ptr();
            while nnz != 0 {
                let p = nnz.trailing_zeros() as usize;
                nnz &= nnz - 1;
                let v = _mm256_set1_epi32(act.0[p]);
                let wp = pp.add(p * 64);
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(v, _mm256_load_si256(wp.cast())));
                b1 = _mm256_add_epi32(
                    b1,
                    _mm256_madd_epi16(v, _mm256_load_si256(wp.add(16).cast())),
                );
                b2 = _mm256_add_epi32(
                    b2,
                    _mm256_madd_epi16(v, _mm256_load_si256(wp.add(32).cast())),
                );
                b3 = _mm256_add_epi32(
                    b3,
                    _mm256_madd_epi16(v, _mm256_load_si256(wp.add(48).cast())),
                );
            }

            let op = self.out.0.as_ptr();
            let mut sum = _mm256_setzero_si256();
            macro_rules! l3_block {
                ($bk:expr, $off:expr) => {{
                    let vals = _mm256_max_epi32($bk, zero);
                    let w = _mm256_load_si256(op.add($off).cast());
                    let even = _mm256_mul_epi32(vals, w);
                    let odd = _mm256_mul_epi32(
                        _mm256_srli_epi64::<32>(vals),
                        _mm256_srli_epi64::<32>(w),
                    );
                    sum = _mm256_add_epi64(sum, _mm256_add_epi64(even, odd));
                }};
            }
            l3_block!(b0, 0);
            l3_block!(b1, 8);
            l3_block!(b2, 16);
            l3_block!(b3, 24);
            let lanes: [i64; 4] = std::mem::transmute(sum);
            let y = self.end + lanes[0] + lanes[1] + lanes[2] + lanes[3];
            y as f32 * (100. / OUTPUT as f32)
        }
    }
}

const S: f32 = 1024.;
const OUTPUT: f64 = 1099511627776.;
