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


def nnue_rs(nnz: bool, d1: bool) -> str:
    l1_body = (
        """                    if d == 1 {
                        a0 = _mm256_add_epi16(a0, _mm256_load_si256(rp.cast()));
                        a1 = _mm256_add_epi16(a1, _mm256_load_si256(rp.add(16).cast()));
                        a2 = _mm256_add_epi16(a2, _mm256_load_si256(rp.add(32).cast()));
                        a3 = _mm256_add_epi16(a3, _mm256_load_si256(rp.add(48).cast()));
                        a4 = _mm256_add_epi16(a4, _mm256_load_si256(rp.add(64).cast()));
                        a5 = _mm256_add_epi16(a5, _mm256_load_si256(rp.add(80).cast()));
                        a6 = _mm256_add_epi16(a6, _mm256_load_si256(rp.add(96).cast()));
                        a7 = _mm256_add_epi16(a7, _mm256_load_si256(rp.add(112).cast()));
                    } else if d == -1 {
                        a0 = _mm256_sub_epi16(a0, _mm256_load_si256(rp.cast()));
                        a1 = _mm256_sub_epi16(a1, _mm256_load_si256(rp.add(16).cast()));
                        a2 = _mm256_sub_epi16(a2, _mm256_load_si256(rp.add(32).cast()));
                        a3 = _mm256_sub_epi16(a3, _mm256_load_si256(rp.add(48).cast()));
                        a4 = _mm256_sub_epi16(a4, _mm256_load_si256(rp.add(64).cast()));
                        a5 = _mm256_sub_epi16(a5, _mm256_load_si256(rp.add(80).cast()));
                        a6 = _mm256_sub_epi16(a6, _mm256_load_si256(rp.add(96).cast()));
                        a7 = _mm256_sub_epi16(a7, _mm256_load_si256(rp.add(112).cast()));
                    } else {
                        let dv = _mm256_set1_epi16(d);
                        a0 = _mm256_add_epi16(a0, _mm256_mullo_epi16(_mm256_load_si256(rp.cast()), dv));
                        a1 = _mm256_add_epi16(a1, _mm256_mullo_epi16(_mm256_load_si256(rp.add(16).cast()), dv));
                        a2 = _mm256_add_epi16(a2, _mm256_mullo_epi16(_mm256_load_si256(rp.add(32).cast()), dv));
                        a3 = _mm256_add_epi16(a3, _mm256_mullo_epi16(_mm256_load_si256(rp.add(48).cast()), dv));
                        a4 = _mm256_add_epi16(a4, _mm256_mullo_epi16(_mm256_load_si256(rp.add(64).cast()), dv));
                        a5 = _mm256_add_epi16(a5, _mm256_mullo_epi16(_mm256_load_si256(rp.add(80).cast()), dv));
                        a6 = _mm256_add_epi16(a6, _mm256_mullo_epi16(_mm256_load_si256(rp.add(96).cast()), dv));
                        a7 = _mm256_add_epi16(a7, _mm256_mullo_epi16(_mm256_load_si256(rp.add(112).cast()), dv));
                    }"""
        if d1
        else """                    let dv = _mm256_set1_epi16(d);
                    a0 = _mm256_add_epi16(a0, _mm256_mullo_epi16(_mm256_load_si256(rp.cast()), dv));
                    a1 = _mm256_add_epi16(a1, _mm256_mullo_epi16(_mm256_load_si256(rp.add(16).cast()), dv));
                    a2 = _mm256_add_epi16(a2, _mm256_mullo_epi16(_mm256_load_si256(rp.add(32).cast()), dv));
                    a3 = _mm256_add_epi16(a3, _mm256_mullo_epi16(_mm256_load_si256(rp.add(48).cast()), dv));
                    a4 = _mm256_add_epi16(a4, _mm256_mullo_epi16(_mm256_load_si256(rp.add(64).cast()), dv));
                    a5 = _mm256_add_epi16(a5, _mm256_mullo_epi16(_mm256_load_si256(rp.add(80).cast()), dv));
                    a6 = _mm256_add_epi16(a6, _mm256_mullo_epi16(_mm256_load_si256(rp.add(96).cast()), dv));
                    a7 = _mm256_add_epi16(a7, _mm256_mullo_epi16(_mm256_load_si256(rp.add(112).cast()), dv));"""
    )

    if nnz:
        l2_body = """            let mut nnz = 0u64;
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
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(v, _mm256_load_si256(wp.add(16).cast())));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(v, _mm256_load_si256(wp.add(32).cast())));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(v, _mm256_load_si256(wp.add(48).cast())));
            }"""
    else:
        l2_body = """            let bp = self.b.0.as_ptr();
            let mut b0 = _mm256_load_si256(bp.cast());
            let mut b1 = _mm256_load_si256(bp.add(8).cast());
            let mut b2 = _mm256_load_si256(bp.add(16).cast());
            let mut b3 = _mm256_load_si256(bp.add(24).cast());
            let pp = self.packed.0.as_ptr();
            for p in 0..64 {
                let v = _mm256_set1_epi32(act.0[p]);
                let wp = pp.add(p * 64);
                b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(v, _mm256_load_si256(wp.cast())));
                b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(v, _mm256_load_si256(wp.add(16).cast())));
                b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(v, _mm256_load_si256(wp.add(32).cast())));
                b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(v, _mm256_load_si256(wp.add(48).cast())));
            }"""

    return f"""use super::Features;
use std::arch::x86_64::*;

#[repr(C, align(32))]
struct Align32<T>(T);

fn box_zeroed<T>() -> Box<T> {{
    let layout = std::alloc::Layout::new::<T>();
    assert!(layout.size() > 0);
    // SAFETY: T is plain integer array wrapper where all-zero is valid.
    unsafe {{
        let ptr = std::alloc::alloc_zeroed(layout).cast::<T>();
        if ptr.is_null() {{
            std::alloc::handle_alloc_error(layout);
        }}
        Box::from_raw(ptr)
    }}
}}

pub(super) struct Net {{
    w: Box<Align32<[[i16; 128]; 160]>>,
    bias: Align32<[i16; 128]>,
    packed: Box<Align32<[i16; 4096]>>,
    b: Align32<[i32; 32]>,
    out: Align32<[i32; 32]>,
    end: i64,
}}

pub(super) struct Acc {{
    x: Align32<Features>,
    a: Align32<[i16; 128]>,
    ready: bool,
}}

impl Default for Acc {{
    fn default() -> Self {{
        Self {{
            x: Align32([0; 160]),
            a: Align32([0; 128]),
            ready: false,
        }}
    }}
}}

impl Net {{
    pub(super) fn new(w: &[f32]) -> Result<Self, &'static str> {{
        if !is_x86_feature_detected!("avx2") {{
            return Err("INT16 requires AVX2");
        }}
        if w[24768].abs() >= 8388608. {{
            return Err("INT16 output bias overflow");
        }}
        let mut n = Self {{
            w: box_zeroed(),
            bias: Align32([0; 128]),
            packed: box_zeroed(),
            b: Align32([0; 32]),
            out: Align32([0; 32]),
            end: (w[24768] as f64 * OUTPUT).round() as i64,
        }};
        for j in 0..128 {{
            n.bias.0[j] = i16::try_from((w[20480 + j] * S).round() as i32)
                .map_err(|_| "INT16 bias overflow")?;
            let mut bound = i32::from(n.bias.0[j]).abs();
            for i in 0..160 {{
                let d = match i {{
                    11 => 3,
                    12 | 112..=135 => 6,
                    _ => 1,
                }};
                let v = (w[i * 128 + j] * S / d as f32).round() as i32;
                n.w.0[i][j] = i16::try_from(v).map_err(|_| "INT16 weight overflow")?;
                bound += v.abs() * if i == 134 || i == 135 {{ 16 }} else {{ d }};
            }}
            if bound > 32767 {{
                return Err("INT16 first layer bound exceeded");
            }}
        }}
        let mut ymax = n.end.abs() as i128;
        for j in 0..32 {{
            let peak = (0..128)
                .map(|i| w[20608 + i * 32 + j].abs())
                .fold(0f32, f32::max);
            let scale = (32767.0 / peak).min(2048.);
            n.b.0[j] = (w[24704 + j] * scale * S).round() as i32;
            let mut bound = i64::from(n.b.0[j]).abs();
            for i in 0..128 {{
                let v = (w[20608 + i * 32 + j] * scale).round() as i16;
                n.packed.0[i / 2 * 64 + 2 * j + i % 2] = v;
                bound += 32767 * i64::from(v).abs();
            }}
            if bound >= i32::MAX as i64 {{
                return Err("INT16 second layer bound exceeded");
            }}
            let out = (w[24736 + j] as f64 * OUTPUT / (scale * S) as f64).round();
            if out.abs() > i32::MAX as f64 {{
                return Err("INT16 output weight overflow");
            }}
            n.out.0[j] = out as i32;
            ymax += bound as i128 * i128::from(n.out.0[j]).abs();
        }}
        if ymax >= i64::MAX as i128 {{
            return Err("INT16 output bound exceeded");
        }}
        Ok(n)
    }}

    pub(super) fn run(&self, x: &Features, c: &mut Acc) -> f32 {{
        assert!(x[134] <= 16 && x[135] <= 16);
        // SAFETY: construction requires AVX2. Only engine-encoded inputs enter this path.
        unsafe {{ self.eval(x, c) }}
    }}

    #[target_feature(enable = "avx2")]
    unsafe fn eval(&self, x: &Features, c: &mut Acc) -> f32 {{
        unsafe {{
            if !c.ready {{
                c.a.0 = self.bias.0;
                c.ready = true;
            }}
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
            for base in (0..160).step_by(32) {{
                let u = _mm256_loadu_si256(xp.add(base).cast());
                let v = _mm256_load_si256(cxp.add(base).cast());
                let mut mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(u, v)) as u32);
                while mask != 0 {{
                    let i = base + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let d = x[i] as i16 - c.x.0[i] as i16;
                    let rp = self.w.0[i].as_ptr();
{l1_body}
                }}
            }}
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

{l2_body}

            let op = self.out.0.as_ptr();
            let mut sum = _mm256_setzero_si256();
            macro_rules! l3_block {{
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
            }}
            l3_block!(b0, 0);
            l3_block!(b1, 8);
            l3_block!(b2, 16);
            l3_block!(b3, 24);
            let lanes: [i64; 4] = std::mem::transmute(sum);
            let y = self.end + lanes[0] + lanes[1] + lanes[2] + lanes[3];
            y as f32 * (100. / OUTPUT as f32)
        }}
    }}
}}

const S: f32 = 1024.;
const OUTPUT: f64 = 1099511627776.;
"""


FAST_ENCODE_FN = """pub fn encode(s: &State) -> Result<Features, &'static str> {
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
}"""


def main() -> None:
    ab_dir = LAB / "ab/nnue"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"

    specs = [
        ("nnue_regblock", "nnue", False, False),
        ("nnue_nnz", "nnue", True, False),
        ("nnue_d1", "nnue", False, True),
        ("fast_encode", "encode", False, False),
    ]
    exes = [("base", base_exe)]
    aexes = [("base", base_audit)]
    base_sha = sha256_file(base_exe)
    for name, kind, nnz, d1 in specs:
        src = ab_dir / f"src_{name}"
        copy_engine(src, ENGINE)
        if kind == "nnue":
            (src / "src/nnue.rs").write_text(nnue_rs(nnz=nnz, d1=d1), encoding="utf-8")
        else:
            replace_one(
                src / "src/solo.rs",
                "    #[inline]\n    pub fn len(self) -> usize {\n        (self.0 >> 44) as usize\n    }",
                "    #[inline]\n    pub(crate) fn raw(self) -> u64 {\n        self.0\n    }\n\n    #[inline]\n    pub fn len(self) -> usize {\n        (self.0 >> 44) as usize\n    }",
            )
            a0_p = src / "src/a0.rs"
            s = a0_p.read_text(encoding="utf-8")
            start = s.index("pub fn encode(s: &State) -> Result<Features, &'static str> {")
            end = s.index("\n\n#[cfg(target_arch = \"x86_64\")]\n#[path = \"nnue.rs\"]")
            a0_p.write_text(s[:start] + FAST_ENCODE_FN + s[end:], encoding="utf-8")
        print(f"Testing {name}...", flush=True)
        run_cargo_test(src, build_dir=stage)
        exe = bin_dir / f"{name}{EXT}"
        aexe = bin_dir / f"{name}_audit{EXT}"
        build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
        build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
        assert sha256_file(exe) != base_sha
        exes.append((name, exe))
        aexes.append((name, aexe))

    report = ["# Group A: NNUE L1/L2/L3 + a0::encode A/B (INT16/FP32, V74)\n"]
    for label, group, prec, mode, n, rounds in [
        ("INT16 zero (1000g, 1t)", exes, "int", "zero", 250, 4),
        ("INT16 50000nodes (12g, 1t)", exes, "int", "50000nodes", 3, 4),
        ("FP32 zero fast_encode (1000g, 1t)", [("base", base_exe), ("fast_encode", bin_dir / f"fast_encode{EXT}")], "fp", "zero", 250, 4),
    ]:
        res = run_bench(group, mode=mode, n=n, rounds=rounds, threads=1, precision=prec, first=9002000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    for label, group, prec, mode, n, rounds, thr in [
        ("Audit INT16 zero (500g)", aexes, "int", "zero", 250, 2, 1),
        ("Audit INT16 50000nodes (8g)", aexes, "int", "50000nodes", 4, 2, 4),
        ("Audit FP32 zero fast_encode (500g)", [("base", base_audit), ("fast_encode", bin_dir / f"fast_encode_audit{EXT}")], "fp", "zero", 250, 2, 1),
    ]:
        res = run_bench(group, mode=mode, n=n, rounds=rounds, threads=thr, precision=prec, audit=True, first=9000000)
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_nnue.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
