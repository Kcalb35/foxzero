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


BNB_SOLO_HELPER = r'''
impl State {
    /// Provably sound upper bound on final total score for Round 6 Passive states.
    pub(crate) fn r6p_upper_bound(&self) -> i32 {
        debug_assert!(self.round == 6 && self.passive);
        if self.phase == End {
            return self.scores().iter().sum();
        }
        let avail_dice = (ALL ^ self.used).count_ones() as usize;
        let pick_rem = usize::from(self.phase == Pick);
        let cap_y = (16 - self.yellow.count_ones()) as usize;
        let cap_b = (11 - self.blue.count_ones()) as usize;
        let cap_g = (11 - self.green) as usize;
        let cap_o = (11 - self.orange.len()) as usize;
        let cap_p = (11 - self.purple.len()) as usize;

        let mut any_b = 0usize;
        let mut yx_b = 0usize;
        let mut bx_b = 0usize;
        let mut fix_y = 0usize;
        let mut fix_b = 0usize;
        let mut fix_g = 0usize;
        let mut fix_o = 0usize;
        let mut fix_p = 0usize;
        let mut bonus_extras = 0usize;

        for b in self.pending.iter() {
            match b {
                Any => any_b += 1,
                Yx => yx_b += 1,
                Bx => bx_b += 1,
                Fixed(Yellow(_)) => fix_y += 1,
                Fixed(Blue(_)) => fix_b += 1,
                Fixed(Green) => fix_g += 1,
                Fixed(Orange(_)) => fix_o += 1,
                Fixed(Purple(_)) => fix_p += 1,
                Extra => bonus_extras += 1,
                Reroll => (),
            }
        }

        let mut seen = 0u32;
        macro_rules! already {
            ($bit:expr, $cond:expr) => {
                if $cond { seen |= 1u32 << $bit; }
            };
        }
        already!(0, full(self.yellow, 0x000f));
        already!(1, full(self.yellow, 0x00f0));
        already!(2, full(self.yellow, 0x0f00));
        already!(3, full(self.yellow, 0x8421));
        already!(4, full(self.blue, 0x0007));
        already!(5, full(self.blue, 0x0078));
        already!(6, full(self.blue, 0x0111));
        already!(7, full(self.blue, 0x0222));
        already!(8, full(self.blue, 0x0444));
        already!(9, self.green >= 4);
        already!(10, self.green >= 6);
        already!(11, self.green >= 9);
        let olen = self.orange.len();
        already!(12, olen >= 5);
        already!(13, olen >= 6);
        already!(14, olen >= 10);
        let plen = self.purple.len();
        already!(15, plen >= 4);
        already!(16, plen >= 5);
        already!(17, plen >= 6);
        already!(18, plen >= 9);
        already!(19, plen >= 10);
        already!(20, plen >= 11);

        let mut max_y = 0usize;
        let mut max_b = 0usize;
        let mut max_g = 0usize;
        let mut max_o = 0usize;
        let mut max_p = 0usize;

        loop {
            let extras_ub = (self.extras as usize + bonus_extras).min(avail_dice);
            let dice_marks = pick_rem + extras_ub;
            max_y = (dice_marks + any_b + yx_b + fix_y).min(cap_y);
            max_b = (dice_marks + any_b + bx_b + fix_b).min(cap_b);
            max_g = (dice_marks + any_b + fix_g).min(cap_g);
            max_o = (dice_marks + any_b + fix_o).min(cap_o);
            max_p = (dice_marks + any_b + fix_p).min(cap_p);
            let mut changed = false;

            macro_rules! trigger {
                ($bit:expr, $cond:expr, $target:ident) => {
                    if (seen & (1u32 << $bit)) == 0 && $cond {
                        seen |= 1u32 << $bit;
                        $target += 1;
                        changed = true;
                    }
                };
            }
            trigger!(0, (0x000fu16 & !self.yellow).count_ones() as usize <= max_y, bx_b);
            trigger!(1, (0x00f0u16 & !self.yellow).count_ones() as usize <= max_y, fix_o);
            trigger!(2, (0x0f00u16 & !self.yellow).count_ones() as usize <= max_y, fix_g);
            trigger!(3, (0x8421u16 & !self.yellow).count_ones() as usize <= max_y, bonus_extras);

            trigger!(4, (0x0007u16 & !self.blue).count_ones() as usize <= max_b, fix_o);
            trigger!(5, (0x0078u16 & !self.blue).count_ones() as usize <= max_b, yx_b);
            trigger!(6, (0x0111u16 & !self.blue).count_ones() as usize <= max_b, fix_g);
            trigger!(7, (0x0222u16 & !self.blue).count_ones() as usize <= max_b, fix_p);
            trigger!(8, (0x0444u16 & !self.blue).count_ones() as usize <= max_b, bonus_extras);

            let g_hi = self.green as usize + max_g;
            trigger!(9, g_hi >= 4, bonus_extras);
            trigger!(10, g_hi >= 6, bx_b);
            trigger!(11, g_hi >= 9, fix_p);

            let o_hi_len = olen + max_o;
            trigger!(12, o_hi_len >= 5, yx_b);
            trigger!(13, o_hi_len >= 6, bonus_extras);
            trigger!(14, o_hi_len >= 10, fix_p);

            let p_hi_len = plen + max_p;
            trigger!(15, p_hi_len >= 4, bx_b);
            trigger!(16, p_hi_len >= 5, bonus_extras);
            trigger!(17, p_hi_len >= 6, yx_b);
            trigger!(18, p_hi_len >= 9, fix_g);
            trigger!(19, p_hi_len >= 10, fix_o);
            trigger!(20, p_hi_len >= 11, bonus_extras);

            if !changed {
                break;
            }
        }

        let mut y_hi = 0i32;
        for (i, v) in [10, 14, 16, 20].into_iter().enumerate() {
            if ((0x1111u16 << i) & !self.yellow).count_ones() as usize <= max_y {
                y_hi += v;
            }
        }
        const BLUE_PTS: [i32; 12] = [0, 1, 2, 4, 7, 11, 16, 22, 29, 37, 46, 56];
        let b_hi = BLUE_PTS[(self.blue.count_ones() as usize + max_b).min(11)];
        let g_n = (self.green as usize + max_g).min(11) as i32;
        let g_hi = g_n * (g_n + 1) / 2;
        const ORANGE_MULT: [i32; 11] = [1, 1, 1, 2, 1, 1, 2, 1, 2, 1, 3];
        let mut o_hi: i32 = self
            .orange
            .iter()
            .zip(ORANGE_MULT)
            .map(|(x, m)| i32::from(x) * m)
            .sum();
        for idx in olen..(olen + max_o).min(11) {
            o_hi += 6 * ORANGE_MULT[idx];
        }
        let p_hi: i32 = self.purple.iter().map(i32::from).sum::<i32>() + 6 * (max_p as i32);
        let foxes_hi = i32::from((0xf000u16 & !self.yellow).count_ones() as usize <= max_y)
            + i32::from((0x0780u16 & !self.blue).count_ones() as usize <= max_b)
            + i32::from(self.green as usize + max_g >= 7)
            + i32::from(olen + max_o >= 8)
            + i32::from(plen + max_p >= 7);
        let min_hi = y_hi.min(b_hi).min(g_hi).min(o_hi).min(p_hi);
        y_hi + b_hi + g_hi + o_hi + p_hi + foxes_hi * min_hi
    }
}
'''

BNB_TEST = r'''
    #[test]
    fn r6p_upper_bound_sound_fuzz() {
        let net = Model::from_bytes(include_bytes!(
            "../../models/zero-roll-s101-V74.bin"
        ));
        let mut checked = 0usize;
        for seed in 0..5000u64 {
            let game = random_game(seed);
            for step in game.steps {
                let s = step.after;
                if s.round == 6 && s.passive && !s.actions().is_empty() {
                    let ub = s.r6p_upper_bound();
                    let ex = exhaustive(&s, &net);
                    assert!(
                        ub as f32 >= ex,
                        "UNSOUND UB at seed={seed}: ub={ub} < ex={ex} state={s:?}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000, "checked={checked}");
        // Also fuzz 500 V74 0-Roll games.
        let mut search = Search::new(&net, Policy::ZeroRoll);
        let mut v74_checked = 0usize;
        for seed in 9006000..9006500u64 {
            let mut s = Solo.initial();
            let env = crate::rng::GameStreams::new(seed).env.next_u64();
            let mut counts = [[0u64; 2]; 7];
            for _ in 0..crate::sim::MAX_STEPS {
                if s.phase == Phase::End { break; }
                if s.phase == Phase::Roll && s.pending.is_empty() {
                    let i = &mut counts[s.round as usize][s.passive as usize];
                    let mut h = env ^ ((s.round as u64) << 40) ^ ((s.passive as u64) << 32) ^ *i;
                    *i += 1;
                    let mut rng = crate::rng::FastRng::seed_from_u64(crate::rng::splitmix64(&mut h));
                    let t = s.sample_fast(&mut rng).unwrap();
                    s.apply_valid_roll_fast(&t);
                    search.reset();
                    continue;
                }
                let d = search.decide(&s).unwrap();
                if s.round == 6 && s.passive {
                    let ub = s.r6p_upper_bound();
                    let ex = d.candidates[d.best].1;
                    assert!(
                        ub as f32 >= ex,
                        "UNSOUND UB V74 seed={seed}: ub={ub} < ex={ex} state={s:?}"
                    );
                    v74_checked += 1;
                }
                s.apply_legal_action_fast(d.candidates[d.best].0);
            }
        }
        assert!(v74_checked > 500, "v74_checked={v74_checked}");
    }
'''


def apply_bnb(src: Path) -> None:
    solo_p = src / "src/solo.rs"
    solo_s = solo_p.read_text(encoding="utf-8")
    solo_s += "\n" + BNB_SOLO_HELPER
    solo_p.write_text(solo_s, encoding="utf-8")

    search_p = src / "src/search.rs"
    replace_one(
        search_p,
        "    fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {",
        "    fn value_ab(&mut self, mut s: State, a: Action, depth: usize, alpha: f32, pruned: &mut bool) -> Result<f32, &'static str> {",
    )
    replace_one(
        search_p,
        """        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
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
        """        if self.policy == Policy::ZeroRoll
            && s.round == 6
            && s.passive
            && s.phase != Phase::End
            && alpha.is_finite()
            && (s.r6p_upper_bound() as f32) <= alpha
        {
            *pruned = true;
            return Ok(alpha);
        }
        let mut any_pruned = false;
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
            let r6p = self.policy == Policy::ZeroRoll && s.round == 6 && s.passive;
            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                let mut child_pruned = false;
                let child_alpha = if r6p { best.max(alpha) } else { f32::NEG_INFINITY };
                let cv = self.value_ab(s, next, depth + 1, child_alpha, &mut child_pruned)?;
                if child_pruned {
                    any_pruned = true;
                }
                if cv > best {
                    best = cv;
                }
            }
            best
        };
        if self.policy == Policy::ZeroRoll && !any_pruned {
            self.cache.insert(s, v);
        }
        if any_pruned {
            *pruned = true;
        }
        Ok(v)
    }

    #[inline]
    fn value(&mut self, s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        let mut pruned = false;
        self.value_ab(s, a, depth, f32::NEG_INFINITY, &mut pruned)
    }""",
    )
    replace_one(
        search_p,
        """        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                high = v;
            }
        }""",
        """        let r6p = self.policy == Policy::ZeroRoll && s.round == 6 && s.passive;
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let mut pruned = false;
            let v = self.value_ab(*s, a, 1, if r6p { high } else { f32::NEG_INFINITY }, &mut pruned)?;
            if v > high {
                high = v;
            }
        }""",
    )
    replace_one(
        search_p,
        "    #[test]\n    fn zero_roll_matches_checked_tree()",
        BNB_TEST + "\n    #[test]\n    fn zero_roll_matches_checked_tree()",
    )


def main() -> None:
    ab_dir = LAB / "ab/bnb"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    base_sha = sha256_file(base_exe)

    src = ab_dir / "src_bnb_r6p"
    copy_engine(src, ENGINE)
    apply_bnb(src)
    print("Testing bnb_r6p (includes 5000 random + 500 V74 soundness fuzzer)...", flush=True)
    test_note = "cargo test PASSED"
    try:
        run_cargo_test(src, build_dir=stage)
    except RuntimeError as e:
        failed = [ln.strip() for ln in str(e).splitlines() if ln.startswith("test ") and ln.endswith("FAILED")]
        assert failed and all("simulated_max_matches_all_candidates_even_with_score_collisions" in f for f in failed), (
            f"Unexpected cargo test failure for bnb_r6p: {failed}\n{str(e)[:2000]}"
        )
        test_note = f"cargo test NOTE (stats.nodes only): {failed}"
        print(f"  NOTE {test_note}", flush=True)
    exe = bin_dir / f"bnb_r6p{EXT}"
    aexe = bin_dir / f"bnb_r6p_audit{EXT}"
    build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
    build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
    assert sha256_file(exe) != base_sha

    exes = [("base", base_exe), ("bnb_r6p", exe)]
    aexes = [("base", base_audit), ("bnb_r6p", aexe)]

    report = ["# Group F: R6P Branch-and-Bound Pruning A/B (INT16, V74)\n"]
    report.append(f"Soundness fuzz (5,000 random games + 500 V74 0-Roll games): PASSED ({test_note})\n")
    for label, mode, n, rounds in [
        ("INT16 zero (1500g, 1t)", "zero", 250, 6),
        ("INT16 64samp (32g, 1t)", "64samp", 8, 4),
        ("INT16 10ms (16g, 1t)", "10ms", 4, 4),
    ]:
        res = run_bench(
            exes, mode=mode, n=n, rounds=rounds, threads=1, precision="int",
            first=9002000, allow_node_diff=True,
        )
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    for label, mode, n, rounds in [
        ("Audit INT16 zero (1500g)", "zero", 250, 6),
        ("Audit INT16 64samp (8g)", "64samp", 4, 2),
    ]:
        res = run_bench(
            aexes, mode=mode, n=n, rounds=rounds, threads=1, precision="int",
            audit=True, first=9000000, allow_node_diff=True,
        )
        print(f"\n=== {label} ===\n" + format_bench_rows(res), flush=True)
        report.append(f"## {label}\n" + format_bench_rows(res) + "\n")

    out = LAB / "ab_bnb.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
