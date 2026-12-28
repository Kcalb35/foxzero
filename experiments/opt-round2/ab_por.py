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


POR_SOLO_HELPERS = r'''
impl State {
    #[inline]
    pub(crate) fn extra_no_pending_reward(&self, m: Mark) -> bool {
        match m {
            Yellow(i) => {
                let y2 = self.yellow | (1u16 << i);
                let row = i / 4;
                !(row < 3 && (y2 & (15u16 << (row * 4))) == (15u16 << (row * 4)))
            }
            Blue(v) => {
                let bit = 1u16 << (v - 2);
                let b2 = self.blue | bit;
                for mask in [7u16, 0x78, 0x111, 0x222] {
                    if (bit & mask) != 0 && (b2 & mask) == mask {
                        return false;
                    }
                }
                true
            }
            Green => !matches!(self.green, 5 | 8),
            Orange(_) => !matches!(self.orange.len(), 4 | 9),
            Purple(_) => !matches!(self.purple.len(), 3 | 5 | 8 | 9),
        }
    }

    #[inline]
    pub(crate) fn extras_commute(&self, a1: Action, a2: Action) -> bool {
        if self.extras < 2 {
            return false;
        }
        let (Take(d1, m1), Take(d2, m2)) = (a1, a2) else {
            return false;
        };
        if d1 == d2 || !self.extra_no_pending_reward(m1) || !self.extra_no_pending_reward(m2) {
            return false;
        }
        match (m1, m2) {
            (Yellow(i1), Yellow(i2)) => i1 != i2,
            (Blue(_), Blue(_)) => false,
            (Green, Green) => {
                let next = self.green as usize + 1;
                next < 11 && self.dice[d1 as usize] >= GREEN[next] && self.dice[d2 as usize] >= GREEN[next]
            }
            (Orange(v1), Orange(v2)) => v1 == v2 && self.orange.len() + 1 < 11,
            (Purple(v1), Purple(v2)) => v1 == 6 && v2 == 6 && self.purple.len() + 1 < 11,
            (Yellow(_), _)
            | (Blue(_), _)
            | (Green, _)
            | (Orange(_), _)
            | (Purple(_), _) => true,
        }
    }
}
'''

SLEEP_SET_CODE = r'''
#[derive(Clone, Copy)]
struct SleepSet {
    items: [Action; 12],
    len: u8,
}

impl SleepSet {
    const EMPTY: Self = Self {
        items: [Action::Finish; 12],
        len: 0,
    };

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn contains(&self, a: Action) -> bool {
        self.items[..self.len as usize].contains(&a)
    }

    #[inline]
    fn push(&mut self, a: Action) {
        if (self.len as usize) < self.items.len() {
            self.items[self.len as usize] = a;
            self.len += 1;
        }
    }

    #[inline]
    fn filter_commuting(&self, s: &State, next: Action) -> Self {
        let mut out = Self::EMPTY;
        for &z in &self.items[..self.len as usize] {
            if s.extras_commute(z, next) {
                out.push(z);
            }
        }
        out
    }
}
'''


def apply_por_passive(src: Path, leaf_add_node: bool = False) -> None:
    search_p = src / "src/search.rs"
    # Note: in PassivePick, Take(5, m) after Take(c, m) reaches the exact same State.
    leaf_skip = (
        """                        if self.simulated {
                            self.stats.nodes += 1;
                        }
                        continue;"""
        if leaf_add_node
        else "                        continue;"
    )
    replace_one(
        search_p,
        """            let mut best = f32::NEG_INFINITY;
            for &next in list.as_slice() {
                best = best.max(self.value(s, next, depth + 1)?);
            }
            best""",
        f"""            let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
            let mut best = f32::NEG_INFINITY;
            for (i, &next) in list.as_slice().iter().enumerate() {{
                if passive_pick
                    && let Action::Take(5, m) = next
                    && list.as_slice()[..i].iter().any(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
                {{
                    {leaf_skip}
                }}
                best = best.max(self.value(s, next, depth + 1)?);
            }}
            best""",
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
        f"""        let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
        let mut high = f32::NEG_INFINITY;
        for (i, &a) in list.as_slice().iter().enumerate() {{
            if passive_pick
                && let Action::Take(5, m) = a
                && list.as_slice()[..i].iter().any(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
            {{
                {leaf_skip}
            }}
            let v = self.value(*s, a, 1)?;
            if v > high {{
                high = v;
            }}
        }}""",
    )
    replace_one(
        search_p,
        """        let mut candidates = Vec::with_capacity(list.len());
        let mut best = 0;
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
        """        let mut candidates: Vec<(Action, f32)> = Vec::with_capacity(list.len());
        let mut best = 0;
        let mut high = f32::NEG_INFINITY;
        let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
        for (i, &a) in list.as_slice().iter().enumerate() {
            let v = if passive_pick
                && let Action::Take(5, m) = a
                && let Some(pos) = list.as_slice()[..i]
                    .iter()
                    .position(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
            {
                candidates[pos].1
            } else {
                self.value(*s, a, 1)?
            };
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
    )


def apply_por_sleep(src: Path, root_prop: bool, in_leaf: bool) -> None:
    solo_p = src / "src/solo.rs"
    solo_s = solo_p.read_text(encoding="utf-8")
    solo_s += "\n" + POR_SOLO_HELPERS
    solo_p.write_text(solo_s, encoding="utf-8")

    search_p = src / "src/search.rs"
    replace_one(
        search_p,
        "pub struct Search<'a> {",
        SLEEP_SET_CODE + "\npub struct Search<'a> {",
    )

    if root_prop:
        replace_one(
            search_p,
            "    fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {",
            """    fn value_prop(
        &mut self,
        mut s: State,
        a: Action,
        depth: usize,
        sleep: SleepSet,
        root: &State,
        root_actions: &[Action],
        prefix_mask: u32,
        cand_best: &mut [f32; 32],
    ) -> Result<(f32, bool), &'static str> {""",
        )
        replace_one(
            search_p,
            """        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        if self.stats.nodes % 32 == 0
            && self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err("deadline");
        }
        self.stats.depth = self.stats.depth.max(depth);
        // Simulated trees are dropped after one throw. Only the score cache
        // spans throws. A boundary never has children, so skipping this TT
        // lookup cannot affect the node budget, traversal, or tie breaking.
        let boundary = s.phase == Phase::Roll && s.pending.is_empty();
        if self.simulated && boundary {
            self.stats.evaluations += 1;
            return self.estimate(&s);
        }
        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            return match self.boundary_scores.entry(s.estimate_key()) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    Ok(*e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    e.insert(v);
                    Ok(v)
                }
            };
        }
        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            return Ok(v);
        }
        // A pending reward takes precedence even if the next phase is Roll.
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
            """        s.apply_legal_action_fast(a);
        self.stats.nodes += 1;
        if self.stats.nodes % 32 == 0
            && self
                .deadline
                .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Err("deadline");
        }
        self.stats.depth = self.stats.depth.max(depth);
        let propagate = |v: f32, mask: u32, cb: &mut [f32; 32]| {
            let mut m = mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if v > cb[idx] {
                    cb[idx] = v;
                }
            }
        };
        let boundary = s.phase == Phase::Roll && s.pending.is_empty();
        if self.simulated && boundary {
            self.stats.evaluations += 1;
            let v = self.estimate(&s)?;
            return Ok((v, false));
        }
        if self.policy == Policy::ZeroRoll && boundary && self.estimates.is_empty() {
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            let v = match self.boundary_scores.entry(s.estimate_key()) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    *e.get()
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    let v = self
                        .model
                        .cached_score(&crate::a0::encode(&s)?, &mut self.accumulator);
                    e.insert(v);
                    v
                }
            };
            if prefix_mask != 0 {
                propagate(v, prefix_mask, cand_best);
            }
            return Ok((v, false));
        }
        if self.policy == Policy::ZeroRoll
            && let Some(&v) = self.cache.get(&s)
        {
            self.stats.hits += 1;
            if prefix_mask != 0 {
                propagate(v, prefix_mask, cand_best);
            }
            return Ok((v, true));
        }
        let v = if self.policy == Policy::Greedy || s.phase == Phase::End || boundary {
            self.stats.evaluations += usize::from(s.phase != Phase::End);
            let v = if s.phase == Phase::End {
                self.model.afterstate(&s)?
            } else {
                self.estimate(&s)?
            };
            if prefix_mask != 0 {
                propagate(v, prefix_mask, cand_best);
            }
            v
        } else {
            let list = s.action_list();
            if list.is_empty() {
                return Err("unresolved deterministic state");
            }
            let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
            let do_por = (!self.simulated || """ + ("true" if in_leaf else "false") + """)
                && self.policy == Policy::ZeroRoll
                && s.phase == Phase::Extras
                && s.pending.is_empty()
                && (s.extras >= 2 || !sleep.is_empty() || prefix_mask != 0);
            let mut best = f32::NEG_INFINITY;
            if do_por {
                let mut cur_sleep = sleep;
                for &next in list.as_slice() {
                    if cur_sleep.contains(next) {
                        continue;
                    }
                    let next_clean = s.extras >= 2 && matches!(next, Action::Take(_, m) if s.extra_no_pending_reward(m));
                    let (child_mask, child_sleep) = if prefix_mask != 0 {
                        let root_clean = matches!(next, Action::Take(_, m) if root.extra_no_pending_reward(m));
                        if root_clean {
                            if let Some(j) = root_actions.iter().position(|&ra| ra == next) {
                                let mut clique_ok = true;
                                let mut m = prefix_mask;
                                while m != 0 {
                                    let p = m.trailing_zeros() as usize;
                                    m &= m - 1;
                                    if !root.extras_commute(root_actions[p], next) {
                                        clique_ok = false;
                                        break;
                                    }
                                }
                                if clique_ok {
                                    let cs = if next_clean { cur_sleep.filter_commuting(&s, next) } else { SleepSet::EMPTY };
                                    (prefix_mask | (1u32 << j), cs)
                                } else {
                                    (0, SleepSet::EMPTY)
                                }
                            } else {
                                (0, SleepSet::EMPTY)
                            }
                        } else {
                            (0, SleepSet::EMPTY)
                        }
                    } else if next_clean {
                        (0, cur_sleep.filter_commuting(&s, next))
                    } else {
                        (0, SleepSet::EMPTY)
                    };
                    let (cv, was_hit) = self.value_prop(s, next, depth + 1, child_sleep, root, root_actions, child_mask, cand_best)?;
                    if cv > best {
                        best = cv;
                    }
                    if prefix_mask != 0 && child_mask == 0 && cv > f32::NEG_INFINITY {
                        propagate(cv, prefix_mask, cand_best);
                    }
                    if next_clean && !(prefix_mask != 0 && was_hit) {
                        cur_sleep.push(next);
                    }
                }
            } else {
                for (i, &next) in list.as_slice().iter().enumerate() {
                    if passive_pick
                        && let Action::Take(5, m) = next
                        && list.as_slice()[..i].iter().any(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
                    {
                        continue;
                    }
                    let (cv, _) = self.value_prop(s, next, depth + 1, SleepSet::EMPTY, root, root_actions, 0, cand_best)?;
                    if cv > best {
                        best = cv;
                    }
                }
                if prefix_mask != 0 {
                    propagate(best, prefix_mask, cand_best);
                }
            }
            best
        };
        if self.policy == Policy::ZeroRoll && sleep.is_empty() {
            self.cache.insert(s, v);
        }
        Ok((v, false))
    }

    #[inline]
    fn value(&mut self, s: State, a: Action, depth: usize) -> Result<f32, &'static str> {
        let mut dummy = [f32::NEG_INFINITY; 32];
        Ok(self.value_prop(s, a, depth, SleepSet::EMPTY, &s, &[], 0, &mut dummy)?.0)
    }""",
        )
        replace_one(
            search_p,
            """        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
            """        let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
        let root_por = self.policy == Policy::ZeroRoll
            && s.phase == Phase::Extras
            && s.pending.is_empty()
            && s.extras >= 2
            && list.len() <= 32;
        if root_por {
            let mut cand_best = [f32::NEG_INFINITY; 32];
            let mut cur_sleep = SleepSet::EMPTY;
            let slice = list.as_slice();
            for (i, &a) in slice.iter().enumerate() {
                let clean = matches!(a, Action::Take(_, m) if s.extra_no_pending_reward(m));
                let (mask, child_sleep) = if clean {
                    (1u32 << i, cur_sleep.filter_commuting(s, a))
                } else {
                    (0, SleepSet::EMPTY)
                };
                let (v, was_hit) = self.value_prop(*s, a, 1, child_sleep, s, slice, mask, &mut cand_best)?;
                if v > cand_best[i] {
                    cand_best[i] = v;
                }
                if clean && !was_hit {
                    cur_sleep.push(a);
                }
            }
            for (i, &a) in slice.iter().enumerate() {
                let v = cand_best[i];
                if v > high {
                    best = i;
                    high = v;
                }
                candidates.push((a, v));
            }
        } else {
            for (i, &a) in list.as_slice().iter().enumerate() {
                let v = if passive_pick
                    && let Action::Take(5, m) = a
                    && let Some(pos) = list.as_slice()[..i]
                        .iter()
                        .position(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
                {
                    candidates[pos].1
                } else {
                    self.value(*s, a, 1)?
                };
                if v > high {
                    best = candidates.len();
                    high = v;
                }
                candidates.push((a, v));
            }
        }""",
        )
    else:
        leaf_flag = "true" if in_leaf else "false"
        replace_one(
            search_p,
            "fn value(&mut self, mut s: State, a: Action, depth: usize) -> Result<f32, &'static str> {",
            "fn value_sleep(&mut self, mut s: State, a: Action, depth: usize, sleep: SleepSet) -> Result<f32, &'static str> {",
        )
        replace_one(
            search_p,
            """            let mut best = f32::NEG_INFINITY;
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
            f"""            let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
            let do_por = (!self.simulated || {leaf_flag})
                && self.policy == Policy::ZeroRoll
                && s.phase == Phase::Extras
                && s.pending.is_empty()
                && (s.extras >= 2 || !sleep.is_empty());
            let mut best = f32::NEG_INFINITY;
            if do_por {{
                let mut cur_sleep = sleep;
                for &next in list.as_slice() {{
                    if cur_sleep.contains(next) {{
                        continue;
                    }}
                    let clean = s.extras >= 2 && matches!(next, Action::Take(_, m) if s.extra_no_pending_reward(m));
                    let child_sleep = if clean {{
                        cur_sleep.filter_commuting(&s, next)
                    }} else {{
                        SleepSet::EMPTY
                    }};
                    let cv = self.value_sleep(s, next, depth + 1, child_sleep)?;
                    if cv > best {{
                        best = cv;
                    }}
                    if clean {{
                        cur_sleep.push(next);
                    }}
                }}
            }} else {{
                for (i, &next) in list.as_slice().iter().enumerate() {{
                    if {leaf_flag}
                        && passive_pick
                        && let Action::Take(5, m) = next
                        && list.as_slice()[..i].iter().any(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
                    {{
                        continue;
                    }}
                    best = best.max(self.value_sleep(s, next, depth + 1, SleepSet::EMPTY)?);
                }}
            }}
            best
        }};
        if self.policy == Policy::ZeroRoll && sleep.is_empty() {{
            self.cache.insert(s, v);
        }}
        Ok(v)
    }}

    #[inline]
    fn value(&mut self, s: State, a: Action, depth: usize) -> Result<f32, &'static str> {{
        self.value_sleep(s, a, depth, SleepSet::EMPTY)
    }}""",
        )
        if in_leaf:
            replace_one(
                search_p,
                """        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                high = v;
            }
        }""",
                """        let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
        let do_por = self.policy == Policy::ZeroRoll
            && s.phase == Phase::Extras
            && s.pending.is_empty()
            && s.extras >= 2;
        let mut cur_sleep = SleepSet::EMPTY;
        let mut high = f32::NEG_INFINITY;
        for (i, &a) in list.as_slice().iter().enumerate() {
            if passive_pick
                && let Action::Take(5, m) = a
                && list.as_slice()[..i].iter().any(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
            {
                continue;
            }
            if do_por && cur_sleep.contains(a) {
                continue;
            }
            let clean = do_por && matches!(a, Action::Take(_, m) if s.extra_no_pending_reward(m));
            let child_sleep = if clean {
                cur_sleep.filter_commuting(s, a)
            } else {
                SleepSet::EMPTY
            };
            let v = self.value_sleep(*s, a, 1, child_sleep)?;
            if v > high {
                high = v;
            }
            if clean {
                cur_sleep.push(a);
            }
        }""",
            )
            # Also handle por_passive in decide when in_leaf
            replace_one(
                search_p,
                """        let mut candidates = Vec::with_capacity(list.len());
        let mut best = 0;
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
                """        let mut candidates: Vec<(Action, f32)> = Vec::with_capacity(list.len());
        let mut best = 0;
        let mut high = f32::NEG_INFINITY;
        let passive_pick = s.passive && s.phase == Phase::Pick && s.pending.is_empty();
        for (i, &a) in list.as_slice().iter().enumerate() {
            let v = if passive_pick
                && let Action::Take(5, m) = a
                && let Some(pos) = list.as_slice()[..i]
                    .iter()
                    .position(|prev| matches!(prev, Action::Take(_, pm) if *pm == m))
            {
                candidates[pos].1
            } else {
                self.value(*s, a, 1)?
            };
            if v > high {
                best = candidates.len();
                high = v;
            }
            candidates.push((a, v));
        }""",
            )


def main() -> None:
    ab_dir = LAB / "ab/por"
    bin_dir = ab_dir / "bin"
    stage = ab_dir / "build"
    base_exe = LAB / "bin" / f"base{EXT}"
    base_audit = LAB / "bin" / f"base_audit{EXT}"
    base_sha = sha256_file(base_exe)

    specs = [
        ("por_passive", lambda s: apply_por_passive(s, leaf_add_node=False)),
        ("por_passive_logn", lambda s: apply_por_passive(s, leaf_add_node=True)),
        ("por_sleep_d1", lambda s: apply_por_sleep(s, root_prop=False, in_leaf=False)),
        ("por_root_prop", lambda s: apply_por_sleep(s, root_prop=True, in_leaf=False)),
        ("por_sleep_leaf", lambda s: apply_por_sleep(s, root_prop=False, in_leaf=True)),
    ]
    exes = [("base", base_exe)]
    aexes = [("base", base_audit)]
    test_notes = []
    for name, fn in specs:
        src = ab_dir / f"src_{name}"
        copy_engine(src, ENGINE)
        fn(src)
        print(f"Testing {name}...", flush=True)
        try:
            run_cargo_test(src, build_dir=stage)
            test_notes.append(f"{name}: cargo test PASSED")
        except RuntimeError as e:
            failed = [ln.strip() for ln in str(e).splitlines() if ln.startswith("test ") and ln.endswith("FAILED")]
            note = f"{name}: cargo test FAILED tests={failed}"
            test_notes.append(note)
            print(f"  NOTE {note}", flush=True)
        exe = bin_dir / f"{name}{EXT}"
        aexe = bin_dir / f"{name}_audit{EXT}"
        build_variant(src, exe, example="expectimax", audit=False, build_dir=stage)
        build_variant(src, aexe, example="expectimax", audit=True, build_dir=stage)
        assert sha256_file(exe) != base_sha
        exes.append((name, exe))
        aexes.append((name, aexe))

    report = ["# Group E: Partial Order Reduction (Action Commutativity) A/B\n"]
    report.append("## Unit test notes\n" + "\n".join(test_notes) + "\n")

    zero_exes = [x for x in exes if x[0] != "por_passive_logn"]
    r_zero = run_bench(
        zero_exes, mode="zero", n=250, rounds=6, threads=1, precision="int",
        first=9002000, allow_node_diff=True,
    )
    print("\n=== INT16 zero (1500g, 1t) ===\n" + format_bench_rows(r_zero), flush=True)
    report.append("## INT16 zero (1500g, 1t)\n" + format_bench_rows(r_zero) + "\n")

    leaf_group = [("base", base_exe), ("por_passive_logn", bin_dir / f"por_passive_logn{EXT}"), ("por_sleep_leaf", bin_dir / f"por_sleep_leaf{EXT}")]
    r_samp = run_bench(
        leaf_group, mode="64samp", n=8, rounds=4, threads=1, precision="int",
        first=9002000, allow_node_diff=True,
    )
    print("\n=== INT16 64samp (32g, 1t) ===\n" + format_bench_rows(r_samp), flush=True)
    report.append("## INT16 64samp (32g, 1t)\n" + format_bench_rows(r_samp) + "\n")

    r_10ms = run_bench(
        leaf_group, mode="10ms", n=4, rounds=4, threads=1, precision="int",
        first=9002000, allow_node_diff=True,
    )
    print("\n=== INT16 10ms (16g, 1t) ===\n" + format_bench_rows(r_10ms), flush=True)
    report.append("## INT16 10ms (16g, 1t)\n" + format_bench_rows(r_10ms) + "\n")

    # Strict bit-exact FOX_AUDIT=1 on 1500g INT16 zero + 500g FP32 zero + 8g 64samp!
    zero_aexes = [x for x in aexes if x[0] != "por_passive_logn"]
    a_int = run_bench(
        zero_aexes, mode="zero", n=250, rounds=6, threads=1, precision="int",
        audit=True, first=9000000, allow_node_diff=True,
    )
    print("\n=== Audit INT16 zero (1500g) ===\n" + format_bench_rows(a_int), flush=True)
    report.append("## Audit INT16 zero (1500g)\n" + format_bench_rows(a_int) + "\n")

    a_fp = run_bench(
        zero_aexes, mode="zero", n=250, rounds=2, threads=1, precision="fp",
        audit=True, first=9000000, allow_node_diff=True,
    )
    print("\n=== Audit FP32 zero (500g) ===\n" + format_bench_rows(a_fp), flush=True)
    report.append("## Audit FP32 zero (500g)\n" + format_bench_rows(a_fp) + "\n")

    a_leaf = run_bench(
        [("base", base_audit), ("por_passive_logn", bin_dir / f"por_passive_logn_audit{EXT}"), ("por_sleep_leaf", bin_dir / f"por_sleep_leaf_audit{EXT}")],
        mode="64samp", n=4, rounds=2, threads=1, precision="int",
        audit=True, first=9000000, allow_node_diff=True,
    )
    print("\n=== Audit INT16 64samp (8g) ===\n" + format_bench_rows(a_leaf), flush=True)
    report.append("## Audit INT16 64samp (8g)\n" + format_bench_rows(a_leaf) + "\n")

    out = LAB / "ab_por.txt"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
