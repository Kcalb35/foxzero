from __future__ import annotations

import csv
import json
import shutil
import subprocess as sp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENGINE, EXT, LAB, MODEL, build_variant, copy_engine

HERE = Path(__file__).resolve().parent

NAMES = {
    1: "recursion/other",
    2: "apply_legal_action_fast",
    3: "cache.get",
    4: "cache.insert (normal)",
    5: "action_list",
    6: "root Vec alloc/push",
    7: "terminal afterstate",
    8: "a0::encode",
    9: "NNUE L1 delta",
    10: "NNUE L2+L3",
    11: "estimates cross-roll cache",
    12: "leaf.reset",
    13: "outer one_roll",
    14: "cache.insert (grow/rehash)",
    15: "boundary_scores (all)",
}


def replace_one(path: Path, old: str, new: str) -> None:
    s = path.read_text(encoding="utf-8")
    assert s.count(old) == 1, f"{path.name}: expected 1 match for:\n{old}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")


def prepare_profile_src(dst: Path) -> None:
    copy_engine(dst, ENGINE)
    shutil.copyfile(HERE / "sample.rs", dst / "src/sample.rs")

    # Instrument search.rs
    search_p = dst / "src/search.rs"
    s = search_p.read_text(encoding="utf-8")
    s = '#[path = "sample.rs"]\npub mod sample;\nuse sample::{span, tag};\n' + s
    search_p.write_text(s, encoding="utf-8")

    replace_one(
        search_p,
        """        let key = s.estimate_key();
        let mut h = rustc_hash::FxHasher::default();
        key.hash(&mut h);
        let index = (h.finish() as usize) & (self.estimates.len() - 1);
        if let Some((k, v)) = self.estimates[index]
            && k == key
        {
            self.estimate_hits += 1;
            return Ok(v);
        }
        let v = self
            .model
            .cached_score(&crate::a0::encode(s)?, &mut self.accumulator);
        self.estimates[index] = Some((key, v));
        Ok(v)""",
        """        let prev_e = sample::swap_tag(11);
        let key = s.estimate_key();
        let mut h = rustc_hash::FxHasher::default();
        key.hash(&mut h);
        let index = (h.finish() as usize) & (self.estimates.len() - 1);
        if let Some((k, v)) = self.estimates[index]
            && k == key
        {
            self.estimate_hits += 1;
            sample::restore_tag(prev_e);
            return Ok(v);
        }
        sample::restore_tag(prev_e);
        let x = span(8, || crate::a0::encode(s))?;
        let v = self.model.cached_score(&x, &mut self.accumulator);
        span(11, || {
            self.estimates[index] = Some((key, v));
        });
        Ok(v)""",
    )
    replace_one(
        search_p,
        """        if self.estimates.is_empty() {
            return Ok(self
                .model
                .cached_score(&crate::a0::encode(s)?, &mut self.accumulator));
        }""",
        """        if self.estimates.is_empty() {
            let x = span(8, || crate::a0::encode(s))?;
            return Ok(self.model.cached_score(&x, &mut self.accumulator));
        }""",
    )
    replace_one(
        search_p,
        "s.apply_legal_action_fast(a);",
        "span(2, || s.apply_legal_action_fast(a));",
    )
    replace_one(
        search_p,
        """            if self.boundary_scores.capacity() == 0 {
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
            };""",
        """            let prev_b = sample::swap_tag(15);
            if self.boundary_scores.capacity() == 0 {
                self.boundary_scores.reserve(512);
            }
            let entry = self.boundary_scores.entry(s.estimate_key());
            return match entry {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.stats.hits += 1;
                    let v = *e.get();
                    sample::restore_tag(prev_b);
                    Ok(v)
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    self.stats.evaluations += 1;
                    sample::restore_tag(prev_b);
                    let x = span(8, || crate::a0::encode(&s))?;
                    let v = self.model.cached_score(&x, &mut self.accumulator);
                    span(15, || {
                        e.insert(v);
                    });
                    Ok(v)
                }
            };""",
    )
    replace_one(
        search_p,
        "if self.policy == Policy::ZeroRoll\n            && let Some(&v) = self.cache.get(&s)",
        "if self.policy == Policy::ZeroRoll\n            && let Some(&v) = span(3, || self.cache.get(&s))",
    )
    replace_one(
        search_p,
        "self.model.afterstate(&s)?",
        "span(7, || self.model.afterstate(&s))?",
    )
    replace_one(
        search_p,
        """        } else {
            let list = s.action_list();""",
        """        } else {
            let list = span(5, || s.action_list());""",
    )
    replace_one(
        search_p,
        "self.cache.insert(s, v);",
        """let tag_id = if self.cache.len() == self.cache.capacity() { 14 } else { 4 };
            span(tag_id, || self.cache.insert(s, v));""",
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
        """        let mut candidates = span(6, || Vec::with_capacity(list.len()));
        let mut best = 0;
        let mut high = f32::NEG_INFINITY;
        for &a in list.as_slice() {
            let v = self.value(*s, a, 1)?;
            if v > high {
                best = candidates.len();
                high = v;
            }
            span(6, || candidates.push((a, v)));
        }""",
    )
    replace_one(
        search_p,
        """        let list = s.action_list();
        if list.is_empty() {
            return Err("expected a decision state");
        }
        let mut high = f32::NEG_INFINITY;""",
        """        let list = span(5, || s.action_list());
        if list.is_empty() {
            return Err("expected a decision state");
        }
        let mut high = f32::NEG_INFINITY;""",
    )
    # Also instrument decide's action_list
    replace_one(
        search_p,
        """        self.stats = Stats::default();
        let list = s.action_list();""",
        """        self.stats = Stats::default();
        let list = span(5, || s.action_list());""",
    )

    # Instrument nnue.rs (L1 delta = 9, L2+L3 = 10)
    nnue_p = dst / "src/nnue.rs"
    replace_one(
        nnue_p,
        """        unsafe {
            for base in (0..160).step_by(32) {""",
        """        unsafe {
            let _prev_n = crate::search::sample::swap_tag(9);
            for base in (0..160).step_by(32) {""",
    )
    replace_one(
        nnue_p,
        """            c.x = *x;
            let mut b = self.b;""",
        """            c.x = *x;
            crate::search::sample::tag(10);
            let mut b = self.b;""",
    )
    replace_one(
        nnue_p,
        "            y as f32 * (100. / OUTPUT as f32)",
        """            crate::search::sample::restore_tag(_prev_n);
            y as f32 * (100. / OUTPUT as f32)""",
    )

    # Instrument one_roll.rs
    one_p = dst / "src/one_roll.rs"
    replace_one(
        one_p,
        "let mut decision = self.decide(s)?;",
        "let mut decision = self.decide(s)?;\n        tag(13);",
    )
    replace_one(
        one_p,
        """                    self.leaf.reset();
                    let result = self.leaf.best_value(&child);""",
        """                    sample::leaf(true);
                    span(12, || self.leaf.reset());
                    let result = self.leaf.best_value(&child);
                    sample::leaf(false);
                    tag(13);""",
    )

    # Instrument expectimax.rs
    ex_p = dst / "examples/expectimax.rs"
    s = ex_p.read_text(encoding="utf-8")
    s = "use foxzero::search::sample::{self, start as sampler, tag};\n" + s
    ex_p.write_text(s, encoding="utf-8")
    replace_one(
        ex_p,
        "let next = AtomicUsize::new(0);",
        "assert_eq!(workers, 1);\n    let handle = sampler();\n    let next = AtomicUsize::new(0);",
    )
    replace_one(
        ex_p,
        'eprintln!("{mode} {}s", start.elapsed().as_secs_f64());',
        'tag(99);\n    eprintln!("{:?}", handle.join().unwrap());\n    eprintln!("{mode} {}s", start.elapsed().as_secs_f64());',
    )
    replace_one(
        ex_p,
        "let now = Instant::now();",
        "let now = Instant::now();\n        tag(1);",
    )
    replace_one(
        ex_p,
        "            times.push(now.elapsed().as_nanos());\n            if let Budget::Time(t) = b {",
        "            tag(0);\n            times.push(now.elapsed().as_nanos());\n            if let Budget::Time(t) = b {",
    )
    replace_one(
        ex_p,
        "changed += usize::from(a.decision.best != tree.decide(&s).unwrap().best);",
        "sample::pause(true);\n            changed += usize::from(a.decision.best != tree.decide(&s).unwrap().best);\n            sample::pause(false);",
    )
    replace_one(
        ex_p,
        "            let d = tree.decide(&s).unwrap();\n            times.push(now.elapsed().as_nanos());",
        "            let d = tree.decide(&s).unwrap();\n            tag(0);\n            times.push(now.elapsed().as_nanos());",
    )


def summarize(mode: str, total_base_ns: int, total_sample_ns: int, total_dec: int, counts: list[int]) -> str:
    denom = sum(counts[1:])
    overhead = (total_sample_ns / total_base_ns - 1.0) * 100.0
    unit = "us" if mode == "zero" else "ms"
    base_per_dec = (total_base_ns / total_dec) / (1e3 if mode == "zero" else 1e6)
    sample_per_dec = (total_sample_ns / total_dec) / (1e3 if mode == "zero" else 1e6)
    lines = [
        f"## Mode: {mode} (INT16, V74, 1 thread, seeds 9006000..)",
        f"decisions={total_dec} base={base_per_dec:.4f} {unit}/dec sample={sample_per_dec:.4f} {unit}/dec overhead={overhead:+.2f}% valid_samples={denom} excluded_tag0={counts[0]}",
        "",
        f"{'scope':>5} {'id':>2} {'label':30} {'samples':>9} {'pct':>7} {f'est_{unit}':>10}",
        "-" * 68,
    ]
    for scope, offset in (("root", 0), ("leaf", 16)):
        scope_sum = 0
        for tid in range(1, 16):
            c = counts[offset + tid]
            if c == 0:
                continue
            scope_sum += c
            pct = 100.0 * c / denom
            est = base_per_dec * c / denom
            lines.append(
                f"{scope:>5} {tid:>2} {NAMES[tid]:30} {c:>9} {pct:>6.2f}% {est:>10.4f}"
            )
        if scope_sum > 0:
            lines.append(
                f"{scope:>5}    {'SUBTOTAL':30} {scope_sum:>9} {100.0 * scope_sum / denom:>6.2f}% {base_per_dec * scope_sum / denom:>10.4f}"
            )
    # Useful rollups
    def grp(ids: list[int]) -> tuple[int, float, float]:
        c = sum(counts[i] for i in ids)
        return c, 100.0 * c / denom, base_per_dec * c / denom

    lines.append("")
    lines.append("Rollups:")
    for label, ids in [
        ("NNUE total (L1+L2+L3, root+leaf)", [9, 10, 25, 26]),
        ("NNUE L1 delta (root+leaf)", [9, 25]),
        ("NNUE L2+L3 (root+leaf)", [10, 26]),
        ("encode (root+leaf)", [8, 24]),
        ("TT cache get+ins+grow (root+leaf)", [3, 4, 14, 19, 20, 30]),
        ("boundary_scores (root+leaf)", [15, 31]),
        ("estimates cross-roll (root+leaf)", [11, 27]),
        ("leaf.reset", [12, 28]),
        ("action_list (root+leaf)", [5, 21]),
        ("apply_legal_action_fast (root+leaf)", [2, 18]),
        ("outer one_roll", [13]),
    ]:
        c, pct, est = grp(ids)
        if c > 0:
            lines.append(f"  {label:38} {c:>9} {pct:>6.2f}%  {est:.4f} {unit}/dec")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    prof_src = LAB / "profile_src"
    prepare_profile_src(prof_src)
    base_exe = LAB / "bin" / f"base{EXT}"
    sample_exe = LAB / "bin" / f"sample{EXT}"
    print("Building sampling profiler binary...", flush=True)
    build_variant(prof_src, sample_exe, example="expectimax", audit=False)

    report_parts = ["# Phase 1 Re-Profiling of Current Optimized Engine (INT16, V74)\n"]
    for mode, n, batches in (("zero", 500, 3), ("50000nodes", 4, 3)):
        total_base_ns = 0
        total_sample_ns = 0
        total_dec = 0
        counts = [0] * 32
        for i in range(batches):
            order = ("base", "sample") if i % 2 == 0 else ("sample", "base")
            rows: dict[str, list[dict[str, str]]] = {}
            batch_counts = None
            start = 9006000 + n * i
            for v in order:
                exe = base_exe if v == "base" else sample_exe
                r = sp.run(
                    [
                        str(exe),
                        str(MODEL),
                        str(start),
                        str(n),
                        "1",
                        mode,
                        str(81006000 + n * i),
                        "--int16",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rows[v] = sorted(csv.DictReader(r.stdout.splitlines()), key=lambda x: int(x["seed"]))
                if v == "sample":
                    batch_counts = json.loads(r.stderr.splitlines()[0])
            assert len(rows["base"]) == len(rows["sample"]) == n
            for a, b in zip(rows["base"], rows["sample"]):
                for k in a:
                    if k not in ("ns", "max_ns"):
                        assert a[k] == b[k], f"{mode} batch {i} mismatch on {k}: {a[k]} != {b[k]}"
            b_ns = sum(int(x["ns"]) for x in rows["base"])
            s_ns = sum(int(x["ns"]) for x in rows["sample"])
            dec = sum(int(x["decisions"]) for x in rows["base"])
            total_base_ns += b_ns
            total_sample_ns += s_ns
            total_dec += dec
            for idx in range(32):
                counts[idx] += batch_counts[idx]
            print(
                f"{mode} batch {i}: dec={dec} base_ns={b_ns} sample_ns={s_ns} "
                f"overhead={(s_ns / b_ns - 1) * 100:+.2f}% valid={sum(batch_counts[1:])}",
                flush=True,
            )
        part = summarize(mode, total_base_ns, total_sample_ns, total_dec, counts)
        print(part, flush=True)
        report_parts.append(part)

    out_path = LAB / "profile_report.txt"
    out_path.write_text("\n".join(report_parts), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
