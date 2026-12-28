use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[repr(align(128))]
struct Line(AtomicUsize);

static CURRENT: Line = Line(AtomicUsize::new(0));

thread_local! {
    static BASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PAUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CUR_LOCAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn publish(raw: usize) {
    if raw == 0 {
        CURRENT.0.store(0, Relaxed);
    } else if raw == 99 {
        CURRENT.0.store(99, Relaxed);
    } else {
        CURRENT.0.store(raw + BASE.with(|b| b.get()), Relaxed);
    }
}

#[inline(always)]
pub fn tag(k: usize) {
    if PAUSED.with(|p| p.get()) {
        return;
    }
    CUR_LOCAL.with(|c| c.set(k));
    publish(k);
}

#[inline(always)]
pub fn swap_tag(k: usize) -> usize {
    if PAUSED.with(|p| p.get()) {
        return 0;
    }
    let prev = CUR_LOCAL.with(|c| {
        let old = c.get();
        c.set(k);
        old
    });
    publish(k);
    prev
}

#[inline(always)]
pub fn restore_tag(prev: usize) {
    if PAUSED.with(|p| p.get()) {
        return;
    }
    CUR_LOCAL.with(|c| c.set(prev));
    publish(prev);
}

#[inline(always)]
pub fn pause(on: bool) {
    PAUSED.with(|p| p.set(on));
    if on {
        CURRENT.0.store(0, Relaxed);
    } else {
        let raw = CUR_LOCAL.with(|c| c.get());
        publish(raw);
    }
}

#[inline(always)]
pub fn leaf(on: bool) {
    BASE.with(|b| b.set(if on { 16 } else { 0 }));
    if !PAUSED.with(|p| p.get()) {
        let raw = CUR_LOCAL.with(|c| c.get());
        publish(raw);
    }
}

#[inline(always)]
pub fn span<T>(k: usize, f: impl FnOnce() -> T) -> T {
    let prev = swap_tag(k);
    let x = f();
    restore_tag(prev);
    x
}

pub fn start() -> std::thread::JoinHandle<[usize; 32]> {
    std::thread::spawn(|| {
        use std::time::Instant;
        let mut n = [0; 32];
        let mut r = 1234567u32;
        loop {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            let t = Instant::now();
            let gap = 6000 + (r % 14000) as u128;
            while t.elapsed().as_nanos() < gap {
                std::hint::spin_loop();
            }
            let k = CURRENT.0.load(Relaxed);
            if k == 99 {
                return n;
            }
            if k < 32 {
                n[k] += 1;
            }
        }
    })
}
