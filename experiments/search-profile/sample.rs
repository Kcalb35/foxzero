use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
#[repr(align(128))]
struct Line(AtomicUsize);
static CURRENT: Line = Line(AtomicUsize::new(0));
#[inline(always)]
pub fn tag(k: usize) {
    CURRENT.0.store(k + BASE.with(|b| b.get()), Relaxed)
}
thread_local! {static BASE:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}
pub fn leaf(on: bool) {
    BASE.with(|b| b.set(if on { 16 } else { 0 }));
}
#[inline(always)]
pub fn span<T>(k: usize, f: impl FnOnce() -> T) -> T {
    tag(k);
    let x = f();
    tag(1);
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
            n[k] += 1;
        }
    })
}
