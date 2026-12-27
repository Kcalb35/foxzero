use foxzero::{
    rng::FastRng,
    solo::{State, Throw},
};

/// Align validation dice by round, phase, throw index and color.
pub fn roll(s: &State, seed: u64, index: u64) -> Throw {
    let key = ((s.round as u64 * 2 + s.passive as u64) << 12) + index;
    let mut rng = FastRng::seed_from_u64(seed ^ key.wrapping_mul(0x9e3779b97f4a7c15));
    let mut faces = [0; 6];
    for (d, f) in faces.iter_mut().enumerate() {
        let v = 1 + rng.next_u32_bounded(6) as u8;
        if s.pool & (1 << d) != 0 {
            *f = v;
        }
    }
    let proximity = s.passive.then(|| {
        let mut a = [0, 1, 2, 3, 4, 5];
        rng.shuffle_6(&mut a);
        a
    });
    Throw { faces, proximity }
}
