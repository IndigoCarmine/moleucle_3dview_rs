//! CPU mirror of the stipple lattice in `composite.wgsl`: spherical Fibonacci
//! points and the O(1) nearest-point lookup of Keinert et al. 2015
//! ("Spherical Fibonacci Mapping"). Kept line-for-line equivalent to the
//! shader (including its `u32` golden-ratio trick and `f32` arithmetic) so
//! the tests here vouch for the GPU code.

use std::f32::consts::PI;

const TAU: f32 = 2.0 * PI;
#[allow(clippy::approx_constant)] // must match the shader literally
const PHI: f32 = 1.618_034;
/// `round(2^32 / PHI)`: `i * GOLDEN_U` wraps to `fract(i * PHI) * 2^32`.
const GOLDEN_U: u32 = 2_654_435_769;

fn frac_phi(i: u32) -> f32 {
    i.wrapping_mul(GOLDEN_U) as f32 * 2.328_306_4e-10
}

/// Point `i` of the `n`-point spherical Fibonacci lattice.
pub(crate) fn sf_point(i: u32, n: f32) -> [f32; 3] {
    let phi = TAU * frac_phi(i);
    let z = 1.0 - (2.0 * i as f32 + 1.0) / n;
    let r = (1.0 - z * z).max(0.0).sqrt();
    [phi.cos() * r, phi.sin() * r, z]
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Index of the lattice point nearest the unit vector `p`.
pub(crate) fn sf_nearest(p: [f32; 3], n: f32) -> u32 {
    let m = 1.0 - 1.0 / n;
    let phi = p[1].atan2(p[0]).min(PI);
    let cos_t = p[2];
    let k = ((n * PI * 5.0f32.sqrt() * (1.0 - cos_t * cos_t)).ln() / (PHI * PHI).ln())
        .floor()
        .max(2.0);
    let fk = PHI.powf(k) / 5.0f32.sqrt();
    let f0 = fk.round();
    let f1 = (fk * PHI).round();
    let ka = [2.0 * f0 / n, 2.0 * f1 / n];
    let kb = [
        TAU * (frac_phi(f0 as u32 + 1) - (PHI - 1.0)),
        TAU * (frac_phi(f1 as u32 + 1) - (PHI - 1.0)),
    ];
    let det = ka[1] * kb[0] - ka[0] * kb[1];
    let q = [phi, cos_t - m];
    let c = [
        ((ka[1] * q[0] + kb[1] * q[1]) / det).floor(),
        ((-ka[0] * q[0] - kb[0] * q[1]) / det).floor(),
    ];
    let mut best = 0;
    let mut best_d = f32::INFINITY;
    for s in 0..4u32 {
        let uv = [(s & 1) as f32, (s >> 1) as f32];
        let fi = (f0 * (uv[0] + c[0]) + f1 * (uv[1] + c[1])).round();
        if fi < 0.0 || fi > n - 1.0 {
            continue;
        }
        let i = fi as u32;
        let d = dist(sf_point(i, n), p);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force(p: [f32; 3], n: u32) -> (u32, f32) {
        (0..n)
            .map(|i| (i, dist(sf_point(i, n as f32), p)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
    }

    /// Deterministic directions spread over the sphere.
    fn directions(count: u32) -> impl Iterator<Item = [f32; 3]> {
        (0..count).map(move |i| {
            let mut h = i.wrapping_mul(0x9e37_79b9) ^ 0x1234_5678;
            let mut next = || {
                h ^= h << 13;
                h ^= h >> 17;
                h ^= h << 5;
                (h >> 8) as f32 / 16_777_216.0
            };
            let z = next() * 2.0 - 1.0;
            let a = next() * TAU;
            let r = (1.0 - z * z).sqrt();
            [a.cos() * r, a.sin() * r, z]
        })
    }

    #[test]
    fn nearest_lookup_agrees_with_brute_force() {
        for n in [12u32, 50, 181, 724, 2896, 11585] {
            let mut exact = 0;
            let mut total = 0;
            let spacing = (4.0 * PI / n as f32).sqrt();
            for p in directions(400) {
                let (want, want_d) = brute_force(p, n);
                let got = sf_nearest(p, n as f32);
                let got_d = dist(sf_point(got, n as f32), p);
                total += 1;
                if got == want {
                    exact += 1;
                }
                // When it misses, it still returns a point about as close.
                assert!(
                    got_d <= want_d + 0.35 * spacing,
                    "n={n}: {got_d} vs {want_d} (spacing {spacing})"
                );
            }
            assert!(
                exact as f32 >= 0.97 * total as f32,
                "n={n}: only {exact}/{total} exact"
            );
        }
    }

    #[test]
    fn points_are_unit_vectors_and_cover_both_poles() {
        let n = 500.0;
        let first = sf_point(0, n);
        let last = sf_point(499, n);
        assert!(first[2] > 0.99 && last[2] < -0.99);
        for i in [0u32, 7, 250, 499] {
            let p = sf_point(i, n);
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
        }
    }

    /// The stipple's tone model on the lattice alone: with thresholds spread
    /// uniformly over a band, the fraction of dots switched on follows the
    /// darkness.
    #[test]
    fn dot_count_grows_with_darkness() {
        let n = 2000u32;
        let lit = |d: f32| {
            (0..n)
                .filter(|&i| {
                    let mut h = i.wrapping_mul(0x7feb_352d);
                    h ^= h >> 15;
                    h = h.wrapping_mul(0x846c_a68b);
                    h ^= h >> 16;
                    let tau = 0.5 + 0.47 * ((h >> 8) as f32 / 16_777_216.0);
                    d > tau
                })
                .count()
        };
        let counts: Vec<usize> = [0.4, 0.6, 0.75, 0.9, 1.0].iter().map(|&d| lit(d)).collect();
        assert_eq!(counts[0], 0);
        assert!(counts.windows(2).all(|w| w[0] < w[1]), "{counts:?}");
    }
}
