//! lloyd's k-means, used for the ivf coarse quantizer and the pq codebooks.
//!
//! init is k-means++. seeding costs n*k distance evals in total, the same as
//! one lloyd iteration, and it avoids the bad local minima you get from
//! picking two seeds inside the same cluster. training is capped at
//! `max_points_per_centroid * k` sampled points. empty clusters steal half of
//! the biggest cluster by splitting its centroid with a tiny perturbation.

use crate::distance::l2sq;
use crate::error::{bail_arg, Result};
use crate::par;
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Params {
    pub k: usize,
    pub iters: usize,
    pub seed: u64,
    pub max_points_per_centroid: usize,
}

impl Params {
    pub fn new(k: usize, seed: u64) -> Params {
        Params { k, iters: 20, seed, max_points_per_centroid: 256 }
    }
}

/// index of the nearest centroid for every row of `x`, plus its distance.
pub fn assign(x: &[f32], centroids: &[f32], d: usize) -> (Vec<u32>, Vec<f32>) {
    let n = x.len() / d;
    let mut labels = vec![0u32; n];
    let mut dists = vec![0f32; n];
    const CHUNK: usize = 256;
    par::for_each(
        labels.chunks_mut(CHUNK).zip(dists.chunks_mut(CHUNK)).enumerate(),
        || (),
        |_, (ci, (lab, dis))| {
            for j in 0..lab.len() {
                let row = &x[(ci * CHUNK + j) * d..][..d];
                let (best, bd) = nearest(row, centroids, d);
                lab[j] = best as u32;
                dis[j] = bd;
            }
        },
    );
    (labels, dists)
}

#[inline]
pub fn nearest(v: &[f32], centroids: &[f32], d: usize) -> (usize, f32) {
    let mut best = 0;
    let mut bd = f32::INFINITY;
    for (c, cen) in centroids.chunks_exact(d).enumerate() {
        let dd = l2sq(v, cen);
        if dd < bd {
            bd = dd;
            best = c;
        }
    }
    (best, bd)
}

pub fn train(x: &[f32], d: usize, p: &Params) -> Result<Vec<f32>> {
    if d == 0 || !x.len().is_multiple_of(d) {
        bail_arg!("training data length {} is not a multiple of dim {d}", x.len());
    }
    let n = x.len() / d;
    let k = p.k;
    if k == 0 {
        bail_arg!("k must be > 0");
    }
    if n < k {
        bail_arg!("need at least {k} training vectors for {k} clusters, got {n}");
    }
    let mut rng = Rng::new(p.seed);

    let cap = k.saturating_mul(p.max_points_per_centroid.max(1));
    let sample: Vec<f32>;
    let x = if n > cap {
        let idx = rng.sample_indices(n, cap);
        let mut s = Vec::with_capacity(cap * d);
        for i in idx {
            s.extend_from_slice(&x[i * d..(i + 1) * d]);
        }
        sample = s;
        &sample[..]
    } else {
        x
    };

    let mut cent = kmeans_pp(x, d, k, &mut rng);

    let mut sums = vec![0f64; k * d];
    let mut counts = vec![0usize; k];
    let mut prev_obj = f64::INFINITY;
    for _ in 0..p.iters {
        let (labels, dists) = assign(x, &cent, d);
        let obj: f64 = dists.iter().map(|&v| v as f64).sum();

        sums.iter_mut().for_each(|s| *s = 0.0);
        counts.iter_mut().for_each(|c| *c = 0);
        for (i, &l) in labels.iter().enumerate() {
            let l = l as usize;
            counts[l] += 1;
            let s = &mut sums[l * d..(l + 1) * d];
            for (acc, &v) in s.iter_mut().zip(&x[i * d..(i + 1) * d]) {
                *acc += v as f64;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                for j in 0..d {
                    cent[c * d + j] = (sums[c * d + j] * inv) as f32;
                }
            }
        }
        split_empty(&mut cent, &mut counts, d, &mut rng);

        // lloyd never increases the objective; once it stops moving we're done.
        if prev_obj.is_finite() && (prev_obj - obj).abs() <= 1e-7 * prev_obj.abs() {
            break;
        }
        prev_obj = obj;
    }
    Ok(cent)
}

fn kmeans_pp(x: &[f32], d: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let n = x.len() / d;
    let mut cent = Vec::with_capacity(k * d);
    let first = rng.below(n);
    cent.extend_from_slice(&x[first * d..(first + 1) * d]);
    let mut mind = vec![f32::INFINITY; n];
    const CHUNK: usize = 1024;
    for c in 1..k {
        let last = &cent[(c - 1) * d..c * d];
        par::for_each(
            mind.chunks_mut(CHUNK).enumerate(),
            || (),
            |_, (ci, m)| {
                for (j, v) in m.iter_mut().enumerate() {
                    let dd = l2sq(&x[(ci * CHUNK + j) * d..][..d], last);
                    if dd < *v {
                        *v = dd;
                    }
                }
            },
        );
        let total: f64 = mind.iter().map(|&v| v as f64).sum();
        let pick = if total > 0.0 {
            // sample proportional to squared distance from the nearest seed.
            let mut r = rng.next_f64() * total;
            let mut pick = n - 1;
            for (i, &v) in mind.iter().enumerate() {
                r -= v as f64;
                if r < 0.0 {
                    pick = i;
                    break;
                }
            }
            pick
        } else {
            // every point sits on a seed already (duplicates); any choice is fine.
            rng.below(n)
        };
        cent.extend_from_slice(&x[pick * d..(pick + 1) * d]);
    }
    cent
}

fn split_empty(cent: &mut [f32], counts: &mut [usize], d: usize, rng: &mut Rng) {
    const EPS: f32 = 1.0 / 1024.0;
    let k = counts.len();
    for c in 0..k {
        if counts[c] != 0 {
            continue;
        }
        let big = (0..k).max_by_key(|&j| counts[j]).unwrap();
        if counts[big] < 2 {
            return;
        }
        for j in 0..d {
            let v = cent[big * d + j];
            let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            cent[c * d + j] = v * (1.0 + sign * EPS);
            cent[big * d + j] = v * (1.0 - sign * EPS);
        }
        counts[c] = counts[big] / 2;
        counts[big] -= counts[c];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_well_separated_blobs() {
        let mut rng = Rng::new(11);
        let d = 8;
        let centers: Vec<Vec<f32>> = (0..4).map(|c| vec![c as f32 * 100.0; d]).collect();
        let mut x = Vec::new();
        for i in 0..2000 {
            for v in &centers[i % 4] {
                x.push(v + rng.normal());
            }
        }
        let cent = train(&x, d, &Params::new(4, 5)).unwrap();
        // every true center should have a learned centroid close to it.
        for c in &centers {
            let (_, dd) = nearest(c, &cent, d);
            assert!(dd < 1.0, "center {c:?} has no centroid nearby, d={dd}");
        }
    }

    #[test]
    fn rejects_too_few_points() {
        let x = vec![0f32; 3 * 4];
        assert!(train(&x, 4, &Params::new(10, 0)).is_err());
    }

    #[test]
    fn handles_duplicate_points_without_nan() {
        let x = vec![1f32; 64 * 4];
        let cent = train(&x, 4, &Params::new(8, 0)).unwrap();
        assert!(cent.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn assign_matches_serial_nearest() {
        let mut rng = Rng::new(3);
        let d = 5;
        let x: Vec<f32> = (0..1000 * d).map(|_| rng.normal()).collect();
        let c: Vec<f32> = (0..7 * d).map(|_| rng.normal()).collect();
        let (lab, dist) = assign(&x, &c, d);
        for i in 0..1000 {
            let (b, bd) = nearest(&x[i * d..(i + 1) * d], &c, d);
            assert_eq!(lab[i] as usize, b);
            assert_eq!(dist[i], bd);
        }
    }
}
