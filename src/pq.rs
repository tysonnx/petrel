//! product quantization: split a d-dim vector into `m` sub-vectors and replace
//! each with the id of its nearest of 256 learned centroids. a 128-dim f32
//! vector (512 bytes) becomes 16 bytes at m=16.
//!
//! search uses asymmetric distance: the query stays exact, a `m x 256` table of
//! query-to-centroid distances is built once, and every code is scored with
//! `m` table lookups.

use crate::distance::{dot, l2sq};
use crate::error::{bail_arg, Result};
use crate::io::{Reader, Writer};
use crate::kmeans;
use crate::par;

pub const KSUB: usize = 256;

#[derive(Clone, Debug)]
pub struct ProductQuantizer {
    pub d: usize,
    pub m: usize,
    pub dsub: usize,
    /// `m * KSUB * dsub`, subspace-major.
    pub centroids: Vec<f32>,
}

impl ProductQuantizer {
    pub fn train(x: &[f32], d: usize, m: usize, seed: u64) -> Result<ProductQuantizer> {
        if m == 0 || !d.is_multiple_of(m) {
            bail_arg!("pq: dim {d} must be divisible by m={m}");
        }
        let n = x.len() / d;
        if n < KSUB {
            bail_arg!("pq: need at least {KSUB} training vectors, got {n}");
        }
        let dsub = d / m;
        let mut centroids = Vec::with_capacity(m * KSUB * dsub);
        let mut sub = vec![0f32; n * dsub];
        for j in 0..m {
            for i in 0..n {
                sub[i * dsub..(i + 1) * dsub].copy_from_slice(&x[i * d + j * dsub..][..dsub]);
            }
            let mut p = kmeans::Params::new(KSUB, seed.wrapping_add(j as u64));
            p.iters = 25;
            centroids.extend(kmeans::train(&sub, dsub, &p)?);
        }
        Ok(ProductQuantizer { d, m, dsub, centroids })
    }

    #[inline]
    fn sub_centroids(&self, j: usize) -> &[f32] {
        &self.centroids[j * KSUB * self.dsub..(j + 1) * KSUB * self.dsub]
    }

    pub fn encode(&self, x: &[f32], code: &mut [u8]) {
        for (j, c) in code.iter_mut().enumerate().take(self.m) {
            let v = &x[j * self.dsub..(j + 1) * self.dsub];
            *c = kmeans::nearest(v, self.sub_centroids(j), self.dsub).0 as u8;
        }
    }

    /// encodes `n` rows into `n * m` bytes, in parallel.
    pub fn encode_batch(&self, x: &[f32]) -> Vec<u8> {
        let n = x.len() / self.d;
        let mut codes = vec![0u8; n * self.m];
        const CHUNK: usize = 512;
        par::for_each(
            codes.chunks_mut(CHUNK * self.m).enumerate(),
            || (),
            |_, (ci, out)| {
                for (r, code) in out.chunks_exact_mut(self.m).enumerate() {
                    let row = ci * CHUNK + r;
                    self.encode(&x[row * self.d..(row + 1) * self.d], code);
                }
            },
        );
        codes
    }

    pub fn decode(&self, code: &[u8], out: &mut [f32]) {
        for j in 0..self.m {
            let c = code[j] as usize;
            out[j * self.dsub..(j + 1) * self.dsub]
                .copy_from_slice(&self.sub_centroids(j)[c * self.dsub..(c + 1) * self.dsub]);
        }
    }

    /// `table[j * 256 + c] = ||q_j - centroid_{j,c}||^2`
    pub fn l2_table(&self, q: &[f32], table: &mut [f32]) {
        for j in 0..self.m {
            let qs = &q[j * self.dsub..(j + 1) * self.dsub];
            let cs = self.sub_centroids(j);
            for c in 0..KSUB {
                table[j * KSUB + c] = l2sq(qs, &cs[c * self.dsub..(c + 1) * self.dsub]);
            }
        }
    }

    /// `table[j * 256 + c] = -<q_j, centroid_{j,c}>`, negated so smaller is better.
    pub fn neg_dot_table(&self, q: &[f32], table: &mut [f32]) {
        for j in 0..self.m {
            let qs = &q[j * self.dsub..(j + 1) * self.dsub];
            let cs = self.sub_centroids(j);
            for c in 0..KSUB {
                table[j * KSUB + c] = -dot(qs, &cs[c * self.dsub..(c + 1) * self.dsub]);
            }
        }
    }

    pub fn write(&self, w: &mut Writer) {
        w.u32(self.d as u32);
        w.u32(self.m as u32);
        w.f32s(&self.centroids);
    }

    pub fn read(r: &mut Reader) -> Result<ProductQuantizer> {
        let d = r.u32()? as usize;
        let m = r.u32()? as usize;
        let centroids = r.f32s()?;
        if m == 0 || !d.is_multiple_of(m) || centroids.len() != m * KSUB * (d / m) {
            return Err(crate::Error::Format("pq header does not match codebook size".into()));
        }
        Ok(ProductQuantizer { d, m, dsub: d / m, centroids })
    }
}

/// sum of `m` table lookups. unrolled by 4; the loads are independent so the
/// cpu overlaps them.
#[inline(always)]
pub fn adc(table: &[f32], code: &[u8]) -> f32 {
    let m = code.len();
    let mut s = [0f32; 4];
    let mut j = 0;
    while j + 4 <= m {
        s[0] += table[j * KSUB + code[j] as usize];
        s[1] += table[(j + 1) * KSUB + code[j + 1] as usize];
        s[2] += table[(j + 2) * KSUB + code[j + 2] as usize];
        s[3] += table[(j + 3) * KSUB + code[j + 3] as usize];
        j += 4;
    }
    while j < m {
        s[0] += table[j * KSUB + code[j] as usize];
        j += 1;
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n * d).map(|_| r.normal()).collect()
    }

    #[test]
    fn adc_equals_distance_to_decoded_vector() {
        let (n, d, m) = (2000, 32, 8);
        let x = data(n, d, 1);
        let pq = ProductQuantizer::train(&x, d, m, 0).unwrap();
        let codes = pq.encode_batch(&x);
        let q = data(1, d, 2);
        let mut t = vec![0f32; m * KSUB];
        pq.l2_table(&q, &mut t);
        let mut dec = vec![0f32; d];
        for i in 0..50 {
            let code = &codes[i * m..(i + 1) * m];
            pq.decode(code, &mut dec);
            let want = l2sq(&q, &dec);
            assert!((adc(&t, code) - want).abs() < 1e-3 * want.max(1.0));
        }
        pq.neg_dot_table(&q, &mut t);
        pq.decode(&codes[..m], &mut dec);
        assert!((adc(&t, &codes[..m]) + dot(&q, &dec)).abs() < 1e-3);
    }

    #[test]
    fn reconstruction_error_is_well_below_signal() {
        let (n, d, m) = (4000, 16, 8);
        let x = data(n, d, 3);
        let pq = ProductQuantizer::train(&x, d, m, 0).unwrap();
        let codes = pq.encode_batch(&x);
        let mut dec = vec![0f32; d];
        let (mut err, mut sig) = (0f64, 0f64);
        for i in 0..n {
            pq.decode(&codes[i * m..(i + 1) * m], &mut dec);
            let row = &x[i * d..(i + 1) * d];
            err += l2sq(row, &dec) as f64;
            sig += dot(row, row) as f64;
        }
        // 2-dim subspaces with 256 centroids each: should keep >90% of the energy.
        assert!(err / sig < 0.1, "relative error {}", err / sig);
    }

    #[test]
    fn rejects_bad_m() {
        assert!(ProductQuantizer::train(&data(300, 10, 0), 10, 3, 0).is_err());
    }
}
