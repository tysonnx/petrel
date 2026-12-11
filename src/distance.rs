//! distance kernels.
//!
//! everything inside the indexes is a distance where smaller is better:
//! squared l2 for `L2`, negative dot product for `InnerProduct` and `Cosine`
//! (cosine vectors are normalized on the way in, so it becomes a dot product).
//! scores handed back to callers flip the sign again for the similarity metrics.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Metric {
    L2 = 0,
    InnerProduct = 1,
    Cosine = 2,
}

impl Metric {
    pub fn from_u8(v: u8) -> Option<Metric> {
        match v {
            0 => Some(Metric::L2),
            1 => Some(Metric::InnerProduct),
            2 => Some(Metric::Cosine),
            _ => None,
        }
    }

    /// internal distance -> what the caller sees.
    #[inline]
    pub fn to_score(self, dist: f32) -> f32 {
        match self {
            Metric::L2 => dist,
            _ => -dist,
        }
    }

    /// the score reported for an empty result slot.
    pub fn empty_score(self) -> f32 {
        match self {
            Metric::L2 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        }
    }
}

type Kernel = fn(&[f32], &[f32]) -> f32;

#[derive(Clone, Copy)]
struct Kernels {
    l2: Kernel,
    dot: Kernel,
    simd: &'static str,
}

fn kernels() -> &'static Kernels {
    static K: OnceLock<Kernels> = OnceLock::new();
    K.get_or_init(|| {
        // any value except empty or "0" turns it on.
        let forced = std::env::var("PETREL_FORCE_SCALAR").is_ok_and(|v| !v.is_empty() && v != "0");
        if forced {
            return Kernels { l2: l2_scalar, dot: dot_scalar, simd: "scalar" };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Kernels { l2: avx2::l2, dot: avx2::dot, simd: "avx2+fma" };
            }
        }
        Kernels { l2: l2_scalar, dot: dot_scalar, simd: "scalar" }
    })
}

/// which kernel set got picked at startup.
pub fn simd_level() -> &'static str {
    kernels().simd
}

#[inline]
pub fn l2sq(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    (kernels().l2)(a, b)
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    (kernels().dot)(a, b)
}

/// metric-aware distance with the kernel pointers resolved once.
#[derive(Clone, Copy)]
pub struct Space {
    pub metric: Metric,
    l2: Kernel,
    dot: Kernel,
}

impl Space {
    pub fn new(metric: Metric) -> Space {
        let k = kernels();
        Space { metric, l2: k.l2, dot: k.dot }
    }

    #[inline(always)]
    pub fn dist(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            Metric::L2 => (self.l2)(a, b),
            _ => -(self.dot)(a, b),
        }
    }
}

/// scales `v` to unit length in place. zero vectors stay zero.
pub fn normalize(v: &mut [f32]) {
    let n = dot(v, v).sqrt();
    if n > 0.0 {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// normalizes every `d`-sized row of `x`.
pub fn normalize_rows(x: &mut [f32], d: usize) {
    for row in x.chunks_exact_mut(d) {
        normalize(row);
    }
}

// four independent accumulators so llvm can keep the pipes busy even
// without explicit simd.
pub fn l2_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..4 {
            let t = x[i] - y[i];
            s[i] += t * t;
        }
    }
    let mut tail = 0f32;
    for (x, y) in ra.iter().zip(rb) {
        let t = x - y;
        tail += t * t;
    }
    (s[0] + s[1]) + (s[2] + s[3]) + tail
}

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 4];
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..4 {
            s[i] += x[i] * y[i];
        }
    }
    let mut tail = 0f32;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    (s[0] + s[1]) + (s[2] + s[3]) + tail
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    pub fn l2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        // only installed after runtime detection in `kernels()`.
        unsafe { l2_impl(a.as_ptr(), b.as_ptr(), n) }
    }

    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        unsafe { dot_impl(a.as_ptr(), b.as_ptr(), n) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, sh);
        let sh = _mm_movehl_ps(sh, s);
        _mm_cvtss_f32(_mm_add_ss(s, sh))
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn l2_impl(a: *const f32, b: *const f32, n: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)));
            let d2 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)));
            let d3 = _mm256_sub_ps(_mm256_loadu_ps(a.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)));
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            i += 32;
        }
        while i + 8 <= n {
            let d = _mm256_sub_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)));
            acc0 = _mm256_fmadd_ps(d, d, acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut s = hsum(acc);
        while i < n {
            let t = *a.add(i) - *b.add(i);
            s += t * t;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_impl(a: *const f32, b: *const f32, n: usize) -> f32 {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)), acc3);
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut s = hsum(acc);
        while i < n {
            s += *a.add(i) * *b.add(i);
            i += 1;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn naive_l2(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum()
    }

    fn naive_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
    }

    #[test]
    fn kernels_match_naive_for_every_length() {
        let mut rng = Rng::new(7);
        // covers the 32-wide loop, the 8-wide loop and the scalar tail.
        for n in 0..300 {
            let a: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
            let tol = 1e-4 * (n as f64 + 1.0);
            for (got, want) in [
                (l2sq(&a, &b) as f64, naive_l2(&a, &b)),
                (dot(&a, &b) as f64, naive_dot(&a, &b)),
                (l2_scalar(&a, &b) as f64, naive_l2(&a, &b)),
                (dot_scalar(&a, &b) as f64, naive_dot(&a, &b)),
            ] {
                assert!((got - want).abs() <= tol, "n={n} got={got} want={want}");
            }
        }
    }

    #[test]
    fn unaligned_slices_are_fine() {
        let mut rng = Rng::new(3);
        let buf: Vec<f32> = (0..200).map(|_| rng.normal()).collect();
        for off in 0..8 {
            let a = &buf[off..off + 100];
            let b = &buf[100..200];
            assert!((l2sq(a, b) as f64 - naive_l2(a, b)).abs() < 1e-2);
        }
    }

    #[test]
    fn normalize_gives_unit_length_and_leaves_zero_alone() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut z = vec![0.0; 5];
        normalize(&mut z);
        assert!(z.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn space_orders_by_metric() {
        let q = [1.0, 0.0];
        let near = [0.9, 0.1];
        let far = [-1.0, 0.0];
        for m in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let s = Space::new(m);
            assert!(s.dist(&q, &near) < s.dist(&q, &far), "{m:?}");
        }
    }
}
