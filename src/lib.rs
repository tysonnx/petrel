//! petrel: approximate nearest neighbor search with no dependencies.
//!
//! three index types behind one [`Index`] enum:
//! - [`Flat`]: exact scan, blocked for cache reuse. ground truth.
//! - [`Hnsw`]: graph index, parallel build, best recall per query.
//! - [`IvfPq`]: inverted file + product quantization, ~30x smaller, optional
//!   exact rerank.
//!
//! the c abi in [`ffi`] (header in `include/petrel.h`) is what the python
//! package talks to.

pub mod distance;
mod error;
pub mod ffi;
pub mod flat;
pub mod hnsw;
mod io;
pub mod ivfpq;
pub mod kmeans;
pub mod par;
pub mod pq;
pub mod rng;
pub mod topk;

pub use distance::Metric;
pub use error::{Error, Result};
pub use flat::Flat;
pub use hnsw::Hnsw;
pub use ivfpq::IvfPq;

use error::bail_arg;
use std::path::Path;
use topk::Neighbor;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

const KIND_FLAT: u8 = 1;
const KIND_HNSW: u8 = 2;
const KIND_IVFPQ: u8 = 3;

/// per-query knobs. each index only reads the field it cares about.
#[derive(Clone, Copy, Debug)]
pub struct SearchParams {
    /// hnsw: size of the dynamic candidate list. higher = better recall, slower.
    pub ef: usize,
    /// ivf-pq: how many cells to scan.
    pub nprobe: usize,
    /// ivf-pq: re-score the top `k * rerank` candidates exactly. 0 = off.
    /// needs `keep_vectors`.
    pub rerank: usize,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams { ef: 64, nprobe: 16, rerank: 0 }
    }
}

pub enum Index {
    Flat(Flat),
    Hnsw(Hnsw),
    IvfPq(IvfPq),
}

pub(crate) fn read_metric(r: &mut io::Reader) -> Result<Metric> {
    let v = r.u8()?;
    Metric::from_u8(v).ok_or_else(|| Error::Format(format!("unknown metric {v}")))
}

enum Scratch {
    None,
    Hnsw(hnsw::Scratch),
    Ivf(ivfpq::Scratch),
}

impl Index {
    pub fn dim(&self) -> usize {
        match self {
            Index::Flat(i) => i.d,
            Index::Hnsw(i) => i.d,
            Index::IvfPq(i) => i.d,
        }
    }

    pub fn metric(&self) -> Metric {
        match self {
            Index::Flat(i) => i.metric,
            Index::Hnsw(i) => i.metric,
            Index::IvfPq(i) => i.metric,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Index::Flat(i) => i.len(),
            Index::Hnsw(i) => i.len(),
            Index::IvfPq(i) => i.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Index::Flat(_) => "flat",
            Index::Hnsw(_) => "hnsw",
            Index::IvfPq(_) => "ivfpq",
        }
    }

    pub fn is_trained(&self) -> bool {
        match self {
            Index::IvfPq(i) => i.is_trained(),
            _ => true,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            Index::Flat(i) => i.memory_bytes(),
            Index::Hnsw(i) => i.memory_bytes(),
            Index::IvfPq(i) => i.memory_bytes(),
        }
    }

    /// only ivf-pq needs training; the others accept and ignore it.
    pub fn train(&mut self, x: &[f32]) -> Result<()> {
        self.check_rows(x)?;
        match self {
            Index::IvfPq(i) => i.train(x),
            _ => Ok(()),
        }
    }

    /// appends rows. ids are assigned in insertion order starting at 0.
    pub fn add(&mut self, x: &[f32]) -> Result<()> {
        self.check_rows(x)?;
        match self {
            Index::Flat(i) => {
                if i.len() + x.len() / i.d > u32::MAX as usize {
                    bail_arg!("flat holds at most {} vectors", u32::MAX);
                }
                i.add(x);
                Ok(())
            }
            Index::Hnsw(i) => i.add(x),
            Index::IvfPq(i) => i.add(x),
        }
    }

    fn check_rows(&self, x: &[f32]) -> Result<()> {
        if !x.len().is_multiple_of(self.dim()) {
            bail_arg!("data length {} is not a multiple of dim {}", x.len(), self.dim());
        }
        if x.iter().any(|v| !v.is_finite()) {
            bail_arg!("data contains nan or inf");
        }
        Ok(())
    }

    /// searches `q` (row-major, `nq * dim`) and writes `nq * k` scores and ids.
    /// rows with fewer than `k` hits are padded with id -1 and the worst
    /// possible score. scores are squared l2 for `L2`, similarity otherwise.
    pub fn search(
        &self,
        q: &[f32],
        k: usize,
        p: &SearchParams,
        dist_out: &mut [f32],
        ids_out: &mut [i64],
    ) -> Result<()> {
        let d = self.dim();
        if !q.len().is_multiple_of(d) {
            bail_arg!("query length {} is not a multiple of dim {d}", q.len());
        }
        let nq = q.len() / d;
        if dist_out.len() != nq * k || ids_out.len() != nq * k {
            bail_arg!("output buffers must hold nq * k = {} entries", nq * k);
        }
        if !self.is_trained() {
            return Err(Error::NotTrained);
        }
        if nq == 0 || k == 0 {
            return Ok(());
        }
        let metric = self.metric();
        let qc = match self {
            Index::Flat(_) => 32, // flat reuses each data block across the whole group
            _ => 8,
        };
        let jobs = q.chunks(qc * d).zip(dist_out.chunks_mut(qc * k)).zip(ids_out.chunks_mut(qc * k));
        let init = || {
            let s = match self {
                Index::Flat(_) => Scratch::None,
                Index::Hnsw(_) => Scratch::Hnsw(hnsw::Scratch::new()),
                Index::IvfPq(_) => Scratch::Ivf(ivfpq::Scratch::new()),
            };
            (s, Vec::<f32>::new())
        };
        par::for_each(jobs, init, |(scratch, qbuf), ((qs, dout), iout)| {
            qbuf.clear();
            qbuf.extend_from_slice(qs);
            if metric == Metric::Cosine {
                distance::normalize_rows(qbuf, d);
            }
            let results: Vec<Vec<Neighbor>> = match (self, scratch) {
                (Index::Flat(f), _) => f.search_block(qbuf, k),
                (Index::Hnsw(h), Scratch::Hnsw(s)) => {
                    qbuf.chunks_exact(d).map(|qv| h.search_one(qv, k, p.ef, s)).collect()
                }
                (Index::IvfPq(ix), Scratch::Ivf(s)) => qbuf
                    .chunks_exact(d)
                    .map(|qv| ix.search_one(qv, k, p.nprobe, p.rerank, s).unwrap_or_default())
                    .collect(),
                _ => unreachable!("scratch is built to match the index"),
            };
            for (row, res) in results.iter().enumerate() {
                let dr = &mut dout[row * k..(row + 1) * k];
                let ir = &mut iout[row * k..(row + 1) * k];
                for j in 0..k {
                    match res.get(j) {
                        Some(n) => {
                            dr[j] = metric.to_score(n.dist);
                            ir[j] = n.id as i64;
                        }
                        None => {
                            dr[j] = metric.empty_score();
                            ir[j] = -1;
                        }
                    }
                }
            }
        });
        Ok(())
    }

    /// allocating convenience wrapper around [`Index::search`].
    pub fn search_vec(&self, q: &[f32], k: usize, p: &SearchParams) -> Result<(Vec<f32>, Vec<i64>)> {
        let nq = q.len() / self.dim().max(1);
        let mut d = vec![0f32; nq * k];
        let mut i = vec![0i64; nq * k];
        self.search(q, k, p, &mut d, &mut i)?;
        Ok((d, i))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let kind = match self {
            Index::Flat(_) => KIND_FLAT,
            Index::Hnsw(_) => KIND_HNSW,
            Index::IvfPq(_) => KIND_IVFPQ,
        };
        let mut w = io::Writer::new(kind);
        match self {
            Index::Flat(i) => i.write(&mut w),
            Index::Hnsw(i) => i.write(&mut w),
            Index::IvfPq(i) => i.write(&mut w),
        }
        w.finish()
    }

    pub fn from_bytes(data: &[u8]) -> Result<Index> {
        let (mut r, kind) = io::Reader::open(data)?;
        let ix = match kind {
            KIND_FLAT => Index::Flat(Flat::read(&mut r)?),
            KIND_HNSW => Index::Hnsw(Hnsw::read(&mut r)?),
            KIND_IVFPQ => Index::IvfPq(IvfPq::read(&mut r)?),
            k => return Err(Error::Format(format!("unknown index kind {k}"))),
        };
        r.expect_end()?;
        Ok(ix)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        io::write_file(path.as_ref(), &self.to_bytes())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Index> {
        Index::from_bytes(&std::fs::read(path)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rng::Rng;

    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n * d).map(|_| r.normal()).collect()
    }

    fn all_kinds(d: usize, metric: Metric) -> Vec<Index> {
        vec![
            Index::Flat(Flat::new(d, metric)),
            Index::Hnsw(Hnsw::new(d, metric, 12, 64, 1).unwrap()),
            Index::IvfPq(IvfPq::new(d, metric, 8, 4, true, 1).unwrap()),
        ]
    }

    #[test]
    fn save_load_gives_identical_results() {
        let d = 16;
        let x = data(1200, d, 1);
        let q = data(20, d, 2);
        let p = SearchParams { ef: 50, nprobe: 4, rerank: 4 };
        for metric in [Metric::L2, Metric::Cosine] {
            for mut ix in all_kinds(d, metric) {
                ix.train(&x).unwrap();
                ix.add(&x).unwrap();
                let before = ix.search_vec(&q, 7, &p).unwrap();
                let back = Index::from_bytes(&ix.to_bytes()).unwrap();
                assert_eq!(back.len(), ix.len());
                assert_eq!(back.search_vec(&q, 7, &p).unwrap(), before, "{} {metric:?}", ix.kind());
            }
        }
    }

    #[test]
    fn loaded_hnsw_keeps_accepting_adds() {
        let d = 8;
        let mut ix = Index::Hnsw(Hnsw::new(d, Metric::L2, 8, 40, 3).unwrap());
        ix.add(&data(500, d, 1)).unwrap();
        let mut back = Index::from_bytes(&ix.to_bytes()).unwrap();
        let more = data(500, d, 2);
        back.add(&more).unwrap();
        // the new rows must be findable by their own vectors.
        let (_, ids) = back.search_vec(&more[..d * 10], 1, &SearchParams::default()).unwrap();
        let hits = ids.iter().enumerate().filter(|(i, &id)| id == 500 + *i as i64).count();
        assert!(hits >= 9, "{ids:?}");
    }

    #[test]
    fn flat_matches_brute_force_and_pads_short_results() {
        let d = 5;
        let x = data(7, d, 3);
        let mut ix = Index::Flat(Flat::new(d, Metric::L2));
        ix.add(&x).unwrap();
        let (dist, ids) = ix.search_vec(&x[..d], 10, &SearchParams::default()).unwrap();
        assert_eq!(ids[0], 0);
        assert_eq!(dist[0], 0.0);
        assert!(dist[..7].windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(&ids[7..], &[-1, -1, -1]);
        assert!(dist[7..].iter().all(|v| v.is_infinite()));
    }

    #[test]
    fn similarity_scores_come_back_positive_and_descending() {
        let d = 4;
        let mut ix = Index::Flat(Flat::new(d, Metric::Cosine));
        ix.add(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]).unwrap();
        let (s, i) = ix.search_vec(&[2.0, 0.0, 0.0, 0.0], 3, &SearchParams::default()).unwrap();
        assert_eq!(i, vec![0, 2, 1]);
        assert!((s[0] - 1.0).abs() < 1e-6 && (s[1] - 0.70710677).abs() < 1e-5 && s[2].abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_input() {
        let mut ix = Index::Flat(Flat::new(4, Metric::L2));
        assert!(ix.add(&[1.0; 5]).is_err());
        assert!(ix.add(&[f32::NAN, 0.0, 0.0, 0.0]).is_err());
        let mut d = vec![0f32; 3];
        let mut i = vec![0i64; 3];
        assert!(ix.search(&[0.0; 4], 2, &SearchParams::default(), &mut d, &mut i).is_err());
        assert!(Index::from_bytes(b"nope").is_err());
        let ivf = Index::IvfPq(IvfPq::new(4, Metric::L2, 2, 2, false, 0).unwrap());
        assert!(matches!(ivf.search_vec(&[0.0; 4], 1, &SearchParams::default()), Err(Error::NotTrained)));
    }

    #[test]
    fn zero_k_and_zero_queries_are_noops() {
        let mut ix = Index::Flat(Flat::new(3, Metric::L2));
        ix.add(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(ix.search_vec(&[0.0; 3], 0, &SearchParams::default()).unwrap().0.len(), 0);
        assert_eq!(ix.search_vec(&[], 5, &SearchParams::default()).unwrap().0.len(), 0);
    }
}
