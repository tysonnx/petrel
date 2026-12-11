//! ivf-pq: a coarse k-means quantizer splits the space into `nlist` cells, each
//! vector is stored in its cell as a pq code of its residual (vector minus the
//! cell centroid). search probes the `nprobe` nearest cells and scores codes
//! with table lookups. with `keep_vectors`, the raw vectors are kept too and the
//! top `k * rerank` pq candidates are re-scored exactly, which recovers most of
//! the recall pq throws away, at the cost of the memory pq was saving.
//!
//! scoring residual codes:
//!   ip:  <q, c + r> = <q, c> + sum_j <q_j, r_j>
//!        the table only depends on the query, so it's built once.
//!   l2:  ||q - c - r||^2 = ||q - c||^2 + sum_j (||r_j||^2 + 2<c_j, r_j>) - 2 sum_j <q_j, r_j>
//!        the middle term only depends on the cell, so it's precomputed at
//!        train time (nlist * m * 256 floats, 16 mb at 1024 x 16). a probe then
//!        costs m * 256 adds instead of m * 256 * dsub multiply-adds.

use crate::bitset::Bitset;
use crate::distance::{dot, l2sq, normalize_rows, Metric, Space};
use crate::error::{bail_arg, Error, Result};
use crate::io::{Reader, Writer};
use crate::kmeans;
use crate::par;
use crate::pq::{adc, ProductQuantizer, KSUB};
use crate::topk::{Neighbor, TopK};
use std::borrow::Cow;

pub struct IvfPq {
    pub d: usize,
    pub metric: Metric,
    space: Space,
    pub nlist: usize,
    pub m: usize,
    seed: u64,
    coarse: Vec<f32>,
    pq: Option<ProductQuantizer>,
    /// l2 only: `nlist * m * 256` terms `||r||^2 + 2<c_j, r>` per cell, subspace
    /// and code. derived from the codebooks, so it's rebuilt on load, not saved.
    precomp: Vec<f32>,
    list_ids: Vec<Vec<u32>>,
    list_codes: Vec<Vec<u8>>,
    vectors: Option<Vec<f32>>,
    ntotal: usize,
}

pub(crate) struct Scratch {
    table: Vec<f32>,
    qtab: Vec<f32>,
    coarse: Vec<(f32, u32)>,
}

impl Scratch {
    pub(crate) fn new() -> Scratch {
        Scratch { table: Vec::new(), qtab: Vec::new(), coarse: Vec::new() }
    }
}

impl IvfPq {
    pub fn new(d: usize, metric: Metric, nlist: usize, m: usize, keep_vectors: bool, seed: u64) -> Result<IvfPq> {
        if d == 0 {
            bail_arg!("dim must be > 0");
        }
        if nlist == 0 {
            bail_arg!("nlist must be > 0");
        }
        if m == 0 || !d.is_multiple_of(m) {
            bail_arg!("dim {d} must be divisible by m={m}");
        }
        Ok(IvfPq {
            d,
            metric,
            space: Space::new(metric),
            nlist,
            m,
            seed,
            coarse: Vec::new(),
            precomp: Vec::new(),
            pq: None,
            list_ids: vec![Vec::new(); nlist],
            list_codes: vec![Vec::new(); nlist],
            vectors: keep_vectors.then(Vec::new),
            ntotal: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.ntotal
    }

    pub fn is_empty(&self) -> bool {
        self.ntotal == 0
    }

    pub fn is_trained(&self) -> bool {
        self.pq.is_some()
    }

    pub fn keeps_vectors(&self) -> bool {
        self.vectors.is_some()
    }

    fn prepared<'a>(&self, x: &'a [f32]) -> Cow<'a, [f32]> {
        if self.metric == Metric::Cosine {
            let mut v = x.to_vec();
            normalize_rows(&mut v, self.d);
            Cow::Owned(v)
        } else {
            Cow::Borrowed(x)
        }
    }

    fn residuals(&self, x: &[f32], labels: &[u32]) -> Vec<f32> {
        let d = self.d;
        let mut r = x.to_vec();
        const CHUNK: usize = 1024;
        par::for_each(
            r.chunks_mut(CHUNK * d).enumerate(),
            || (),
            |_, (ci, rows)| {
                for (j, row) in rows.chunks_exact_mut(d).enumerate() {
                    let c = labels[ci * CHUNK + j] as usize;
                    for (v, cv) in row.iter_mut().zip(&self.coarse[c * d..(c + 1) * d]) {
                        *v -= cv;
                    }
                }
            },
        );
        r
    }

    pub fn train(&mut self, x: &[f32]) -> Result<()> {
        if !x.len().is_multiple_of(self.d) {
            bail_arg!("data length {} is not a multiple of dim {}", x.len(), self.d);
        }
        let n = x.len() / self.d;
        let need = self.nlist.max(KSUB);
        if n < need {
            bail_arg!("need at least {need} training vectors (max of nlist and 256), got {n}");
        }
        let x = self.prepared(x);
        self.coarse = kmeans::train(&x, self.d, &kmeans::Params::new(self.nlist, self.seed))?;
        let (labels, _) = kmeans::assign(&x, &self.coarse, self.d);
        let resid = self.residuals(&x, &labels);
        self.pq = Some(ProductQuantizer::train(&resid, self.d, self.m, self.seed.wrapping_add(1))?);
        self.build_precomp();
        Ok(())
    }

    pub fn add(&mut self, x: &[f32]) -> Result<()> {
        if !x.len().is_multiple_of(self.d) {
            bail_arg!("data length {} is not a multiple of dim {}", x.len(), self.d);
        }
        let Some(pq) = self.pq.as_ref() else {
            return Err(Error::NotTrained);
        };
        let n = x.len() / self.d;
        if self.ntotal + n > u32::MAX as usize {
            bail_arg!("ivf-pq holds at most {} vectors", u32::MAX);
        }
        let x = self.prepared(x);
        let (labels, _) = kmeans::assign(&x, &self.coarse, self.d);
        let codes = pq.encode_batch(&self.residuals(&x, &labels));
        for (i, &l) in labels.iter().enumerate() {
            let l = l as usize;
            self.list_ids[l].push((self.ntotal + i) as u32);
            self.list_codes[l].extend_from_slice(&codes[i * self.m..(i + 1) * self.m]);
        }
        if let Some(v) = self.vectors.as_mut() {
            v.extend_from_slice(&x);
        }
        self.ntotal += n;
        Ok(())
    }

    /// `q` must already be normalized for cosine.
    pub(crate) fn search_one(
        &self,
        q: &[f32],
        k: usize,
        nprobe: usize,
        rerank: usize,
        allow: Option<&Bitset>,
        s: &mut Scratch,
    ) -> Result<Vec<Neighbor>> {
        let Some(pq) = self.pq.as_ref() else {
            return Err(Error::NotTrained);
        };
        if k == 0 || self.ntotal == 0 {
            return Ok(Vec::new());
        }
        let d = self.d;
        let nprobe = nprobe.clamp(1, self.nlist);
        let is_l2 = self.metric == Metric::L2;

        s.coarse.clear();
        for (c, cen) in self.coarse.chunks_exact(d).enumerate() {
            let cd = if is_l2 { l2sq(q, cen) } else { -dot(q, cen) };
            s.coarse.push((cd, c as u32));
        }
        let by_dist = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0);
        if nprobe < s.coarse.len() {
            s.coarse.select_nth_unstable_by(nprobe - 1, by_dist);
            s.coarse.truncate(nprobe);
        }
        s.coarse.sort_unstable_by(by_dist);

        let rerank = if self.vectors.is_some() { rerank } else { 0 };
        let kk = if rerank > 0 { k.saturating_mul(rerank) } else { k };
        let mut top = TopK::new(kk);
        let tsize = self.m * KSUB;
        s.table.resize(tsize, 0.0);
        s.qtab.resize(tsize, 0.0);
        // -<q_j, r> for every subspace and code. for ip that is the whole
        // table; for l2 it gets doubled and added to the cell's precomputed part.
        pq.neg_dot_table(q, &mut s.qtab);
        if !is_l2 {
            s.table.copy_from_slice(&s.qtab);
        } else {
            s.qtab.iter_mut().for_each(|v| *v *= 2.0);
        }
        for &(cd, c) in &s.coarse {
            let c = c as usize;
            // ||q - c - r||^2 = ||q - c||^2 + (||r||^2 + 2<c, r>) - 2<q, r>
            //   l2:  cd = ||q - c||^2, table = precomp[c] + qtab
            //   ip:  cd = -<q, c>,     table = -<q, r>
            if is_l2 {
                let pre = &self.precomp[c * tsize..(c + 1) * tsize];
                for ((t, p), qt) in s.table.iter_mut().zip(pre).zip(&s.qtab) {
                    *t = p + qt;
                }
            }
            let base = cd;
            let ids = &self.list_ids[c];
            for (code, &id) in self.list_codes[c].chunks_exact(self.m).zip(ids) {
                if allow.is_some_and(|a| !a.get(id as usize)) {
                    continue;
                }
                let dd = base + adc(&s.table, code);
                if dd < top.threshold() {
                    top.push(dd, id);
                }
            }
        }

        let cands = top.into_sorted();
        if rerank == 0 {
            return Ok(cands);
        }
        let vecs = self.vectors.as_ref().unwrap();
        let mut exact = TopK::new(k);
        for n in cands {
            let v = &vecs[n.id as usize * d..(n.id as usize + 1) * d];
            exact.push(self.space.dist(q, v), n.id);
        }
        Ok(exact.into_sorted())
    }

    fn build_precomp(&mut self) {
        self.precomp.clear();
        let Some(pq) = self.pq.as_ref() else { return };
        if self.metric != Metric::L2 {
            return;
        }
        let (d, m, dsub) = (self.d, self.m, pq.dsub);
        let tsize = m * KSUB;
        let mut pre = vec![0f32; self.nlist * tsize];
        let coarse = &self.coarse;
        par::for_each(
            pre.chunks_mut(tsize).enumerate(),
            || (),
            |_, (c, out)| {
                let cen = &coarse[c * d..(c + 1) * d];
                for j in 0..m {
                    let cj = &cen[j * dsub..(j + 1) * dsub];
                    let cents = &pq.centroids[j * KSUB * dsub..(j + 1) * KSUB * dsub];
                    for (k, r) in cents.chunks_exact(dsub).enumerate() {
                        out[j * KSUB + k] = dot(r, r) + 2.0 * dot(cj, r);
                    }
                }
            },
        );
        self.precomp = pre;
    }

    /// the raw vector, if `keep_vectors` is on.
    pub(crate) fn vec(&self, i: u32) -> Option<&[f32]> {
        self.vectors.as_ref().map(|v| &v[i as usize * self.d..][..self.d])
    }

    /// sizes of the inverted lists. a lopsided distribution means slow probes.
    pub fn list_sizes(&self) -> Vec<usize> {
        self.list_ids.iter().map(|l| l.len()).collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.coarse.len() * 4
            + self.pq.as_ref().map_or(0, |p| p.centroids.len() * 4)
            + self.precomp.len() * 4
            + self.list_ids.iter().map(|l| l.len() * 4).sum::<usize>()
            + self.list_codes.iter().map(|l| l.len()).sum::<usize>()
            + self.vectors.as_ref().map_or(0, |v| v.len() * 4)
    }

    pub fn write(&self, w: &mut Writer) {
        w.u32(self.d as u32);
        w.u8(self.metric as u8);
        w.u32(self.nlist as u32);
        w.u32(self.m as u32);
        w.u64(self.seed);
        w.u64(self.ntotal as u64);
        w.u8(self.vectors.is_some() as u8);
        w.u8(self.pq.is_some() as u8);
        if let Some(pq) = &self.pq {
            w.f32s(&self.coarse);
            pq.write(w);
            for (ids, codes) in self.list_ids.iter().zip(&self.list_codes) {
                w.u32s(ids);
                w.bytes(codes);
            }
        }
        if let Some(v) = &self.vectors {
            w.f32s(v);
        }
    }

    pub fn read(r: &mut Reader) -> Result<IvfPq> {
        let bad = |m: &str| Error::Format(format!("ivf-pq: {m}"));
        let d = r.u32()? as usize;
        let metric = crate::read_metric(r)?;
        let nlist = r.u32()? as usize;
        let m = r.u32()? as usize;
        let seed = r.u64()?;
        let ntotal = r.u64()? as usize;
        let keep = r.u8()? != 0;
        let trained = r.u8()? != 0;
        let mut ix = IvfPq::new(d, metric, nlist, m, keep, seed).map_err(|e| bad(&e.to_string()))?;
        if trained {
            ix.coarse = r.f32s()?;
            if ix.coarse.len() != nlist * d {
                return Err(bad("coarse centroid table has the wrong size"));
            }
            let pq = ProductQuantizer::read(r)?;
            if pq.d != d || pq.m != m {
                return Err(bad("pq shape does not match the index"));
            }
            ix.pq = Some(pq);
            ix.build_precomp();
            let mut seen = 0usize;
            for c in 0..nlist {
                let ids = r.u32s()?;
                let codes = r.bytes()?;
                if codes.len() != ids.len() * m || ids.iter().any(|&id| id as usize >= ntotal) {
                    return Err(bad("inverted list is inconsistent"));
                }
                seen += ids.len();
                ix.list_ids[c] = ids;
                ix.list_codes[c] = codes;
            }
            if seen != ntotal {
                return Err(bad("list sizes do not add up to the vector count"));
            }
        } else if ntotal != 0 {
            return Err(bad("untrained index cannot hold vectors"));
        }
        if keep {
            let v = r.f32s()?;
            if v.len() != ntotal * d {
                return Err(bad("stored vectors do not match the vector count"));
            }
            ix.vectors = Some(v);
        }
        ix.ntotal = ntotal;
        Ok(ix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat::Flat;
    use crate::rng::Rng;

    /// gaussian blobs, so the coarse quantizer has real structure to find.
    fn blobs(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        let centers: Vec<f32> = (0..32 * d).map(|_| r.normal() * 4.0).collect();
        let mut x = Vec::with_capacity(n * d);
        for _ in 0..n {
            let c = r.below(32);
            for j in 0..d {
                x.push(centers[c * d + j] + r.normal());
            }
        }
        x
    }

    fn recall(ix: &IvfPq, x: &[f32], q: &[f32], k: usize, nprobe: usize, rerank: usize) -> f64 {
        let d = ix.d;
        let mut f = Flat::new(d, ix.metric);
        f.add(x);
        let mut s = Scratch::new();
        let mut hit = 0;
        let nq = q.len() / d;
        for i in 0..nq {
            let mut qv = q[i * d..(i + 1) * d].to_vec();
            if ix.metric == Metric::Cosine {
                crate::distance::normalize(&mut qv);
            }
            let got: Vec<u32> =
                ix.search_one(&qv, k, nprobe, rerank, None, &mut s).unwrap().iter().map(|n| n.id).collect();
            hit += f.search_one(&qv, k).into_sorted().iter().filter(|n| got.contains(&n.id)).count();
        }
        hit as f64 / (nq * k) as f64
    }

    #[test]
    fn rerank_recovers_recall_on_every_metric() {
        let (n, d) = (6000, 32);
        // queries drawn from the same blobs as the data.
        let all = blobs(n + 60, d, 1);
        let (x, q) = all.split_at(n * d);
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let mut ix = IvfPq::new(d, metric, 32, 8, true, 3).unwrap();
            ix.train(x).unwrap();
            ix.add(x).unwrap();
            let raw = recall(&ix, x, q, 10, 32, 0);
            let rr = recall(&ix, x, q, 10, 32, 10);
            assert!(rr > 0.95, "{metric:?} rerank recall {rr}");
            assert!(rr >= raw, "{metric:?} rerank made it worse: {raw} -> {rr}");
        }
    }

    #[test]
    fn probing_everything_with_rerank_is_nearly_exact() {
        let (n, d) = (3000, 16);
        let all = blobs(n + 40, d, 4);
        let (x, q) = all.split_at(n * d);
        let mut ix = IvfPq::new(d, Metric::L2, 16, 4, true, 0).unwrap();
        ix.train(x).unwrap();
        ix.add(x).unwrap();
        assert_eq!(ix.list_sizes().iter().sum::<usize>(), n);
        assert!(recall(&ix, x, q, 5, 16, 50) > 0.99);
    }

    #[test]
    fn untrained_add_and_search_fail_cleanly() {
        let mut ix = IvfPq::new(8, Metric::L2, 4, 2, false, 0).unwrap();
        assert!(matches!(ix.add(&[0.0; 8]), Err(Error::NotTrained)));
        assert!(ix.search_one(&[0.0; 8], 1, 1, 0, None, &mut Scratch::new()).is_err());
        assert!(ix.train(&[0.0; 8 * 10]).is_err()); // too few points
        assert!(IvfPq::new(10, Metric::L2, 4, 3, false, 0).is_err());
    }
}
