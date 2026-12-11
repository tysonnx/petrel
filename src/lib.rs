//! petrel: approximate nearest neighbor search with no dependencies.
//!
//! three index types behind one [`Index`]:
//! - [`Flat`]: exact scan, blocked for cache reuse. ground truth.
//! - [`Hnsw`]: graph index, parallel build, best recall per query.
//! - [`IvfPq`]: inverted file + product quantization, ~14x smaller, optional
//!   exact rerank.
//!
//! [`Index`] adds what an application needs on top of the raw structures:
//! your own `i64` ids, deletes, and filtered search. the c abi in [`ffi`]
//! (header in `include/petrel.h`) is what the python package talks to.

pub mod bitset;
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

use bitset::Bitset;
use distance::Space;
use error::bail_arg;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use topk::{Neighbor, TopK};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

const KIND_FLAT: u8 = 1;
const KIND_HNSW: u8 = 2;
const KIND_IVFPQ: u8 = 3;

/// when a filtered search should scan the allowed vectors exactly instead of
/// walking the index.
///
/// the exact scan costs one distance per allowed vector. graph search through
/// a filter keeping a fraction f of n vectors has to wade through ~1/f
/// rejected nodes per accepted one, so its cost grows like 1/f. the two meet
/// where allowed is proportional to sqrt(n). measured on sift (hnsw m=16,
/// ef=64) the crossover sits at ~10k allowed for n=100k and ~30k for n=1m,
/// i.e. allowed ~= 32 * sqrt(n). below it the exact path is up to ~950x
/// faster (1k allowed out of 1m), and it's exact.
fn prefer_exact(allowed: usize, n: usize) -> bool {
    (allowed as f64) <= 32.0 * (n as f64).sqrt()
}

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

pub enum Inner {
    Flat(Flat),
    Hnsw(Hnsw),
    IvfPq(IvfPq),
}

/// how external ids map to internal slots. the common case (ids 0, 1, 2, ...
/// in insertion order) needs no table at all, so it costs nothing; the map
/// only appears once someone passes ids that break that pattern.
enum Ids {
    Identity,
    Custom {
        /// internal slot -> external id.
        labels: Vec<i64>,
        /// external id -> internal slot, live entries only.
        lookup: HashMap<i64, u32>,
        next: i64,
    },
}

pub struct Index {
    inner: Inner,
    ids: Ids,
    /// `None` until the first delete. deleted slots stay in the structure
    /// (an hnsw graph needs them to stay connected) but never come back.
    live: Option<Bitset>,
    deleted: usize,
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

impl Inner {
    fn len(&self) -> usize {
        match self {
            Inner::Flat(i) => i.len(),
            Inner::Hnsw(i) => i.len(),
            Inner::IvfPq(i) => i.len(),
        }
    }

    /// stored vector for exact scoring, if this index keeps one.
    fn vec(&self, i: u32) -> Option<&[f32]> {
        match self {
            Inner::Flat(f) => Some(f.vec(i)),
            Inner::Hnsw(h) => Some(h.vec(i)),
            Inner::IvfPq(ix) => ix.vec(i),
        }
    }

    fn has_vectors(&self) -> bool {
        match self {
            Inner::IvfPq(ix) => ix.keeps_vectors(),
            _ => true,
        }
    }
}

impl Index {
    /// wraps an index; whatever it already holds gets ids 0..n.
    pub fn new(inner: Inner) -> Index {
        Index { inner, ids: Ids::Identity, live: None, deleted: 0 }
    }

    pub fn flat(d: usize, metric: Metric) -> Result<Index> {
        if d == 0 {
            bail_arg!("dim must be > 0");
        }
        Ok(Index::new(Inner::Flat(Flat::new(d, metric))))
    }

    pub fn hnsw(d: usize, metric: Metric, m: usize, ef_construction: usize, seed: u64) -> Result<Index> {
        Ok(Index::new(Inner::Hnsw(Hnsw::new(d, metric, m, ef_construction, seed)?)))
    }

    pub fn ivfpq(d: usize, metric: Metric, nlist: usize, m: usize, keep_vectors: bool, seed: u64) -> Result<Index> {
        Ok(Index::new(Inner::IvfPq(IvfPq::new(d, metric, nlist, m, keep_vectors, seed)?)))
    }

    pub fn inner(&self) -> &Inner {
        &self.inner
    }

    pub fn dim(&self) -> usize {
        match &self.inner {
            Inner::Flat(i) => i.d,
            Inner::Hnsw(i) => i.d,
            Inner::IvfPq(i) => i.d,
        }
    }

    pub fn metric(&self) -> Metric {
        match &self.inner {
            Inner::Flat(i) => i.metric,
            Inner::Hnsw(i) => i.metric,
            Inner::IvfPq(i) => i.metric,
        }
    }

    /// live vectors (added minus removed).
    pub fn len(&self) -> usize {
        self.inner.len() - self.deleted
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// slots in the underlying structure, deleted ones included.
    pub fn slots(&self) -> usize {
        self.inner.len()
    }

    pub fn kind(&self) -> &'static str {
        match &self.inner {
            Inner::Flat(_) => "flat",
            Inner::Hnsw(_) => "hnsw",
            Inner::IvfPq(_) => "ivfpq",
        }
    }

    pub fn is_trained(&self) -> bool {
        match &self.inner {
            Inner::IvfPq(i) => i.is_trained(),
            _ => true,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let inner = match &self.inner {
            Inner::Flat(i) => i.memory_bytes(),
            Inner::Hnsw(i) => i.memory_bytes(),
            Inner::IvfPq(i) => i.memory_bytes(),
        };
        let ids = match &self.ids {
            Ids::Identity => 0,
            // hashbrown stores key + value + 1 control byte per bucket.
            Ids::Custom { labels, lookup, .. } => labels.len() * 8 + lookup.capacity() * (8 + 4 + 1),
        };
        inner + ids + self.live.as_ref().map_or(0, |b| b.words().len() * 8)
    }

    fn is_live(&self, slot: usize) -> bool {
        self.live.as_ref().is_none_or(|b| b.get(slot))
    }

    fn slot_of(&self, id: i64) -> Option<u32> {
        match &self.ids {
            Ids::Identity => {
                let s = usize::try_from(id).ok().filter(|&s| s < self.inner.len() && self.is_live(s))?;
                Some(s as u32)
            }
            Ids::Custom { lookup, .. } => lookup.get(&id).copied(),
        }
    }

    #[inline]
    fn label_of(&self, slot: u32) -> i64 {
        match &self.ids {
            Ids::Identity => slot as i64,
            Ids::Custom { labels, .. } => labels[slot as usize],
        }
    }

    pub fn contains(&self, id: i64) -> bool {
        self.slot_of(id).is_some()
    }

    /// the id the next `add` without ids will start from: one past the
    /// largest id ever used.
    pub fn next_id(&self) -> i64 {
        match &self.ids {
            Ids::Identity => self.inner.len() as i64,
            Ids::Custom { next, .. } => *next,
        }
    }

    /// switches to an explicit id table covering slots `0..n`.
    fn make_custom(&mut self, n: usize) {
        if let Ids::Identity = self.ids {
            let labels: Vec<i64> = (0..n as i64).collect();
            let lookup = (0..n).filter(|&s| self.is_live(s)).map(|s| (s as i64, s as u32)).collect();
            self.ids = Ids::Custom { labels, lookup, next: n as i64 };
        }
    }

    /// only ivf-pq needs training; the others accept and ignore it.
    pub fn train(&mut self, x: &[f32]) -> Result<()> {
        self.check_rows(x)?;
        match &mut self.inner {
            Inner::IvfPq(i) => i.train(x),
            _ => Ok(()),
        }
    }

    /// appends rows with ids continuing from [`Index::next_id`].
    pub fn add(&mut self, x: &[f32]) -> Result<()> {
        self.add_with_ids(x, None)
    }

    /// appends rows. with `ids`, each row gets that id; ids must be >= 0 and
    /// not already live. re-adding an id after removing it is fine, which is
    /// how you update a vector. nothing changes if any check fails.
    pub fn add_with_ids(&mut self, x: &[f32], ids: Option<&[i64]>) -> Result<()> {
        self.check_rows(x)?;
        let rows = x.len() / self.dim();
        let n0 = self.inner.len();
        if n0 + rows > u32::MAX as usize {
            bail_arg!("an index holds at most {} vectors", u32::MAX);
        }
        let mut sequential = true;
        if let Some(ids) = ids {
            if ids.len() != rows {
                bail_arg!("got {} ids for {rows} vectors", ids.len());
            }
            if let Some(bad) = ids.iter().find(|&&id| id < 0) {
                bail_arg!("ids must be >= 0, got {bad}");
            }
            let mut seen = HashSet::with_capacity(ids.len());
            for &id in ids {
                if !seen.insert(id) {
                    bail_arg!("id {id} appears twice in this batch");
                }
                if self.contains(id) {
                    bail_arg!("id {id} is already in the index; remove it first to replace it");
                }
            }
            let start = self.next_id();
            sequential = ids.iter().enumerate().all(|(i, &id)| id == start + i as i64);
        }

        match &mut self.inner {
            Inner::Flat(i) => i.add(x),
            Inner::Hnsw(i) => i.add(x)?,
            Inner::IvfPq(i) => i.add(x)?,
        }

        if ids.is_some() && !sequential {
            // the rows were just added, so cover only the ones from before.
            self.make_custom(n0);
        }
        if let Ids::Custom { labels, lookup, next } = &mut self.ids {
            let start = *next;
            for i in 0..rows {
                let id = ids.map_or(start + i as i64, |v| v[i]);
                labels.push(id);
                lookup.insert(id, (n0 + i) as u32);
                *next = (*next).max(id + 1);
            }
        }
        if let Some(live) = &mut self.live {
            live.resize(n0 + rows, true);
        }
        Ok(())
    }

    /// removes vectors by id and returns how many were actually present.
    pub fn remove(&mut self, ids: &[i64]) -> usize {
        let slots: Vec<u32> =
            ids.iter().filter_map(|&id| self.slot_of(id)).collect::<HashSet<_>>().into_iter().collect();
        if slots.is_empty() {
            return 0;
        }
        let n = self.inner.len();
        let live = self.live.get_or_insert_with(|| Bitset::full(n));
        for &s in &slots {
            live.clear(s as usize);
        }
        if let Ids::Custom { labels, lookup, .. } = &mut self.ids {
            for &s in &slots {
                lookup.remove(&labels[s as usize]);
            }
        }
        self.deleted += slots.len();
        slots.len()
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
        self.search_filtered(q, k, p, None, dist_out, ids_out)
    }

    /// like [`Index::search`], but only ids in `filter` can be returned.
    /// unknown or removed ids in the filter are ignored.
    ///
    /// a filter that keeps few vectors switches to an exact scan of just
    /// those, so a very selective filter gets exact results instead of a
    /// starved graph search.
    pub fn search_filtered(
        &self,
        q: &[f32],
        k: usize,
        p: &SearchParams,
        filter: Option<&[i64]>,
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

        // which slots may be returned. the filter is resolved through the id
        // map, which only knows live ids, so it never lets a deleted one through.
        let mut exact_slots: Option<Vec<u32>> = None;
        let owned_allow;
        let allow: Option<&Bitset> = match filter {
            Some(f) => {
                let mut b = Bitset::new(self.inner.len());
                let mut slots = Vec::new();
                for &id in f {
                    if let Some(s) = self.slot_of(id) {
                        if !b.get(s as usize) {
                            b.set(s as usize);
                            slots.push(s);
                        }
                    }
                }
                if prefer_exact(slots.len(), self.inner.len()) && self.inner.has_vectors() {
                    exact_slots = Some(slots);
                }
                owned_allow = b;
                Some(&owned_allow)
            }
            None => self.live.as_ref().filter(|_| self.deleted > 0),
        };
        let mut p = *p;
        if let (Inner::IvfPq(ix), Some(_), None) = (&self.inner, filter, &exact_slots) {
            // without stored vectors there's no exact path; probing more cells
            // is the only way a selective filter can still fill k results.
            let kept = allow.map_or(0, |a| a.count_ones());
            if prefer_exact(kept, self.inner.len()) {
                p.nprobe = ix.nlist;
            }
        }

        let metric = self.metric();
        let space = Space::new(metric);
        let qc = match (&self.inner, &exact_slots) {
            (Inner::Flat(_), None) => 32, // flat reuses each data block across the whole group
            _ => 8,
        };
        let jobs = q.chunks(qc * d).zip(dist_out.chunks_mut(qc * k)).zip(ids_out.chunks_mut(qc * k));
        let init = || {
            let s = match &self.inner {
                Inner::Flat(_) => Scratch::None,
                Inner::Hnsw(_) => Scratch::Hnsw(hnsw::Scratch::new()),
                Inner::IvfPq(_) => Scratch::Ivf(ivfpq::Scratch::new()),
            };
            (s, Vec::<f32>::new())
        };
        par::for_each(jobs, init, |(scratch, qbuf), ((qs, dout), iout)| {
            qbuf.clear();
            qbuf.extend_from_slice(qs);
            if metric == Metric::Cosine {
                distance::normalize_rows(qbuf, d);
            }
            let results: Vec<Vec<Neighbor>> = if let Some(slots) = &exact_slots {
                qbuf.chunks_exact(d)
                    .map(|qv| {
                        let mut top = TopK::new(k);
                        for &s in slots {
                            // has_vectors() was checked before choosing this path.
                            if let Some(v) = self.inner.vec(s) {
                                top.push(space.dist(qv, v), s);
                            }
                        }
                        top.into_sorted()
                    })
                    .collect()
            } else {
                match (&self.inner, scratch) {
                    (Inner::Flat(f), _) => f.search_block(qbuf, k, allow),
                    (Inner::Hnsw(h), Scratch::Hnsw(s)) => {
                        qbuf.chunks_exact(d).map(|qv| h.search_one(qv, k, p.ef, allow, s)).collect()
                    }
                    (Inner::IvfPq(ix), Scratch::Ivf(s)) => qbuf
                        .chunks_exact(d)
                        .map(|qv| ix.search_one(qv, k, p.nprobe, p.rerank, allow, s).unwrap_or_default())
                        .collect(),
                    _ => unreachable!("scratch is built to match the index"),
                }
            };
            for (row, res) in results.iter().enumerate() {
                let dr = &mut dout[row * k..(row + 1) * k];
                let ir = &mut iout[row * k..(row + 1) * k];
                for j in 0..k {
                    match res.get(j) {
                        Some(n) => {
                            dr[j] = metric.to_score(n.dist);
                            ir[j] = self.label_of(n.id);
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
        self.search_filtered_vec(q, k, p, None)
    }

    pub fn search_filtered_vec(
        &self,
        q: &[f32],
        k: usize,
        p: &SearchParams,
        filter: Option<&[i64]>,
    ) -> Result<(Vec<f32>, Vec<i64>)> {
        let nq = q.len() / self.dim().max(1);
        let mut d = vec![0f32; nq * k];
        let mut i = vec![0i64; nq * k];
        self.search_filtered(q, k, p, filter, &mut d, &mut i)?;
        Ok((d, i))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let kind = match &self.inner {
            Inner::Flat(_) => KIND_FLAT,
            Inner::Hnsw(_) => KIND_HNSW,
            Inner::IvfPq(_) => KIND_IVFPQ,
        };
        let mut w = io::Writer::new(kind);
        match &self.inner {
            Inner::Flat(i) => i.write(&mut w),
            Inner::Hnsw(i) => i.write(&mut w),
            Inner::IvfPq(i) => i.write(&mut w),
        }
        match &self.ids {
            Ids::Identity => w.u8(0),
            Ids::Custom { labels, next, .. } => {
                w.u8(1);
                w.u64s(&labels.iter().map(|&l| l as u64).collect::<Vec<_>>());
                w.u64(*next as u64);
            }
        }
        match &self.live {
            None => w.u8(0),
            Some(b) => {
                w.u8(1);
                w.u64(b.len() as u64);
                w.u64s(b.words());
            }
        }
        w.finish()
    }

    pub fn from_bytes(data: &[u8]) -> Result<Index> {
        let (mut r, kind, version) = io::Reader::open(data)?;
        let inner = match kind {
            KIND_FLAT => Inner::Flat(Flat::read(&mut r)?),
            KIND_HNSW => Inner::Hnsw(Hnsw::read(&mut r)?),
            KIND_IVFPQ => Inner::IvfPq(IvfPq::read(&mut r)?),
            k => return Err(Error::Format(format!("unknown index kind {k}"))),
        };
        let mut ix = Index::new(inner);
        // v1 files have no id section: ids are 0..n and nothing is deleted.
        if version >= 2 {
            let n = ix.inner.len();
            let bad = |m: &str| Error::Format(format!("ids: {m}"));
            if r.u8()? != 0 {
                let labels: Vec<i64> = r.u64s()?.into_iter().map(|v| v as i64).collect();
                let next = r.u64()? as i64;
                if labels.len() != n {
                    return Err(bad("id table size does not match the index"));
                }
                if next < 0 || labels.iter().any(|&l| l < 0 || l >= next) {
                    return Err(bad("id out of range"));
                }
                ix.ids = Ids::Custom { labels, lookup: HashMap::with_capacity(n), next };
            }
            if r.u8()? != 0 {
                let len = r.u64()? as usize;
                let words = r.u64s()?;
                if len != n {
                    return Err(bad("live set size does not match the index"));
                }
                let live = Bitset::from_words(words, len).ok_or_else(|| bad("malformed live set"))?;
                ix.deleted = n - live.count_ones();
                ix.live = Some(live);
            }
            if let Ids::Custom { labels, lookup, .. } = &mut ix.ids {
                for (s, &l) in labels.iter().enumerate() {
                    let alive = ix.live.as_ref().is_none_or(|b| b.get(s));
                    if alive && lookup.insert(l, s as u32).is_some() {
                        return Err(bad("two live vectors share an id"));
                    }
                }
            }
        }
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
            Index::flat(d, metric).unwrap(),
            Index::hnsw(d, metric, 12, 64, 1).unwrap(),
            Index::ivfpq(d, metric, 8, 4, true, 1).unwrap(),
        ]
    }

    fn p() -> SearchParams {
        SearchParams { ef: 64, nprobe: 8, rerank: 8 }
    }

    #[test]
    fn save_load_gives_identical_results() {
        let d = 16;
        let x = data(1200, d, 1);
        let q = data(20, d, 2);
        for metric in [Metric::L2, Metric::Cosine] {
            for mut ix in all_kinds(d, metric) {
                ix.train(&x).unwrap();
                ix.add(&x).unwrap();
                let before = ix.search_vec(&q, 7, &p()).unwrap();
                let back = Index::from_bytes(&ix.to_bytes()).unwrap();
                assert_eq!(back.len(), ix.len());
                assert_eq!(back.search_vec(&q, 7, &p()).unwrap(), before, "{} {metric:?}", ix.kind());
            }
        }
    }

    #[test]
    fn loaded_hnsw_keeps_accepting_adds() {
        let d = 8;
        let mut ix = Index::hnsw(d, Metric::L2, 8, 40, 3).unwrap();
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
        let mut ix = Index::flat(d, Metric::L2).unwrap();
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
        let mut ix = Index::flat(4, Metric::Cosine).unwrap();
        ix.add(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]).unwrap();
        let (s, i) = ix.search_vec(&[2.0, 0.0, 0.0, 0.0], 3, &SearchParams::default()).unwrap();
        assert_eq!(i, vec![0, 2, 1]);
        assert!((s[0] - 1.0).abs() < 1e-6 && (s[1] - 0.70710677).abs() < 1e-5 && s[2].abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_input() {
        let mut ix = Index::flat(4, Metric::L2).unwrap();
        assert!(ix.add(&[1.0; 5]).is_err());
        assert!(ix.add(&[f32::NAN, 0.0, 0.0, 0.0]).is_err());
        let mut d = vec![0f32; 3];
        let mut i = vec![0i64; 3];
        assert!(ix.search(&[0.0; 4], 2, &SearchParams::default(), &mut d, &mut i).is_err());
        assert!(Index::from_bytes(b"nope").is_err());
        let ivf = Index::ivfpq(4, Metric::L2, 2, 2, false, 0).unwrap();
        assert!(matches!(ivf.search_vec(&[0.0; 4], 1, &SearchParams::default()), Err(Error::NotTrained)));
        assert!(Index::flat(0, Metric::L2).is_err());
    }

    #[test]
    fn zero_k_and_zero_queries_are_noops() {
        let mut ix = Index::flat(3, Metric::L2).unwrap();
        ix.add(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(ix.search_vec(&[0.0; 3], 0, &SearchParams::default()).unwrap().0.len(), 0);
        assert_eq!(ix.search_vec(&[], 5, &SearchParams::default()).unwrap().0.len(), 0);
    }

    #[test]
    fn custom_ids_come_back_and_bad_ids_change_nothing() {
        let d = 8;
        let x = data(300, d, 4);
        for mut ix in all_kinds(d, Metric::L2) {
            ix.train(&x).unwrap();
            let ids: Vec<i64> = (0..300).map(|i| 1_000_000 + i * 7).collect();
            ix.add_with_ids(&x, Some(&ids)).unwrap();
            let (_, got) = ix.search_vec(&x[5 * d..6 * d], 1, &p()).unwrap();
            assert_eq!(got[0], ids[5], "{}", ix.kind());
            assert!(ix.contains(ids[0]) && !ix.contains(0));

            let mem = ix.memory_bytes();
            assert!(ix.add_with_ids(&x[..d], Some(&[ids[3]])).is_err(), "duplicate of a live id");
            assert!(ix.add_with_ids(&x[..2 * d], Some(&[9, 9])).is_err(), "duplicate within a batch");
            assert!(ix.add_with_ids(&x[..d], Some(&[-4])).is_err(), "negative id");
            assert!(ix.add_with_ids(&x[..d], Some(&[1, 2])).is_err(), "count mismatch");
            assert_eq!((ix.len(), ix.memory_bytes()), (300, mem), "{}: a failed add changed state", ix.kind());

            // auto ids continue after the largest one used.
            ix.add(&x[..d]).unwrap();
            assert!(ix.contains(ids[299] + 1));
        }
    }

    #[test]
    fn default_ids_need_no_id_table() {
        let mut a = Index::flat(4, Metric::L2).unwrap();
        a.add(&data(100, 4, 1)).unwrap();
        a.add_with_ids(&data(2, 4, 2), Some(&[100, 101])).unwrap(); // still sequential
        assert_eq!(a.memory_bytes(), 102 * 4 * 4);
    }

    #[test]
    fn removed_ids_never_come_back_on_any_index() {
        let d = 16;
        let x = data(2000, d, 5);
        for metric in [Metric::L2, Metric::InnerProduct] {
            for mut ix in all_kinds(d, metric) {
                ix.train(&x).unwrap();
                ix.add(&x).unwrap();
                let gone: Vec<i64> = (0..2000).step_by(2).collect();
                assert_eq!(ix.remove(&gone), 1000);
                assert_eq!(ix.remove(&gone), 0, "removing twice");
                assert_eq!(ix.remove(&[99_999, -1]), 0, "unknown ids");
                assert_eq!(ix.len(), 1000);
                let (_, ids) = ix.search_vec(&x[..20 * d], 10, &p()).unwrap();
                assert!(
                    ids.iter().all(|&id| id == -1 || id % 2 == 1),
                    "{} {metric:?} returned a removed id",
                    ix.kind()
                );
                // the odd neighbors are all still reachable.
                assert!(ids.iter().filter(|&&id| id >= 0).count() >= 190, "{}", ix.kind());
                let back = Index::from_bytes(&ix.to_bytes()).unwrap();
                assert_eq!(back.len(), 1000);
                assert_eq!(back.search_vec(&x[..20 * d], 10, &p()).unwrap().1, ids);
            }
        }
    }

    #[test]
    fn remove_then_readd_updates_a_vector() {
        let mut ix = Index::hnsw(2, Metric::L2, 4, 16, 0).unwrap();
        ix.add(&[0.0, 0.0, 10.0, 10.0]).unwrap();
        ix.remove(&[0]);
        ix.add_with_ids(&[9.0, 9.0], Some(&[0])).unwrap();
        let (_, ids) = ix.search_vec(&[9.0, 9.0], 2, &SearchParams::default()).unwrap();
        assert_eq!(ids, vec![0, 1]);
        assert_eq!(ix.len(), 2);
        assert_eq!(ix.slots(), 3);
    }

    #[test]
    fn filtered_search_matches_exact_search_over_the_subset() {
        let d = 16;
        let x = data(5000, d, 6);
        let q = data(20, d, 7);
        // a big filter goes through the index, a small one through the exact path.
        for keep_every in [2usize, 97] {
            let allowed: Vec<i64> = (0..5000).step_by(keep_every).map(|i| i as i64).collect();
            let mut subset = Index::flat(d, Metric::L2).unwrap();
            let rows: Vec<f32> =
                allowed.iter().flat_map(|&i| x[i as usize * d..(i as usize + 1) * d].to_vec()).collect();
            subset.add_with_ids(&rows, Some(&allowed)).unwrap();
            let (_, want) = subset.search_vec(&q, 10, &p()).unwrap();
            for mut ix in all_kinds(d, Metric::L2) {
                ix.train(&x).unwrap();
                ix.add(&x).unwrap();
                let wide = SearchParams { ef: 200, nprobe: 8, rerank: 20 };
                let (_, got) = ix.search_filtered_vec(&q, 10, &wide, Some(&allowed)).unwrap();
                assert!(got.iter().all(|id| *id >= 0 && allowed.contains(id)), "{} leaked", ix.kind());
                let hit = got.iter().filter(|id| want.contains(id)).count() as f64 / want.len() as f64;
                assert!(hit > 0.9, "{} keep 1/{keep_every}: recall {hit}", ix.kind());
            }
        }
    }

    #[test]
    fn filter_ignores_unknown_and_removed_ids() {
        let mut ix = Index::flat(2, Metric::L2).unwrap();
        ix.add(&[0.0, 0.0, 1.0, 1.0, 2.0, 2.0]).unwrap();
        ix.remove(&[1]);
        let (_, ids) = ix.search_filtered_vec(&[1.0, 1.0], 3, &p(), Some(&[1, 2, 77, -5])).unwrap();
        assert_eq!(ids, vec![2, -1, -1]);
        let (_, ids) = ix.search_filtered_vec(&[1.0, 1.0], 2, &p(), Some(&[])).unwrap();
        assert_eq!(ids, vec![-1, -1]);
    }

    #[test]
    fn version_1_files_still_load() {
        // a v1 file is the v2 layout without the id section, version 1, own crc.
        let mut ix = Index::flat(3, Metric::L2).unwrap();
        ix.add(&data(10, 3, 8)).unwrap();
        let v2 = ix.to_bytes();
        let body_end = v2.len() - 4 - 2; // drop crc and the two "absent" flag bytes
        let mut v1 = v2[..body_end].to_vec();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        let crc = io::crc32(&v1);
        v1.extend_from_slice(&crc.to_le_bytes());
        let back = Index::from_bytes(&v1).unwrap();
        assert_eq!(back.len(), 10);
        assert_eq!(back.search_vec(&data(1, 3, 9), 3, &p()).unwrap(), ix.search_vec(&data(1, 3, 9), 3, &p()).unwrap());
    }
}
