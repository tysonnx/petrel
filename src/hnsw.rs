//! hnsw (malkov & yashunin, 2016).
//!
//! layout: level-0 links for every node live in one flat array of fixed
//! `m0 + 1` slots (`[count, id, id, ...]`), so a level-0 hop is one cache-friendly
//! read with no pointer chasing. the few nodes that reach upper levels get a
//! small boxed array of `level * (m + 1)` slots.
//!
//! concurrency: `add` inserts in parallel. links are `AtomicU32` and every
//! node has a mutex; during construction, reads and writes of a node's links
//! take that node's lock, and at most one node lock is held at a time, so it
//! can't deadlock. search takes `&self` while add takes `&mut self`, so search
//! never overlaps a build and reads the links without locking.

use crate::bitset::Bitset;
use crate::distance::{normalize_rows, Metric, Space};
use crate::error::{bail_arg, Error, Result};
use crate::io::{Reader, Writer};
use crate::par;
use crate::rng::Rng;
use crate::topk::Neighbor;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

const MAX_LEVEL: usize = 30;

pub struct Hnsw {
    pub d: usize,
    pub metric: Metric,
    space: Space,
    pub m: usize,
    m0: usize,
    pub ef_construction: usize,
    level_mult: f64,
    rng: Rng,
    vectors: Vec<f32>,
    levels: Vec<u8>,
    level0: Vec<AtomicU32>,
    upper: Vec<Box<[AtomicU32]>>,
    locks: Vec<Mutex<()>>,
    entry: u32,
    /// -1 while empty.
    max_level: i32,
}

struct Visited {
    tags: Vec<u16>,
    cur: u16,
}

impl Visited {
    fn new() -> Visited {
        Visited { tags: Vec::new(), cur: 0 }
    }

    /// O(1) clear: bump the generation instead of zeroing the array.
    fn reset(&mut self, n: usize) {
        if self.tags.len() < n {
            self.tags.resize(n, 0);
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.tags.fill(0);
            self.cur = 1;
        }
    }

    #[inline]
    fn insert(&mut self, i: u32) -> bool {
        let t = &mut self.tags[i as usize];
        if *t == self.cur {
            false
        } else {
            *t = self.cur;
            true
        }
    }
}

pub(crate) struct Scratch {
    vis: Visited,
    buf: Vec<u32>,
}

// visited arrays are one u16 per node (2 mb at 1m vectors). allocating and
// faulting that in on every search call costs more than a small search does,
// so workers borrow them from here and hand them back when they finish.
static VISITED_POOL: Mutex<Vec<Visited>> = Mutex::new(Vec::new());

impl Scratch {
    pub(crate) fn new() -> Scratch {
        let vis = VISITED_POOL.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_else(Visited::new);
        Scratch { vis, buf: Vec::with_capacity(64) }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let vis = std::mem::replace(&mut self.vis, Visited::new());
        let mut pool = VISITED_POOL.lock().unwrap_or_else(|e| e.into_inner());
        // one per possible worker is enough; anything beyond that is just held memory.
        if pool.len() < crate::par::num_threads() {
            pool.push(vis);
        }
    }
}

#[inline(always)]
fn prefetch(v: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // one hint per 64-byte line, capped at 8 lines (512 bytes).
        for line in (0..v.len().min(128)).step_by(16) {
            // prefetch is a hint: it never faults, and the pointer is in bounds anyway.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(v.as_ptr().add(line) as *const i8) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = v;
}

fn lock(m: &Mutex<()>) -> MutexGuard<'_, ()> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Hnsw {
    pub fn new(d: usize, metric: Metric, m: usize, ef_construction: usize, seed: u64) -> Result<Hnsw> {
        if d == 0 {
            bail_arg!("dim must be > 0");
        }
        if !(2..=256).contains(&m) {
            bail_arg!("m must be in 2..=256, got {m}");
        }
        Ok(Hnsw {
            d,
            metric,
            space: Space::new(metric),
            m,
            m0: 2 * m,
            ef_construction: ef_construction.max(m),
            level_mult: 1.0 / (m as f64).ln(),
            rng: Rng::new(seed),
            vectors: Vec::new(),
            levels: Vec::new(),
            level0: Vec::new(),
            upper: Vec::new(),
            locks: Vec::new(),
            entry: 0,
            max_level: -1,
        })
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    #[inline(always)]
    pub(crate) fn vec(&self, i: u32) -> &[f32] {
        &self.vectors[i as usize * self.d..][..self.d]
    }

    #[inline(always)]
    fn slot(&self, node: u32, lev: usize) -> &[AtomicU32] {
        if lev == 0 {
            let b = node as usize * (self.m0 + 1);
            &self.level0[b..b + self.m0 + 1]
        } else {
            let s = (lev - 1) * (self.m + 1);
            &self.upper[node as usize][s..s + self.m + 1]
        }
    }

    fn cap(&self, lev: usize) -> usize {
        if lev == 0 {
            self.m0
        } else {
            self.m
        }
    }

    fn read_links(&self, node: u32, lev: usize, locked: bool, buf: &mut Vec<u32>) {
        buf.clear();
        let s = self.slot(node, lev);
        let _g = locked.then(|| lock(&self.locks[node as usize]));
        let cnt = (s[0].load(Relaxed) as usize).min(s.len() - 1);
        buf.extend(s[1..1 + cnt].iter().map(|a| a.load(Relaxed)));
    }

    fn random_level(&mut self) -> usize {
        let u = 1.0 - self.rng.next_f64(); // (0, 1]
        ((-u.ln() * self.level_mult) as usize).min(MAX_LEVEL)
    }

    /// walk to a local minimum at one level.
    fn greedy(&self, q: &[f32], mut cur: Neighbor, lev: usize, locked: bool, buf: &mut Vec<u32>) -> Neighbor {
        loop {
            let mut changed = false;
            self.read_links(cur.id, lev, locked, buf);
            for &nb in buf.iter() {
                let d = self.space.dist(q, self.vec(nb));
                if d < cur.dist {
                    cur = Neighbor { dist: d, id: nb };
                    changed = true;
                }
            }
            if !changed {
                return cur;
            }
        }
    }

    /// best-first search at one level, keeping `ef` results. returned ascending.
    ///
    /// with `allow`, nodes outside it are still walked through (removing them
    /// would cut the graph into pieces) but never enter the results.
    #[allow(clippy::too_many_arguments)]
    fn search_layer(
        &self,
        q: &[f32],
        ep: Neighbor,
        ef: usize,
        lev: usize,
        locked: bool,
        allow: Option<&Bitset>,
        s: &mut Scratch,
    ) -> Vec<Neighbor> {
        let ok = |id: u32| allow.is_none_or(|a| a.get(id as usize));
        s.vis.reset(self.len());
        let mut buf = std::mem::take(&mut s.buf);
        let mut cand: BinaryHeap<Reverse<Neighbor>> = BinaryHeap::with_capacity(ef * 2);
        let mut res: BinaryHeap<Neighbor> = BinaryHeap::with_capacity(ef + 1);
        s.vis.insert(ep.id);
        cand.push(Reverse(ep));
        if ok(ep.id) {
            res.push(ep);
        }
        while let Some(Reverse(c)) = cand.pop() {
            let worst = res.peek().map_or(f32::INFINITY, |n| n.dist);
            if c.dist > worst && res.len() >= ef {
                break;
            }
            self.read_links(c.id, lev, locked, &mut buf);
            // two passes: first drop visited ids and prefetch every remaining
            // vector, then compute distances. the cache misses overlap instead
            // of being paid one after another.
            buf.retain(|&nb| s.vis.insert(nb));
            for &nb in &buf {
                prefetch(self.vec(nb));
            }
            for &nb in &buf {
                let d = self.space.dist(q, self.vec(nb));
                let worst = res.peek().map_or(f32::INFINITY, |n| n.dist);
                if res.len() < ef || d < worst {
                    let n = Neighbor { dist: d, id: nb };
                    cand.push(Reverse(n));
                    if ok(nb) {
                        res.push(n);
                        if res.len() > ef {
                            res.pop();
                        }
                    }
                }
            }
        }
        s.buf = buf;
        res.into_sorted_vec()
    }

    /// the paper's neighbor-selection heuristic: walk candidates nearest-first
    /// and keep one only if it is closer to the base than to anything already
    /// kept. this spreads links out in different directions instead of
    /// spending them all on one tight cluster, which is what keeps recall up
    /// on clustered data.
    fn select(&self, cands: &[Neighbor], m: usize) -> Vec<Neighbor> {
        if cands.len() <= m {
            return cands.to_vec();
        }
        let mut out: Vec<Neighbor> = Vec::with_capacity(m);
        for &c in cands {
            if out.len() >= m {
                break;
            }
            let cv = self.vec(c.id);
            if out.iter().all(|r| self.space.dist(cv, self.vec(r.id)) > c.dist) {
                out.push(c);
            }
        }
        out
    }

    /// add a back link `nb -> q`, re-running the heuristic if `nb` is full.
    fn connect(&self, nb: u32, q: u32, dq: f32, lev: usize) {
        let cap = self.cap(lev);
        let _g = lock(&self.locks[nb as usize]);
        let slot = self.slot(nb, lev);
        let cnt = slot[0].load(Relaxed) as usize;
        if slot[1..1 + cnt].iter().any(|a| a.load(Relaxed) == q) {
            return;
        }
        if cnt < cap {
            slot[1 + cnt].store(q, Relaxed);
            slot[0].store(cnt as u32 + 1, Relaxed);
            return;
        }
        let nbv = self.vec(nb);
        let mut c: Vec<Neighbor> = slot[1..1 + cnt]
            .iter()
            .map(|a| {
                let id = a.load(Relaxed);
                Neighbor { dist: self.space.dist(nbv, self.vec(id)), id }
            })
            .collect();
        c.push(Neighbor { dist: dq, id: q });
        c.sort_unstable();
        let sel = self.select(&c, cap);
        for (i, n) in sel.iter().enumerate() {
            slot[1 + i].store(n.id, Relaxed);
        }
        slot[0].store(sel.len() as u32, Relaxed);
    }

    fn insert(&self, q: u32, s: &mut Scratch, glob: &Mutex<(u32, i32)>) {
        let lq = self.levels[q as usize] as i32;
        let qv = self.vec(q);

        // a node that raises the top level keeps the global lock for its whole
        // insert, so two such nodes can't race on the entry point.
        let mut guard = Some(glob.lock().unwrap_or_else(|e| e.into_inner()));
        let (ep, maxl) = **guard.as_ref().unwrap();
        if lq <= maxl {
            guard = None;
        }

        let mut cur = Neighbor { dist: self.space.dist(qv, self.vec(ep)), id: ep };
        let mut buf = std::mem::take(&mut s.buf);
        for lev in ((lq + 1)..=maxl).rev() {
            cur = self.greedy(qv, cur, lev as usize, true, &mut buf);
        }
        s.buf = buf;

        for lev in (0..=lq.min(maxl)).rev() {
            let lev = lev as usize;
            let mut cands = self.search_layer(qv, cur, self.ef_construction, lev, true, None, s);
            // q can show up if a concurrent insert already linked to it.
            cands.retain(|c| c.id != q);
            if cands.is_empty() {
                continue;
            }
            let sel = self.select(&cands, self.m);
            {
                let _g = lock(&self.locks[q as usize]);
                let slot = self.slot(q, lev);
                let cnt = slot[0].load(Relaxed) as usize;
                // a concurrent insert that picked q as a neighbor may already have
                // written itself into this list. merge instead of overwriting, or
                // that link is lost in one direction.
                let own = if cnt == 0 {
                    sel.clone()
                } else {
                    let mut all = sel.clone();
                    for a in &slot[1..1 + cnt] {
                        let id = a.load(Relaxed);
                        if id != q && !all.iter().any(|n| n.id == id) {
                            all.push(Neighbor { dist: self.space.dist(qv, self.vec(id)), id });
                        }
                    }
                    all.sort_unstable();
                    self.select(&all, self.cap(lev))
                };
                for (i, n) in own.iter().enumerate() {
                    slot[1 + i].store(n.id, Relaxed);
                }
                slot[0].store(own.len() as u32, Relaxed);
            }
            for n in &sel {
                self.connect(n.id, q, n.dist, lev);
            }
            cur = cands[0];
        }

        if let Some(mut g) = guard {
            if lq > g.1 {
                *g = (q, lq);
            }
        }
    }

    pub fn add(&mut self, x: &[f32]) -> Result<()> {
        if !x.len().is_multiple_of(self.d) {
            bail_arg!("data length {} is not a multiple of dim {}", x.len(), self.d);
        }
        let n0 = self.len();
        let nn = x.len() / self.d;
        if n0 + nn > u32::MAX as usize {
            bail_arg!("hnsw holds at most {} vectors", u32::MAX);
        }
        let start_v = self.vectors.len();
        self.vectors.extend_from_slice(x);
        if self.metric == Metric::Cosine {
            normalize_rows(&mut self.vectors[start_v..], self.d);
        }
        self.level0.reserve(nn * (self.m0 + 1));
        for _ in 0..nn {
            let l = self.random_level();
            self.levels.push(l as u8);
            self.level0.extend((0..=self.m0).map(|_| AtomicU32::new(0)));
            self.upper.push((0..l * (self.m + 1)).map(|_| AtomicU32::new(0)).collect());
            self.locks.push(Mutex::new(()));
        }

        let mut first = n0;
        if self.max_level < 0 && nn > 0 {
            self.entry = n0 as u32;
            self.max_level = self.levels[n0] as i32;
            first += 1;
        }
        let glob = Mutex::new((self.entry, self.max_level));
        let this = &*self;
        let todo = par::ranges(n0 + nn - first, 32).map(|(a, b)| (a + first, b + first));
        par::for_each(todo, Scratch::new, |s, (a, b)| {
            for q in a..b {
                this.insert(q as u32, s, &glob);
            }
        });
        let (e, l) = glob.into_inner().unwrap_or_else(|e| e.into_inner());
        self.entry = e;
        self.max_level = l;
        Ok(())
    }

    pub(crate) fn search_one(
        &self,
        q: &[f32],
        k: usize,
        ef: usize,
        allow: Option<&Bitset>,
        s: &mut Scratch,
    ) -> Vec<Neighbor> {
        if self.max_level < 0 || k == 0 {
            return Vec::new();
        }
        let mut cur = Neighbor { dist: self.space.dist(q, self.vec(self.entry)), id: self.entry };
        let mut buf = std::mem::take(&mut s.buf);
        for lev in (1..=self.max_level as usize).rev() {
            cur = self.greedy(q, cur, lev, false, &mut buf);
        }
        s.buf = buf;
        let mut res = self.search_layer(q, cur, ef.max(k), 0, false, allow, s);
        res.truncate(k);
        res
    }

    pub fn memory_bytes(&self) -> usize {
        self.vectors.len() * 4
            + self.level0.len() * 4
            + self.upper.iter().map(|u| u.len() * 4 + std::mem::size_of::<Box<[AtomicU32]>>()).sum::<usize>()
            + self.locks.len() * std::mem::size_of::<Mutex<()>>()
            + self.levels.len()
    }

    /// average level-0 out-degree. useful for sanity checks and the bench.
    pub fn mean_degree(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let total: u64 = (0..self.len()).map(|i| self.slot(i as u32, 0)[0].load(Relaxed) as u64).sum();
        total as f64 / self.len() as f64
    }

    pub fn write(&self, w: &mut Writer) {
        w.u32(self.d as u32);
        w.u8(self.metric as u8);
        w.u32(self.m as u32);
        w.u32(self.ef_construction as u32);
        w.u64(self.rng.state());
        w.u32(self.entry);
        w.u32((self.max_level + 1) as u32);
        w.bytes(&self.levels);
        let l0: Vec<u32> = self.level0.iter().map(|a| a.load(Relaxed)).collect();
        w.u32s(&l0);
        let up: Vec<u32> = self.upper.iter().flat_map(|u| u.iter().map(|a| a.load(Relaxed))).collect();
        w.u32s(&up);
        w.f32s(&self.vectors);
    }

    pub fn read(r: &mut Reader) -> Result<Hnsw> {
        let bad = |m: &str| Error::Format(format!("hnsw: {m}"));
        let d = r.u32()? as usize;
        let metric = crate::read_metric(r)?;
        let m = r.u32()? as usize;
        let efc = r.u32()? as usize;
        let rng_state = r.u64()?;
        let entry = r.u32()?;
        let max_level = r.u32()? as i64 - 1;
        let levels = r.bytes()?;
        let l0 = r.u32s()?;
        let up = r.u32s()?;
        let vectors = r.f32s()?;

        let mut h = Hnsw::new(d, metric, m, efc, 0).map_err(|e| bad(&e.to_string()))?;
        h.rng = Rng::from_state(rng_state);
        let n = levels.len();
        if vectors.len() != n * d {
            return Err(bad("vector count does not match node count"));
        }
        if l0.len() != n * (h.m0 + 1) {
            return Err(bad("level-0 link table has the wrong size"));
        }
        if levels.iter().any(|&l| l as usize > MAX_LEVEL) {
            return Err(bad("node level out of range"));
        }
        let up_len: usize = levels.iter().map(|&l| l as usize * (m + 1)).sum();
        if up.len() != up_len {
            return Err(bad("upper link table has the wrong size"));
        }
        if n == 0 {
            if max_level != -1 {
                return Err(bad("empty index with a non-empty entry point"));
            }
        } else if entry as usize >= n || max_level != levels[entry as usize] as i64 {
            return Err(bad("entry point is inconsistent"));
        }
        // every link must point at a real node, or search would index out of bounds.
        let check = |slots: &[u32], cap: usize| -> bool {
            slots
                .chunks_exact(cap + 1)
                .all(|s| s[0] as usize <= cap && s[1..1 + s[0] as usize].iter().all(|&id| (id as usize) < n))
        };
        if !check(&l0, h.m0) || !check(&up, m) {
            return Err(bad("link table references a missing node or overflows a slot"));
        }

        h.vectors = vectors;
        h.level0 = l0.into_iter().map(AtomicU32::new).collect();
        let mut it = up.into_iter();
        h.upper =
            levels.iter().map(|&l| it.by_ref().take(l as usize * (m + 1)).map(AtomicU32::new).collect()).collect();
        h.locks = (0..n).map(|_| Mutex::new(())).collect();
        h.levels = levels;
        h.entry = entry;
        h.max_level = max_level as i32;
        Ok(h)
    }

    #[cfg(test)]
    fn check_graph(&self) {
        for i in 0..self.len() as u32 {
            for lev in 0..=self.levels[i as usize] as usize {
                let mut b = Vec::new();
                self.read_links(i, lev, false, &mut b);
                assert!(b.len() <= self.cap(lev));
                assert!(!b.contains(&i), "self link at node {i}");
                let mut s = b.clone();
                s.sort_unstable();
                s.dedup();
                assert_eq!(s.len(), b.len(), "duplicate link at node {i}");
                for &nb in &b {
                    assert!(
                        self.levels[nb as usize] as usize >= lev,
                        "link to a node that doesn't exist at level {lev}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat::Flat;

    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n * d).map(|_| r.normal()).collect()
    }

    fn recall(h: &Hnsw, f: &Flat, q: &[f32], k: usize, ef: usize) -> f64 {
        let d = h.d;
        let mut s = Scratch::new();
        let mut hit = 0;
        let nq = q.len() / d;
        for i in 0..nq {
            let qv = &q[i * d..(i + 1) * d];
            let got: Vec<u32> = h.search_one(qv, k, ef, None, &mut s).iter().map(|n| n.id).collect();
            for n in f.search_one(qv, k).into_sorted() {
                if got.contains(&n.id) {
                    hit += 1;
                }
            }
        }
        hit as f64 / (nq * k) as f64
    }

    #[test]
    fn high_recall_on_every_metric() {
        let (n, d) = (3000, 24);
        let x = data(n, d, 1);
        let q = data(100, d, 2);
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let mut h = Hnsw::new(d, metric, 16, 100, 7).unwrap();
            h.add(&x).unwrap();
            h.check_graph();
            let mut f = Flat::new(d, metric);
            f.add(&x);
            let r = recall(&h, &f, &q, 10, 128);
            assert!(r > 0.95, "{metric:?} recall {r}");
        }
    }

    #[test]
    fn incremental_adds_stay_searchable() {
        let (n, d) = (2000, 16);
        let x = data(n, d, 3);
        let mut h = Hnsw::new(d, Metric::L2, 12, 80, 1).unwrap();
        for part in x.chunks(d * 500) {
            h.add(part).unwrap();
        }
        h.check_graph();
        let mut f = Flat::new(d, Metric::L2);
        f.add(&x);
        assert!(recall(&h, &f, &data(50, d, 4), 10, 100) > 0.95);
    }

    #[test]
    fn finds_exact_copies() {
        let (n, d) = (1500, 8);
        let x = data(n, d, 5);
        let mut h = Hnsw::new(d, Metric::L2, 8, 64, 2).unwrap();
        h.add(&x).unwrap();
        let mut s = Scratch::new();
        let mut found = 0;
        for i in 0..n {
            let r = h.search_one(&x[i * d..(i + 1) * d], 1, 32, None, &mut s);
            if r[0].id == i as u32 {
                found += 1;
            }
        }
        assert!(found as f64 / n as f64 > 0.99, "{found}/{n}");
    }

    #[test]
    fn tiny_and_empty_indexes() {
        let mut h = Hnsw::new(4, Metric::L2, 4, 16, 0).unwrap();
        let mut s = Scratch::new();
        assert!(h.search_one(&[0.0; 4], 5, 10, None, &mut s).is_empty());
        h.add(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let r = h.search_one(&[0.0; 4], 5, 10, None, &mut s);
        assert_eq!(r.len(), 1);
        h.add(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        assert_eq!(h.search_one(&[0.0; 4], 5, 10, None, &mut s).len(), 3);
    }

    #[test]
    fn rejects_bad_params_and_lengths() {
        assert!(Hnsw::new(0, Metric::L2, 16, 100, 0).is_err());
        assert!(Hnsw::new(8, Metric::L2, 1, 100, 0).is_err());
        let mut h = Hnsw::new(8, Metric::L2, 8, 100, 0).unwrap();
        assert!(h.add(&[0.0; 7]).is_err());
    }
}
