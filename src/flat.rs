//! exact search. scans everything; it's the ground truth the other indexes
//! are measured against, and honestly the right choice below ~50k vectors.

use crate::bitset::Bitset;
use crate::distance::{normalize_rows, Metric, Space};
use crate::error::Result;
use crate::io::{Reader, Writer};
use crate::topk::{Neighbor, TopK};

pub struct Flat {
    pub d: usize,
    pub metric: Metric,
    space: Space,
    pub(crate) data: Vec<f32>,
}

impl Flat {
    pub fn new(d: usize, metric: Metric) -> Flat {
        Flat { d, metric, space: Space::new(metric), data: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.d
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn add(&mut self, x: &[f32]) {
        let start = self.data.len();
        self.data.extend_from_slice(x);
        if self.metric == Metric::Cosine {
            normalize_rows(&mut self.data[start..], self.d);
        }
    }

    pub fn search_one(&self, q: &[f32], k: usize) -> TopK {
        let mut top = TopK::new(k);
        for (i, row) in self.data.chunks_exact(self.d).enumerate() {
            let dd = self.space.dist(q, row);
            if dd < top.threshold() {
                top.push(dd, i as u32);
            }
        }
        top
    }

    /// exact top-k for a group of queries. the data is walked in blocks small
    /// enough to stay in l2, and every query in the group scans a block before
    /// moving on, so each block comes from dram once per group instead of
    /// once per query. that turns a bandwidth-bound loop into a compute-bound one.
    pub fn search_block(&self, qs: &[f32], k: usize, allow: Option<&Bitset>) -> Vec<Vec<Neighbor>> {
        const BLOCK_BYTES: usize = 256 * 1024;
        let d = self.d;
        let rows_per_block = (BLOCK_BYTES / (d * 4)).max(1);
        let mut tops: Vec<TopK> = qs.chunks_exact(d).map(|_| TopK::new(k)).collect();
        for (bi, block) in self.data.chunks(rows_per_block * d).enumerate() {
            let base = bi * rows_per_block;
            for (q, top) in qs.chunks_exact(d).zip(tops.iter_mut()) {
                let mut thr = top.threshold();
                for (r, row) in block.chunks_exact(d).enumerate() {
                    if allow.is_some_and(|a| !a.get(base + r)) {
                        continue;
                    }
                    let dd = self.space.dist(q, row);
                    if dd < thr {
                        top.push(dd, (base + r) as u32);
                        thr = top.threshold();
                    }
                }
            }
        }
        tops.into_iter().map(TopK::into_sorted).collect()
    }

    #[inline]
    pub(crate) fn vec(&self, i: u32) -> &[f32] {
        &self.data[i as usize * self.d..][..self.d]
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() * 4
    }

    pub fn write(&self, w: &mut Writer) {
        w.u32(self.d as u32);
        w.u8(self.metric as u8);
        w.f32s(&self.data);
    }

    pub fn read(r: &mut Reader) -> Result<Flat> {
        let d = r.u32()? as usize;
        let metric = crate::read_metric(r)?;
        let data = r.f32s()?;
        if d == 0 || !data.len().is_multiple_of(d) {
            return Err(crate::Error::Format("flat data is not a whole number of rows".into()));
        }
        Ok(Flat { d, metric, space: Space::new(metric), data })
    }
}
