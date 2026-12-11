//! fixed-size bitset. marks which internal ids are live, or allowed by a filter.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bitset {
    words: Vec<u64>,
    len: usize,
}

impl Bitset {
    pub fn new(len: usize) -> Bitset {
        Bitset { words: vec![0; len.div_ceil(64)], len }
    }

    pub fn full(len: usize) -> Bitset {
        let mut b = Bitset::new(0);
        b.resize(len, true);
        b
    }

    pub fn from_words(words: Vec<u64>, len: usize) -> Option<Bitset> {
        if words.len() != len.div_ceil(64) {
            return None;
        }
        // bits past `len` must be clear, or count_ones would lie.
        if !len.is_multiple_of(64) && words.last().is_some_and(|w| w >> (len % 64) != 0) {
            return None;
        }
        Some(Bitset { words, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// grows to `len` bits; new bits are `value`.
    pub fn resize(&mut self, len: usize, value: bool) {
        if len <= self.len {
            return;
        }
        let old = self.len;
        self.words.resize(len.div_ceil(64), 0);
        self.len = len;
        if value {
            for i in old..len {
                self.set(i);
            }
        }
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        i < self.len && self.words[i / 64] & (1 << (i % 64)) != 0
    }

    #[inline]
    pub fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1 << (i % 64);
    }

    #[inline]
    pub fn clear(&mut self, i: usize) {
        self.words[i / 64] &= !(1 << (i % 64));
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// indices of set bits, ascending.
    pub fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                Some(wi * 64 + b)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_clear_count_and_iterate() {
        let mut b = Bitset::new(130);
        for i in [0, 63, 64, 129] {
            b.set(i);
        }
        assert!(b.get(63) && b.get(64) && !b.get(1) && !b.get(500));
        assert_eq!(b.count_ones(), 4);
        b.clear(63);
        assert_eq!(b.ones().collect::<Vec<_>>(), vec![0, 64, 129]);
    }

    #[test]
    fn resize_fills_new_bits_only() {
        let mut b = Bitset::new(3);
        b.set(1);
        b.resize(70, true);
        assert_eq!(b.count_ones(), 1 + 67);
        assert!(!b.get(0) && b.get(1) && !b.get(2) && b.get(3) && b.get(69));
    }

    #[test]
    fn from_words_rejects_stray_high_bits() {
        assert!(Bitset::from_words(vec![1 << 5], 5).is_none());
        assert!(Bitset::from_words(vec![1 << 4], 5).is_some());
        assert!(Bitset::from_words(vec![0, 0], 5).is_none());
    }
}
