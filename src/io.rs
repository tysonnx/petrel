//! on-disk format.
//!
//! ```text
//! "PTRL" | version u32 | kind u8 | index payload | ids (v2+) | crc32 u32
//! ```
//!
//! little endian throughout. the crc covers every byte before it, so a torn
//! write or a flipped bit fails loudly at load time instead of returning wrong
//! neighbors. files are written to `<path>.tmp` and renamed into place.

use crate::error::{Error, Result};
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"PTRL";
/// v1: index only, ids were implicit 0..n. v2 adds external ids and deletes.
/// v1 files still load.
pub const VERSION: u32 = 2;
pub const MIN_VERSION: u32 = 1;

pub struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    pub fn new(kind: u8) -> Writer {
        let mut w = Writer { buf: Vec::with_capacity(1 << 16) };
        w.buf.extend_from_slice(MAGIC);
        w.u32(VERSION);
        w.u8(kind);
        w
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        self.buf.reserve(v.len() * 4);
        for x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    pub fn u32s(&mut self, v: &[u32]) {
        self.u64(v.len() as u64);
        self.buf.reserve(v.len() * 4);
        for x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    pub fn bytes(&mut self, v: &[u8]) {
        self.u64(v.len() as u64);
        self.buf.extend_from_slice(v);
    }

    pub fn u64s(&mut self, v: &[u64]) {
        self.u64(v.len() as u64);
        self.buf.reserve(v.len() * 8);
        for x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        let c = crc32(&self.buf);
        self.u32(c);
        self.buf
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// checks magic, version and crc, and returns the reader, the kind byte
    /// and the format version.
    pub fn open(data: &'a [u8]) -> Result<(Reader<'a>, u8, u32)> {
        if data.len() < 4 + 4 + 1 + 4 {
            return Err(Error::Format("file too short".into()));
        }
        if &data[..4] != MAGIC {
            return Err(Error::Format("not a petrel index (bad magic)".into()));
        }
        let body = &data[..data.len() - 4];
        let want = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
        if crc32(body) != want {
            return Err(Error::Format("checksum mismatch, file is corrupt or truncated".into()));
        }
        let mut r = Reader { buf: body, pos: 4 };
        let version = r.u32()?;
        if !(MIN_VERSION..=VERSION).contains(&version) {
            return Err(Error::Format(format!(
                "unsupported version {version}, this build reads {MIN_VERSION}..={VERSION}"
            )));
        }
        let kind = r.u8()?;
        Ok((r, kind, version))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len());
        match end {
            Some(end) => {
                let s = &self.buf[self.pos..end];
                self.pos = end;
                Ok(s)
            }
            None => Err(Error::Format("unexpected end of data".into())),
        }
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn len(&mut self, elem: usize) -> Result<usize> {
        let n = self.u64()?;
        // a corrupt length must not turn into a giant allocation.
        let n = usize::try_from(n).map_err(|_| Error::Format("length overflow".into()))?;
        if n.checked_mul(elem).is_none_or(|b| b > self.buf.len() - self.pos) {
            return Err(Error::Format("length runs past end of data".into()));
        }
        Ok(n)
    }

    pub fn f32s(&mut self) -> Result<Vec<f32>> {
        let n = self.len(4)?;
        let raw = self.take(n * 4)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    pub fn u32s(&mut self) -> Result<Vec<u32>> {
        let n = self.len(4)?;
        let raw = self.take(n * 4)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    pub fn bytes(&mut self) -> Result<Vec<u8>> {
        let n = self.len(1)?;
        Ok(self.take(n)?.to_vec())
    }

    pub fn u64s(&mut self) -> Result<Vec<u64>> {
        let n = self.len(8)?;
        let raw = self.take(n * 8)?;
        Ok(raw.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect())
    }

    pub fn expect_end(&self) -> Result<()> {
        if self.pos != self.buf.len() {
            return Err(Error::Format(format!("{} trailing bytes", self.buf.len() - self.pos)));
        }
        Ok(())
    }
}

pub fn write_file(path: &Path, data: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

// crc32 (ieee 802.3, reflected), byte-at-a-time with a table built at compile time.
const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn roundtrip_and_corruption() {
        let mut w = Writer::new(7);
        w.u32(42);
        w.f32s(&[1.5, -2.0]);
        w.u32s(&[9, 8, 7]);
        w.bytes(b"hi");
        let data = w.finish();

        let (mut r, kind, version) = Reader::open(&data).unwrap();
        assert_eq!((kind, version), (7, VERSION));
        assert_eq!(r.u32().unwrap(), 42);
        assert_eq!(r.f32s().unwrap(), vec![1.5, -2.0]);
        assert_eq!(r.u32s().unwrap(), vec![9, 8, 7]);
        assert_eq!(r.bytes().unwrap(), b"hi".to_vec());
        r.expect_end().unwrap();

        for i in 0..data.len() {
            let mut bad = data.clone();
            bad[i] ^= 0x10;
            assert!(Reader::open(&bad).is_err(), "flip at byte {i} went unnoticed");
        }
        assert!(Reader::open(&data[..data.len() - 1]).is_err());
    }

    #[test]
    fn huge_length_is_rejected_not_allocated() {
        let mut w = Writer::new(1);
        w.u64(u64::MAX / 2);
        let data = w.finish();
        let (mut r, _, _) = Reader::open(&data).unwrap();
        assert!(r.f32s().is_err());
    }
}
