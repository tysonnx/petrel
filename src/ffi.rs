//! c abi. contracts live in `include/petrel.h`; keep the two in sync.
//!
//! every entry point returns a status code and catches panics, so a bug in
//! here can't unwind into c or python. on failure the message is available
//! from `petrel_last_error()` on the same thread.

// the safety contract for every function is the header's, not rustdoc's.
#![allow(clippy::missing_safety_doc)]

use crate::{Error, Index, Inner, Metric, SearchParams};
use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

pub const PETREL_OK: c_int = 0;
pub const PETREL_ERR_ARG: c_int = 1;
pub const PETREL_ERR_NOT_TRAINED: c_int = 2;
pub const PETREL_ERR_IO: c_int = 3;
pub const PETREL_ERR_FORMAT: c_int = 4;
pub const PETREL_ERR_PANIC: c_int = 5;

#[repr(C)]
pub struct PetrelSearchParams {
    pub ef: u32,
    pub nprobe: u32,
    pub rerank: u32,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: &str) {
    let c = CString::new(msg.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

fn code(e: &Error) -> c_int {
    match e {
        Error::InvalidArgument(_) => PETREL_ERR_ARG,
        Error::NotTrained => PETREL_ERR_NOT_TRAINED,
        Error::Io(_) => PETREL_ERR_IO,
        Error::Format(_) => PETREL_ERR_FORMAT,
    }
}

fn guard(f: impl FnOnce() -> crate::Result<()>) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => PETREL_OK,
        Ok(Err(e)) => {
            set_error(&e.to_string());
            code(&e)
        }
        Err(p) => {
            let what = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".into());
            set_error(&format!("internal error (panic): {what}"));
            PETREL_ERR_PANIC
        }
    }
}

fn arg(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}

fn metric(m: c_int) -> crate::Result<Metric> {
    u8::try_from(m).ok().and_then(Metric::from_u8).ok_or_else(|| arg("metric must be 0 (l2), 1 (ip) or 2 (cosine)"))
}

unsafe fn rows<'a>(x: *const f32, n: u64, d: usize) -> crate::Result<&'a [f32]> {
    let len = usize::try_from(n).ok().and_then(|n| n.checked_mul(d)).ok_or_else(|| arg("n * dim overflows"))?;
    if len == 0 {
        return Ok(&[]);
    }
    if x.is_null() {
        return Err(arg("data pointer is null"));
    }
    Ok(std::slice::from_raw_parts(x, len))
}

unsafe fn ids_slice<'a>(ids: *const i64, n: u64) -> crate::Result<&'a [i64]> {
    let n = usize::try_from(n).map_err(|_| arg("id count overflows"))?;
    if n == 0 {
        return Ok(&[]);
    }
    if ids.is_null() {
        return Err(arg("ids pointer is null"));
    }
    Ok(std::slice::from_raw_parts(ids, n))
}

unsafe fn index_ref<'a>(ix: *const Index) -> crate::Result<&'a Index> {
    ix.as_ref().ok_or_else(|| arg("index pointer is null"))
}

unsafe fn index_mut<'a>(ix: *mut Index) -> crate::Result<&'a mut Index> {
    ix.as_mut().ok_or_else(|| arg("index pointer is null"))
}

unsafe fn put(out: *mut *mut Index, ix: Index) -> crate::Result<()> {
    if out.is_null() {
        return Err(arg("out pointer is null"));
    }
    *out = Box::into_raw(Box::new(ix));
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn petrel_flat_new(dim: u32, metric_: c_int, out: *mut *mut Index) -> c_int {
    guard(|| put(out, Index::flat(dim as usize, metric(metric_)?)?))
}

#[no_mangle]
pub unsafe extern "C" fn petrel_hnsw_new(
    dim: u32,
    metric_: c_int,
    m: u32,
    ef_construction: u32,
    seed: u64,
    out: *mut *mut Index,
) -> c_int {
    guard(|| put(out, Index::hnsw(dim as usize, metric(metric_)?, m as usize, ef_construction as usize, seed)?))
}

#[no_mangle]
pub unsafe extern "C" fn petrel_ivfpq_new(
    dim: u32,
    metric_: c_int,
    nlist: u32,
    m: u32,
    keep_vectors: c_int,
    seed: u64,
    out: *mut *mut Index,
) -> c_int {
    guard(|| {
        let ix = Index::ivfpq(dim as usize, metric(metric_)?, nlist as usize, m as usize, keep_vectors != 0, seed)?;
        put(out, ix)
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_free(ix: *mut Index) {
    if !ix.is_null() {
        drop(Box::from_raw(ix));
    }
}

#[no_mangle]
pub unsafe extern "C" fn petrel_train(ix: *mut Index, x: *const f32, n: u64) -> c_int {
    guard(|| {
        let ix = index_mut(ix)?;
        let x = rows(x, n, ix.dim())?;
        ix.train(x)
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_add(ix: *mut Index, x: *const f32, n: u64) -> c_int {
    guard(|| {
        let ix = index_mut(ix)?;
        let x = rows(x, n, ix.dim())?;
        ix.add(x)
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_add_with_ids(ix: *mut Index, x: *const f32, ids: *const i64, n: u64) -> c_int {
    guard(|| {
        let ix = index_mut(ix)?;
        let x = rows(x, n, ix.dim())?;
        let ids = ids_slice(ids, n)?;
        ix.add_with_ids(x, Some(ids))
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_remove(ix: *mut Index, ids: *const i64, n: u64, removed: *mut u64) -> c_int {
    guard(|| {
        let ix = index_mut(ix)?;
        let ids = ids_slice(ids, n)?;
        let r = ix.remove(ids) as u64;
        if let Some(out) = removed.as_mut() {
            *out = r;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_contains(ix: *const Index, id: i64) -> c_int {
    ix.as_ref().is_some_and(|i| i.contains(id)) as c_int
}

#[no_mangle]
pub unsafe extern "C" fn petrel_search(
    ix: *const Index,
    q: *const f32,
    nq: u64,
    k: u32,
    params: *const PetrelSearchParams,
    dist_out: *mut f32,
    ids_out: *mut i64,
) -> c_int {
    petrel_search_filtered(ix, q, nq, k, params, ptr::null(), 0, dist_out, ids_out)
}

/// a null `allow` means no filter. a non-null `allow` with `n_allow` == 0
/// allows nothing.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn petrel_search_filtered(
    ix: *const Index,
    q: *const f32,
    nq: u64,
    k: u32,
    params: *const PetrelSearchParams,
    allow: *const i64,
    n_allow: u64,
    dist_out: *mut f32,
    ids_out: *mut i64,
) -> c_int {
    guard(|| {
        let ix = index_ref(ix)?;
        let q = rows(q, nq, ix.dim())?;
        let filter = if allow.is_null() { None } else { Some(ids_slice(allow, n_allow)?) };
        let p = match params.as_ref() {
            Some(p) => SearchParams { ef: p.ef as usize, nprobe: p.nprobe as usize, rerank: p.rerank as usize },
            None => SearchParams::default(),
        };
        let total = (nq as usize).checked_mul(k as usize).ok_or_else(|| arg("nq * k overflows"))?;
        if total == 0 {
            return ix.search_filtered(q, k as usize, &p, filter, &mut [], &mut []);
        }
        if dist_out.is_null() || ids_out.is_null() {
            return Err(arg("output pointer is null"));
        }
        let d = std::slice::from_raw_parts_mut(dist_out, total);
        let i = std::slice::from_raw_parts_mut(ids_out, total);
        ix.search_filtered(q, k as usize, &p, filter, d, i)
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_save(ix: *const Index, path: *const c_char) -> c_int {
    guard(|| {
        let ix = index_ref(ix)?;
        if path.is_null() {
            return Err(arg("path is null"));
        }
        let p = CStr::from_ptr(path).to_str().map_err(|_| arg("path is not valid utf-8"))?;
        ix.save(p)
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_load(path: *const c_char, out: *mut *mut Index) -> c_int {
    guard(|| {
        if path.is_null() {
            return Err(arg("path is null"));
        }
        let p = CStr::from_ptr(path).to_str().map_err(|_| arg("path is not valid utf-8"))?;
        put(out, Index::load(p)?)
    })
}

#[no_mangle]
pub unsafe extern "C" fn petrel_len(ix: *const Index) -> u64 {
    ix.as_ref().map_or(0, |i| i.len() as u64)
}

#[no_mangle]
pub unsafe extern "C" fn petrel_dim(ix: *const Index) -> u32 {
    ix.as_ref().map_or(0, |i| i.dim() as u32)
}

#[no_mangle]
pub unsafe extern "C" fn petrel_metric(ix: *const Index) -> c_int {
    ix.as_ref().map_or(-1, |i| i.metric() as c_int)
}

/// 1 flat, 2 hnsw, 3 ivf-pq, 0 for null.
#[no_mangle]
pub unsafe extern "C" fn petrel_kind(ix: *const Index) -> c_int {
    match ix.as_ref() {
        Some(ix) => match ix.inner() {
            Inner::Flat(_) => 1,
            Inner::Hnsw(_) => 2,
            Inner::IvfPq(_) => 3,
        },
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn petrel_is_trained(ix: *const Index) -> c_int {
    ix.as_ref().is_some_and(|i| i.is_trained()) as c_int
}

#[no_mangle]
pub unsafe extern "C" fn petrel_memory_bytes(ix: *const Index) -> u64 {
    ix.as_ref().map_or(0, |i| i.memory_bytes() as u64)
}

#[no_mangle]
pub extern "C" fn petrel_set_num_threads(n: u32) {
    crate::par::set_num_threads(n as usize);
}

#[no_mangle]
pub extern "C" fn petrel_num_threads() -> u32 {
    crate::par::num_threads() as u32
}

/// valid until the next failing call on the same thread.
#[no_mangle]
pub extern "C" fn petrel_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn petrel_version() -> *const c_char {
    static V: &CStr = match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
        Ok(v) => v,
        Err(_) => c"unknown",
    };
    V.as_ptr()
}

#[no_mangle]
pub extern "C" fn petrel_simd() -> *const c_char {
    match crate::distance::simd_level() {
        "avx2+fma" => c"avx2+fma".as_ptr(),
        _ => c"scalar".as_ptr(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn roundtrip_through_the_c_surface() {
        unsafe {
            let mut ix: *mut Index = ptr::null_mut();
            assert_eq!(petrel_hnsw_new(4, 0, 8, 32, 1, &mut ix), PETREL_OK);
            let x: Vec<f32> = (0..400).map(|i| (i % 37) as f32).collect();
            assert_eq!(petrel_add(ix, x.as_ptr(), 100), PETREL_OK);
            assert_eq!(petrel_len(ix), 100);
            let mut d = [0f32; 3];
            let mut i = [0i64; 3];
            let p = PetrelSearchParams { ef: 32, nprobe: 0, rerank: 0 };
            assert_eq!(petrel_search(ix, x.as_ptr(), 1, 3, &p, d.as_mut_ptr(), i.as_mut_ptr()), PETREL_OK);
            assert_eq!(d[0], 0.0);
            petrel_free(ix);
        }
    }

    #[test]
    fn ids_remove_and_filter_through_c() {
        unsafe {
            let mut ix: *mut Index = ptr::null_mut();
            assert_eq!(petrel_flat_new(2, 0, &mut ix), PETREL_OK);
            let x = [0f32, 0.0, 1.0, 1.0, 2.0, 2.0];
            let ids = [10i64, 20, 30];
            assert_eq!(petrel_add_with_ids(ix, x.as_ptr(), ids.as_ptr(), 3), PETREL_OK);
            assert_eq!(petrel_add_with_ids(ix, x.as_ptr(), ids.as_ptr(), 1), PETREL_ERR_ARG);
            let mut removed = 0u64;
            assert_eq!(petrel_remove(ix, [20i64, 99].as_ptr(), 2, &mut removed), PETREL_OK);
            assert_eq!((removed, petrel_len(ix), petrel_contains(ix, 20), petrel_contains(ix, 30)), (1, 2, 0, 1));
            let mut d = [0f32; 2];
            let mut i = [0i64; 2];
            let allow = [10i64, 20];
            let q = [1.0f32, 1.0];
            let rc = petrel_search_filtered(
                ix,
                q.as_ptr(),
                1,
                2,
                ptr::null(),
                allow.as_ptr(),
                2,
                d.as_mut_ptr(),
                i.as_mut_ptr(),
            );
            assert_eq!((rc, i), (PETREL_OK, [10, -1]));
            // a non-null filter with zero entries allows nothing.
            let rc = petrel_search_filtered(
                ix,
                q.as_ptr(),
                1,
                2,
                ptr::null(),
                allow.as_ptr(),
                0,
                d.as_mut_ptr(),
                i.as_mut_ptr(),
            );
            assert_eq!((rc, i), (PETREL_OK, [-1, -1]));
            petrel_free(ix);
        }
    }

    #[test]
    fn errors_set_a_message_and_never_panic_across() {
        unsafe {
            let mut ix: *mut Index = ptr::null_mut();
            assert_eq!(petrel_flat_new(4, 9, &mut ix), PETREL_ERR_ARG);
            let msg = CStr::from_ptr(petrel_last_error()).to_str().unwrap();
            assert!(msg.contains("metric"), "{msg}");
            assert_eq!(petrel_add(ptr::null_mut(), ptr::null(), 0), PETREL_ERR_ARG);
            assert_eq!(petrel_flat_new(4, 0, &mut ix), PETREL_OK);
            assert_eq!(petrel_add(ix, ptr::null(), 3), PETREL_ERR_ARG);
            let mut ivf: *mut Index = ptr::null_mut();
            assert_eq!(petrel_ivfpq_new(4, 0, 2, 2, 0, 0, &mut ivf), PETREL_OK);
            let mut d = [0f32; 1];
            let mut i = [0i64; 1];
            let q = [0f32; 4];
            assert_eq!(
                petrel_search(ivf, q.as_ptr(), 1, 1, ptr::null(), d.as_mut_ptr(), i.as_mut_ptr()),
                PETREL_ERR_NOT_TRAINED
            );
            assert_eq!(petrel_load(c"definitely/not/here.petrel".as_ptr(), &mut ix), PETREL_ERR_IO);
            petrel_free(ix);
            petrel_free(ivf);
            petrel_free(ptr::null_mut());
            assert!(!CStr::from_ptr(petrel_version()).to_bytes().is_empty());
        }
    }
}
