//! tiny work-sharing helpers on top of `std::thread::scope`. no pool: spawning
//! 16 threads costs tens of microseconds, which is noise next to the work we hand
//! them. callers that do very little work should stay serial (`min_items`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

static THREADS: AtomicUsize = AtomicUsize::new(0);

/// 0 means "use every core".
pub fn set_num_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

pub fn num_threads() -> usize {
    match THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

/// runs `f(state, item)` for every item, spread over the worker threads. each
/// worker builds its own scratch state with `init` once. items are handed out
/// one at a time through a mutex, so make them coarse (a chunk of rows, not a
/// single row).
pub fn for_each<It, S, I, F>(items: It, init: I, f: F)
where
    It: Iterator + Send,
    It::Item: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, It::Item) + Sync,
{
    // never start more workers than there are items: a single-query search
    // should run on the caller's thread, not pay for spawning 16.
    let threads = num_threads().min(items.size_hint().1.unwrap_or(usize::MAX));
    if threads <= 1 {
        let mut s = init();
        for item in items {
            f(&mut s, item);
        }
        return;
    }
    let queue = Mutex::new(items);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut s = init();
                loop {
                    // the guard is dropped before `f` runs.
                    let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                    match next {
                        Some(item) => f(&mut s, item),
                        None => break,
                    }
                }
            });
        }
    });
}

/// `[start, end)` ranges covering `0..n` in steps of `chunk`.
pub fn ranges(n: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> + Send {
    let chunk = chunk.max(1);
    (0..n).step_by(chunk).map(move |s| (s, (s + chunk).min(n)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_item_runs_exactly_once() {
        let total = AtomicU64::new(0);
        let calls = AtomicU64::new(0);
        for_each(
            ranges(10_007, 64),
            || (),
            |_, (s, e)| {
                calls.fetch_add(1, Ordering::Relaxed);
                total.fetch_add((s..e).map(|i| i as u64).sum::<u64>(), Ordering::Relaxed);
            },
        );
        assert_eq!(total.into_inner(), (0..10_007u64).sum::<u64>());
        assert_eq!(calls.into_inner(), 10_007u64.div_ceil(64));
    }

    #[test]
    fn disjoint_mutable_chunks() {
        let mut out = vec![0u32; 1000];
        for_each(
            out.chunks_mut(37).enumerate(),
            || (),
            |_, (ci, chunk)| {
                for (j, v) in chunk.iter_mut().enumerate() {
                    *v = (ci * 37 + j) as u32;
                }
            },
        );
        assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32));
    }
}
