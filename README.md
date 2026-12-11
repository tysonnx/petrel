# petrel

zero-dependency vector search in rust, with a python package and a c abi on top. hnsw and ivf-pq, avx2 distance kernels, parallel builds, checksummed index files. no crates, just `std`. the python side only needs numpy.

kestrel and kvpage are about serving the model. petrel is the retrieval half: given a million embeddings, return the 10 nearest in under 300 microseconds, and know exactly what recall you're paying for that speed.

```
                 python (numpy in, numpy out)         c / c++ (include/petrel.h)
                              │ ctypes, gil released         │
                              └──────────────┬───────────────┘
                                     c abi (src/ffi.rs)
                     status codes · last_error · catch_unwind at the edge
                                             │
             ┌───────────────────────────────┼───────────────────────────────┐
           flat                            hnsw                           ivf-pq
     blocked exact scan          layered graph, parallel insert      k-means cells + pq codes
       (ground truth)            per-node locks, lock-free reads    adc lookup tables, rerank
             └───────────────────────────────┼───────────────────────────────┘
                         distance kernels: avx2+fma / scalar, picked at runtime
                         k-means++ · thread pool on std::thread::scope · crc32 io
```

## numbers

two datasets from [ann-benchmarks](https://github.com/erikbern/ann-benchmarks). sift1m: 1m x 128 float vectors, 10k queries, l2, recall@10 against the dataset's ground truth. ryzen 7 7730u laptop (8c/16t, 15 w), 16 threads, windows 11. every library gets the same data, threads and build parameters. qps is all 10k queries as one batch, best of 3. full tables in [bench/results/](bench/results/).

**hnsw** (m=16, ef_construction=200)

| ef | petrel | | faiss | | hnswlib | |
|---:|---:|---:|---:|---:|---:|---:|
| | recall | qps | recall | qps | recall | qps |
| 16 | 0.794 | **80,975** | 0.808 | 62,493 | 0.801 | 64,849 |
| 32 | 0.897 | **49,936** | 0.911 | 38,910 | 0.903 | 38,888 |
| 64 | 0.959 | **28,732** | 0.967 | 22,343 | 0.963 | 22,790 |
| 128 | 0.987 | **15,966** | 0.990 | 12,394 | 0.989 | 12,385 |
| 256 | 0.995 | **8,978** | 0.997 | 6,817 | 0.997 | 6,983 |
| 512 | 0.998 | **5,166** | 0.999 | 3,609 | 0.999 | 3,868 |
| build | | **78.8 s** | | 124.2 s | | 113.7 s |

- **1.25–1.4x the throughput** of faiss and hnswlib at the same `ef`, and a **1.4–1.6x faster build**.
- recall at the same `ef` is a hair lower (0.959 vs 0.963–0.967 at ef=64), so the fair comparison is at equal recall: petrel reaches 0.987 at 16.0k qps, hnswlib 0.989 at 12.4k.
- 637 mb, of which 488 mb is the vectors themselves (mb here means 2^20 bytes, as in the tables).
- one query at a time from python on one thread: **278 us p50** at ef=64 (0.952 recall), 456 us at ef=128. [details](bench/results/latency-and-simd.md).

**ivf-pq** (nlist=1024, m=16 bytes per vector)

| nprobe | petrel | | faiss | | petrel + rerank 10 | |
|---:|---:|---:|---:|---:|---:|---:|
| | recall | qps | recall | qps | recall | qps |
| 8 | 0.535 | **28,911** | 0.538 | 23,329 | 0.836 | 24,830 |
| 16 | 0.559 | **17,611** | 0.561 | 13,578 | 0.922 | 14,729 |
| 32 | 0.568 | **9,544** | 0.570 | 7,211 | 0.963 | 8,823 |
| 64 | 0.571 | **5,115** | 0.572 | 3,766 | 0.976 | 4,876 |
| build | | 55.6 s | | **27.8 s** | | |

- same recall as faiss (same algorithm), **1.2–1.4x the qps**. faiss trains its k-means on blas and builds 2x faster; mine is a plain loop.
- **36 mb instead of 488 mb** of raw floats (16 mb codes, 4 mb ids, 16 mb precomputed tables).
- pq on its own tops out around 0.57 recall@10 on sift, in both libraries. that's the quantizer, not the code. `rerank=10` re-scores 100 candidates against the raw vectors and gets 0.963 at nprobe=32, at the cost of keeping those vectors (524 mb).

**glove-100** (1.18m x 100, cosine, same machine and settings, ivf-pq m=20). a harder dataset where the gap to hnswlib closes:

| ef | petrel | | faiss | | hnswlib | |
|---:|---:|---:|---:|---:|---:|---:|
| | recall | qps | recall | qps | recall | qps |
| 64 | 0.762 | **21,001** | 0.764 | 17,974 | 0.761 | 20,914 |
| 128 | 0.831 | **12,371** | 0.832 | 9,526 | 0.832 | 11,812 |
| 512 | 0.925 | **3,658** | 0.921 | 2,679 | 0.926 | 3,459 |
| build | | **142.5 s** | | 214.7 s | | 166.7 s |

- basically tied with hnswlib on search (1.0–1.06x), 1.2–1.4x faster than faiss, and the fastest build of the three. recall at each `ef` matches within 0.004.
- i haven't pinned down why the sift lead doesn't carry over. glove needs much longer graph walks for the same recall, so more of the time is cache misses that every implementation pays the same.
- ivf-pq: 1.04–1.44x faiss's qps at the same or slightly better recall. full table in [bench/results/glove100.md](bench/results/glove100.md).

**simd.** avx2+fma vs the scalar path: flat scan 2.3x, hnsw search 1.1x, hnsw build 1.18x. graph search mostly waits on memory, which is why it got software prefetch (+5–14% qps) rather than a fancier kernel.

reproduce:

```sh
curl -o bench/data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
pip install numpy h5py faiss-cpu hnswlib
cargo build --release
python bench/bench.py --dataset sift-128-euclidean
python bench/bench.py --dataset glove-100-angular   # after downloading glove-100-angular.hdf5 the same way
python bench/latency.py
```

## how it works

**distance kernels** ([src/distance.rs](src/distance.rs)). squared l2 and dot product, 32 floats per iteration across four independent fma accumulators so the adds don't serialize on latency. picked once at startup with `is_x86_feature_detected!`, scalar fallback everywhere else (arm, old x86, or `PETREL_FORCE_SCALAR=1`). internally every metric is "smaller is better": l2 is squared distance, inner product is `-dot`, and cosine normalizes on the way in and becomes inner product. scores flip back to similarity at the api edge.

**hnsw** ([src/hnsw.rs](src/hnsw.rs)). the layered graph from malkov & yashunin. level-0 links for all nodes sit in one flat array of fixed `2m + 1` slots (`[count, ids...]`), so the hop that dominates search is a single contiguous read. the few nodes on upper levels get a small boxed array each. neighbor selection uses the paper's heuristic (keep a candidate only if it's closer to the new node than to anything already kept) which is what keeps recall up on clustered data.

the build is parallel. links are `AtomicU32`, every node has a mutex, and at most one node lock is held at a time, so it can't deadlock. the subtle part: while node `q` is being inserted, another thread can pick `q` as its neighbor and write itself into `q`'s list before `q` writes that list. overwriting it drops the edge in one direction. merging instead took recall on clustered test data from 0.957 to 0.998. search takes `&self` and add takes `&mut self`, so the compiler guarantees they never overlap and search reads links with no locks at all.

**ivf-pq** ([src/ivfpq.rs](src/ivfpq.rs), [src/pq.rs](src/pq.rs)). k-means splits space into `nlist` cells. each vector is stored in its cell as a product-quantized code of its residual (vector minus centroid): 128 floats (512 bytes) become 16 bytes. search ranks cells, then scores every code in the `nprobe` closest with a `16 x 256` lookup table: 16 loads and adds per vector. the trick is building that table cheaply. for l2, `||q - c - r||^2` splits into `||q - c||^2` (already computed when ranking cells), `||r||^2 + 2<c, r>` (depends only on the cell, so it's precomputed at train time) and `-2<q, r>` (depends only on the query, so it's computed once). each probe then costs 4096 adds instead of 32k multiply-adds, which made ivf-pq 1.6–2.5x faster and is what puts it ahead of faiss. inner product needs no precompute: its table is per-query from the start. `keep_vectors=True` stores the raw vectors as well and re-scores the top `k * rerank` candidates exactly, which recovers most of the recall pq loses.

**k-means** ([src/kmeans.rs](src/kmeans.rs)). k-means++ seeding (costs the same as one lloyd step, avoids two seeds landing in one cluster), parallel assignment, empty clusters split the biggest one, training capped at 256 points per centroid like faiss.

**flat** ([src/flat.rs](src/flat.rs)). exact scan, but each worker takes 32 queries and walks the data in 256 kb blocks, scanning every query against a block before moving on. each block comes from dram once per 32 queries instead of once per query.

**ids and deletes** ([src/lib.rs](src/lib.rs), [src/bitset.rs](src/bitset.rs)). every index stores vectors in slots `0..n`. if you never pass ids, slot = id and nothing extra is kept. the first time you pass ids that don't line up with slots, the index builds a slot -> id array and an id -> slot hash map (about 24 bytes per vector). `remove` clears a bit in a live bitset; the vector stays in place and hnsw keeps routing through it, so graph quality doesn't degrade, it just never shows up in results. memory comes back only when you rebuild.

**filtered search.** a filter becomes a bitset over slots. hnsw walks the graph as usual but only lets allowed nodes into the result list, so it can pass through filtered-out regions to reach allowed ones. that works well when a decent share of the index is allowed and badly when almost nothing is: the walk has to visit lots of nodes to find a few allowed ones. below `32 * sqrt(n)` allowed ids (about 32k at n=1m) petrel skips the index and scans the allowed vectors exactly, which is both faster there and exact. the threshold comes from measuring both paths on sift ([bench/results/filters.md](bench/results/filters.md)): at 1k allowed out of 1m, the scan does 74.6k qps and the graph walk 78.

**file format** ([src/io.rs](src/io.rs)). `PTRL | version | kind | payload | ids | crc32`, little endian. the ids section (version 2) holds the custom id table and live bitset if there are any; version 1 files still load. written to `path.tmp` then renamed, so a crash mid-save leaves the old file. on load the crc is checked first, every length is bounds-checked before allocating, and every graph link and list id is range-checked, so a corrupt file is an error, not an out-of-bounds read later.

**c abi** ([src/ffi.rs](src/ffi.rs), [include/petrel.h](include/petrel.h)). opaque handles, integer status codes, `petrel_last_error()` per thread, `catch_unwind` on every entry point so a panic becomes `PETREL_ERR_PANIC` instead of unwinding into c or python. searches on one index are safe from many threads at once.

## use it

python:

```sh
pip install petrel-ann   # wheels for linux x86_64/arm64, windows x64, mac arm64. import name is petrel
pip install .            # from a checkout: runs cargo build --release and bundles the library
```

```python
import numpy as np, petrel

x = np.random.rand(100_000, 128).astype(np.float32)

ix = petrel.HNSW(dim=128, metric="l2", m=16, ef_construction=200)
ix.add(x)                                   # ids are 0..n-1, in order
scores, ids = ix.search(x[:5], k=10, ef=64) # (5, 10) each
ix.save("vectors.petrel")
ix = petrel.load("vectors.petrel")          # comes back as an HNSW

pq = petrel.IVFPQ(dim=128, nlist=1024, m=16, keep_vectors=True)
pq.train(x)
pq.add(x)
scores, ids = pq.search(x[:5], k=10, nprobe=32, rerank=10)
```

your own ids, deletes and filters work the same on every index type:

```python
ix = petrel.HNSW(dim=128)
ix.add(x, ids=doc_ids)                      # any int64 >= 0, unique
ix.remove([17, 42])                         # returns how many were there
42 in ix                                    # False
ix.add(new_vec, ids=[42])                   # re-adding an id is how you update it
scores, ids = ix.search(q, k=10, filter=allowed_ids)  # only ids in allowed_ids come back
```

ids you pass are what search returns, and they survive `save` / `load`. without `ids=` they count up from 0, and the index keeps no id table at all. a filter is a list or array of ids; unknown ids in it are ignored, and an empty filter returns nothing.

metrics: `"l2"` (scores are squared distance, lower is better), `"ip"` and `"cosine"` (scores are similarity, higher is better). rows with fewer than `k` results are padded with id `-1`. `petrel.set_num_threads(n)` caps the threads per call.

rust: `petrel::Index::{flat, hnsw, ivfpq}` with `add`, `add_with_ids`, `remove`, `train`, `search`, `search_filtered`, `save`, `load`.

c / c++:

```sh
cargo build --release
# linux / mac
g++ -std=c++17 -O2 -Iinclude examples/cpp/search.cpp -Ltarget/release -lpetrel -o search
LD_LIBRARY_PATH=target/release ./search
# windows (zig or clang)
zig c++ -std=c++17 -O2 -target x86_64-windows-gnu -Iinclude examples/cpp/search.cpp target/release/petrel.dll.lib -o search.exe
```

## test

```sh
cargo test --release                        # 49 tests: kernels, k-means, pq, graph invariants, recall, ids, deletes, filters, file corruption, c abi
PETREL_FORCE_SCALAR=1 cargo test --release  # same, without avx2
cargo build --release && pytest             # 29 tests: numpy parity, recall, ids, filters, save/load, threads, errors
```

ci runs both on linux, windows and macos (arm, so the scalar path gets real coverage), plus the c++ example.

## limits

- deletes are tombstones. removed vectors keep their memory (and hnsw keeps using them for routing) until you rebuild the index.
- filters are id lists, not metadata queries. keep your metadata elsewhere and turn the query into ids.
- one index has to fit in ram, no mmap yet.
- hnsw build is not bit-for-bit deterministic with more than one thread (insert order races). `set_num_threads(1)` makes it deterministic.
- ivf-pq uses 8-bit codes only (256 centroids per subspace), and `dim` must be divisible by `m`.
- no gpu path. faiss-gpu exists if you need it.
- no wheels for intel macs or musl linux yet. `pip install petrel-ann` falls back to building from source there, which needs rust 1.88+.

## layout

```
src/distance.rs   kernels, metrics
src/hnsw.rs       graph index
src/ivfpq.rs      inverted file + pq
src/pq.rs         product quantizer, adc
src/kmeans.rs     k-means++ / lloyd
src/flat.rs       exact search
src/bitset.rs     live / filter bitsets
src/lib.rs        Index: ids, deletes, filters, save/load
src/io.rs         file format, crc32
src/ffi.rs        c abi
src/par.rs        work sharing on std::thread::scope
include/petrel.h  c header
python/petrel/    python package (ctypes)
bench/bench.py    recall / qps against faiss and hnswlib
examples/cpp/     c++ usage
```

mit license.
