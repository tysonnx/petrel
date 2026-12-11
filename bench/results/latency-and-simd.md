# single-query latency

`python bench/latency.py`: sift1m, hnsw m=16 ef_construction=200, 2000 queries sent one at a time from python, 1 thread. includes the python -> ctypes call.

| ef | recall@10 | p50 us | p99 us |
|---|---:|---:|---:|
| 32 | 0.882 | 177 | 537 |
| 64 | 0.952 | 278 | 633 |
| 128 | 0.984 | 456 | 1195 |
| 256 | 0.994 | 826 | 1908 |

# avx2 vs scalar kernels

`PETREL_FORCE_SCALAR=0|1 python bench/bench.py --libs petrel --indexes flat,hnsw --queries 1000`, 16 threads. the scalar path is plain rust with four accumulators, which llvm still auto-vectorizes to sse.

| | avx2+fma | scalar | speedup |
|---|---:|---:|---:|
| flat scan, qps | 377 | 165 | 2.3x |
| hnsw ef=64, qps | 25,455 | 23,072 | 1.10x |
| hnsw build, s | 80.4 | 95.0 | 1.18x |

the flat scan is pure arithmetic, so the kernel is the whole story. graph search spends most of its time waiting on memory for the next neighbor, so a faster kernel helps much less there.
