# filtered search: exact scan vs graph walk

hnsw m=16 ef_construction=200, ef=64, sift vectors, 1000 queries, k=10, 16 threads. the filter is a random subset of ids; ground truth is exact search over that subset. each row forces one path.

## n = 1,000,000

| filter keeps | allowed | exact scan qps | graph qps | graph recall |
|---|---:|---:|---:|---:|
| 0.1% | 1,000 | **74,557** | 78 | 1.000 |
| 0.5% | 5,000 | **14,398** | 294 | 1.000 |
| 1% | 10,000 | **6,709** | 528 | 0.999 |
| 2% | 20,000 | **2,711** | 953 | 1.000 |
| 5% | 50,000 | 981 | **1,974** | 0.999 |
| 10% | 100,000 | 534 | **3,363** | 0.998 |
| 30% | 300,000 | 146 | **7,874** | 0.990 |

## n = 100,000

| filter keeps | allowed | exact scan qps | graph qps | graph recall |
|---|---:|---:|---:|---:|
| 2% | 2,000 | **41,635** | 1,795 | 1.000 |
| 5% | 5,000 | **21,815** | 4,040 | 1.000 |
| 10% | 10,000 | **8,344** | 7,023 | 1.000 |
| 20% | 20,000 | 3,613 | **11,890** | 0.999 |
| 40% | 40,000 | 1,982 | **19,067** | 0.997 |

graph search keeps its recall under a filter but not its speed: it has to walk through ~1/f rejected nodes for every accepted one. the exact scan costs one distance per allowed vector. so the crossover is at a fixed multiple of sqrt(n), not a fixed percentage: ~10k allowed at n=100k, ~30k at n=1m. petrel switches at `allowed <= 32 * sqrt(n)`.
