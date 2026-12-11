# sift1m, all libraries

`python bench/bench.py --dataset sift-128-euclidean`, 16 threads, ryzen 7 7730u laptop (zen 3, 8c/16t, 15 w), 15 gb ram, windows 11. one run, final code.

sift-128-euclidean: 1,000,000 x 128, 10,000 queries, l2, 16 threads, petrel kernels avx2+fma
| lib | index | param | recall@10 | qps | build s | mem mb |
|---|---|---|---:|---:|---:|---:|
| petrel | hnsw | ef=16 | 0.794 | 80,975 | 78.8 | 637 |
| petrel | hnsw | ef=32 | 0.897 | 49,936 | 78.8 | 637 |
| petrel | hnsw | ef=64 | 0.959 | 28,732 | 78.8 | 637 |
| petrel | hnsw | ef=128 | 0.987 | 15,966 | 78.8 | 637 |
| petrel | hnsw | ef=256 | 0.995 | 8,978 | 78.8 | 637 |
| petrel | hnsw | ef=512 | 0.998 | 5,166 | 78.8 | 637 |
| petrel | ivfpq | nprobe=4 | 0.486 | 45,917 | 55.6 | 36 |
| petrel | ivfpq | nprobe=8 | 0.535 | 28,911 | 55.6 | 36 |
| petrel | ivfpq | nprobe=16 | 0.559 | 17,611 | 55.6 | 36 |
| petrel | ivfpq | nprobe=32 | 0.568 | 9,544 | 55.6 | 36 |
| petrel | ivfpq | nprobe=64 | 0.571 | 5,115 | 55.6 | 36 |
| petrel | ivfpq | nprobe=128 | 0.571 | 2,672 | 55.6 | 36 |
| petrel | ivfpq+rerank | nprobe=4 | 0.701 | 35,969 | 55.6 | 524 |
| petrel | ivfpq+rerank | nprobe=8 | 0.836 | 24,830 | 55.6 | 524 |
| petrel | ivfpq+rerank | nprobe=16 | 0.922 | 14,729 | 55.6 | 524 |
| petrel | ivfpq+rerank | nprobe=32 | 0.963 | 8,823 | 55.6 | 524 |
| petrel | ivfpq+rerank | nprobe=64 | 0.976 | 4,876 | 55.6 | 524 |
| petrel | ivfpq+rerank | nprobe=128 | 0.979 | 2,607 | 55.6 | 524 |
| faiss | hnsw | ef=16 | 0.808 | 62,493 | 124.2 | - |
| faiss | hnsw | ef=32 | 0.911 | 38,910 | 124.2 | - |
| faiss | hnsw | ef=64 | 0.967 | 22,343 | 124.2 | - |
| faiss | hnsw | ef=128 | 0.990 | 12,394 | 124.2 | - |
| faiss | hnsw | ef=256 | 0.997 | 6,817 | 124.2 | - |
| faiss | hnsw | ef=512 | 0.999 | 3,609 | 124.2 | - |
| faiss | ivfpq | nprobe=4 | 0.486 | 38,258 | 27.8 | - |
| faiss | ivfpq | nprobe=8 | 0.538 | 23,329 | 27.8 | - |
| faiss | ivfpq | nprobe=16 | 0.561 | 13,578 | 27.8 | - |
| faiss | ivfpq | nprobe=32 | 0.570 | 7,211 | 27.8 | - |
| faiss | ivfpq | nprobe=64 | 0.572 | 3,766 | 27.8 | - |
| faiss | ivfpq | nprobe=128 | 0.573 | 1,901 | 27.8 | - |
| hnswlib | hnsw | ef=16 | 0.801 | 64,849 | 113.7 | - |
| hnswlib | hnsw | ef=32 | 0.903 | 38,888 | 113.7 | - |
| hnswlib | hnsw | ef=64 | 0.963 | 22,790 | 113.7 | - |
| hnswlib | hnsw | ef=128 | 0.989 | 12,385 | 113.7 | - |
| hnswlib | hnsw | ef=256 | 0.997 | 6,983 | 113.7 | - |
| hnswlib | hnsw | ef=512 | 0.999 | 3,868 | 113.7 | - |
