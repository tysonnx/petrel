# glove-100-angular

1,183,514 x 100 word vectors, 10,000 queries, cosine, recall@10 against the dataset's ground truth. ryzen 7 7730u (8c/16t), 16 threads, windows 11. hnsw m=16 ef_construction=200 for all three libraries; ivf-pq nlist=1024, m=20 (5-dim subspaces), rerank=10. qps is all queries as one batch, best of 3.

glove is much harder than sift: the vectors are spread out and neighbors are far apart, so every library needs a far bigger `ef` for the same recall.

| lib | index | param | recall@10 | qps | build s | mem mb |
|---|---|---|---:|---:|---:|---:|
| petrel | hnsw | ef=16 | 0.558 | 59,422 | 142.5 | 627 |
| petrel | hnsw | ef=32 | 0.671 | 37,452 | 142.5 | 627 |
| petrel | hnsw | ef=64 | 0.762 | 21,001 | 142.5 | 627 |
| petrel | hnsw | ef=128 | 0.831 | 12,371 | 142.5 | 627 |
| petrel | hnsw | ef=256 | 0.884 | 6,830 | 142.5 | 627 |
| petrel | hnsw | ef=512 | 0.925 | 3,658 | 142.5 | 627 |
| petrel | ivfpq | nprobe=4 | 0.388 | 27,769 | 80.2 | 28 |
| petrel | ivfpq | nprobe=8 | 0.425 | 17,189 | 80.2 | 28 |
| petrel | ivfpq | nprobe=16 | 0.452 | 9,828 | 80.2 | 28 |
| petrel | ivfpq | nprobe=32 | 0.469 | 5,267 | 80.2 | 28 |
| petrel | ivfpq | nprobe=64 | 0.480 | 2,590 | 80.2 | 28 |
| petrel | ivfpq | nprobe=128 | 0.488 | 1,466 | 80.2 | 28 |
| petrel | ivfpq+rerank | nprobe=4 | 0.614 | 23,217 | 80.2 | 479 |
| petrel | ivfpq+rerank | nprobe=8 | 0.703 | 14,913 | 80.2 | 479 |
| petrel | ivfpq+rerank | nprobe=16 | 0.774 | 9,184 | 80.2 | 479 |
| petrel | ivfpq+rerank | nprobe=32 | 0.827 | 5,128 | 80.2 | 479 |
| petrel | ivfpq+rerank | nprobe=64 | 0.864 | 2,727 | 80.2 | 479 |
| petrel | ivfpq+rerank | nprobe=128 | 0.891 | 1,439 | 80.2 | 479 |
| faiss | hnsw | ef=16 | 0.564 | 48,219 | 214.7 | - |
| faiss | hnsw | ef=32 | 0.675 | 31,570 | 214.7 | - |
| faiss | hnsw | ef=64 | 0.764 | 17,974 | 214.7 | - |
| faiss | hnsw | ef=128 | 0.832 | 9,526 | 214.7 | - |
| faiss | hnsw | ef=256 | 0.882 | 5,058 | 214.7 | - |
| faiss | hnsw | ef=512 | 0.921 | 2,679 | 214.7 | - |
| faiss | ivfpq | nprobe=4 | 0.395 | 22,568 | 28.3 | - |
| faiss | ivfpq | nprobe=8 | 0.427 | 14,759 | 28.3 | - |
| faiss | ivfpq | nprobe=16 | 0.448 | 6,806 | 28.3 | - |
| faiss | ivfpq | nprobe=32 | 0.461 | 4,707 | 28.3 | - |
| faiss | ivfpq | nprobe=64 | 0.468 | 2,399 | 28.3 | - |
| faiss | ivfpq | nprobe=128 | 0.473 | 1,415 | 28.3 | - |
| hnswlib | hnsw | ef=16 | 0.561 | 57,047 | 166.7 | - |
| hnswlib | hnsw | ef=32 | 0.672 | 34,443 | 166.7 | - |
| hnswlib | hnsw | ef=64 | 0.761 | 20,914 | 166.7 | - |
| hnswlib | hnsw | ef=128 | 0.832 | 11,812 | 166.7 | - |
| hnswlib | hnsw | ef=256 | 0.885 | 6,488 | 166.7 | - |
| hnswlib | hnsw | ef=512 | 0.926 | 3,459 | 166.7 | - |

mem mb is petrel's own `memory_bytes()` (2^20 bytes). the other libraries don't report it the same way, so it's left out.

reproduce:

```sh
curl -o bench/data/glove-100-angular.hdf5 http://ann-benchmarks.com/glove-100-angular.hdf5
python bench/bench.py --dataset glove-100-angular
```
