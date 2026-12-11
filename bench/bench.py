"""recall vs throughput on ann-benchmarks datasets.

    python bench/bench.py --dataset sift-128-euclidean
    python bench/bench.py --dataset glove-100-angular --indexes hnsw
    PETREL_FORCE_SCALAR=1 python bench/bench.py --libs petrel --indexes flat --queries 1000

datasets are the hdf5 files from https://ann-benchmarks.com (train / test /
neighbors). put them in bench/data/ or pass --path. faiss and hnswlib are
optional; libraries that aren't installed are skipped.

every library gets the same data, the same thread count and the same build
parameters. qps is the whole query set as one batch (best of 3), so it
measures throughput, not single-query latency.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "python"))

import petrel  # noqa: E402

try:
    import faiss
except ImportError:
    faiss = None
try:
    import hnswlib
except ImportError:
    hnswlib = None

HNSW_M, HNSW_EFC = 16, 200
EF_SWEEP = [16, 32, 64, 128, 256, 512]
IVF_NLIST = 1024


def ivf_m(d):
    """pq bytes per vector: 16 if it divides dim, else the closest divisor."""
    return min((m for m in range(1, d + 1) if d % m == 0), key=lambda m: (abs(m - 16), m))
NPROBE_SWEEP = [4, 8, 16, 32, 64, 128]


def load(path):
    import h5py

    with h5py.File(path, "r") as f:
        metric = f.attrs.get("distance", "euclidean")
        if isinstance(metric, bytes):
            metric = metric.decode()
        x = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        q = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        gt = f["neighbors"][:]
    return x, q, gt, {"euclidean": "l2", "angular": "cosine"}[metric]


def recall(ids, gt, k):
    gt = gt[:, :k]
    return float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(ids[:, :k], gt)]) / k)


def timed(fn, repeat=3):
    fn()  # warm caches and page in the index
    best = float("inf")
    out = None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def build(fn):
    t = time.perf_counter()
    obj = fn()
    return time.perf_counter() - t, obj


def row(lib, index, param, rec, qps, build_s=None, mem=None):
    return {"lib": lib, "index": index, "param": param, "recall": rec, "qps": qps, "build_s": build_s, "mem_mb": mem}


def run_petrel(x, q, gt, metric, k, indexes):
    out = []
    d = x.shape[1]
    if "hnsw" in indexes:
        bs, ix = build(lambda: _petrel_hnsw(x, metric))
        mem = ix.memory_bytes / 2**20
        for ef in EF_SWEEP:
            s, (_, ids) = timed(lambda: ix.search(q, k, ef=ef))
            out.append(row("petrel", "hnsw", f"ef={ef}", recall(ids, gt, k), len(q) / s, bs, mem))
        ix.close()
    if "ivfpq" in indexes:
        bs, ix = build(lambda: _petrel_ivfpq(x, metric))
        mem_pq = (ix.memory_bytes - x.nbytes) / 2**20
        for npb in NPROBE_SWEEP:
            s, (_, ids) = timed(lambda: ix.search(q, k, nprobe=npb))
            out.append(row("petrel", "ivfpq", f"nprobe={npb}", recall(ids, gt, k), len(q) / s, bs, mem_pq))
        for npb in NPROBE_SWEEP:
            s, (_, ids) = timed(lambda: ix.search(q, k, nprobe=npb, rerank=10))
            out.append(row("petrel", "ivfpq+rerank", f"nprobe={npb}", recall(ids, gt, k), len(q) / s, bs,
                           ix.memory_bytes / 2**20))
        ix.close()
    if "flat" in indexes:
        ix = petrel.Flat(d, metric)
        ix.add(x)
        s, (_, ids) = timed(lambda: ix.search(q, k), repeat=1)
        out.append(row("petrel", "flat", "-", recall(ids, gt, k), len(q) / s, None, ix.memory_bytes / 2**20))
    return out


def _petrel_hnsw(x, metric):
    ix = petrel.HNSW(x.shape[1], metric, m=HNSW_M, ef_construction=HNSW_EFC)
    ix.add(x)
    return ix


def _petrel_ivfpq(x, metric):
    ix = petrel.IVFPQ(x.shape[1], nlist=IVF_NLIST, m=ivf_m(x.shape[1]), metric=metric, keep_vectors=True)
    ix.train(x)
    ix.add(x)
    return ix


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def run_faiss(x, q, gt, metric, k, indexes):
    out = []
    d = x.shape[1]
    fm = faiss.METRIC_L2
    if metric == "cosine":
        x, q, fm = _unit(x), _unit(q), faiss.METRIC_INNER_PRODUCT
    if "hnsw" in indexes:
        def mk():
            ix = faiss.IndexHNSWFlat(d, HNSW_M, fm)
            ix.hnsw.efConstruction = HNSW_EFC
            ix.add(x)
            return ix

        bs, ix = build(mk)
        for ef in EF_SWEEP:
            ix.hnsw.efSearch = ef
            s, (_, ids) = timed(lambda: ix.search(q, k))
            out.append(row("faiss", "hnsw", f"ef={ef}", recall(ids, gt, k), len(q) / s, bs))
    if "ivfpq" in indexes:
        def mk():
            quant = faiss.IndexFlat(d, fm)
            ix = faiss.IndexIVFPQ(quant, d, IVF_NLIST, ivf_m(d), 8, fm)
            ix.train(x)
            ix.add(x)
            return ix

        bs, ix = build(mk)
        for npb in NPROBE_SWEEP:
            ix.nprobe = npb
            s, (_, ids) = timed(lambda: ix.search(q, k))
            out.append(row("faiss", "ivfpq", f"nprobe={npb}", recall(ids, gt, k), len(q) / s, bs))
    if "flat" in indexes:
        ix = faiss.IndexFlat(d, fm)
        ix.add(x)
        s, (_, ids) = timed(lambda: ix.search(q, k), repeat=1)
        out.append(row("faiss", "flat", "-", recall(ids, gt, k), len(q) / s))
    return out


def run_hnswlib(x, q, gt, metric, k, indexes, threads):
    if "hnsw" not in indexes:
        return []
    out = []
    space = {"l2": "l2", "cosine": "cosine"}[metric]

    def mk():
        ix = hnswlib.Index(space=space, dim=x.shape[1])
        ix.init_index(max_elements=len(x), M=HNSW_M, ef_construction=HNSW_EFC)
        ix.set_num_threads(threads)
        ix.add_items(x)
        return ix

    bs, ix = build(mk)
    for ef in EF_SWEEP:
        ix.set_ef(max(ef, k))
        s, (ids, _) = timed(lambda: ix.knn_query(q, k=k, num_threads=threads))
        out.append(row("hnswlib", "hnsw", f"ef={ef}", recall(ids, gt, k), len(q) / s, bs))
    return out


def table(rows):
    lines = ["| lib | index | param | recall@10 | qps | build s | mem mb |", "|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        b = f"{r['build_s']:.1f}" if r["build_s"] is not None else "-"
        m = f"{r['mem_mb']:.0f}" if r["mem_mb"] is not None else "-"
        lines.append(f"| {r['lib']} | {r['index']} | {r['param']} | {r['recall']:.3f} | {r['qps']:,.0f} | {b} | {m} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sift-128-euclidean")
    ap.add_argument("--path", help="hdf5 file; defaults to bench/data/<dataset>.hdf5")
    ap.add_argument("--libs", default="petrel,faiss,hnswlib")
    ap.add_argument("--indexes", default="hnsw,ivfpq")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--queries", type=int, default=0, help="use only the first n queries")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    path = Path(args.path or ROOT / "data" / f"{args.dataset}.hdf5")
    if not path.exists():
        sys.exit(f"missing {path}\ndownload it: curl -o {path} http://ann-benchmarks.com/{args.dataset}.hdf5")
    x, q, gt, metric = load(path)
    if args.queries:
        q, gt = q[: args.queries], gt[: args.queries]
    libs = args.libs.split(",")
    indexes = args.indexes.split(",")

    petrel.set_num_threads(args.threads)
    if faiss is not None:
        faiss.omp_set_num_threads(args.threads)
    print(f"{args.dataset}: {len(x):,} x {x.shape[1]}, {len(q):,} queries, {metric}, "
          f"{args.threads} threads, petrel kernels {petrel.simd()}, ivf-pq m={ivf_m(x.shape[1])}", flush=True)

    rows = []
    if "petrel" in libs:
        rows += run_petrel(x, q, gt, metric, args.k, indexes)
    if "faiss" in libs and faiss is not None:
        rows += run_faiss(x, q, gt, metric, args.k, indexes)
    if "hnswlib" in libs and hnswlib is not None:
        rows += run_hnswlib(x, q, gt, metric, args.k, indexes, args.threads)

    print(table(rows))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = f"{args.dataset}-t{args.threads}" + ("-scalar" if os.environ.get("PETREL_FORCE_SCALAR") else "")
    (out / f"{tag}.json").write_text(json.dumps({"dataset": args.dataset, "threads": args.threads,
                                                 "simd": petrel.simd(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
