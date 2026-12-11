"""single-query latency: one query per call, one thread, timed from python.

    python bench/latency.py --dataset sift-128-euclidean

this is the number an online service sees per request, python call overhead
included. bench.py measures batch throughput instead.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "python"))
sys.path.insert(0, str(ROOT))

import petrel  # noqa: E402
from bench import load, recall  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sift-128-euclidean")
    ap.add_argument("--queries", type=int, default=2000)
    args = ap.parse_args()
    x, q, gt, metric = load(ROOT / "data" / f"{args.dataset}.hdf5")
    q, gt = q[: args.queries], gt[: args.queries]

    ix = petrel.HNSW(x.shape[1], metric, m=16, ef_construction=200)
    ix.add(x)  # build with every core
    petrel.set_num_threads(1)

    print(f"{args.dataset}, {len(q)} queries one at a time, 1 thread")
    print("| ef | recall@10 | p50 us | p99 us |")
    print("|---|---:|---:|---:|")
    for ef in (32, 64, 128, 256):
        lat = np.empty(len(q))
        ids = np.empty((len(q), 10), dtype=np.int64)
        for i in range(len(q)):
            t = time.perf_counter()
            _, ids[i] = ix.search(q[i], 10, ef=ef)
            lat[i] = time.perf_counter() - t
        p50, p99 = np.percentile(lat * 1e6, [50, 99])
        print(f"| {ef} | {recall(ids, gt, 10):.3f} | {p50:.0f} | {p99:.0f} |")


if __name__ == "__main__":
    main()
