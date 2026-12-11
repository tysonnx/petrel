"""petrel: vector search backed by a rust core.

    import numpy as np, petrel

    ix = petrel.HNSW(dim=128, m=16, ef_construction=200)
    ix.add(vectors)                     # (n, 128), ids are 0..n-1
    scores, ids = ix.search(queries, k=10, ef=64)

scores are squared l2 for metric="l2" (lower is better) and similarity for
"ip" / "cosine" (higher is better). rows with fewer than k hits are padded
with id -1.
"""

import ctypes
import os

import numpy as np

from . import _native
from ._native import lib

__all__ = [
    "Flat",
    "HNSW",
    "IVFPQ",
    "Index",
    "PetrelError",
    "NotTrainedError",
    "load",
    "set_num_threads",
    "num_threads",
    "simd",
]

__version__ = lib.petrel_version().decode()

_METRICS = {"l2": 0, "ip": 1, "cosine": 2}
_METRIC_NAMES = {v: k for k, v in _METRICS.items()}


class PetrelError(RuntimeError):
    pass


class NotTrainedError(PetrelError):
    pass


def _check(code):
    if code == _native.OK:
        return
    msg = _native.last_error()
    if code == _native.ERR_ARG:
        raise ValueError(msg)
    if code == _native.ERR_NOT_TRAINED:
        raise NotTrainedError(msg)
    if code == _native.ERR_IO:
        raise OSError(msg)
    raise PetrelError(msg)


def _metric(name):
    try:
        return _METRICS[name]
    except KeyError:
        raise ValueError(f"metric must be one of {sorted(_METRICS)}, got {name!r}") from None


def _path(path):
    # the rust side takes utf-8 on every platform.
    p = os.fspath(path)
    return p.encode("utf-8") if isinstance(p, str) else p


def _f32p(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class Index:
    """base class. use Flat, HNSW, IVFPQ, or petrel.load()."""

    def __init__(self, handle):
        self._h = handle

    @classmethod
    def _wrap(cls, handle):
        obj = cls.__new__(cls)
        Index.__init__(obj, handle)
        return obj

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._h = None
            try:
                lib.petrel_free(h)
            except (AttributeError, TypeError):
                pass  # interpreter shutdown already tore down ctypes

    def close(self):
        """free the native index now instead of waiting for gc."""
        self.__del__()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def _handle(self):
        if not self._h:
            raise PetrelError("index is closed")
        return self._h

    def __len__(self):
        return int(lib.petrel_len(self._handle))

    @property
    def dim(self):
        return int(lib.petrel_dim(self._handle))

    @property
    def metric(self):
        return _METRIC_NAMES[lib.petrel_metric(self._handle)]

    @property
    def is_trained(self):
        return bool(lib.petrel_is_trained(self._handle))

    @property
    def memory_bytes(self):
        """bytes held by the index: vectors, graph or codes, codebooks."""
        return int(lib.petrel_memory_bytes(self._handle))

    def _rows(self, x, what):
        a = np.ascontiguousarray(x, dtype=np.float32)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.ndim != 2 or a.shape[1] != self.dim:
            raise ValueError(f"{what} must have shape (n, {self.dim}), got {np.shape(x)}")
        return a

    def train(self, x):
        a = self._rows(x, "training data")
        _check(lib.petrel_train(self._handle, _f32p(a), a.shape[0]))

    def add(self, x):
        """append vectors. their ids continue from len(self)."""
        a = self._rows(x, "data")
        _check(lib.petrel_add(self._handle, _f32p(a), a.shape[0]))

    def _search(self, q, k, params):
        if k < 0:
            raise ValueError("k must be >= 0")
        single = np.ndim(q) == 1
        a = self._rows(q, "queries")
        nq = a.shape[0]
        scores = np.empty((nq, k), dtype=np.float32)
        ids = np.empty((nq, k), dtype=np.int64)
        # ctypes drops the gil for the call, so python threads can search in parallel.
        _check(
            lib.petrel_search(
                self._handle,
                _f32p(a),
                nq,
                k,
                ctypes.byref(params) if params is not None else None,
                _f32p(scores),
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
        )
        if single:
            return scores[0], ids[0]
        return scores, ids

    def search(self, q, k=10):
        return self._search(q, k, None)

    def save(self, path):
        """write to disk. the file is checksummed and written atomically."""
        _check(lib.petrel_save(self._handle, _path(path)))

    def __repr__(self):
        if not self._h:
            return f"<{type(self).__name__} closed>"
        return f"<{type(self).__name__} dim={self.dim} metric={self.metric} n={len(self)}>"


class Flat(Index):
    """exact search. use it for ground truth, or when n is small."""

    def __init__(self, dim, metric="l2"):
        h = ctypes.c_void_p()
        _check(lib.petrel_flat_new(dim, _metric(metric), ctypes.byref(h)))
        super().__init__(h)


class HNSW(Index):
    """graph index. m = links per node (memory/recall), ef_construction = build effort."""

    def __init__(self, dim, metric="l2", m=16, ef_construction=200, seed=0):
        h = ctypes.c_void_p()
        _check(lib.petrel_hnsw_new(dim, _metric(metric), m, ef_construction, seed, ctypes.byref(h)))
        super().__init__(h)

    def search(self, q, k=10, ef=64):
        """ef is the search-time candidate list size; raise it for recall."""
        return self._search(q, k, _native.SearchParams(ef, 0, 0))


class IVFPQ(Index):
    """inverted file + product quantization. needs train() before add().

    dim must be divisible by m. each vector costs m bytes plus a 4-byte id,
    or dim * 4 more with keep_vectors=True (which enables rerank).
    """

    def __init__(self, dim, nlist=1024, m=16, metric="l2", keep_vectors=False, seed=0):
        h = ctypes.c_void_p()
        _check(lib.petrel_ivfpq_new(dim, _metric(metric), nlist, m, int(keep_vectors), seed, ctypes.byref(h)))
        super().__init__(h)

    def search(self, q, k=10, nprobe=16, rerank=0):
        """nprobe = cells to scan. rerank = re-score k * rerank candidates exactly."""
        return self._search(q, k, _native.SearchParams(0, nprobe, rerank))


_KINDS = {1: Flat, 2: HNSW, 3: IVFPQ}


def load(path):
    """load any index saved with .save(); returns the matching class."""
    h = ctypes.c_void_p()
    _check(lib.petrel_load(_path(path), ctypes.byref(h)))
    return _KINDS[lib.petrel_kind(h)]._wrap(h)


def set_num_threads(n):
    """threads used inside each call. 0 = all cores (default)."""
    lib.petrel_set_num_threads(int(n))


def num_threads():
    return int(lib.petrel_num_threads())


def simd():
    """which distance kernels the cpu got: 'avx2+fma' or 'scalar'."""
    return lib.petrel_simd().decode()
