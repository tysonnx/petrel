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


def _ids(x, what, allow_negative=False):
    a = np.ascontiguousarray(x, dtype=np.int64).reshape(-1)
    if np.ndim(x) > 1:
        raise ValueError(f"{what} must be 1-d")
    if not allow_negative and len(a) and a.min() < 0:
        raise ValueError(f"{what} must be >= 0")
    return a


def _i64p(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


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

    def add(self, x, ids=None):
        """append vectors.

        ids: optional int64 >= 0, one per row, not already in the index.
        without them, ids continue from one past the largest id used so far
        (so 0, 1, 2, ... if you never pass any). if anything is invalid,
        nothing is added.
        """
        a = self._rows(x, "data")
        if ids is None:
            _check(lib.petrel_add(self._handle, _f32p(a), a.shape[0]))
            return
        i = _ids(ids, "ids")
        if len(i) != a.shape[0]:
            raise ValueError(f"got {len(i)} ids for {a.shape[0]} vectors")
        _check(lib.petrel_add_with_ids(self._handle, _f32p(a), _i64p(i), a.shape[0]))

    def remove(self, ids):
        """remove vectors by id. returns how many were present.

        removed vectors stop showing up in results right away. their memory is
        reclaimed only by rebuilding. adding an id again after removing it is
        how you update a vector.
        """
        i = _ids(ids, "ids")
        removed = ctypes.c_uint64()
        _check(lib.petrel_remove(self._handle, _i64p(i), len(i), ctypes.byref(removed)))
        return int(removed.value)

    def __contains__(self, id):
        return bool(lib.petrel_contains(self._handle, int(id)))

    def _search(self, q, k, params, filter):
        if k < 0:
            raise ValueError("k must be >= 0")
        single = np.ndim(q) == 1
        a = self._rows(q, "queries")
        nq = a.shape[0]
        scores = np.empty((nq, k), dtype=np.float32)
        ids = np.empty((nq, k), dtype=np.int64)
        allow, n_allow = None, 0
        if filter is not None:
            f = _ids(filter, "filter", allow_negative=True)
            # keep a non-null pointer even for an empty filter: empty means "allow nothing".
            allow, n_allow = _i64p(f if len(f) else np.zeros(1, dtype=np.int64)), len(f)
        # ctypes drops the gil for the call, so python threads can search in parallel.
        _check(
            lib.petrel_search_filtered(
                self._handle,
                _f32p(a),
                nq,
                k,
                ctypes.byref(params) if params is not None else None,
                allow,
                n_allow,
                _f32p(scores),
                _i64p(ids),
            )
        )
        if single:
            return scores[0], ids[0]
        return scores, ids

    def search(self, q, k=10, filter=None):
        """k nearest neighbors. filter: optional ids; only those can be returned."""
        return self._search(q, k, None, filter)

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

    def search(self, q, k=10, ef=64, filter=None):
        """ef is the search-time candidate list size; raise it for recall.

        with a filter, the graph is still walked through filtered-out nodes,
        and a filter that keeps few vectors switches to an exact scan of them.
        """
        return self._search(q, k, _native.SearchParams(ef, 0, 0), filter)


class IVFPQ(Index):
    """inverted file + product quantization. needs train() before add().

    dim must be divisible by m. each vector costs m bytes plus a 4-byte slot
    number, or dim * 4 more with keep_vectors=True (which enables rerank).
    """

    def __init__(self, dim, nlist=1024, m=16, metric="l2", keep_vectors=False, seed=0):
        h = ctypes.c_void_p()
        _check(lib.petrel_ivfpq_new(dim, _metric(metric), nlist, m, int(keep_vectors), seed, ctypes.byref(h)))
        super().__init__(h)

    def search(self, q, k=10, nprobe=16, rerank=0, filter=None):
        """nprobe = cells to scan. rerank = re-score k * rerank candidates exactly."""
        return self._search(q, k, _native.SearchParams(0, nprobe, rerank), filter)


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
