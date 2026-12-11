"""ctypes bindings for the c abi in include/petrel.h. nothing else imports ctypes."""

import ctypes
import os
import sys
from ctypes import POINTER, c_char_p, c_float, c_int, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

OK = 0
ERR_ARG = 1
ERR_NOT_TRAINED = 2
ERR_IO = 3
ERR_FORMAT = 4
ERR_PANIC = 5


class SearchParams(ctypes.Structure):
    _fields_ = [("ef", c_uint32), ("nprobe", c_uint32), ("rerank", c_uint32)]


def _lib_name():
    if sys.platform == "win32":
        return "petrel.dll"
    if sys.platform == "darwin":
        return "libpetrel.dylib"
    return "libpetrel.so"


def _candidates():
    env = os.environ.get("PETREL_LIBRARY")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    name = _lib_name()
    yield here / name  # installed wheel
    root = here.parent.parent  # source checkout: python/petrel -> repo root
    yield root / "target" / "release" / name
    yield root / "target" / "debug" / name


def _load():
    tried = []
    for p in _candidates():
        tried.append(str(p))
        if p.is_file():
            return ctypes.CDLL(str(p))
    raise ImportError(
        "could not find the petrel native library. run `cargo build --release` in the repo, "
        "or set PETREL_LIBRARY. looked in:\n  " + "\n  ".join(tried)
    )


lib = _load()

_idx = c_void_p
_sigs = {
    "petrel_flat_new": (c_int, [c_uint32, c_int, POINTER(_idx)]),
    "petrel_hnsw_new": (c_int, [c_uint32, c_int, c_uint32, c_uint32, c_uint64, POINTER(_idx)]),
    "petrel_ivfpq_new": (c_int, [c_uint32, c_int, c_uint32, c_uint32, c_int, c_uint64, POINTER(_idx)]),
    "petrel_free": (None, [_idx]),
    "petrel_train": (c_int, [_idx, POINTER(c_float), c_uint64]),
    "petrel_add": (c_int, [_idx, POINTER(c_float), c_uint64]),
    "petrel_add_with_ids": (c_int, [_idx, POINTER(c_float), POINTER(c_int64), c_uint64]),
    "petrel_remove": (c_int, [_idx, POINTER(c_int64), c_uint64, POINTER(c_uint64)]),
    "petrel_contains": (c_int, [_idx, c_int64]),
    "petrel_search": (
        c_int,
        [_idx, POINTER(c_float), c_uint64, c_uint32, POINTER(SearchParams), POINTER(c_float), POINTER(c_int64)],
    ),
    "petrel_search_filtered": (
        c_int,
        [
            _idx,
            POINTER(c_float),
            c_uint64,
            c_uint32,
            POINTER(SearchParams),
            POINTER(c_int64),
            c_uint64,
            POINTER(c_float),
            POINTER(c_int64),
        ],
    ),
    "petrel_save": (c_int, [_idx, c_char_p]),
    "petrel_load": (c_int, [c_char_p, POINTER(_idx)]),
    "petrel_len": (c_uint64, [_idx]),
    "petrel_dim": (c_uint32, [_idx]),
    "petrel_metric": (c_int, [_idx]),
    "petrel_kind": (c_int, [_idx]),
    "petrel_is_trained": (c_int, [_idx]),
    "petrel_memory_bytes": (c_uint64, [_idx]),
    "petrel_set_num_threads": (None, [c_uint32]),
    "petrel_num_threads": (c_uint32, []),
    "petrel_last_error": (c_char_p, []),
    "petrel_version": (c_char_p, []),
    "petrel_simd": (c_char_p, []),
}
for _name, (_res, _args) in _sigs.items():
    _f = getattr(lib, _name)
    _f.restype = _res
    _f.argtypes = _args


def last_error():
    msg = lib.petrel_last_error()
    return msg.decode("utf-8", "replace") if msg else "unknown error"
