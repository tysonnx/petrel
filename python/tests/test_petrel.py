import threading

import numpy as np
import pytest

import petrel


def blobs(n, d, seed, centers=32):
    rng = np.random.default_rng(seed)
    c = rng.normal(scale=4.0, size=(centers, d)).astype(np.float32)
    return (c[rng.integers(0, centers, n)] + rng.normal(size=(n, d))).astype(np.float32)


def brute(x, q, k, metric):
    if metric == "cosine":
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    if metric == "l2":
        s = (q**2).sum(1)[:, None] - 2 * q @ x.T + (x**2).sum(1)[None, :]
        return np.argsort(s, axis=1, kind="stable")[:, :k]
    return np.argsort(-(q @ x.T), axis=1, kind="stable")[:, :k]


def recall(got, want):
    return np.mean([len(set(g) & set(w)) / len(w) for g, w in zip(got, want)])


@pytest.fixture(scope="module")
def data():
    # queries come from the same blobs as the data, like real traffic would.
    a = blobs(4100, 32, 1)
    return a[:4000], a[4000:]


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_flat_matches_numpy(data, metric):
    x, q = data
    ix = petrel.Flat(32, metric)
    ix.add(x)
    _, ids = ix.search(q, k=10)
    assert recall(ids, brute(x, q, 10, metric)) > 0.999


def test_flat_scores_are_exact_and_sorted(data):
    x, q = data
    ix = petrel.Flat(32)
    ix.add(x)
    s, ids = ix.search(q[:5], k=4)
    want = ((x[ids] - q[:5, None, :]) ** 2).sum(-1)
    np.testing.assert_allclose(s, want, rtol=1e-4, atol=1e-3)
    assert np.all(np.diff(s, axis=1) >= 0)
    sim_ix = petrel.Flat(32, "ip")
    sim_ix.add(x)
    s, _ = sim_ix.search(q[:5], k=4)
    assert np.all(np.diff(s, axis=1) <= 0)


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_hnsw_recall(data, metric):
    x, q = data
    ix = petrel.HNSW(32, metric, m=16, ef_construction=100)
    ix.add(x)
    assert len(ix) == len(x)
    _, ids = ix.search(q, k=10, ef=128)
    assert recall(ids, brute(x, q, 10, metric)) > 0.95


def test_hnsw_ef_trades_speed_for_recall(data):
    x, q = data
    ix = petrel.HNSW(32, m=8, ef_construction=40)
    ix.add(x)
    truth = brute(x, q, 10, "l2")
    low = recall(ix.search(q, 10, ef=10)[1], truth)
    high = recall(ix.search(q, 10, ef=200)[1], truth)
    assert high >= low and high > 0.95


def test_ivfpq_needs_training_and_rerank_helps(data):
    x, q = data
    ix = petrel.IVFPQ(32, nlist=32, m=8, keep_vectors=True)
    assert not ix.is_trained
    with pytest.raises(petrel.NotTrainedError):
        ix.add(x)
    ix.train(x)
    ix.add(x)
    truth = brute(x, q, 10, "l2")
    plain = recall(ix.search(q, 10, nprobe=8)[1], truth)
    reranked = recall(ix.search(q, 10, nprobe=8, rerank=10)[1], truth)
    assert reranked >= plain and reranked > 0.9


def test_ivfpq_costs_m_plus_4_bytes_per_vector(data):
    x, _ = data
    ix = petrel.IVFPQ(32, nlist=16, m=4)
    ix.train(x)
    ix.add(x)
    before = ix.memory_bytes
    ix.add(x)
    # 4-byte pq code + 4-byte id per vector, vs 128 bytes of float32. the
    # codebooks and tables are a fixed cost on top and don't grow with n.
    assert ix.memory_bytes - before == len(x) * (4 + 4)


@pytest.mark.parametrize(
    "make",
    [
        lambda: petrel.Flat(32, "cosine"),
        lambda: petrel.HNSW(32, "ip", m=8, ef_construction=40),
        lambda: petrel.IVFPQ(32, nlist=8, m=4, keep_vectors=True),
    ],
)
def test_save_load_roundtrip(tmp_path, data, make):
    x, q = data
    ix = make()
    ix.train(x)
    ix.add(x)
    path = tmp_path / "ix.petrel"
    ix.save(path)
    back = petrel.load(path)
    assert type(back) is type(ix)
    assert (len(back), back.dim, back.metric) == (len(ix), ix.dim, ix.metric)
    a = ix.search(q, 5)
    b = back.search(q, 5)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[0], b[0])


def test_corrupt_and_missing_files(tmp_path, data):
    x, _ = data
    ix = petrel.Flat(32)
    ix.add(x[:10])
    path = tmp_path / "ix.petrel"
    ix.save(str(path))
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(petrel.PetrelError, match="checksum"):
        petrel.load(path)
    with pytest.raises(OSError):
        petrel.load(tmp_path / "nope.petrel")


def test_shapes_padding_and_validation():
    ix = petrel.Flat(3)
    ix.add(np.eye(3, dtype=np.float64))  # float64 is converted
    s, ids = ix.search([1, 0, 0], k=5)  # 1-d query gives 1-d results
    assert ids.shape == (5,) and ids[0] == 0
    assert list(ids[3:]) == [-1, -1] and np.isinf(s[3:]).all()
    with pytest.raises(ValueError):
        ix.add(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        ix.add([[np.nan, 0, 0]])
    with pytest.raises(ValueError):
        petrel.Flat(3, "hamming")
    with pytest.raises(ValueError):
        petrel.IVFPQ(10, nlist=4, m=3)
    assert ix.search(np.zeros((0, 3)), k=3)[1].shape == (0, 3)


def test_close_and_context_manager():
    with petrel.Flat(2) as ix:
        ix.add([[1, 2]])
        assert "n=1" in repr(ix)
    with pytest.raises(petrel.PetrelError, match="closed"):
        len(ix)
    ix.close()  # twice is fine


def test_threads_search_concurrently_and_agree(data):
    x, q = data
    ix = petrel.HNSW(32, m=12, ef_construction=64)
    ix.add(x)
    want = ix.search(q, 10, ef=64)[1]
    out = [None] * 8

    def run(i):
        out[i] = ix.search(q, 10, ef=64)[1]

    ts = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for o in out:
        np.testing.assert_array_equal(o, want)


def test_module_info():
    assert petrel.__version__
    assert petrel.simd() in ("avx2+fma", "scalar")
    old = petrel.num_threads()
    petrel.set_num_threads(2)
    assert petrel.num_threads() == 2
    petrel.set_num_threads(0)
    assert petrel.num_threads() >= 1
    assert old >= 1


INDEXES = [
    lambda: petrel.Flat(32),
    lambda: petrel.HNSW(32, m=12, ef_construction=64),
    lambda: petrel.IVFPQ(32, nlist=16, m=8, keep_vectors=True),
]


@pytest.mark.parametrize("make", INDEXES)
def test_custom_ids_remove_and_readd(data, make):
    x, q = data
    ix = make()
    ix.train(x)
    ids = np.arange(len(x)) * 10 + 5
    ix.add(x, ids=ids)
    _, got = ix.search(x[7], k=1, **_wide(ix))
    assert got[0] == 75
    assert 75 in ix and 7 not in ix

    assert ix.remove([75, 85, 123456]) == 2
    assert len(ix) == len(x) - 2 and 75 not in ix
    _, got = ix.search(x[7], k=5, **_wide(ix))
    assert 75 not in got and 85 not in got

    ix.add(x[7:8], ids=[75])  # put it back: this is how an update works
    assert ix.search(x[7], k=1, **_wide(ix))[1][0] == 75

    with pytest.raises(ValueError, match="already"):
        ix.add(x[:1], ids=[5])
    with pytest.raises(ValueError):
        ix.add(x[:2], ids=[1])
    with pytest.raises(ValueError):
        ix.add(x[:1], ids=[-3])


def _wide(ix):
    if isinstance(ix, petrel.HNSW):
        return {"ef": 200}
    if isinstance(ix, petrel.IVFPQ):
        return {"nprobe": 16, "rerank": 20}
    return {}


@pytest.mark.parametrize("make", INDEXES)
@pytest.mark.parametrize("keep_every", [3, 211])
def test_filter_only_returns_allowed_ids(data, make, keep_every):
    x, q = data
    ix = make()
    ix.train(x)
    ix.add(x)
    allowed = np.arange(0, len(x), keep_every)
    _, ids = ix.search(q, k=10, filter=allowed, **_wide(ix))
    assert np.isin(ids[ids >= 0], allowed).all()
    want = allowed[brute(x[allowed], q, 10, "l2")]
    assert recall(ids, want) > 0.9


def test_empty_filter_allows_nothing(data):
    x, q = data
    ix = petrel.Flat(32)
    ix.add(x)
    _, ids = ix.search(q[:2], k=3, filter=[])
    assert (ids == -1).all()


def test_ids_and_deletes_survive_save_load(tmp_path, data):
    x, q = data
    ix = petrel.HNSW(32, m=12, ef_construction=64)
    ix.add(x, ids=np.arange(len(x)) + 1000)
    ix.remove(np.arange(1000, 1100))
    ix.save(tmp_path / "ix.petrel")
    back = petrel.load(tmp_path / "ix.petrel")
    assert len(back) == len(x) - 100 and 1050 not in back and 1200 in back
    np.testing.assert_array_equal(back.search(q, 10)[1], ix.search(q, 10)[1])
