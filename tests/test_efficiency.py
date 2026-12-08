"""Optional hashing contracts and checks for the provided experiment harness."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from instance_retrieval import efficiency


@pytest.mark.coursework
def test_efficiency_sign_hash_packing_and_zero():
    features = np.array([[1., -2., 3., 0., 5., -0., 7., -8.], [0.] * 8], dtype=np.float32)
    before = features.copy()
    try:
        codes = efficiency.sign_hash(features)
    except NotImplementedError:
        pytest.skip("Optional E-HASH1 is not implemented yet")
    assert codes.dtype == np.uint8
    np.testing.assert_array_equal(codes, [[170], [0]])
    np.testing.assert_array_equal(features, before)
    assert efficiency.sign_hash(np.empty((0, 384), dtype=np.float32)).shape == (0, 48)


@pytest.mark.coursework
def test_efficiency_hamming_full_bits_ties_and_multiple_queries():
    database = np.array([[0] * 48, [0] * 48, [255] * 48], dtype=np.uint8)
    queries = database[[0, 2]].copy()
    before = database.copy()
    try:
        ranks, distances = efficiency.hamming_search(database, queries)
    except NotImplementedError:
        pytest.skip("Optional E-HASH2 is not implemented yet")
    np.testing.assert_array_equal(distances, [[0, 384], [0, 384], [384, 0]])
    np.testing.assert_array_equal(ranks, [[0, 2], [1, 0], [2, 1]])
    assert np.issubdtype(distances.dtype, np.integer) and distances.dtype.itemsize >= 4
    np.testing.assert_array_equal(database, before)
    np.testing.assert_array_equal(queries, before[[0, 2]])


@pytest.mark.coursework
@pytest.mark.parametrize("features", [
    np.ones(8), np.ones((1, 2, 8)), np.ones((1, 7)), np.ones((1, 0)),
    np.full((1, 8), np.nan), np.full((1, 8), np.inf),
    np.ones((1, 8), dtype=np.complex64), np.full((1, 8), "invalid"),
])
def test_efficiency_hash_rejects_invalid_features(features):
    with pytest.raises(ValueError):
        efficiency.sign_hash(features)


@pytest.mark.coursework
def test_efficiency_hamming_matches_independent_unpacked_reference():
    rng = np.random.default_rng(214)
    # Strided views ensure the search does not depend on contiguous inputs.
    database = rng.integers(0, 256, (17, 96), dtype=np.uint8)[:, ::2]
    queries = rng.integers(0, 256, (5, 96), dtype=np.uint8)[:, ::2]
    database.setflags(write=False)
    queries.setflags(write=False)
    reference = (np.unpackbits(database, axis=1)[:, None, :]
                 != np.unpackbits(queries, axis=1)[None, :, :]).sum(axis=2)
    ranks, distances = efficiency.hamming_search(database, queries)
    np.testing.assert_array_equal(distances, reference)
    np.testing.assert_array_equal(ranks, np.argsort(reference, axis=0, kind="stable"))
    empty_ranks, empty_distances = efficiency.hamming_search(database, queries[:0])
    assert empty_ranks.shape == empty_distances.shape == (17, 0)


@pytest.mark.coursework
@pytest.mark.parametrize("database,queries", [
    (np.zeros(2, dtype=np.uint8), np.zeros((1, 2), dtype=np.uint8)),
    (np.zeros((2, 2), dtype=np.uint8), np.zeros(2, dtype=np.uint8)),
    (np.zeros((0, 2), dtype=np.uint8), np.zeros((1, 2), dtype=np.uint8)),
    (np.zeros((2, 0), dtype=np.uint8), np.zeros((1, 0), dtype=np.uint8)),
    (np.zeros((2, 2), dtype=np.uint8), np.zeros((1, 3), dtype=np.uint8)),
    (np.zeros((2, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.uint8)),
    (np.zeros((2, 2), dtype=np.uint8), np.zeros((1, 2), dtype=np.int64)),
])
def test_efficiency_hamming_rejects_invalid_codes(database, queries):
    with pytest.raises(ValueError):
        efficiency.hamming_search(database, queries)


@pytest.fixture
def tiny_cache(monkeypatch):
    database = np.array([[1, -1, 0, 0, 0, 0, 0, 0],
                         [-1, 1, 0, 0, 0, 0, 0, 0],
                         [1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    ds = SimpleNamespace(gnd=[{"easy": [1], "hard": [0], "junk": []},
                              {"easy": [], "hard": [1], "junk": []}])
    def load(root, dataset, method):
        return ds, database.copy(), database[:2].copy(), {"dataset": dataset, "method": method}
    monkeypatch.setattr(efficiency, "load_features", load)
    return database


@pytest.mark.infrastructure
def test_efficiency_harness_exports_both_datasets(tmp_path, monkeypatch, tiny_cache):
    # Fixed fixtures exercise orchestration without supplying either TODO's algorithm.
    packed = {tuple(row): [code] for row, code in zip(tiny_cache, [128, 64, 192])}
    def hash_fixture(features):
        return np.array([packed[tuple(row)] for row in features], dtype=np.uint8)
    def search_fixture(database, queries):
        assert database.shape in [(2, 1), (3, 1)]
        n = len(database)
        distances = {128: [0, 2, 1], 64: [2, 0, 1]}
        ranks = {128: [0, 2, 1], 64: [1, 2, 0]}
        q = int(queries[0, 0])
        ranking = [i for i in ranks[q] if i < n]
        return np.array(ranking)[:, None], np.array(distances[q][:n], dtype=np.int32)[:, None]
    monkeypatch.setattr(efficiency, "sign_hash", hash_fixture)
    monkeypatch.setattr(efficiency, "hamming_search", search_fixture)
    results = efficiency.run(tmp_path, repeats=1)
    assert len(results) == 4
    assert set(results.dataset) == {"roxford5k", "rparis6k"}
    assert set(results.variant) == {"exact_cosine", "sign_hash"}
    hashed = results[results.variant == "sign_hash"]
    assert (hashed.bytes_per_image == 1).all()
    assert (hashed.storage_reduction == 32).all()
    assert (results.mAP_H == 100).all()
    folder = tmp_path / "results/efficiency/dino_s14_518_cls"
    pd.testing.assert_frame_equal(pd.read_csv(folder / "summary.csv"), results)
    for name in results.dataset.unique():
        record = json.loads((folder / name / "results.json").read_text())
        assert record["records"][1]["hash_bits"] == 8
        assert "seed" not in record
        with np.load(folder / name / "ranks.npz") as ranks:
            assert ranks["sign_hash"].shape == (3, 2)
    assert (folder / "tradeoffs.png").stat().st_size > 0
    assert (folder / "tradeoffs.pdf").stat().st_size > 0


@pytest.mark.infrastructure
def test_efficiency_unfinished_hash_writes_no_results(tmp_path, monkeypatch, tiny_cache):
    def unfinished(features):
        raise NotImplementedError("E-HASH1")
    monkeypatch.setattr(efficiency, "sign_hash", unfinished)
    with pytest.raises(NotImplementedError, match="E-HASH1"):
        efficiency.run(tmp_path)
    assert not (tmp_path / "results").exists()


@pytest.mark.infrastructure
def test_efficiency_rejects_invalid_run_configuration(tmp_path):
    with pytest.raises(ValueError, match="datasets"):
        efficiency.run(tmp_path, datasets=[])
    with pytest.raises(ValueError, match="repeats"):
        efficiency.run(tmp_path, repeats=0)


@pytest.mark.infrastructure
@pytest.mark.parametrize("compare_faiss", [False, True])
def test_efficiency_three_budgets_match_prefix_reference(tmp_path, monkeypatch, compare_faiss):
    rng = np.random.default_rng(214)
    database = rng.standard_normal((7, 384)).astype(np.float32)
    queries = rng.standard_normal((2, 384)).astype(np.float32)
    ds = SimpleNamespace(gnd=[{"easy": [1], "hard": [0], "junk": []},
                              {"easy": [], "hard": [1], "junk": []}])
    monkeypatch.setattr(efficiency, "load_features", lambda root, dataset, method:
                        (ds, database, queries, {"dataset": dataset, "method": method}))
    results = efficiency.run(tmp_path, datasets="roxford5k", bits=(128, 256, 384), repeats=1,
                             compare_faiss=compare_faiss)
    original = results[results.backend != "faiss"]
    assert list(original.variant) == ["exact_cosine", "sign_128bit", "sign_256bit", "sign_hash"]
    assert list(original.bytes_per_image) == [1536, 16, 32, 48]
    assert list(original.storage_reduction) == [1, 96, 48, 32]
    assert len(results) == (7 if compare_faiss else 4)
    folder = tmp_path / "results/efficiency/dino_s14_518_cls/roxford5k"
    with np.load(folder / "ranks.npz") as rankings:
        for bits, variant in [(128, "sign_128bit"), (256, "sign_256bit"), (384, "sign_hash")]:
            distances = ((database[:, None, :bits] > 0)
                         != (queries[None, :, :bits] > 0)).sum(axis=2)
            expected = np.argsort(distances, axis=0, kind="stable")
            np.testing.assert_array_equal(rankings[variant], expected)
            if compare_faiss:
                np.testing.assert_array_equal(rankings[f"faiss_{bits}bit"], expected)
            row = results[results.variant == variant].iloc[0]
            metrics = efficiency.evaluate(expected, ds.gnd)
            assert row.mAP_M == metrics["medium"]["mAP"]
            assert row.mAP_H == metrics["hard"]["mAP"]


@pytest.mark.infrastructure
def test_efficiency_faiss_full_distances_ties_and_strided_inputs():
    rng = np.random.default_rng(214)
    database = rng.integers(0, 256, (19, 96), dtype=np.uint8)[:, ::2]
    queries = rng.integers(0, 256, (4, 96), dtype=np.uint8)[:, ::2]
    database[:2] = 0
    database[2] = 255
    queries[0] = 0
    database.setflags(write=False)
    queries.setflags(write=False)
    expected = (np.unpackbits(database, axis=1)[:, None, :]
                != np.unpackbits(queries, axis=1)[None, :, :]).sum(axis=2)
    index = efficiency.FaissHammingIndex(database)
    ranks, distances = index.search(queries)
    np.testing.assert_array_equal(distances, expected)
    np.testing.assert_array_equal(ranks, np.argsort(expected, axis=0, kind="stable"))
    assert distances[2, 0] == 384
    empty_ranks, empty_distances = index.search(queries[:0])
    assert empty_ranks.shape == empty_distances.shape == (19, 0)


@pytest.mark.infrastructure
@pytest.mark.parametrize("bad", [np.zeros(8, dtype=np.uint8),
                                 np.zeros((1, 48), dtype=np.int64),
                                 np.zeros((0, 48), dtype=np.uint8),
                                 np.zeros((1, 0), dtype=np.uint8)])
def test_efficiency_faiss_rejects_invalid_database(bad):
    with pytest.raises(ValueError):
        efficiency.FaissHammingIndex(bad)


@pytest.mark.infrastructure
@pytest.mark.parametrize("bad", [np.zeros(48, dtype=np.uint8),
                                 np.zeros((1, 48), dtype=np.int64),
                                 np.zeros((1, 47), dtype=np.uint8)])
def test_efficiency_faiss_rejects_invalid_query(bad):
    index = efficiency.FaissHammingIndex(np.zeros((2, 48), dtype=np.uint8))
    with pytest.raises(ValueError):
        index.search(bad)


@pytest.mark.infrastructure
@pytest.mark.parametrize("bits", [(), (0,), (7,), (16,), (8, 8), (8.0,), (True,)])
def test_efficiency_rejects_invalid_bit_budgets(tmp_path, tiny_cache, bits):
    with pytest.raises(ValueError, match="bits"):
        efficiency.run(tmp_path, bits=bits)
    assert not (tmp_path / "results").exists()
