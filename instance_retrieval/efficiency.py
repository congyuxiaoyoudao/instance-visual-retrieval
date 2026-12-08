"""Optional coursework: exact cosine versus packed CLS sign hashing.

Call run(ROOT, method=DINO_METHOD) from
the notebook. Both datasets are evaluated by default using existing feature caches.
Every coordinate contributes one bit: DINO-S/14 uses 384 bits / 48 bytes instead
of 384 float32 values / 1,536 bytes.
Pass bits=(128, 256, 384) to compare fixed coordinate prefixes; no randomness
or learned projection is used. The default still hashes every coordinate.
"""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .data import DATASETS, RevisitedDataset
from .evaluation import evaluate
from .utils import normalize, save_npz, write_json

_BYTE_POPCOUNT = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)


def _ahash_pixels(image):
    """Extract row-major 8x8 luminance values from a PIL image."""
    return np.asarray(image.convert("L").resize((8, 8), Image.Resampling.LANCZOS),
                      dtype=np.uint8).reshape(64)


def _pack_ahash(pixels):
    """Threshold each uint8 [N, 64] grayscale descriptor at its own mean."""
    pixels = np.asarray(pixels)
    if pixels.ndim != 2 or pixels.shape[1] != 64 or pixels.dtype != np.uint8:
        raise ValueError("aHash pixels must be uint8 [N, 64]")
    return np.packbits(pixels > pixels.mean(axis=1, keepdims=True), axis=1, bitorder="big")


def average_hash(image):
    """Standard 64-bit aHash of a PIL image, returned as eight packed uint8 bytes.

    Convert to grayscale, resize to 8x8 with LANCZOS, then set bits where
    luminance is strictly greater than the mean. Constant images map to zero.
    This descriptor comes from pixels, not DINO features.
    """
    return _pack_ahash(_ahash_pixels(image)[None, :])[0]


def sign_hash(features):
    """E-HASH1: pack every coordinate's sign into actual bits.

    Inputs:
        features: finite float array [N, D]; N may be 0; D > 0 and divisible by 8.
    Return uint8 codes [N, D // 8]. A bit is 1 iff its value is > 0;
    zero (including -0.0) maps to 0. Preserve the original coordinate order.
    Use big-endian bit order within each byte. Do not modify the input.

    Validate the input shape, finite values, and dimension divisibility.
    L2 normalization is unnecessary: positive scaling does not change signs.
    Hint: NumPy's packbits is allowed; bool/uint8 per coordinate is NOT bit packing.
    Example: signs [+, -, +, -, +, -, +, -] must pack to byte 170 (0b10101010).
    """
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError("features must have shape [N, D]")
    if not np.issubdtype(features.dtype, np.number) or np.iscomplexobj(features):
        raise ValueError("features must contain real numbers")
    if not np.isfinite(features).all():
        raise ValueError("features must not contain NaN or infinity")
    _, dim = features.shape
    if dim <= 0 or dim % 8 != 0:
        raise ValueError(f"feature dimension D must be > 0 and divisible by 8, got {dim}")
    bits = features > 0
    return np.packbits(bits, axis=1, bitorder="big")


def hamming_search(database_codes, query_codes):
    """E-HASH2: exhaustive Hamming retrieval with stable ties.

    Inputs: uint8 database_codes [N, W], query_codes [Q, W], N > 0, W > 0.
    Q may be 0. Reject mismatched widths, shapes, or non-uint8 inputs.
    Return (ranks, distances), both integer arrays [N, Q].
    distances[i, j] counts DIFFERING BITS, not differing bytes, between database
    row i and query row j. Distances stay in original database row order.
    ranks[:, j] is a complete permutation of range(N), sorted by increasing
    distance, with equal distances ordered by database index. Do not mutate inputs.
    Accumulate in at least int32: a 384-bit code can have distance 384, not 128.

    Hint: XOR plus a 256-entry byte popcount lookup table is sufficient. Avoid a
    large [N, Q, W] temporary by processing queries individually or in batches.
    """
    database_codes = np.asarray(database_codes)
    query_codes = np.asarray(query_codes)
    if database_codes.ndim != 2 or query_codes.ndim != 2:
        raise ValueError("codes must have shape [N, W] and [Q, W]")
    if database_codes.dtype != np.uint8 or query_codes.dtype != np.uint8:
        raise ValueError("packed codes must have dtype uint8")
    n, width = database_codes.shape
    if n == 0 or width == 0 or query_codes.shape[1] != width:
        raise ValueError("database must be nonempty and code widths must match")

    distances = np.empty((n, len(query_codes)), dtype=np.int32)
    for j, query in enumerate(query_codes):
        different_bits = np.bitwise_xor(database_codes, query)
        distances[:, j] = _BYTE_POPCOUNT[different_bits].sum(axis=1, dtype=np.int32)
    ranks = np.argsort(distances, axis=0, kind="stable")
    return ranks, distances


class FaissHammingIndex:
    """Reusable exhaustive binary index with the same contract as hamming_search.

    Build once offline. Search includes full ranking and database-index tie
    resolution. Counting selection avoids a large top-k heap when k equals N.
    FAISS results are scattered back to database order before stable sorting;
    this does not rely on FAISS's undocumented ordering of equal distances.
    """

    def __init__(self, database_codes):
        import faiss
        codes = np.asarray(database_codes)
        if codes.ndim != 2 or codes.dtype != np.uint8 or 0 in codes.shape:
            raise ValueError("database codes must be nonempty uint8 [N, W]")
        self.size, self.width = codes.shape
        self.index = faiss.IndexBinaryFlat(self.width * 8)
        self.index.use_heap = False
        self.index.add(np.ascontiguousarray(codes))

    def search(self, query_codes):
        codes = np.asarray(query_codes)
        if codes.ndim != 2 or codes.dtype != np.uint8 or codes.shape[1] != self.width:
            raise ValueError("query codes must be uint8 [Q, W] with matching width")
        if len(codes) == 0:
            return (np.empty((self.size, 0), dtype=np.int64),
                    np.empty((self.size, 0), dtype=np.int32))
        ordered_distances, ids = self.index.search(np.ascontiguousarray(codes), self.size)
        distances = np.empty((self.size, len(codes)), dtype=np.int32)
        np.put_along_axis(distances, ids.T, ordered_distances.T, axis=0)
        return np.argsort(distances, axis=0, kind="stable"), distances


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_features(root, dataset, method):
    """Read the exact cache referenced by the existing result manifest."""
    root = Path(root).resolve()
    manifest = root / "results" / "coursework" / f"{dataset}__{method}.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    config = record.get("config", {})
    if config.get("family") != "dinov2" or config.get("pooling") != "cls":
        raise ValueError("This exercise requires DINO CLS features, not positive GeM.")
    ds = RevisitedDataset(root / "data", dataset)
    if (record["dataset"] != dataset or record["method"] != method
            or record["annotation_sha256"] != ds.signature or not record["query_crop"]):
        raise ValueError("The result manifest does not match the dataset/query protocol.")
    path = root / record["feature_path"]
    with np.load(path, allow_pickle=False) as cache:
        database = np.asarray(cache["database"], dtype=np.float32)
        queries = np.asarray(cache["queries"], dtype=np.float32)
    if (database.ndim != 2 or queries.ndim != 2
            or database.shape != (len(ds.imlist), record["dimension"])
            or queries.shape != (len(ds.qimlist), record["dimension"])):
        raise ValueError("Unexpected feature shape or database/query count.")
    if not np.isfinite(database).all() or not np.isfinite(queries).all():
        raise ValueError("Feature cache contains NaN or infinity.")
    provenance = {
        "dataset": dataset, "method": method, "feature_path": str(path),
        "feature_sha256": _sha256(path), "manifest_sha256": _sha256(manifest),
        "annotation_sha256": ds.signature, "feature_config": config,
        "database_size": len(database), "queries": len(queries),
        "dimension": database.shape[1], "query_crop": True,
    }
    return ds, database, queries, provenance


def _measure(search, queries, database_size, repeats):
    """Warm up, then time individual queries; validate rankings outside the timer."""
    search(queries[:1])
    elapsed, columns = [], []
    for repeat in range(repeats):
        for query in queries:
            start = time.perf_counter()
            ranks, distances = search(query[None, :])
            elapsed.append((time.perf_counter() - start) * 1000)
            if ranks.shape != (database_size, 1) or distances.shape != ranks.shape:
                raise ValueError("Search must return complete [N, Q] ranks and scores/distances.")
            if repeat == 0:
                columns.append(ranks[:, 0].copy())
    return np.column_stack(columns), {
        "search_ms_mean": float(np.mean(elapsed)),
        "search_ms_p95": float(np.percentile(elapsed, 95)),
        "repeats": repeats,
    }


def plot_results(results):
    """Plot measured accuracy/storage and accuracy/time tradeoffs."""
    import matplotlib.pyplot as plt
    names = results["dataset"].unique()
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 4 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        data = results[results.dataset == name]
        exact = data[data.variant == "exact_cosine"].iloc[0]
        ahash = data[data.variant == "ahash_64bit"]
        hashed = data[~data.variant.isin(["exact_cosine", "ahash_64bit"])].sort_values("bytes_per_image")
        for col, key, label in [(0, "bytes_per_image", "Descriptor bytes / image (log scale)"),
                                (1, "search_ms_mean", "Mean query time (ms)")]:
            ax = axes[row, col]
            for protocol, color in [("M", "#244d75"), ("H", "#c47636")]:
                metric = f"mAP_{protocol}"
                if col == 0:
                    groups = [("sign hash", hashed.drop_duplicates("bytes_per_image"), "o-")]
                else:
                    groups = [("NumPy hash", hashed[~hashed.variant.str.startswith("faiss_")], "o--"),
                              ("FAISS hash", hashed[hashed.variant.str.startswith("faiss_")], "s-")]
                for engine, points, style in groups:
                    if points.empty:
                        continue
                    ax.plot(points[key], points[metric], style, color=color, label=f"{protocol}: {engine}")
                    for _, point in points.iterrows():
                        ax.annotate(f"{int(point.bytes_per_image * 8)}b", (point[key], point[metric]),
                                    xytext=(4, 6), textcoords="offset points", fontsize=8)
                ax.scatter([exact[key]], [exact[metric]], marker="*", s=140,
                           color=color, label=f"{protocol}: exact cosine", zorder=3)
                if not ahash.empty:
                    ax.scatter(ahash[key], ahash[metric], marker="D", s=45,
                               color=color, label=f"{protocol}: aHash 64b", zorder=3)
            if col == 0:
                ax.set_xscale("log")
            ax.set(title=name, xlabel=label, ylabel="mAP (%)", ylim=(0, 100))
            ax.margins(x=.15)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    return fig


def _benchmark(ds, database, queries, repeats, bits=None, compare_faiss=False):
    """Compare exact search with one or more fixed-prefix hash lengths."""
    dimension = database.shape[1]
    if dimension == 0 or dimension % 8:
        raise ValueError("CLS dimension must be positive and divisible by 8.")
    budgets = (dimension,) if bits is None else tuple(bits)
    if (not budgets or any(isinstance(b, bool) or not isinstance(b, (int, np.integer))
                          or b <= 0 or b % 8 or b > dimension for b in budgets)
            or len(set(budgets)) != len(budgets)):
        raise ValueError("bits must be distinct positive multiples of 8, no larger than the CLS dimension")
    variants = []
    for budget in budgets:
        start = time.perf_counter()
        codes = sign_hash(database[:, :budget])
        build_ms = (time.perf_counter() - start) * 1000
        if codes.dtype != np.uint8 or codes.shape != (len(database), budget // 8):
            raise ValueError("sign_hash must return packed uint8 [N, B // 8] codes.")
        # Fail before benchmarking or exporting if either algorithm is unfinished.
        hamming_search(codes[:2], codes[:1])
        variant = "sign_hash" if budget == dimension else f"sign_{budget}bit"
        variants.append((variant, budget, codes, build_ms))
    prepared = normalize(database)

    def exact_search(query):
        scores = prepared @ normalize(query).T
        return np.argsort(-scores, axis=0, kind="stable"), scores

    records, rankings = [], {}
    searches = [("exact_cosine", exact_search, prepared, {"backend": "blas"})]
    for variant, budget, codes, build_ms in variants:
        def binary_search(query, codes=codes, budget=budget):
            return hamming_search(codes, sign_hash(query[:, :budget]))
        searches.append((variant, binary_search, codes,
                         {"backend": "numpy", "hash_bits": int(budget), "hash_build_ms": build_ms}))
        if compare_faiss:
            import faiss
            start = time.perf_counter()
            index = FaissHammingIndex(codes)
            index_build_ms = (time.perf_counter() - start) * 1000
            def faiss_search(query, index=index, budget=budget):
                return index.search(sign_hash(query[:, :budget]))
            searches.append((f"faiss_{budget}bit", faiss_search, codes,
                             {"backend": "faiss", "hash_bits": int(budget),
                              "hash_build_ms": build_ms, "index_build_ms": index_build_ms,
                              "faiss_version": faiss.__version__, "use_heap": False}))
    for variant, search, payload, metadata in searches:
        ranks, timing = _measure(search, queries, len(database), repeats)
        if metadata["backend"] == "faiss":
            budget = metadata["hash_bits"]
            reference = "sign_hash" if budget == dimension else f"sign_{budget}bit"
            if not np.array_equal(ranks, rankings[reference]):
                raise AssertionError("FAISS and NumPy must produce identical complete rankings")
            metadata["matches_numpy_ranks"] = True
        records.append({"variant": variant, "bytes_per_image": int(payload.nbytes // len(database)),
                        "database_payload_bytes": int(payload.nbytes), **metadata, **timing,
                        "metrics": evaluate(ranks, ds.gnd)})
        rankings[variant] = ranks
    return records, rankings


def _benchmark_ahash(ds, repeats):
    """Measure mean-threshold packing and FAISS search; exclude image encoding."""
    import faiss
    start = time.perf_counter()
    def pixels(query):
        count = len(ds.qimlist) if query else len(ds.imlist)
        values = np.empty((count, 64), dtype=np.uint8)
        for i in range(count):
            with ds.image(i, query=query) as image:
                values[i] = _ahash_pixels(image)
        return values
    # The dataset loader applies the official query bounding boxes.
    database_pixels, query_pixels = pixels(False), pixels(True)
    preprocessing_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    database_codes = _pack_ahash(database_pixels)
    hash_build_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    index = FaissHammingIndex(database_codes)
    index_build_ms = (time.perf_counter() - start) * 1000
    ranks, timing = _measure(lambda query: index.search(_pack_ahash(query)),
                             query_pixels, len(database_codes), repeats)
    query_codes = _pack_ahash(query_pixels)
    reference, _ = hamming_search(database_codes, query_codes)
    if not np.array_equal(ranks, reference):
        raise AssertionError("aHash FAISS and NumPy complete rankings must match")
    record = {
        "variant": "ahash_64bit", "method": "ahash_8x8", "backend": "faiss",
        "hash_bits": 64, "bytes_per_image": 8,
        "database_payload_bytes": int(database_codes.nbytes),
        "descriptor": "image -> PIL L -> 8x8 LANCZOS -> pixel > image mean -> big-endian packed bits",
        "query_crop": True, "image_preprocessing_ms": preprocessing_ms,
        "hash_build_ms": hash_build_ms, "index_build_ms": index_build_ms,
        "faiss_version": faiss.__version__, "use_heap": False,
        "matches_numpy_ranks": True, **timing, "metrics": evaluate(ranks, ds.gnd),
        "timing": "mean threshold, bit packing, full FAISS search and stable ties; excludes image loading, grayscale/resize and offline database preparation",
    }
    return record, ranks, {"database": database_codes, "queries": query_codes}


def run(root, *, datasets=DATASETS, method="dino_s14_518_cls", repeats=3, bits=None,
        compare_faiss=False, compare_ahash=False):
    """Evaluate cached CLS features and return a combined notebook-ready table.

    Reuse ROOT and DINO_METHOD from the notebook. Default bits=None hashes all
    coordinates; explicit bit budgets use deterministic prefixes. No seed is needed.
    compare_faiss=True additionally measures prebuilt FAISS binary flat indexes
    and verifies complete rankings against NumPy. Thread limits are caller-owned.
    compare_ahash=True adds standard 8x8 pixel aHash with the same FAISS engine.
    Results are saved under results/efficiency/<method>/, with per-dataset records.
    """
    names = (datasets,) if isinstance(datasets, str) else tuple(datasets)
    if not names or len(set(names)) != len(names) or any(n not in DATASETS for n in names):
        raise ValueError("Choose one or both distinct benchmark datasets.")
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    destination = Path(root).resolve() / "results" / "efficiency" / method
    rows = []
    for name in names:
        ds, database, queries, provenance = load_features(root, name, method)
        records, rankings = _benchmark(ds, database, queries, repeats, bits=bits,
                                      compare_faiss=compare_faiss)
        if compare_ahash:
            record, ranks, ahash_codes = _benchmark_ahash(ds, repeats)
            records.append(record)
            rankings[record["variant"]] = ranks
        from threadpoolctl import threadpool_info
        folder = destination / name
        write_json(folder / "results.json", {
            **provenance, "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "implementation_sha256": _sha256(__file__), "records": records,
            "threadpools": threadpool_info(),
            "hash": "CLS: first B coordinates > 0; aHash: 8x8 grayscale pixels > mean; big-endian packed bits",
            "ranking": "complete; stable database-index ties; official M/H mAP",
            "timing": "single-query CPU search plus query transform and full sorting; excludes image encoding and offline database preparation",
            "storage": "descriptor payload only; not process peak RAM",
        })
        save_npz(folder / "ranks.npz", **rankings)
        if compare_ahash:
            save_npz(folder / "ahash_codes.npz", **ahash_codes)
        baseline = records[0]
        for record in records:
            rows.append({"dataset": name, "method": record.get("method", method), "variant": record["variant"],
                         "backend": record["backend"],
                         "bytes_per_image": record["bytes_per_image"],
                         "storage_reduction": baseline["bytes_per_image"] / record["bytes_per_image"],
                         "search_ms_mean": record["search_ms_mean"],
                         "search_ms_p95": record["search_ms_p95"],
                         "speedup": baseline["search_ms_mean"] / record["search_ms_mean"],
                         "mAP_M": record["metrics"]["medium"]["mAP"],
                         "mAP_H": record["metrics"]["hard"]["mAP"],
                         "mP10_M": record["metrics"]["medium"]["mP@10"],
                         "mP10_H": record["metrics"]["hard"]["mP@10"]})
    results = pd.DataFrame(rows)
    results.to_csv(destination / "summary.csv", index=False)
    fig = plot_results(results)
    fig.savefig(destination / "tradeoffs.png", dpi=180)
    fig.savefig(destination / "tradeoffs.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return results
