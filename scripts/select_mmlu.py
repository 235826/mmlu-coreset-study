"""Select MMLU row indices using global sparse Facility Location."""

import hashlib
import heapq
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/mmlu/all/test-00000-of-00001.parquet"
EMBEDDINGS = ROOT / "artifacts/mmlu_test_embeddings.npy"
BUDGETS = (1000, 3000, 5000)
ALPHA = 1.0


def nearest_candidates(vectors, candidates, width):
    """Return descending top similarities per client without a dense full matrix."""
    facilities = vectors[candidates].T.copy()
    neighbors = np.empty((len(vectors), width), dtype=np.int32)
    weights = np.empty(neighbors.shape, dtype=np.float32)
    for start in range(0, len(vectors), 256):
        similarities = vectors[start:start + 256] @ facilities
        np.clip(similarities, 0, 1, out=similarities)
        top = np.argsort(-similarities, axis=1, kind="stable")[:, :width]
        stop = start + len(top)
        neighbors[start:stop] = top
        weights[start:stop] = np.take_along_axis(similarities, top, axis=1)
    return neighbors, weights


def greedy_facility_location(graph, budget):
    """Use lazy greedy with exact recomputation of the current top gain."""
    coverage = np.zeros(graph.shape[0], dtype=np.float64)
    heap = [(-gain, column, 0) for column, gain in
            enumerate(np.asarray(graph.sum(axis=0)).ravel())]
    heapq.heapify(heap)
    selected = []
    while len(selected) < budget:
        neg_gain, column, evaluated_at = heapq.heappop(heap)
        start, stop = graph.indptr[column:column + 2]
        clients = graph.indices[start:stop]
        weights = graph.data[start:stop]
        if evaluated_at == len(selected):
            coverage[clients] = np.maximum(coverage[clients], weights)
            selected.append(column)
        else:
            gain = np.maximum(weights - coverage[clients], 0).sum()
            heapq.heappush(heap, (-gain, column, len(selected)))
    return selected, float(coverage.sum())


def main():
    metadata = json.loads(EMBEDDINGS.with_suffix(".json").read_text())
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    questions = pq.read_table(SOURCE, columns=["question"])["question"].to_pylist()
    vectors = np.load(EMBEDDINGS, allow_pickle=False)
    if (
        metadata["source_sha256"] != source_hash
        or metadata["row_order"] != "source_parquet"
        or list(vectors.shape) != metadata["shape"]
        or vectors.shape != (len(questions), 2560)
        or len(questions) != 14_042
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Embedding metadata, values or shape do not match the source")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity requires nonzero embeddings")
    vectors /= norms[:, None]
    counts = Counter(questions)
    candidates = np.array([i for i, q in enumerate(questions) if counts[q] == 1])
    if len(candidates) < max(BUDGETS):
        raise ValueError("Insufficient unambiguous candidates")
    print(f"Verified {len(questions)} rows and {len(candidates)} eligible candidates", flush=True)

    widths = {k: min(len(candidates), math.ceil(ALPHA * len(vectors) / k))
              for k in BUDGETS}
    started = perf_counter()
    neighbors, weights = nearest_candidates(vectors, candidates, max(widths.values()))
    neighbor_seconds = perf_counter() - started
    runs = {}
    for budget, width in widths.items():
        started = perf_counter()
        graph = csr_matrix(
            (weights[:, :width].ravel().astype(np.float64),
             neighbors[:, :width].ravel(),
             np.arange(0, (len(vectors) + 1) * width, width)),
            shape=(len(vectors), len(candidates)),
        ).tocsc()
        selected, objective = greedy_facility_location(graph, budget)
        rows = candidates[selected].tolist()
        if len(set(rows)) != budget:
            raise ValueError("Greedy selection returned duplicate rows")
        runs[budget] = {
            "top_t": width,
            "seconds": perf_counter() - started,
            "coverage_objective": objective,
            "row_indices": rows,
        }
        print(f"k={budget} t={width} coverage={objective:.6f} "
              f"seconds={runs[budget]['seconds']:.3f}", flush=True)

    output = EMBEDDINGS.parent / "mmlu_facility_location.json"
    output.write_text(json.dumps({
        "source_sha256": source_hash,
        "client_count": len(questions),
        "candidate_count": len(candidates),
        "alpha": ALPHA,
        "neighbor_seconds": neighbor_seconds,
        "runs": runs,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
