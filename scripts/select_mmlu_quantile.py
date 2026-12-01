"""Select MMLU questions at deterministic distance quantiles within semantic clusters."""

import hashlib
import json
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.cluster import KMeans

from select_mmlu import BUDGETS, EMBEDDINGS, SOURCE

OUTPUT = EMBEDDINGS.parent / "quantile"
CLUSTERS_PER_SUBJECT = 5
CLUSTER_SEED = 0
CLUSTER_INITIALIZATIONS = 10


def proportional_quotas(groups, budget):
    sizes = np.array([len(group) for group in groups], dtype=np.int64)
    quotas, remainders = np.divmod(budget * sizes, sizes.sum())
    remaining = budget - quotas.sum()
    quotas[np.argsort(-remainders, kind="stable")[:remaining]] += 1
    return quotas


def main():
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    metadata = json.loads(EMBEDDINGS.with_suffix(".json").read_text())
    table = pq.read_table(SOURCE, columns=["question", "subject"])
    questions = table["question"].to_pylist()
    subjects = np.array(table["subject"].to_pylist())
    vectors = np.load(EMBEDDINGS, allow_pickle=False)
    if (
        metadata["source_sha256"] != source_hash
        or metadata["row_order"] != "source_parquet"
        or list(vectors.shape) != metadata["shape"]
        or vectors.shape != (len(questions), 2560)
        or len(questions) != 14_042
    ):
        raise ValueError("Embedding metadata or shape does not match the source")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Clustering requires finite nonzero embeddings")
    vectors /= norms[:, None]

    counts = Counter(questions)
    candidates = np.array([i for i, q in enumerate(questions) if counts[q] == 1])
    subject_groups = [
        candidates[subjects[candidates] == subject] for subject in np.unique(subjects)
    ]
    subject_clusters = []
    for group in subject_groups:
        clustering = KMeans(
            n_clusters=CLUSTERS_PER_SUBJECT,
            random_state=CLUSTER_SEED,
            n_init=CLUSTER_INITIALIZATIONS,
        ).fit(vectors[group])
        # Predict against the fitted centers, as in the experimental comparison.
        labels = clustering.predict(vectors[group])
        clusters = []
        for label, center in enumerate(clustering.cluster_centers_):
            members = group[labels == label]
            distances = np.linalg.norm(vectors[members] - center, axis=1)
            clusters.append(members[np.lexsort((members, distances))])
        subject_clusters.append(clusters)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = {}
    for budget in BUDGETS:
        selected = []
        for clusters, subject_quota in zip(
            subject_clusters, proportional_quotas(subject_groups, budget), strict=True
        ):
            for cluster, quota in zip(
                clusters, proportional_quotas(clusters, subject_quota), strict=True
            ):
                if quota:
                    ranks = ((2 * np.arange(quota) + 1) * len(cluster)) // (2 * quota)
                    selected.extend(cluster[ranks].tolist())
        if len(selected) != budget or len(set(selected)) != budget:
            raise ValueError(f"Invalid selection for budget {budget}")
        runs[str(budget)] = {"row_indices": selected}
        submission = {"budget": budget, "questions": [questions[i] for i in selected]}
        (OUTPUT / f"selection_{budget}.json").write_text(
            json.dumps(submission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    (OUTPUT / "mmlu_quantile.json").write_text(
        json.dumps({
            "source_sha256": source_hash,
            "candidate_count": len(candidates),
            "clusters_per_subject": CLUSTERS_PER_SUBJECT,
            "cluster_seed": CLUSTER_SEED,
            "cluster_initializations": CLUSTER_INITIALIZATIONS,
            "runs": runs,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved selections for {BUDGETS} to {OUTPUT}")


if __name__ == "__main__":
    main()
