import numpy as np


def run_benchmark(rows, embedder, thresholds: list[float]) -> list[dict]:
    """Measure false-hit rate vs hit-rate across thresholds on labeled pairs.

    For each pair, a "cache hit" happens when cosine similarity >= threshold.
    A hit on a non-duplicate pair (label False) is a FALSE hit -- the cache
    would have served a wrong answer. Validated against human labels.

    All sentences are batch-encoded in two calls (not one per pair), then
    pairwise cosine is computed vectorized -- the difference between minutes
    and hours on real datasets.
    """
    q1s = [r[0] for r in rows]
    q2s = [r[1] for r in rows]
    dups = [bool(r[2]) for r in rows]

    v1 = np.asarray(embedder.encode(q1s), dtype=float)
    v2 = np.asarray(embedder.encode(q2s), dtype=float)

    num = np.sum(v1 * v2, axis=1)
    den = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12
    sims = num / den

    pairs = list(zip(sims.tolist(), dups))

    results = []
    total = len(pairs)
    dup_total = sum(1 for _, dup in pairs if dup)
    nondup_total = total - dup_total
    for t in thresholds:
        hits = [(sim, dup) for sim, dup in pairs if sim >= t]
        n_hits = len(hits)
        dup_hits = sum(1 for _, dup in hits if dup)
        false_hits = n_hits - dup_hits
        hit_rate = n_hits / total if total else 0.0
        false_hit_rate = (false_hits / n_hits) if n_hits else 0.0
        # base-rate-independent: conditional on the true label
        recall_tpr = (dup_hits / dup_total) if dup_total else 0.0
        fpr = (false_hits / nondup_total) if nondup_total else 0.0
        results.append(
            {
                "threshold": round(t, 4),
                "hit_rate": round(hit_rate, 6),
                "false_hit_rate": round(false_hit_rate, 6),  # QQP-native (worst case)
                "recall_tpr": round(recall_tpr, 6),
                "fpr": round(fpr, 6),
            }
        )
    return results


def adjusted_false_hit_rate(fpr: float, recall_tpr: float, dup_base_rate: float) -> float:
    """False-hit rate a real cache would see, given its true-duplicate base rate.

    Base-rate-independent FPR/TPR let us project to any production prior:
    P(wrong | served) = FPR*(1-p) / [FPR*(1-p) + TPR*p], where p = dup base rate.
    """
    served_wrong = fpr * (1.0 - dup_base_rate)
    served_right = recall_tpr * dup_base_rate
    denom = served_wrong + served_right
    return (served_wrong / denom) if denom else 0.0


def main():
    from cacheguard.embedder import Embedder
    from cacheguard.benchmark.dataset import load_qqp

    rows = load_qqp(limit=5000)
    thresholds = [round(0.70 + 0.02 * i, 2) for i in range(13)]  # 0.70..0.94
    results = run_benchmark(rows, Embedder(), thresholds)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
