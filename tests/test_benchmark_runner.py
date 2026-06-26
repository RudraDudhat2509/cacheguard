import numpy as np

from cacheguard.benchmark.runner import run_benchmark, adjusted_false_hit_rate


class FakeEmbedder:
    """Maps each unique string to a fixed vector for deterministic tests."""

    def __init__(self, table):
        self.table = table

    def encode(self, texts):
        return np.array([self.table[t] for t in texts])


def test_curve_monotonic_and_bounded():
    table = {
        "a1": [1.0, 0.0], "a2": [1.0, 0.0],      # cos = 1.0, dup True  -> correct hit
        "b1": [1.0, 0.0], "b2": [0.96, 0.28],    # cos ~0.96, dup False -> false hit
    }
    rows = [("a1", "a2", True), ("b1", "b2", False)]
    emb = FakeEmbedder(table)
    res = run_benchmark(rows, emb, thresholds=[0.90, 0.99])
    by_t = {r["threshold"]: r for r in res}
    # at 0.90 both hit -> 1 false / 2 hits = 0.5
    assert abs(by_t[0.90]["false_hit_rate"] - 0.5) < 1e-6
    # at 0.99 only the duplicate (cos 1.0) hits -> 0 false
    assert by_t[0.99]["false_hit_rate"] == 0.0
    # hit_rate decreases as threshold rises
    assert by_t[0.99]["hit_rate"] <= by_t[0.90]["hit_rate"]


def test_no_hits_gives_zero_false_hit_rate():
    table = {"x": [1.0, 0.0], "y": [0.0, 1.0]}
    rows = [("x", "y", False)]
    emb = FakeEmbedder(table)
    res = run_benchmark(rows, emb, thresholds=[0.99])
    assert res[0]["hit_rate"] == 0.0
    assert res[0]["false_hit_rate"] == 0.0


def test_tpr_and_fpr_base_rate_independent():
    table = {
        "a1": [1.0, 0.0], "a2": [1.0, 0.0],      # dup, cos 1.0
        "b1": [1.0, 0.0], "b2": [0.96, 0.28],    # non-dup, cos ~0.96
    }
    rows = [("a1", "a2", True), ("b1", "b2", False)]
    res = run_benchmark(rows, FakeEmbedder(table), thresholds=[0.99])
    r = res[0]
    # at 0.99 only the duplicate hits: recall 1.0, fpr 0.0
    assert r["recall_tpr"] == 1.0
    assert r["fpr"] == 0.0


def test_adjusted_false_hit_rate_matches_realistic_prior():
    # FPR ~0.21, recall ~0.76 (the real QQP @0.80 numbers); at 70% dup base rate
    fhr = adjusted_false_hit_rate(fpr=0.21, recall_tpr=0.76, dup_base_rate=0.70)
    assert 0.05 <= fhr <= 0.20  # lands near AWS's ~9%, not QQP's worst-case 31%


def test_adjusted_false_hit_rate_no_traffic_is_zero():
    assert adjusted_false_hit_rate(fpr=0.0, recall_tpr=0.0, dup_base_rate=0.7) == 0.0


class CountingEmbedder:
    model_name = "fake-model"

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.array([self.table[t] for t in texts])


def test_embedding_cache_avoids_recompute(tmp_path):
    table = {"a1": [1.0, 0.0], "a2": [1.0, 0.0], "b1": [1.0, 0.0], "b2": [0.0, 1.0]}
    rows = [("a1", "a2", True), ("b1", "b2", False)]
    cache_dir = str(tmp_path / "emb")

    emb1 = CountingEmbedder(table)
    run_benchmark(rows, emb1, thresholds=[0.9], cache_dir=cache_dir)
    assert emb1.calls == 2  # one encode for q1s, one for q2s (cold cache)

    emb2 = CountingEmbedder(table)
    run_benchmark(rows, emb2, thresholds=[0.9], cache_dir=cache_dir)
    assert emb2.calls == 0  # warm cache -> no encode calls at all
