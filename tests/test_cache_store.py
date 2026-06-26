import numpy as np

from cacheguard.cache_store import CacheStore


def test_add_and_best_match():
    s = CacheStore()
    s.add(np.array([1.0, 0.0]), "ans-A", "query A")
    sim, ans, q = s.best_match(np.array([1.0, 0.0]))
    assert ans == "ans-A"
    assert abs(sim - 1.0) < 1e-6


def test_empty_store_returns_none():
    s = CacheStore()
    assert s.best_match(np.array([1.0, 0.0])) is None


def test_eviction_at_max_size():
    s = CacheStore(max_size=2)
    s.add(np.array([1.0, 0.0]), "a", "qa")
    s.add(np.array([0.0, 1.0]), "b", "qb")
    s.add(np.array([0.7, 0.7]), "c", "qc")  # evicts oldest ("a")
    assert len(s) == 2
    sim, ans, q = s.best_match(np.array([1.0, 0.0]))
    assert ans != "a"
