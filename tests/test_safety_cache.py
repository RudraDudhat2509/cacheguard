import numpy as np

from cacheguard.cache_store import CacheStore
from cacheguard.safety_cache import SafetyCache


class FakeEmbedder:
    def __init__(self, table):
        self.table = table

    def encode(self, texts):
        return np.array([self.table[t] for t in texts])


class FakeJudge:
    def __init__(self, verdict):
        self.verdict = verdict

    def are_equivalent(self, *a, **k):
        return self.verdict


def make(table, judge_verdict=True):
    calls = {"n": 0}

    def llm_fn(q):
        calls["n"] += 1
        return f"LLM:{q}"

    sc = SafetyCache(FakeEmbedder(table), CacheStore(), FakeJudge(judge_verdict),
                     llm_fn, emit_telemetry=False)
    return sc, calls


def test_miss_calls_llm_and_stores():
    sc, calls = make({"q1": [1.0, 0.0]})
    out = sc.ask("q1")
    assert out["decision"] == "miss"
    assert out["llm_called"] is True
    assert out["answer"] == "LLM:q1"
    assert calls["n"] == 1


def test_exact_repeat_is_hit_no_llm():
    sc, calls = make({"q1": [1.0, 0.0]})
    sc.ask("q1")            # miss, stores
    out = sc.ask("q1")      # identical -> hit
    assert out["decision"] == "hit"
    assert out["llm_called"] is False
    assert calls["n"] == 1


def test_danger_band_verified_serves_cache():
    table = {"q1": [1.0, 0.0], "q2": [0.85, 0.5267]}  # cos ~0.85
    sc, calls = make(table, judge_verdict=True)
    sc.ask("q1")
    out = sc.ask("q2")
    assert out["decision"] == "verified"
    assert out["llm_called"] is False


def test_danger_band_blocked_calls_llm():
    table = {"q1": [1.0, 0.0], "q2": [0.85, 0.5267]}
    sc, calls = make(table, judge_verdict=False)  # judge says NOT equivalent
    sc.ask("q1")
    out = sc.ask("q2")
    assert out["decision"] == "blocked"
    assert out["llm_called"] is True
