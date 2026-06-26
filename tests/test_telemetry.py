import numpy as np

from cacheguard import telemetry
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


def setup_function():
    telemetry.configure_for_test()
    telemetry.reset_spans()


def test_record_decision_one_span_with_attributes():
    telemetry.reset_spans()
    telemetry.record_decision({"decision": "hit", "similarity": 0.97, "llm_called": False})
    spans = telemetry.get_spans()
    assert len(spans) == 1
    a = spans[0].attributes
    assert a["cache.decision"] == "hit"
    assert abs(a["cache.similarity"] - 0.97) < 1e-6
    assert a["llm.called"] is False


def test_disabled_emits_no_span():
    telemetry.reset_spans()
    telemetry.record_decision({"decision": "miss", "similarity": 0.1, "llm_called": True}, enabled=False)
    assert len(telemetry.get_spans()) == 0


def _run_decision(table, judge_verdict, query, store_seed=None):
    telemetry.reset_spans()
    store = CacheStore()
    if store_seed:
        vec, ans, q = store_seed
        store.add(np.array(vec), ans, q)
    sc = SafetyCache(FakeEmbedder(table), store, FakeJudge(judge_verdict),
                     llm_fn=lambda q: "LLM", emit_telemetry=True)
    return sc.ask(query)


def test_all_four_decisions_emit_correctly_labeled_span():
    # miss
    out = _run_decision({"q": [1.0, 0.0]}, True, "q")
    s = telemetry.get_spans()
    assert len(s) == 1 and s[0].attributes["cache.decision"] == out["decision"] == "miss"
    assert s[0].attributes["llm.called"] is True

    # hit (exact match seeded)
    out = _run_decision({"q": [1.0, 0.0]}, True, "q",
                        store_seed=([1.0, 0.0], "cached", "q-old"))
    s = telemetry.get_spans()
    assert len(s) == 1 and s[0].attributes["cache.decision"] == out["decision"] == "hit"
    assert s[0].attributes["llm.called"] is False

    # verified (danger band, judge YES)
    out = _run_decision({"q2": [0.85, 0.5267]}, True, "q2",
                        store_seed=([1.0, 0.0], "cached", "q1"))
    s = telemetry.get_spans()
    assert len(s) == 1 and s[0].attributes["cache.decision"] == out["decision"] == "verified"
    assert s[0].attributes["llm.called"] is False

    # blocked (danger band, judge NO)
    out = _run_decision({"q2": [0.85, 0.5267]}, False, "q2",
                        store_seed=([1.0, 0.0], "cached", "q1"))
    s = telemetry.get_spans()
    assert len(s) == 1 and s[0].attributes["cache.decision"] == out["decision"] == "blocked"
    assert s[0].attributes["llm.called"] is True
