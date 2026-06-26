import numpy as np

from cacheguard.decision import classify
from cacheguard.telemetry import record_decision


class SafetyCache:
    """Semantic cache that verifies risky (danger-band) matches before reusing.

    Decision per query:
      - hit      (sim >= high):           serve cached answer, no LLM call.
      - verified (danger band, judge YES): serve cached answer, no LLM call.
      - blocked  (danger band, judge NO):  call the LLM (a wrong reuse avoided).
      - miss     (sim < low):              call the LLM, store the result.
    """

    def __init__(self, embedder, store, judge, llm_fn, high: float = 0.93,
                 low: float = 0.80, emit_telemetry: bool = True):
        self.embedder = embedder
        self.store = store
        self.judge = judge
        self.llm_fn = llm_fn
        self.high = high
        self.low = low
        self.emit_telemetry = emit_telemetry

    def _decide(self, query: str) -> dict:
        vec = np.asarray(self.embedder.encode([query])[0])
        match = self.store.best_match(vec)
        similarity = match[0] if match else 0.0
        decision = classify(similarity, self.high, self.low) if match else "miss"

        if decision == "hit":
            return {"answer": match[1], "decision": "hit",
                    "similarity": similarity, "llm_called": False}

        if decision == "danger":
            _, cached_answer, cached_query = match
            if self.judge.are_equivalent(query, cached_query, cached_answer):
                return {"answer": cached_answer, "decision": "verified",
                        "similarity": similarity, "llm_called": False}
            answer = self.llm_fn(query)
            self.store.add(vec, answer, query)
            return {"answer": answer, "decision": "blocked",
                    "similarity": similarity, "llm_called": True}

        answer = self.llm_fn(query)
        self.store.add(vec, answer, query)
        return {"answer": answer, "decision": "miss",
                "similarity": similarity, "llm_called": True}

    def ask(self, query: str) -> dict:
        result = self._decide(query)
        record_decision(result, enabled=self.emit_telemetry)
        return result
