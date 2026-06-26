"""Feature 3 gate: does the safety cache cut wrong answers without killing savings?

Replays real QQP pairs. Each pair seeds the cache with q1, then queries q2.
- Naive cache: serve whenever similarity >= LOW (threshold-only).
- Safety cache: the real SafetyCache.ask code path, with an ORACLE judge
  (perfect equivalence from the human label) to isolate the *mechanism*
  from judge quality. The real judge's accuracy is gated separately (Feature 6).
"""
import numpy as np
from cacheguard.embedder import Embedder
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached
from cacheguard.cache_store import CacheStore
from cacheguard.safety_cache import SafetyCache

LOW, HIGH = 0.80, 0.93

rows = load_qqp(limit=4000)
q1s = [r[0] for r in rows]
q2s = [r[1] for r in rows]
dups = [bool(r[2]) for r in rows]

emb = Embedder("all-MiniLM-L6-v2")
v1 = _encode_cached(emb, q1s, ".emb_cache")  # cached from Feature 2 -> instant
v2 = _encode_cached(emb, q2s, ".emb_cache")


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class OneVecEmbedder:
    def __init__(self, vec):
        self.vec = vec

    def encode(self, texts):
        return np.array([self.vec])


class OracleJudge:
    def __init__(self, verdict):
        self.verdict = verdict

    def are_equivalent(self, *a, **k):
        return self.verdict


correct_naive = false_naive = 0
correct_safety = false_safety = served_safety = 0

for i in range(len(rows)):
    sim = cos(v1[i], v2[i])
    dup = dups[i]

    # naive: serve if sim >= LOW
    if sim >= LOW:
        if dup:
            correct_naive += 1
        else:
            false_naive += 1

    # safety: drive the real SafetyCache with an oracle judge
    store = CacheStore()
    store.add(v1[i], "cached-answer", q1s[i])
    sc = SafetyCache(OneVecEmbedder(v2[i]), store, OracleJudge(dup),
                     llm_fn=lambda q: "LLM", high=HIGH, low=LOW)
    out = sc.ask(q2s[i])
    if out["decision"] in ("hit", "verified"):  # an answer was reused
        served_safety += 1
        if dup:
            correct_safety += 1
        else:
            false_safety += 1

reduction = (false_naive - false_safety) / false_naive if false_naive else 0.0
retention = correct_safety / correct_naive if correct_naive else 0.0

print(f"pairs: {len(rows)}")
print(f"naive  @{LOW}: correct_hits={correct_naive}  false_hits={false_naive}")
print(f"safety {LOW}-{HIGH}: correct_hits={correct_safety}  false_hits={false_safety}")
print("---METRIC GATE---")
print(f"false-hit reduction : {reduction:.1%} (target >= 80%)")
print(f"correct-hit retention: {retention:.1%} (target >= 80%)")
print(f"GATE PASS: {reduction >= 0.80 and retention >= 0.80}")
