"""Latency of SafetyCache.ask() by decision path, no network: stub llm_fn (instant) and stub judge (instant YES).
Gray-zone JUDGE latency is measured separately with the real API in run_judge_e2e.py; this script gives the cacheguard overhead
(embedding + lookup) per path. 500 queries per path, one fresh single-entry store per query."""
import numpy as np, time
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached
from cacheguard.cache_store import CacheStore
from cacheguard.embedder import Embedder
from cacheguard.safety_cache import SafetyCache

class YesJudge:
    def are_equivalent(self, *a): return True
rows = load_qqp(limit=5000); q1 = [r[0] for r in rows]; q2 = [r[1] for r in rows]
emb = Embedder("all-MiniLM-L6-v2")
a = _encode_cached(emb, q1, "benchmarks/.emb"); b = _encode_cached(emb, q2, "benchmarks/.emb")
sim = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
paths = {"hit (>=0.93)": np.where(sim >= .93)[0], "gray (0.80-0.93), stub judge": np.where((sim >= .8) & (sim < .93))[0], "miss (<0.80)": np.where(sim < .8)[0]}
rng = np.random.default_rng(0)
emb.encode(["warmup"])
for name, idxs in paths.items():
    t = []
    for i in rng.choice(idxs, 500, replace=False):
        store = CacheStore(); store.add(a[i], "cached answer", q1[i])
        sc = SafetyCache(emb, store, YesJudge(), lambda q: "gen", emit_telemetry=False)
        s = time.perf_counter(); r = sc.ask(q2[i]); t.append((time.perf_counter() - s) * 1000)
    t = np.array(t); print(f"{name:32s} p50 {np.percentile(t,50):.1f} ms  p95 {np.percentile(t,95):.1f} ms  (n=500)")
