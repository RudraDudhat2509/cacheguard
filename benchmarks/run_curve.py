"""False-hit curve with bootstrap CIs, and 4-model comparison at EQUAL hit rate. QQP first 5000 pairs, seed 0, 1000 bootstrap resamples."""
import json, sys, numpy as np
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import _encode_cached, adjusted_false_hit_rate
from cacheguard.embedder import Embedder

rows = load_qqp(limit=5000)
q1 = [r[0] for r in rows]; q2 = [r[1] for r in rows]; dup = np.array([r[2] for r in rows])
print(f"n={len(rows)} dup_rate={dup.mean():.3f}", flush=True)

def sims_for(name):
    e = Embedder(name)
    a = _encode_cached(e, q1, "benchmarks/.emb"); b = _encode_cached(e, q2, "benchmarks/.emb")
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)

def stats(s, d, t):
    hit = s >= t; n = hit.sum()
    fh = ((~d) & hit).sum() / n if n else 0.0                     # QQP-native false-hit rate
    tpr = (d & hit).sum() / max(d.sum(), 1); fpr = ((~d) & hit).sum() / max((~d).sum(), 1)
    return hit.mean(), fh, adjusted_false_hit_rate(fpr, tpr, 0.70)

rng = np.random.default_rng(0)
B = 1000; idx = [rng.integers(0, len(rows), len(rows)) for _ in range(B)]
ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
out = {}

mini = sims_for("all-MiniLM-L6-v2")
print("\nCURVE all-MiniLM-L6-v2 (native = share of served answers that are wrong on QQP; adj = projected to 70% true-duplicate traffic)")
print("thr  hit_rate  native_FH [95% CI]        adjusted_FH [95% CI]")
for t in (0.75, 0.80, 0.85, 0.90, 0.93):
    h, fh, adj = stats(mini, dup, t)
    bs = np.array([stats(mini[i], dup[i], t) for i in idx])
    print(f"{t:.2f} {h:7.3f}   {fh:.3f} [{ci(bs[:,1])[0]:.3f},{ci(bs[:,1])[1]:.3f}]   {adj:.3f} [{ci(bs[:,2])[0]:.3f},{ci(bs[:,2])[1]:.3f}]", flush=True)
    out[f"curve_{t}"] = dict(hit=h, native=fh, adj=adj, native_ci=ci(bs[:,1]), adj_ci=ci(bs[:,2]))

TARGET = 0.30
print(f"\nMODEL COMPARISON at equal hit rate {TARGET:.0%} (threshold = quantile so each model serves exactly 30% of pairs), adjusted FH, 70% dup prior")
res = {}
for m in ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "BAAI/bge-small-en-v1.5", "thenlper/gte-small"]:
    s = mini if m.startswith("all-MiniLM") else sims_for(m)
    def adj_at(si, di):
        t = np.quantile(si, 1 - TARGET); return stats(si, di, t)[2]
    res[m] = (s, adj_at(s, dup), np.array([adj_at(s[i], dup[i]) for i in idx]))
    print(f"{m:26s} adj FH {res[m][1]:.3f} [{ci(res[m][2])[0]:.3f},{ci(res[m][2])[1]:.3f}]", flush=True)
base = res["all-MiniLM-L6-v2"]
for m in res:
    if m == "all-MiniLM-L6-v2": continue
    rel = 1 - res[m][2] / base[2]
    print(f"{m:26s} relative reduction vs MiniLM: {1-res[m][1]/base[1]:+.1%} [{ci(rel)[0]:+.1%},{ci(rel)[1]:+.1%}]")
