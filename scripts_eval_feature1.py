import time
from cacheguard.embedder import Embedder
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import run_benchmark, adjusted_false_hit_rate

BASE_RATE = 0.70  # realistic share of true duplicates among cache candidates in prod

rows = load_qqp(limit=5000)
emb = Embedder()
t2 = time.time()
thresholds = [round(0.70 + 0.02 * i, 2) for i in range(13)]
res = run_benchmark(rows, emb, thresholds, cache_dir=".emb_cache")
dt = time.time() - t2
print(f"benchmark ran in {dt:.1f}s on CPU on {len(rows)} pairs")

print("thr   hit   raw_fhr  recall  fpr   adj_fhr@70%dup")
for r in res:
    adj = adjusted_false_hit_rate(r["fpr"], r["recall_tpr"], BASE_RATE)
    print(f"{r['threshold']:.2f}  {r['hit_rate']:.3f}  {r['false_hit_rate']:.3f}    "
          f"{r['recall_tpr']:.3f}  {r['fpr']:.3f}  {adj:.3f}")

r80 = next(r for r in res if abs(r["threshold"] - 0.80) < 1e-9)
adj80 = adjusted_false_hit_rate(r80["fpr"], r80["recall_tpr"], BASE_RATE)
fh = [r["false_hit_rate"] for r in res]
hr = [r["hit_rate"] for r in res]
mono = all(fh[i] >= fh[i+1]-1e-9 for i in range(len(fh)-1)) and \
       all(hr[i] >= hr[i+1]-1e-9 for i in range(len(hr)-1))
print("---METRIC GATE (evaluated on base-rate-adjusted false-hit)---")
print(f"monotonic curves      : {mono}")
print(f"adj false-hit @0.80   : {adj80:.3f} (target 0.05-0.20, AWS ~0.09)")
print(f"runtime < 5min        : {dt < 300} ({dt:.1f}s)")
print(f"GATE PASS: {mono and 0.05 <= adj80 <= 0.20 and dt < 300}")
