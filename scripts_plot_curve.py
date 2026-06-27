"""Generate the real false-hit curve PNG from cached QQP embeddings (fast)."""
import os
from cacheguard.embedder import Embedder
from cacheguard.benchmark.dataset import load_qqp
from cacheguard.benchmark.runner import run_benchmark
from cacheguard.benchmark.plot import save_curve_png

os.makedirs("assets", exist_ok=True)
rows = load_qqp(limit=5000)
thresholds = [round(0.70 + 0.02 * i, 2) for i in range(13)]
results = run_benchmark(rows, Embedder("all-MiniLM-L6-v2"), thresholds, cache_dir=".emb_cache")
save_curve_png(results, "assets/false_hit_curve.png")
print("wrote assets/false_hit_curve.png")
