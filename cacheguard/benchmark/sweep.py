from cacheguard.benchmark.runner import run_benchmark, adjusted_false_hit_rate
from cacheguard.embedder import Embedder


def run_sweep(rows, model_names, thresholds, embedder_factory=Embedder, cache_dir=None):
    """Run the false-hit benchmark across several embedding models.

    A model that fails to load is skipped so one bad model never kills the
    whole sweep. Returns {model_name: curve}.
    """
    sweep = {}
    for name in model_names:
        try:
            embedder = embedder_factory(name)
        except Exception:
            continue
        sweep[name] = run_benchmark(rows, embedder, thresholds, cache_dir=cache_dir)
    return sweep


def _row_at_hit_rate(curve, target_hit_rate):
    return min(curve, key=lambda r: abs(r["hit_rate"] - target_hit_rate))


def rank_models(sweep, target_hit_rate, dup_base_rate: float = 0.70):
    """Rank models by base-rate-adjusted false-hit at a matched hit-rate.

    Comparing at the same coverage (hit-rate) is the fair question: 'at equal
    savings, which embedding model serves the fewest wrong answers?'
    Returns [(model, adjusted_false_hit_rate)] sorted safest-first.
    """
    scored = []
    for name, curve in sweep.items():
        r = _row_at_hit_rate(curve, target_hit_rate)
        adj = adjusted_false_hit_rate(r["fpr"], r["recall_tpr"], dup_base_rate)
        scored.append((name, round(adj, 6)))
    return sorted(scored, key=lambda x: x[1])
