import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cacheguard.benchmark.runner import adjusted_false_hit_rate


def save_curve_png(results: list[dict], path: str, dup_base_rate: float = 0.70) -> None:
    """Plot the safety-vs-savings tradeoff of a semantic cache across thresholds."""
    thr = [r["threshold"] for r in results]
    hit = [r["hit_rate"] for r in results]
    fhr = [r["false_hit_rate"] for r in results]
    adj = [adjusted_false_hit_rate(r["fpr"], r["recall_tpr"], dup_base_rate) for r in results]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(thr, hit, color="#22c55e", marker="o", linewidth=2, label="cache hit rate (savings)")
    ax.plot(thr, fhr, color="#ef4444", marker="o", linewidth=2, label="false-hit rate — QQP worst case")
    ax.plot(thr, adj, color="#f59e0b", marker="o", linestyle="--", linewidth=2,
            label=f"false-hit rate — realistic ({int(dup_base_rate*100)}% dup traffic)")

    # mark the vendor folklore threshold
    ax.axvline(0.85, color="#94a3b8", linestyle=":", linewidth=1.5)
    ax.annotate('vendors say\n"use 0.85"', xy=(0.85, 0.55), xytext=(0.86, 0.62),
                fontsize=9, color="#475569")

    ax.set_xlabel("similarity threshold")
    ax.set_ylabel("rate")
    ax.set_title("Semantic cache: the safety vs savings tradeoff (Quora Question Pairs)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.95)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
