import numpy as np

from cacheguard.benchmark.sweep import run_sweep, rank_models


class FakeEmbedder:
    """Each 'model' shifts the non-duplicate pair's vector, so models differ."""

    def __init__(self, name="m", b2=(0.96, 0.28)):
        self.name = name
        self._b2 = list(b2)

    def encode(self, texts):
        base = {"a1": [1.0, 0.0], "a2": [1.0, 0.0], "b1": [1.0, 0.0], "b2": self._b2}
        return np.array([base[t] for t in texts])


def test_sweep_runs_all_models():
    rows = [("a1", "a2", True), ("b1", "b2", False)]
    sweep = run_sweep(
        rows, ["m1", "m2"], thresholds=[0.90],
        embedder_factory=lambda name: FakeEmbedder(name),
    )
    assert set(sweep.keys()) == {"m1", "m2"}
    assert sweep["m1"][0]["threshold"] == 0.90


def test_rank_models_sorted_by_safety():
    sweep = {
        "safe": [{"threshold": 0.85, "hit_rate": 0.5, "false_hit_rate": 0.05,
                  "recall_tpr": 0.8, "fpr": 0.05}],
        "risky": [{"threshold": 0.85, "hit_rate": 0.5, "false_hit_rate": 0.40,
                   "recall_tpr": 0.8, "fpr": 0.50}],
    }
    ranked = rank_models(sweep, target_hit_rate=0.5)
    assert ranked[0][0] == "safe"
    assert ranked[-1][0] == "risky"


def test_failed_model_does_not_crash_sweep():
    rows = [("a1", "a2", True), ("b1", "b2", False)]

    def factory(name):
        if name == "bad":
            raise RuntimeError("model load failed")
        return FakeEmbedder(name)

    sweep = run_sweep(rows, ["bad", "m2"], thresholds=[0.90], embedder_factory=factory)
    assert "bad" not in sweep
    assert "m2" in sweep
