import os

from cacheguard.benchmark.plot import save_curve_png, save_comparison_png


def test_saves_valid_png(tmp_path):
    results = [
        {"threshold": 0.75, "hit_rate": 0.6, "false_hit_rate": 0.12, "fpr": 0.20, "recall_tpr": 0.8},
        {"threshold": 0.90, "hit_rate": 0.3, "false_hit_rate": 0.03, "fpr": 0.05, "recall_tpr": 0.5},
    ]
    out = tmp_path / "curve.png"
    save_curve_png(results, str(out))
    assert os.path.exists(out)
    with open(out, "rb") as f:
        header = f.read(8)
    assert header[:4] == b"\x89PNG"      # valid PNG signature
    assert os.path.getsize(out) > 2000


def test_saves_comparison_png(tmp_path):
    out = tmp_path / "vs.png"
    save_comparison_png(505, 1141, 196, 991, str(out))
    assert os.path.exists(out)
    with open(out, "rb") as f:
        assert f.read(4) == b"\x89PNG"
    assert os.path.getsize(out) > 2000
