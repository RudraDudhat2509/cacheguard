from cacheguard.decision import classify


def test_high_similarity_is_hit():
    assert classify(0.95) == "hit"


def test_danger_band():
    assert classify(0.85) == "danger"


def test_low_is_miss():
    assert classify(0.50) == "miss"


def test_boundaries():
    assert classify(0.93) == "hit"      # >= high
    assert classify(0.80) == "danger"   # >= low
    assert classify(0.7999) == "miss"
