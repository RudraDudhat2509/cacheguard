import pytest


@pytest.fixture
def sample_pairs():
    # (question_a, question_b, is_duplicate)
    return [
        ("how do i reset my password", "how can i reset my password", True),
        ("what is the refund policy for europe", "what is the refund policy for the us", False),
        ("how to learn python", "best way to learn python", True),
        ("how far is the moon", "how far is the sun", False),
    ]
