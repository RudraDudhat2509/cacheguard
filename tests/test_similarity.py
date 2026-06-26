import numpy as np

from cacheguard.similarity import cosine, max_similarity


def test_cosine_identical_is_one():
    v = np.array([1.0, 0.0, 0.0])
    assert abs(cosine(v, v) - 1.0) < 1e-6


def test_cosine_orthogonal_is_zero():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine(a, b)) < 1e-6


def test_max_similarity_finds_best():
    q = np.array([1.0, 0.0])
    matrix = np.array([[0.0, 1.0], [0.9, 0.1], [1.0, 0.0]])
    idx, score = max_similarity(q, matrix)
    assert idx == 2
    assert abs(score - 1.0) < 1e-6


def test_max_similarity_empty_matrix():
    q = np.array([1.0, 0.0])
    idx, score = max_similarity(q, np.empty((0, 2)))
    assert idx == -1
    assert score == 0.0
