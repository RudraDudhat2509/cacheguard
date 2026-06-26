import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def max_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> tuple[int, float]:
    if matrix.shape[0] == 0:
        return -1, 0.0
    sims = matrix @ query_vec / (
        np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec) + 1e-12
    )
    best = int(np.argmax(sims))
    return best, float(sims[best])
