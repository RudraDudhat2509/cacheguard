import numpy as np
from collections import deque

from cacheguard.similarity import max_similarity


class CacheStore:
    """Bounded in-memory store of (embedding, answer, query) with FIFO eviction."""

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._vecs: deque = deque()
        self._answers: deque = deque()
        self._queries: deque = deque()

    def add(self, vec: np.ndarray, answer: str, query: str) -> None:
        if len(self._vecs) >= self.max_size:
            self._vecs.popleft()
            self._answers.popleft()
            self._queries.popleft()
        self._vecs.append(np.asarray(vec))
        self._answers.append(answer)
        self._queries.append(query)

    def best_match(self, vec: np.ndarray):
        if not self._vecs:
            return None
        matrix = np.vstack(self._vecs)
        idx, score = max_similarity(np.asarray(vec), matrix)
        if idx < 0:
            return None
        return score, self._answers[idx], self._queries[idx]

    def __len__(self) -> int:
        return len(self._vecs)
