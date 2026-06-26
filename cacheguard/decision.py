def classify(similarity: float, high: float = 0.93, low: float = 0.80) -> str:
    """Classify a candidate cache match into hit / danger / miss.

    - hit    (>= high): clearly the same -> trust the cached answer.
    - danger (>= low):  similar but risky -> verify before trusting.
    - miss   (< low):   not close enough -> call the LLM.
    """
    if similarity >= high:
        return "hit"
    if similarity >= low:
        return "danger"
    return "miss"
