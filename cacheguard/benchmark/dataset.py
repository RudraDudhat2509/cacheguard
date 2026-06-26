from datasets import load_dataset


def load_qqp(limit: int | None = None) -> list[tuple[str, str, bool]]:
    """Load Quora Question Pairs as (question1, question2, is_duplicate) triples.

    Uses the sentence-transformers/quora-duplicates 'pair-class' config, whose
    `label` is 1 when the two questions are duplicates (same answer) and 0 when
    they are not (similar-looking but different answer = false-hit candidate).
    """
    ds = load_dataset(
        "sentence-transformers/quora-duplicates", "pair-class", split="train"
    )
    rows: list[tuple[str, str, bool]] = []
    for i, ex in enumerate(ds):
        if limit is not None and i >= limit:
            break
        rows.append((ex["sentence1"], ex["sentence2"], bool(ex["label"])))
    return rows
