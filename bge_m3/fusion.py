"""Combine dense and sparse MLDR retrieval runs."""


def fuse(
    dense: list[tuple[str, float]],
    sparse: list[tuple[str, float]],
    k: int = 1000,
    *,
    alpha: float = 0.2,
) -> list[tuple[str, float]]:
    """Merge top-k hits using dense scores and raw sparse impacts."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    # Insertion order makes the score sort resolve ties like the official run.
    scores = {
        docid: (impact / 10_000) * (1 - alpha)
        for docid, impact in sparse[:k]
    }
    for docid, score in dense[:k]:
        scores[docid] = scores.get(docid, 0.0) + score * alpha

    return sorted(scores.items(), key=lambda hit: hit[1], reverse=True)[:k]
