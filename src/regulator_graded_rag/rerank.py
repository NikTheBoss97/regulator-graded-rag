# Author: Nicola Antonello
"""Reranking the first stage's top passages with a cross-encoder (ADR-0009).

A cross-encoder reads the question with each passage and scores the pair. The pipeline
asks it once per question for the first stage's top DEPTH passages, and rerank() then
reorders only the top d of them by that score; ranks d + 1 to DEPTH keep the first
stage's order. Every depth reuses the one scoring pass, so the depth is no part of the
scores' cache key.
"""

from collections.abc import Sequence
from typing import Protocol

from regulator_graded_rag.bm25 import Hit


class Scorer(Protocol):
    """A cross-encoder: a relevance score for each passage text read with the question,
    and the device and libraries it runs on, which join the scores' cache key."""

    def score(self, question: str, passages: Sequence[str]) -> list[float]: ...

    def runtime(self) -> dict[str, str]: ...


def rerank(hits: Sequence[Hit], scores: Sequence[float], depth: int) -> list[Hit]:
    """The top depth hits ordered by their scores, best first, each carrying its score,
    with ties in first-stage order; then the other hits as the first stage gave them."""
    if len(scores) != len(hits):
        raise ValueError(f"{len(scores)} scores for {len(hits)} hits")
    top = sorted(range(min(depth, len(hits))), key=lambda i: (-scores[i], i))
    return [Hit(hits[i].passage_id, scores[i]) for i in top] + list(hits[depth:])
