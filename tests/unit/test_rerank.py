# Author: Nicola Antonello
import pytest

from regulator_graded_rag.bm25 import Hit
from regulator_graded_rag.rerank import rerank

HITS = [Hit(f"171.{n}:1", 10.0 - n) for n in range(5)]


def ids(found: list[Hit]) -> list[str]:
    return [hit.passage_id for hit in found]


def test_rerank_reorders_only_the_top_depth() -> None:
    # The reranker's scores reorder the first three; 171.3 scores highest of all but
    # sits below the depth, so it keeps its place.
    found = rerank(HITS, [0.1, 0.9, 0.5, 0.99, 0.2], 3)
    assert ids(found) == ["171.1:1", "171.2:1", "171.0:1", "171.3:1", "171.4:1"]
    assert [hit.score for hit in found[:3]] == [0.9, 0.5, 0.1]


def test_rerank_keeps_first_stage_order_below_depth() -> None:
    # Below the depth the first stage's hits stand as they were, scores included.
    found = rerank(HITS, [0.1, 0.9, 0.5, 0.99, 0.2], 2)
    assert found[2:] == HITS[2:]


def test_rerank_ties_keep_first_stage_order() -> None:
    found = rerank(HITS[:3], [0.5, 0.5, 0.7], 3)
    assert ids(found) == ["171.2:1", "171.0:1", "171.1:1"]


def test_a_depth_beyond_the_list_reorders_all_of_it() -> None:
    found = rerank(HITS[:2], [0.1, 0.2], 10)
    assert ids(found) == ["171.1:1", "171.0:1"]


def test_scores_must_match_the_hits() -> None:
    with pytest.raises(ValueError, match="scores"):
        rerank(HITS, [0.1, 0.2], 3)
