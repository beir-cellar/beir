from __future__ import annotations

from copy import deepcopy

from beir.retrieval.evaluation import EvaluateRetrieval


def test_filtering_matching_ids_does_not_modify_the_retrieval_run():
    qrels = {"q1": {"q1": 1, "d2": 0}, "q2": {"d3": 1}}
    results = {"q1": {"q1": 2.0, "d2": 1.0}, "q2": {"d3": 3.0}}
    original = deepcopy(results)

    without_identical_ids = EvaluateRetrieval.evaluate(qrels, results, [1])
    with_identical_ids = EvaluateRetrieval.evaluate(qrels, results, [1], ignore_identical_ids=False)

    assert without_identical_ids[0] == {"NDCG@1": 0.5}
    assert with_identical_ids[0] == {"NDCG@1": 1.0}
    assert results == original
