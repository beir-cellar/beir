from __future__ import annotations

import pytest

from beir.retrieval.evaluation import EvaluateRetrieval


@pytest.mark.parametrize(
    ("scores", "hit"),
    [
        ({"10": 1.0, "2": 1.0}, 1.0),
        ({"2": 1.0, "10": 1.0}, 1.0),
        ({"2": 1.0, "10": 2.0}, 0.0),
    ],
)
def test_custom_metrics_break_exact_score_ties_like_trec(scores, hit):
    qrels = {"q": {"2": 1}}
    results = {"q": scores}
    _, mean_ap, _, _ = EvaluateRetrieval.evaluate(qrels, results, [1, 2])
    evaluate = EvaluateRetrieval.evaluate_custom

    assert mean_ap["MAP@1"] == hit
    assert evaluate(qrels, results, [1, 2], "mrr") == {"MRR@1": hit, "MRR@2": mean_ap["MAP@2"]}
    assert evaluate(qrels, results, [1], "recall_cap") == {"R_cap@1": hit}
    assert evaluate(qrels, results, [1], "top_k_accuracy") == {"Accuracy@1": hit}
    assert evaluate(qrels, results, [1], "hole") == {"Hole@1": 1 - hit}
