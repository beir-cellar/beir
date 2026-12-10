from __future__ import annotations

import pytest

from beir.retrieval.custom_metrics import hole, mrr, recall_cap, top_k_accuracy


@pytest.mark.parametrize(
    ("metric", "prefix", "at_1", "at_2"),
    [
        (hole, "Hole", 0.5, 0.25),
        (mrr, "MRR", 0, 0.25),
        (recall_cap, "R_cap", 0, 0.5),
        (top_k_accuracy, "Accuracy", 0, 0.5),
    ],
)
def test_unjudged_topics_do_not_contribute(metric, prefix, at_1, at_2):
    qrels = {"judged": {"relevant": 1}, "missing": {"other": 1}}
    scores = {"unassessed": 2.0, "relevant": 1.0}
    results = {"judged": scores, "extra": scores}

    assert metric(qrels, results, [1, 2]) == {f"{prefix}@1": at_1, f"{prefix}@2": at_2}
    assert metric(qrels, {"extra": scores}, [1, 2]) == {f"{prefix}@1": 0, f"{prefix}@2": 0}
