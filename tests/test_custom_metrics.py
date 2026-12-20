from __future__ import annotations

import pytest

from beir.retrieval.custom_metrics import hole, mrr, recall_cap, top_k_accuracy


@pytest.mark.parametrize("metric", [mrr, recall_cap, top_k_accuracy, hole])
@pytest.mark.parametrize("n_queries", [1, 3])
def test_repeated_cutoffs_do_not_change_scores(metric, n_queries):
    qrels = {str(i): {"doc": 1} for i in range(n_queries)}
    results = {qid: {"unjudged": 2.0, "doc": 1.0} for qid in qrels}

    assert metric(qrels, results, [2, 1, 2]) == metric(qrels, results, [2, 1])
