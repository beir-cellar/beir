from beir.retrieval.custom_metrics import recall_cap


def test_capped_recall_includes_queries_without_relevant_documents():
    qrels = {"matched": {"a": 1}, "nonrelevant": {"a": 0}, "empty": {}}
    results = {query: {"a": 1.0} for query in qrels}
    assert recall_cap(qrels, results, [1, 5]) == {"R_cap@1": 0.33333, "R_cap@5": 0.33333}
