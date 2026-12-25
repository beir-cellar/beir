import pytest

from beir.retrieval.evaluation import EvaluateRetrieval


@pytest.mark.parametrize("n", [1, 3, 10])
def test_repeated_cutoffs_preserve_standard_metrics(n):
    qrels = {str(i): {"target": 1} for i in range(n)}
    results = {str(i): {"target": 1.0} for i in range(n)}
    cutoffs = [1, 2, 1]
    expected = EvaluateRetrieval.evaluate(qrels, results, [1, 2])
    assert EvaluateRetrieval.evaluate(qrels, results, cutoffs) == expected
    assert cutoffs == [1, 2, 1]
