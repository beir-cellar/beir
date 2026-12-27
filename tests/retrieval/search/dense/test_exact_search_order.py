from __future__ import annotations

import torch

from beir.retrieval.search.dense import DenseRetrievalExactSearch


class ScalarEncoder:
    def encode_queries(self, queries, **kwargs):
        return torch.tensor([[float(query)] for query in queries])

    def encode_corpus(self, corpus, **kwargs):
        return torch.tensor([[float(doc["text"])] for doc in corpus])


def test_return_sorted_orders_final_hits_across_chunks():
    searcher = DenseRetrievalExactSearch(ScalarEncoder(), corpus_chunk_size=2)
    corpus = {f"d{i}": {"text": str(i)} for i in (2, 4, 1, 3)}
    queries = {"d4": "1", "q": "-1"}

    results = searcher.search(corpus, queries, top_k=3, score_function="dot", return_sorted=True)

    # Exclude the self-match for d4 and rank the remaining hits globally.
    assert list(results["d4"].items()) == [("d3", 3.0), ("d2", 2.0), ("d1", 1.0)]
    assert list(results["q"].items()) == [("d1", -1.0), ("d2", -2.0), ("d3", -3.0)]
    assert searcher.search(corpus, queries, top_k=3, score_function="dot") == results
