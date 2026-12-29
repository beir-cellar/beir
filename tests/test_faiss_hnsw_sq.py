from __future__ import annotations

import numpy as np
import pytest

from beir.retrieval.search.dense import HNSWSQFaissSearch

pytest.importorskip("faiss")


class _Search(HNSWSQFaissSearch):
    # BaseSearch also requires the offline embedding methods.
    def encode(self, *args, **kwargs):
        raise NotImplementedError

    def search_from_files(self, *args, **kwargs):
        raise NotImplementedError


class _Model:
    def encode_corpus(self, corpus, **kwargs):
        return self.encode_queries([doc["text"] for doc in corpus], **kwargs)

    def encode_queries(self, queries, normalize_embeddings, **kwargs):
        vectors = np.array([text.split() for text in queries], dtype=np.float32)
        if normalize_embeddings:
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


@pytest.mark.parametrize("quantizer", ["QT_8bit", "QT_fp16"])
@pytest.mark.parametrize(
    ("score_function", "expected"),
    [
        ("dot", {"large": 6.0, "aligned": 2.0, "opposite": -4.0}),
        ("cos_sim", {"large": 3 / np.sqrt(13), "aligned": 1.0, "opposite": -1.0}),
    ],
)
def test_hnsw_sq_indexes_and_scores_model_embeddings(quantizer, score_function, expected):
    searcher = _Search(_Model(), quantizer_type=quantizer, hnsw_store_n=8)
    corpus = {"large": {"text": "3 2"}, "aligned": {"text": "1 0"}, "opposite": {"text": "-2 0"}}
    scores = searcher.search(corpus, {"q": "2 0"}, top_k=3, score_function=score_function)["q"]
    assert scores == pytest.approx(expected, abs=0.03)
    assert max(scores, key=scores.get) == max(expected, key=expected.get)
