from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search import BaseSearch
from beir.retrieval.search.sparse import SparseSearch


def test_sparse_retrieval_without_embedding_files():
    model = Mock()
    model.encode_corpus.return_value = np.array([[1, 0], [0, 1]])
    model.encode_query.return_value = np.array([0, 1])
    retriever = EvaluateRetrieval(SparseSearch(model), k_values=[1])
    corpus = {"d1": {"text": "apple"}, "d2": {"text": "pear"}}

    assert retriever.retrieve(corpus, {"q": "pear"}, query_weights=True) == {"q": {"d2": 1.0}}


def test_unsupported_embedding_file_operations():
    search = SparseSearch(Mock())

    with pytest.raises(NotImplementedError):
        search.encode({}, {})
    with pytest.raises(NotImplementedError):
        search.search_from_files("queries.pkl", ["corpus.0.pkl"], top_k=1)


def test_search_is_still_required():
    with pytest.raises(TypeError, match="search"):
        BaseSearch()
