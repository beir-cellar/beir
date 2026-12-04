import numpy as np
import pytest

from beir.retrieval.search.dense import DenseRetrievalExactSearch
from beir.retrieval.search.dense.util import save_embeddings


def test_saved_embedding_search_returns_only_indexed_neighbors(tmp_path):
    pytest.importorskip("faiss")
    corpus = tmp_path / "corpus.pkl"
    queries = tmp_path / "queries.pkl"
    save_embeddings(np.eye(2, dtype=np.float32), ["first", "last"], corpus)
    save_embeddings(np.array([[1, 0]], dtype=np.float32), ["query"], queries)

    search = DenseRetrievalExactSearch(model=None)
    assert search.search_from_files(queries, [corpus], top_k=4) == {"query": {"first": 1.0, "last": 0.0}}
