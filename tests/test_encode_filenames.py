from unittest.mock import Mock

import numpy as np

from beir.retrieval.search.dense import DenseRetrievalExactSearch


def test_encode_custom_corpus_shards(tmp_path):
    encoder = Mock()
    encoder.encode_queries.return_value = np.ones((1, 2), dtype=np.float32)
    encoder.encode_corpus.side_effect = lambda docs, **kwargs: np.ones((len(docs), 2), dtype=np.float32)
    retriever = DenseRetrievalExactSearch(encoder, corpus_chunk_size=2)
    corpus = {str(i): {"text": f"document {i}"} for i in range(3)}
    queries = {"q": "example query"}
    options = dict(encode_output_path=tmp_path, query_filename="model-q.pkl", corpus_filename="model-docs-*.pkl")

    retriever.encode(corpus, queries, **options)
    assert {file.name for file in tmp_path.iterdir()} == {"model-q.pkl", "model-docs-0.pkl", "model-docs-1.pkl"}

    retriever.encode(corpus, queries, **options)
    encoder.encode_queries.assert_called_once()
    assert encoder.encode_corpus.call_count == 2
