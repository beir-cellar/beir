import numpy as np
import pytest

pytest.importorskip("faiss")

from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense import DenseRetrievalExactSearch


class FixedEncoder:
    vectors = {"x": [1, 0], "y": [0, 1], "a": [0.8, 0.15], "b": [8, 6], "c": [-0.3, 2], "zero": [0, 0]}

    def encode_queries(self, queries, **kwargs):
        return np.array([self.vectors[q] for q in queries], dtype=np.float32)

    def encode_corpus(self, corpus, **kwargs):
        return self.encode_queries([d["text"] for d in corpus])


@pytest.mark.parametrize("k", [2, 4])
def test_saved_embeddings_preserve_score_function(tmp_path, k):
    corpus = {d: {"text": d} for d in ("a", "b", "c", "zero")}
    queries = {"qx": "x", "qy": "y"}
    model = DenseRetrievalExactSearch(FixedEncoder(), corpus_chunk_size=2)
    for metric, best in [("cos_sim", ["a", "c"]), ("dot", ["b", "b"])]:
        retriever = EvaluateRetrieval(model, k_values=[k], score_function=metric)
        direct = retriever.retrieve(corpus, queries)
        saved = retriever.encode_and_retrieve(corpus, queries, encode_output_path=tmp_path)
        for qid, expected_doc in zip(queries, best):
            assert max(saved[qid], key=saved[qid].get) == expected_doc
            assert saved[qid] == pytest.approx(direct[qid], abs=1e-6)
