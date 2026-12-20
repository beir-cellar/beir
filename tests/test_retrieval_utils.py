from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from beir.reranking.rerank import Rerank
from beir.retrieval.search.dense.util import pickle_load, save_embeddings
from beir.retrieval.search.sparse.sparse_search import SparseSearch
from beir.util import load_runfile, save_runfile


class _DummySparseModel:
    def __init__(self, matrix: np.ndarray):
        self.matrix = matrix

    def encode_corpus(self, documents, batch_size=16):
        return self.matrix

    def encode_query(self, query):
        return [0]


class _DummyCrossEncoder:
    def __init__(self):
        self.calls = 0

    def predict(self, sentence_pairs, batch_size=128):
        self.calls += 1
        if not sentence_pairs:
            raise ValueError("Empty sentence_pairs passed to predict()")
        return [float(len(q) + len(d)) for q, d in sentence_pairs]


class _ConcreteSparseSearch(SparseSearch):
    def encode(self, *args, **kwargs):
        raise NotImplementedError

    def search_from_files(self, *args, **kwargs):
        raise NotImplementedError


def test_sparse_search_top_k_exceeds_corpus_and_resets_results():
    # Shape (vocab=1, num_docs=3)
    matrix = np.array([[0.2, 0.9, 0.5]])
    searcher = _ConcreteSparseSearch(_DummySparseModel(matrix))
    corpus = {
        "d1": {"title": "a", "text": "one"},
        "d2": {"title": "b", "text": "two"},
        "d3": {"title": "c", "text": "three"},
    }

    res1 = searcher.search(corpus, {"q1": "hello"}, top_k=100, score_function="dot")
    assert set(res1.keys()) == {"q1"}
    assert set(res1["q1"].keys()) == {"d1", "d2", "d3"}
    assert res1["q1"]["d2"] == pytest.approx(0.9)

    # A subsequent search must not retain stale query IDs from earlier calls.
    res2 = searcher.search(corpus, {"q2": "world"}, top_k=2, score_function="dot")
    assert set(res2.keys()) == {"q2"}
    assert len(res2["q2"]) == 2

    # top_k == 0 returns empty per-query results cleanly.
    res3 = searcher.search(corpus, {"q3": "zero"}, top_k=0, score_function="dot")
    assert res3 == {"q3": {}}


def test_rerank_handles_none_fields_and_empty_candidates():
    ce = _DummyCrossEncoder()
    reranker = Rerank(ce)
    corpus = {
        "d1": {"title": None, "text": "body text"},
        "d2": {"title": "only title", "text": None},
    }
    queries = {"q1": "query"}

    # None title/text fields must not raise TypeError.
    reranked = reranker.rerank(corpus, queries, {"q1": {"d1": 0.8, "d2": 0.4}}, top_k=2)
    assert set(reranked["q1"].keys()) == {"d1", "d2"}
    assert ce.calls == 1

    # Empty candidate set or top_k=0 must not invoke predict([]).
    empty_res = reranker.rerank(corpus, queries, {"q1": {}}, top_k=5)
    assert empty_res == {"q1": {}}
    assert ce.calls == 1

    zero_k_res = reranker.rerank(corpus, queries, {"q1": {"d1": 0.8}}, top_k=0)
    assert zero_k_res == {"q1": {}}
    assert ce.calls == 1


def test_save_and_load_runfile_ranks_and_whitespace(tmp_path):
    runfile = tmp_path / "run.trec"
    results = {"q1": {"d1": 0.2, "d2": 0.9, "d3": 0.5}}
    save_runfile(str(runfile), results, run_name="testrun", top_k=2)

    lines = [line.strip() for line in runfile.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines == [
        "q1 Q0 d2 1 0.9 testrun",
        "q1 Q0 d3 2 0.5 testrun",
    ]

    # load_runfile must handle tab-delimited, multi-space, and blank lines.
    mixed_runfile = tmp_path / "mixed.trec"
    mixed_runfile.write_text(
        "\nq1\tQ0\td2\t1\t0.9\ttestrun\n\nq1  Q0  d3  2  0.5  testrun\n",
        encoding="utf-8",
    )
    loaded = load_runfile(str(mixed_runfile))
    assert loaded == {"q1": {"d2": 0.9, "d3": 0.5}}


def test_save_embeddings_bare_filename_and_tensor_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    emb_list = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    save_embeddings(emb_list, ["d1", "d2"], output_filename="bare_emb.pkl")

    assert os.path.isfile(tmp_path / "bare_emb.pkl")
    reps, lookup = pickle_load(str(tmp_path / "bare_emb.pkl"))
    assert lookup == ["d1", "d2"]
    np.testing.assert_allclose(reps, np.array([[1.0, 2.0], [3.0, 4.0]]))
