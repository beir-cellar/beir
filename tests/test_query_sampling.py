import json

import pytest
import torch

from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.dense.exact_search import DenseRetrievalExactSearch
from beir.datasets.data_loader import GenericDataLoader


@pytest.fixture
def dataset_folder(tmp_path):
    corpus = [
        {"_id": "d1", "title": "First document", "text": "Relevant text"},
        {"_id": "d2", "title": "Second document", "text": "Other text"},
    ]
    queries = [
        {"_id": f"q{index}", "text": f"Query {index}"}
        for index in range(1, 5)
    ]

    for filename, records in (("corpus.jsonl", corpus), ("queries.jsonl", queries)):
        (tmp_path / filename).write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    qrels_folder = tmp_path / "qrels"
    qrels_folder.mkdir()
    (qrels_folder / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        "q1\td1\t2\n"
        "q1\td2\t1\n"
        "q2\td1\t1\n"
        "q3\td1\t1\n"
        "q4\td1\t1\n",
        encoding="utf-8",
    )
    return tmp_path


@pytest.mark.parametrize("sample_options", [{"query_count": 2}, {"query_ratio": 0.5}])
def test_sampling_preserves_qrels_and_allows_reload(dataset_folder, sample_options):
    loader = GenericDataLoader(data_folder=str(dataset_folder))

    corpus, sampled_queries, sampled_qrels = loader.load(seed=42, **sample_options)

    assert set(corpus) == {"d1", "d2"}
    assert len(sampled_queries) == 2
    assert sampled_queries.keys() == sampled_qrels.keys()
    assert sampled_qrels["q1"] == {"d1": 2, "d2": 1}

    _, all_queries, all_qrels = loader.load()

    assert set(all_queries) == set(all_qrels) == {"q1", "q2", "q3", "q4"}

def test_single_sampled_query_can_be_retrieved_and_evaluated(dataset_folder):
    class FixedEncoder:
        def encode_queries(self, queries, **kwargs):
            assert queries == list(sampled_queries.values())
            return torch.tensor([[1.0, 0.0]])

        def encode_corpus(self, documents, **kwargs):
            return torch.tensor([
                [1.0, 0.0] if document["title"] == "First document" else [0.0, 1.0]
                for document in documents
            ])

    loader = GenericDataLoader(data_folder=str(dataset_folder))
    corpus, sampled_queries, sampled_qrels = loader.load(query_count=1, seed=42)
    assert len(sampled_queries) == 1

    retriever = EvaluateRetrieval(
        DenseRetrievalExactSearch(FixedEncoder()),
        k_values=[1],
    )
    results = retriever.retrieve(corpus, sampled_queries)

    assert results.keys() == sampled_queries.keys() == sampled_qrels.keys()
    query_id = next(iter(sampled_queries))
    assert max(results[query_id], key=results[query_id].get) == "d1"

    _, _, _, precision = retriever.evaluate(sampled_qrels, results, [1])
    assert precision == {"P@1": 1.0}

@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"query_count": 2, "query_ratio": 0.5},
            "Specify either query_count or query_ratio",
        ),
        ({"query_count": 0}, "query_count must be a positive integer"),
        ({"query_count": 5}, "exceeds the 4 queries"),
        ({"query_ratio": 0.0}, "query_ratio must be in"),
        ({"query_ratio": 1.1}, "query_ratio must be in"),
    ],
)
def test_sampling_rejects_invalid_options(dataset_folder, options, message):
    loader = GenericDataLoader(data_folder=str(dataset_folder))

    with pytest.raises(ValueError, match=message):
        loader.load(**options)