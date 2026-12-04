import json

import pytest

from beir.datasets.data_loader import GenericDataLoader


@pytest.mark.parametrize("show_progress_bar", [True, False])
def test_corpus_progress_does_not_change_documents(tmp_path, capsys, show_progress_bar):
    record = {"_id": "doc1", "title": "Title", "text": "A passage"}
    (tmp_path / "corpus.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    corpus = GenericDataLoader(data_folder=str(tmp_path), show_progress_bar=show_progress_bar).load_corpus()
    assert corpus == {"doc1": {"title": "Title", "text": "A passage"}}
    assert bool(capsys.readouterr().err) == show_progress_bar
