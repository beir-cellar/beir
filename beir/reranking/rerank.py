from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


# Parent class for any reranking model
class Rerank:
    def __init__(self, model, batch_size: int = 128, **kwargs):
        self.cross_encoder = model
        self.batch_size = batch_size
        self.rerank_results = {}

    def rerank(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        results: dict[str, dict[str, float]],
        top_k: int,
    ) -> dict[str, dict[str, float]]:
        sentence_pairs, pair_ids = [], []

        if top_k > 0:
            for query_id in results:
                if len(results[query_id]) > top_k:
                    doc_ids = [
                        doc_id
                        for doc_id, _ in sorted(results[query_id].items(), key=lambda item: item[1], reverse=True)[
                            :top_k
                        ]
                    ]
                else:
                    doc_ids = list(results[query_id])

                for doc_id in doc_ids:
                    pair_ids.append([query_id, doc_id])
                    title = corpus[doc_id].get("title") or ""
                    text = corpus[doc_id].get("text") or ""
                    corpus_text = (title + " " + text).strip()
                    sentence_pairs.append([queries[query_id], corpus_text])

        self.rerank_results = {query_id: {} for query_id in results}
        if not sentence_pairs:
            return self.rerank_results

        #### Starting to Rerank using cross-attention
        logging.info(f"Starting To Rerank Top-{top_k}....")
        rerank_scores = [
            float(score) for score in self.cross_encoder.predict(sentence_pairs, batch_size=self.batch_size)
        ]

        #### Reranking results
        for pair, score in zip(pair_ids, rerank_scores):
            query_id, doc_id = pair[0], pair[1]
            self.rerank_results[query_id][doc_id] = score

        return self.rerank_results
