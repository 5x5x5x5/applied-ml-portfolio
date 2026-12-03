"""Hybrid BM25 + TF-IDF/LSA Dense Retrieval & RAG Evaluation Harness.

Provides genuine semantic + lexical hybrid retrieval via Reciprocal Rank Fusion
(RRF) — replacing hash-based placeholder vectors — and standard IR evaluation
metrics (Recall@k, MRR, NDCG@k) for pharmaceutical QA benchmarks.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    score: float
    text: str


class HybridPharmaRetriever:
    """BM25 + Dense TF-IDF/LSA Hybrid Retriever with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, rrf_k: int = 60, svd_components: int = 16) -> None:
        self.rrf_k = rrf_k
        self.svd_components = svd_components
        self._doc_ids: list[str] = []
        self._texts: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._dense_matrix: np.ndarray | None = None

    def index(self, docs: Sequence[tuple[str, str]]) -> None:
        self._doc_ids = [d[0] for d in docs]
        self._texts = [d[1] for d in docs]
        tokenized = [_tokenize(t) for t in self._texts]
        self._bm25 = BM25Okapi(tokenized)

        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        tfidf_mat = self._tfidf.fit_transform(self._texts)
        n_comp = min(self.svd_components, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
        if tfidf_mat.shape[0] >= 6 and n_comp >= 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(tfidf_mat)
        else:
            self._svd = None
            dense = tfidf_mat.toarray()
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        self._dense_matrix = dense / np.maximum(norms, 1e-8)

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[RetrievedDoc]:
        assert self._bm25 is not None and self._tfidf is not None and self._dense_matrix is not None
        bm25_scores = np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=np.float64)
        q_tfidf = self._tfidf.transform([query])
        q_dense = self._svd.transform(q_tfidf)[0] if self._svd is not None else q_tfidf.toarray()[0]
        q_dense = q_dense / max(float(np.linalg.norm(q_dense)), 1e-8)
        dense_scores = self._dense_matrix @ q_dense

        if mode == "bm25":
            order = np.argsort(-bm25_scores)[:top_k]
            return [RetrievedDoc(self._doc_ids[i], float(bm25_scores[i]), self._texts[i]) for i in order]
        if mode == "dense":
            order = np.argsort(-dense_scores)[:top_k]
            return [RetrievedDoc(self._doc_ids[i], float(dense_scores[i]), self._texts[i]) for i in order]

        # Reciprocal Rank Fusion
        bm25_ranks = np.argsort(np.argsort(-bm25_scores)) + 1
        dense_ranks = np.argsort(np.argsort(-dense_scores)) + 1
        rrf_scores = 1.0 / (self.rrf_k + bm25_ranks) + 1.0 / (self.rrf_k + dense_ranks)
        order = np.argsort(-rrf_scores)[:top_k]
        return [RetrievedDoc(self._doc_ids[i], float(rrf_scores[i]), self._texts[i]) for i in order]


def evaluate_retrieval(
    retriever: HybridPharmaRetriever,
    queries: Sequence[tuple[str, set[str]]],
    mode: str = "hybrid",
    k: int = 3,
) -> dict[str, float]:
    """Compute Recall@1, Recall@k, MRR, and NDCG@k over labeled (query, relevant_doc_ids)."""
    rec1, reck, mrrs, ndcgs = [], [], [], []
    for q, rel in queries:
        hits = retriever.retrieve(q, top_k=max(k, 5), mode=mode)
        ids = [h.doc_id for h in hits]
        rec1.append(1.0 if ids[:1] and ids[0] in rel else 0.0)
        reck.append(len(set(ids[:k]) & rel) / max(len(rel), 1))
        rr = 0.0
        for rank, did in enumerate(ids, start=1):
            if did in rel:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
        dcg = sum((1.0 / math.log2(r + 1)) for r, did in enumerate(ids[:k], start=1) if did in rel)
        idcg = sum((1.0 / math.log2(r + 1)) for r in range(1, min(len(rel), k) + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return {
        "recall_at_1": round(float(np.mean(rec1)), 4),
        f"recall_at_{k}": round(float(np.mean(reck)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)), 4),
    }
