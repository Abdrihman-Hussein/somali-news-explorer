#!/usr/bin/env python3
"""Search and topic-discovery engine for Somali News Explorer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.parquet"
INDEX_DIR = ROOT / "data" / "index"
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
RRF_K = 60


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


class NewsSearchIndex:
    def __init__(self) -> None:
        self.frame = pd.read_parquet(
            CORPUS,
            columns=[
                "doc_id",
                "title",
                "text",
                "source",
                "dataset",
                "category",
                "published_date",
                "url",
                "word_count",
            ],
        )
        self.doc_ids = self.frame["doc_id"].astype(str).to_numpy()
        self.vectorizer = joblib.load(INDEX_DIR / "tfidf_vectorizer.joblib")
        self.X = sparse.load_npz(INDEX_DIR / "tfidf_matrix.npz").tocsr()
        self.svd = joblib.load(INDEX_DIR / "svd_model.joblib")
        self.lsa_docs = np.load(INDEX_DIR / "lsa_docs.npy")
        self.nmf = joblib.load(INDEX_DIR / "nmf_model.joblib")
        self.doc_topics = np.load(INDEX_DIR / "doc_topics.npy")
        self.topic_terms = json.loads(
            (INDEX_DIR / "topic_terms.json").read_text(encoding="utf-8")
        )
        self.doc_topic_argmax = self.doc_topics.argmax(axis=1)
        self.dataset = self.frame["dataset"].astype(str).to_numpy()
        self.source = self.frame["source"].astype(str).to_numpy()
        self.category = self.frame["category"].fillna("").astype(str).to_numpy()
        self.labeled = self.category != ""
        self._id_to_pos = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}

    def _allowed_mask(
        self,
        dataset: str | None = None,
        source: str | None = None,
        category: str | None = None,
        topic: int | None = None,
        labeled_only: bool = False,
    ) -> np.ndarray:
        mask = np.ones(len(self.frame), dtype=bool)
        if dataset:
            mask &= self.dataset == dataset
        if source:
            mask &= self.source == source
        if category:
            mask &= self.category == category
        if topic is not None:
            mask &= self.doc_topic_argmax == int(topic)
        if labeled_only:
            mask &= self.labeled
        return mask

    def _scores(self, query: str):
        query = str(query or "").strip()
        if not query:
            return None, None
        q_vec = self.vectorizer.transform([query])
        lexical = np.asarray((self.X @ q_vec.T).toarray()).ravel()
        q_lsa = self.svd.transform(q_vec).astype(np.float32)
        q_lsa = normalize(q_lsa, norm="l2")
        semantic = (self.lsa_docs @ q_lsa.T).ravel()
        return lexical, semantic

    def _top_indices(self, scores: np.ndarray, mask: np.ndarray, limit: int = 300) -> list[int]:
        masked = np.where(mask, scores, -np.inf)
        if not np.isfinite(masked).any():
            return []
        k = min(limit, masked.size)
        idx = np.argpartition(masked, -k)[-k:]
        idx = idx[np.isfinite(masked[idx])]
        idx = idx[np.argsort(masked[idx])[::-1]]
        return [int(i) for i in idx]

    def _rrf_fuse(
        self,
        lexical: np.ndarray,
        semantic: np.ndarray,
        mask: np.ndarray,
        lexical_limit: int = 300,
        semantic_limit: int = 300,
        k: int = RRF_K,
    ) -> dict[int, float]:
        fused: dict[int, float] = {}

        def add(order: list[int]) -> None:
            for rank, idx in enumerate(order, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)

        lex_order = [
            i for i in self._top_indices(lexical, mask, lexical_limit) if lexical[i] > 0
        ]
        sem_order = [
            i for i in self._top_indices(semantic, mask, semantic_limit) if semantic[i] > 0
        ]
        if lex_order:
            add(lex_order)
        if sem_order:
            add(sem_order)
        return fused

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 10,
        dataset: str | None = None,
        source: str | None = None,
        category: str | None = None,
        topic: int | None = None,
        labeled_only: bool = False,
    ) -> list[dict]:
        lexical, semantic = self._scores(query)
        if lexical is None:
            return []
        mask = self._allowed_mask(dataset, source, category, topic, labeled_only)
        if not mask.any():
            return []

        if mode == "lexical":
            ranked = [
                idx
                for idx in self._top_indices(lexical, mask, max(top_k, 300))
                if lexical[idx] > 0
            ]
            fused_scores = {idx: float(lexical[idx]) for idx in ranked}
        elif mode == "semantic":
            ranked = [
                idx
                for idx in self._top_indices(semantic, mask, max(top_k, 300))
                if semantic[idx] > 0
            ]
            fused_scores = {idx: float(semantic[idx]) for idx in ranked}
        else:
            fused = self._rrf_fuse(lexical, semantic, mask)
            fused_scores = fused
            ranked = sorted(fused, key=fused.get, reverse=True)

        results = []
        for idx in ranked[: max(top_k, 1)]:
            row = self.frame.iloc[idx]
            results.append(
                {
                    "doc_id": str(row["doc_id"]),
                    "title": str(row["title"]),
                    "source": str(row["source"]),
                    "dataset": str(row["dataset"]),
                    "category": str(row["category"] or ""),
                    "published_date": str(row["published_date"] or ""),
                    "url": str(row["url"] or ""),
                    "snippet": self.snippet(str(row["text"]), query),
                    "score": float(fused_scores.get(idx, 0.0)),
                    "lexical_score": float(lexical[idx]),
                    "semantic_score": float(semantic[idx]),
                    "topic_id": int(self.doc_topic_argmax[idx]),
                }
            )
        return results

    @staticmethod
    def snippet(text: str, query: str, max_chars: int = 320) -> str:
        text = re.sub(r"\s+", " ", str(text or "")).strip()
        if len(text) <= max_chars:
            return text
        query_tokens = set(tokens(query))
        parts = re.split(r"(?<=[.!?])\s+", text)
        if query_tokens:
            best = max(
                parts,
                key=lambda part: (len(query_tokens & set(tokens(part))), -len(part)),
            )
            if query_tokens & set(tokens(best)):
                snippet = best
            else:
                snippet = text
        else:
            snippet = text
        if len(snippet) > max_chars:
            if query_tokens:
                # centre the window around the first matching token
                words = snippet.split()
                for i, word in enumerate(words):
                    if set(tokens(word)) & query_tokens:
                        start = max(0, i - 35)
                        snippet = " ".join(words[start : start + 70])
                        break
                if len(snippet) > max_chars:
                    snippet = snippet[:max_chars]
            else:
                snippet = snippet[:max_chars]
        snippet = snippet.strip()
        if snippet != text:
            snippet = "… " + snippet + " …"
        return snippet

    def topic(self, topic_id: int) -> dict:
        return self.topic_terms[int(topic_id)]

    def topic_docs(
        self, topic_id: int, top_k: int = 10, dataset: str | None = None
    ) -> list[dict]:
        mask = self._allowed_mask(dataset=dataset, topic=topic_id)
        weights = np.where(mask, self.doc_topics[:, int(topic_id)], -np.inf)
        k = min(max(top_k, 1), int(mask.sum()))
        if k <= 0:
            return []
        idx = np.argpartition(weights, -k)[-k:]
        idx = idx[np.isfinite(weights[idx])]
        idx = idx[np.argsort(weights[idx])[::-1]]
        results = []
        for i in idx:
            row = self.frame.iloc[int(i)]
            results.append(
                {
                    "doc_id": str(row["doc_id"]),
                    "title": str(row["title"]),
                    "source": str(row["source"]),
                    "dataset": str(row["dataset"]),
                    "category": str(row["category"] or ""),
                    "snippet": self.snippet(str(row["text"]), "", max_chars=280),
                    "topic_weight": float(self.doc_topics[int(i), int(topic_id)]),
                }
            )
        return results

    def stats(self) -> dict:
        return {
            "docs": int(len(self.frame)),
            "datasets": self.frame["dataset"].value_counts().to_dict(),
            "sources": self.frame["source"].value_counts().to_dict(),
            "labeled": int(self.labeled.sum()),
            "topics": len(self.topic_terms),
        }
