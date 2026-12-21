#!/usr/bin/env python3
"""Build the TF-IDF, LSA (semantic) and NMF topic indexes.

Outputs under data/index/:
- tfidf_vectorizer.joblib, tfidf_matrix.npz
- svd_model.joblib, lsa_docs.npy (L2-normalised)
- nmf_model.joblib, doc_topics.npy, topic_terms.json
- doc_ids.npy, index_stats.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import MiniBatchNMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from stopwords import STOP_WORDS

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.parquet"
INDEX_DIR = ROOT / "data" / "index"
N_COMPONENTS_LSA = 150
N_TOPICS = 15
SEED = 42


def main() -> int:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(CORPUS, columns=["doc_id", "title", "text"])
    texts = (frame["title"].astype(str).str.strip() + " " + frame["text"].astype(str).str.strip()).tolist()
    doc_ids = frame["doc_id"].astype(str).to_numpy()
    print("docs:", len(texts))

    t0 = time.time()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.50,
        max_features=60_000,
        sublinear_tf=True,
        stop_words=STOP_WORDS,
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        dtype=np.float32,
    )
    X = vectorizer.fit_transform(texts)
    print(f"TF-IDF: {X.shape}, nnz={X.nnz:,}, {time.time()-t0:.1f}s")
    joblib.dump(vectorizer, INDEX_DIR / "tfidf_vectorizer.joblib", compress=3)
    sparse.save_npz(INDEX_DIR / "tfidf_matrix.npz", X, compressed=True)

    t0 = time.time()
    svd = TruncatedSVD(n_components=N_COMPONENTS_LSA, random_state=SEED, algorithm="randomized", n_iter=7)
    lsa_docs = svd.fit_transform(X).astype(np.float32)
    lsa_docs = normalize(lsa_docs, norm="l2", copy=False)
    joblib.dump(svd, INDEX_DIR / "svd_model.joblib", compress=3)
    np.save(INDEX_DIR / "lsa_docs.npy", lsa_docs)
    print(
        f"LSA: {lsa_docs.shape}, explained variance={svd.explained_variance_ratio_.sum():.3f}, "
        f"{time.time()-t0:.1f}s"
    )

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sample_n = min(20_000, X.shape[0])
    sample_idx = np.sort(rng.choice(X.shape[0], size=sample_n, replace=False))
    nmf = MiniBatchNMF(
        n_components=N_TOPICS,
        init="nndsvda",
        random_state=SEED,
        batch_size=1024,
        max_iter=250,
        tol=1e-3,
    )
    nmf.fit(X[sample_idx])
    doc_topics = nmf.transform(X).astype(np.float32)
    joblib.dump(nmf, INDEX_DIR / "nmf_model.joblib", compress=3)
    np.save(INDEX_DIR / "doc_topics.npy", doc_topics)
    terms = np.asarray(vectorizer.get_feature_names_out())
    topics = []
    for topic_id, weights in enumerate(nmf.components_):
        top_idx = np.argsort(weights)[::-1][:15]
        top_terms = [str(terms[i]) for i in top_idx if weights[i] > 0]
        topics.append(
            {
                "topic_id": int(topic_id),
                "label": " · ".join(top_terms[:3]) if top_terms else f"Topic {topic_id}",
                "top_terms": top_terms,
            }
        )
    (INDEX_DIR / "topic_terms.json").write_text(
        json.dumps(topics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.save(INDEX_DIR / "doc_ids.npy", doc_ids)
    print(f"NMF topics: {N_TOPICS}, sample={sample_n}, {time.time()-t0:.1f}s")
    for topic in topics:
        print(f"  T{topic['topic_id']:02d}: {', '.join(topic['top_terms'][:8])}")

    stats = {
        "docs": int(len(doc_ids)),
        "tfidf_features": int(X.shape[1]),
        "tfidf_nnz": int(X.nnz),
        "lsa_components": N_COMPONENTS_LSA,
        "lsa_explained_variance": round(float(svd.explained_variance_ratio_.sum()), 4),
        "topics": N_TOPICS,
        "nmf_sample_docs": sample_n,
        "seed": SEED,
    }
    (INDEX_DIR / "index_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
