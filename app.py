#!/usr/bin/env python3
"""Streamlit website for Somali News Explorer: semantic search + topic discovery.

Run from the project root:
    python -m streamlit run app.py --server.port 8503 --server.address 127.0.0.1
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from search import NewsSearchIndex, tokens  # noqa: E402

CATEGORIES = ["Politics", "Business", "Sports", "Technology", "Education"]
DATASETS = ["All datasets", "SomaliWeb-v1", "XL-Sum", "VOA"]
MODES = ["Hybrid (recommended)", "Lexical TF-IDF", "Semantic LSA"]


@st.cache_resource
def load_index() -> NewsSearchIndex:
    return NewsSearchIndex()


def highlight(text: str, query: str) -> str:
    escaped = html.escape(str(text))
    query_tokens = sorted({t for t in tokens(query) if len(t) >= 3}, key=len, reverse=True)
    for token in query_tokens[:12]:
        escaped = re.sub(
            f"({re.escape(html.escape(token))})",
            r"<mark>\1</mark>",
            escaped,
            flags=re.IGNORECASE,
        )
    return escaped


st.set_page_config(page_title="Somali News Explorer", page_icon="🔎", layout="wide")
st.title("Somali News Explorer")
st.caption(
    "Semantic search and topic discovery over **56,393** Somali news documents "
    "(SomaliWeb v1 + XL-Sum/BBC + VOA)."
)
st.warning(
    "**Local research demo.** The corpus is published separately on Hugging Face "
    "([abdrihman/somali-news-explorer](https://huggingface.co/datasets/abdrihman/somali-news-explorer)) "
    "under mixed source licences; treat it as non-commercial research data. "
    "SomaliWeb v1 is CC BY-SA 4.0; XL-Sum/BBC is CC BY-NC-SA 4.0; VOA-produced "
    "text is public domain. The 250 restricted local-publisher rows are excluded. "
    "Generated index files remain local-only; see the dataset card before reuse."
)

try:
    index = load_index()
except Exception as exc:
    st.error(f"Index not found. Run `python src/build_index.py` first.\n\n{exc}")
    st.stop()

with st.sidebar:
    st.header("Corpus")
    stats = index.stats()
    st.write(f"**{stats['docs']:,} documents**")
    for dataset, count in stats["datasets"].items():
        st.write(f"{dataset}: **{int(count):,}**")
    st.caption(
        "56,393 total = 55,888 SomaliWeb + 492 BBC XL-Sum + 13 VOA. "
        "Only the 505 XL-Sum/VOA documents have category labels."
    )
    st.divider()
    st.header("Filters")
    dataset_filter = st.selectbox("Dataset", DATASETS)
    category_filter = st.selectbox("Category (labelled docs only)", ["All categories"] + CATEGORIES)
    source_options = ["All sources"] + sorted(set(index.source.tolist()))
    source_filter = st.selectbox("Source", source_options)
    top_k = st.slider("Number of results", 5, 20, 10)
    st.caption(
        "Hybrid combines TF-IDF lexical ranking and LSA latent-semantic ranking "
        "with reciprocal-rank fusion."
    )

dataset_value = None if dataset_filter == "All datasets" else dataset_filter
category_value = None if category_filter == "All categories" else category_filter
source_value = None if source_filter == "All sources" else source_filter
labeled_only = category_value is not None

search_tab, topics_tab, about_tab = st.tabs(["🔎 Search", "🧭 Topics", "ℹ️ About & limitations"])

with search_tab:
    query = st.text_input(
        "Search Somali news",
        placeholder="e.g. doorashada Soomaaliya, ama ganacsiga dhaqaalaha",
    )
    mode_label = st.radio("Search mode", MODES, horizontal=True)
    mode = {"Hybrid (recommended)": "hybrid", "Lexical TF-IDF": "lexical", "Semantic LSA": "semantic"}[mode_label]

    if query.strip():
        results = index.search(
            query,
            mode=mode,
            top_k=top_k,
            dataset=dataset_value,
            source=source_value,
            category=category_value,
            labeled_only=labeled_only,
        )
        st.write(f"### {len(results)} results for “{query.strip()}”")
        if not results:
            st.info(
                "No matching documents. Try a Somali query with common words "
                "(e.g. Soomaaliya, dowladda, ciyaaraha, ganacsiga), or remove filters."
            )
        for rank, item in enumerate(results, start=1):
            with st.container(border=True):
                st.markdown(f"**{rank}. {html.escape(item['title'])}**")
                meta = f"{item['dataset']} · {item['source']}"
                if item["category"]:
                    meta += f" · **{item['category']}**"
                if item["published_date"]:
                    meta += f" · {item['published_date']}"
                meta += f" · topic T{item['topic_id']:02d}"
                st.caption(meta)
                if mode == "lexical":
                    st.caption(f"Lexical score: {item['lexical_score']:.3f}")
                elif mode == "semantic":
                    st.caption(f"Semantic score: {item['semantic_score']:.3f}")
                else:
                    st.caption(
                        f"Hybrid score: {item['score']:.4f} "
                        f"(lexical {item['lexical_score']:.2f}, semantic {item['semantic_score']:.2f})"
                    )
                st.markdown(
                    f"<div style='line-height:1.6'>{highlight(item['snippet'], query)}</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("Type a Somali query above and press Enter. Try “doorashada Soomaaliya” or “kubadda cagta”.")

with topics_tab:
    n_topics = len(index.topic_terms)
    topic_labels = [f"T{t['topic_id']:02d} — {t['label']}" for t in index.topic_terms]
    chosen_label = st.selectbox("Choose a topic", topic_labels)
    topic_id = topic_labels.index(chosen_label)
    topic = index.topic(topic_id)
    st.write("**Top terms:** " + " · ".join(f"`{term}`" for term in topic["top_terms"]))
    counts = np.bincount(index.doc_topic_argmax, minlength=n_topics)
    topic_counts = pd.DataFrame(
        {"Topic": [f"T{i:02d}" for i in range(n_topics)], "Documents": counts}
    )
    st.bar_chart(topic_counts, x="Topic", y="Documents", height=220)
    st.caption(f"Dominant-topic assignment across the corpus; topic T{topic_id:02d} has {int(counts[topic_id]):,} documents.")
    for rank, item in enumerate(
        index.topic_docs(topic_id, top_k=top_k, dataset=dataset_value), start=1
    ):
        with st.container(border=True):
            st.markdown(f"**{rank}. {html.escape(item['title'])}**")
            meta = f"{item['dataset']} · {item['source']}"
            if item["category"]:
                meta += f" · **{item['category']}**"
            meta += f" · topic weight {item['topic_weight']:.3f}"
            st.caption(meta)
            st.write(item["snippet"])

with about_tab:
    st.markdown(
        """
### What this project does
- **Search:** TF-IDF lexical search, LSA (latent semantic analysis) search, and a hybrid rank-fusion mode.
- **Topics:** 15 NMF topics learned without labels; each topic shows its top terms and representative documents.
- **No classification model is used for search.** The 505 category labels are metadata/evaluation only, not features.

### Data
| Dataset | Documents | Licence |
|---|---:|---|
| SomaliWeb v1 (`hplt2-so`, `cc100-so`, `wikipedia-so`) | 55,888 | CC BY-SA 4.0 (arXiv:2605.18232) |
| XL-Sum / BBC Somali | 492 | CC BY-NC-SA 4.0 |
| VOA Somali | 13 | Public domain (VOA-produced text only) |
| **Total** | **56,393** | |

The 250 local-publisher rows from the classification project are excluded because they are under verbal fair-use only, with no written permission.

The corpus is published separately as two Parquet shards on [Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer) with a licence/attribution dataset card; treat it as non-commercial research data. The generated index remains local-only.

### Evaluation (505 labelled documents only)
- Title-as-query self-retrieval: Recall@1, Recall@10, MRR for lexical / semantic / hybrid.
- Category-query precision@10 using Somali category terms.
- NMF topic alignment with the five categories: NMI, ARI, purity.
- See `reports/evaluation.md` for the numbers.

### Known limitations
- Only 505 of 56,393 documents have labels; the rest are unlabeled.
- The 505 labels are agent-assisted drafts (the first 25-row audit gate failed: 72.0% agreement, kappa 0.650).
- LSA is latent TF-IDF, not a multilingual neural embedding; Somali queries work better than English ones.
- No new human relevance judgments were collected.
- XL-Sum/BBC has no publication dates; SomaliWeb has no dates or publisher names.
        """
    )

st.caption(
    "Somali News Explorer · data: SomaliWeb v1 (CC BY-SA 4.0), XL-Sum (CC BY-NC-SA 4.0), "
    "VOA (public domain). Local research demo; corpus on Hugging Face; indexes local-only."
)
