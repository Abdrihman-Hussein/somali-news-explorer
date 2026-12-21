# Project proposal — Somali News Explorer

**Title:** Somali News Explorer: Semantic Search and Topic Discovery for
Low-Resource Somali News

## 1. Problem

Somali news text is low-resource and growing online, but most NLP work on Somali
focuses on classification or translation. A reader who wants to find news about
a topic must browse publisher pages; there is no local search or topic-explorer
tool built on a reproducible, openly licensed Somali news corpus. News
classification is already being studied by other students, so this project
takes a different task: **information retrieval and unsupervised topic
discovery**.

## 2. Research questions

1. **RQ1 — Retrieval:** How well can a lightweight TF-IDF search engine retrieve
   relevant Somali news documents compared with a latent-semantic (LSA) search
   and a hybrid of both?
2. **RQ2 — Topic discovery:** Can unsupervised NMF topic modelling discover
   interpretable topics in a 56k Somali news corpus without category labels?
3. **RQ3 — Alignment:** How well do the discovered topics align with the five
   existing news categories on the 505 labelled documents?
4. **RQ4 — Low-resource design:** Can a local, CPU-only system provide useful
   Somali news search without large multilingual language models?

## 3. Data

| Dataset | Docs | Labels | Dates | Licence | Role |
|---|---:|---|---|---|---|
| SomaliWeb v1 news-like subset | 55,888 | None | None | CC BY-SA 4.0 | Search + topics |
| XL-Sum / BBC Somali | 492 | 5 classes | None | CC BY-NC-SA 4.0 | Search + topics + evaluation |
| VOA Somali | 13 | 5 classes | Yes | Public domain | Search + topics + evaluation |
| **Total** | **56,393** | 505 labelled | 13 dated | | |

The 250 local-publisher rows from the classification project are excluded
because they are under verbal fair-use only. This project uses datasets with
clear licences.

The combined corpus is published on Hugging Face at
[`abdrihman/somali-news-explorer`](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
with a licence/attribution dataset card. Treat the full corpus as
non-commercial research data because the XL-Sum/BBC portion is CC BY-NC-SA 4.0.

## 4. Methods

1. **Corpus preparation:** clean text, derive display titles for SomaliWeb
   documents, keep dataset/source/category metadata.
2. **Lexical search:** TF-IDF (word 1–2 grams, `min_df=3`, sublinear TF,
   max 60k features), cosine similarity.
3. **Semantic search:** `TruncatedSVD` (150 components) over TF-IDF; L2-normalise
   document vectors; cosine similarity in the latent space.
4. **Hybrid search:** reciprocal-rank fusion of lexical and semantic result
   lists.
5. **Topic discovery:** `MiniBatchNMF` (15 topics) fitted on a 20,000-document
   sample and applied to all 56,393 documents. Each topic is represented by its
   top terms and highest-weight documents.
6. **Website:** Streamlit app with Search and Topics tabs, filters (dataset,
   source, category for labelled docs), snippets with query highlighting.

## 5. Evaluation

All quantitative evaluation uses the 505 labelled XL-Sum/VOA documents:

- **Title-as-query self-retrieval:** Recall@1, Recall@10, MRR for lexical,
  semantic and hybrid search. Sanity check, not a human relevance benchmark.
- **Category-query precision@10:** five Somali category queries; fraction of
  top-10 results whose stored category matches. The labels are draft/silver, so
  results are indicative.
- **Topic alignment:** NMI, ARI and purity between NMF dominant topics and the
  five categories on the 505 labelled docs.
- **Qualitative inspection:** top terms per topic and representative documents.

The 55,888 SomaliWeb documents are unlabelled and cannot be scored for
category accuracy; they are used for search and topic discovery. A small
human relevance/query set is suggested as future work.

## 6. Novelty / contribution

- First reproducible **Somali news semantic search + topic explorer** built on
  openly licensed data (to our knowledge).
- A **cross-dataset** corpus combining SomaliWeb web news with XL-Sum/BBC and
  VOA, with clear licence separation.
- An **offline, low-resource** pipeline: no GPU, no proprietary APIs, no new
  labels.
- A reusable **Streamlit demo** for Somali readers/researchers.

## 7. Expected outcomes

- A working local search engine and topic explorer (port 8503).
- A public Hugging Face corpus release (two Parquet shards) with licence and
  attribution documentation.
- Evaluation table comparing lexical, LSA and hybrid retrieval, plus topic
  alignment metrics.
- A thesis-ready report: methodology, results, error analysis, limitations.
- Code and documentation that can be extended with multilingual embeddings
  (e.g., XLM-R/AfroXLMR) in future work.

## 8. Limitations

- LSA is not a multilingual neural embedding; English queries are weak.
- Only 505 labelled docs (agent-assisted drafts; first audit gate failed:
  72.0% agreement, kappa 0.650); no new human relevance judgments.
- No dates/publishers for SomaliWeb; no dates for XL-Sum.
- Topic number (15) is a design choice; no human topic interpretation study.
- The corpus is published on Hugging Face under per-source licences; treat the
  full corpus as non-commercial research data because XL-Sum is CC BY-NC-SA
  4.0. The generated index stays local-only.

## 9. Timeline (suggested)

| Week | Work |
|---|---|
| 1 | Corpus preparation, licence/attribution, exploratory stats |
| 2 | TF-IDF baseline + LSA index + Streamlit search page |
| 3 | NMF topics + topic explorer page |
| 4 | Evaluation (retrieval, category queries, topic alignment) |
| 5 | Error analysis, interface polish, report writing |
| 6 | Final demo, documentation, submission |
