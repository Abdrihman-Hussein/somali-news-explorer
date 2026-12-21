# Somali News Explorer

**Semantic search and unsupervised topic discovery for Somali news.**

[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-ffd21e?style=flat-square)](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
[![GitHub Repository](https://img.shields.io/badge/GitHub-somali--news--explorer-181717?logo=github&logoColor=white&style=flat-square)](https://github.com/Abdrihman-Hussein/somali-news-explorer)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=flat-square)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white&style=flat-square)](https://streamlit.io/)

Somali News Explorer is a local research project that turns a **56,393-document
Somali news corpus** into a searchable, topic-organised explorer. It combines
**TF-IDF lexical search**, **LSA semantic search**, **hybrid reciprocal-rank
fusion**, and **15 unsupervised NMF topics** in a lightweight Streamlit app.

> **Not a news classifier.** The 505 category labels are metadata/evaluation
> only; no classifier is used for search, and labels never train the search or
> topic models.

## Contents

- [Highlights](#highlights)
- [Why this project](#why-this-project)
- [Quick links](#quick-links)
- [Dataset](#dataset)
- [How it works](#how-it-works)
- [Evaluation results](#evaluation-results)
- [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Licences and attribution](#licences-and-attribution)

## Highlights

- **56,393** Somali news documents from SomaliWeb v1, XL-Sum/BBC Somali, and
  VOA Somali.
- **Three search modes:** lexical TF-IDF, semantic LSA, and hybrid ranking.
- **15 unsupervised topics** discovered without using category labels.
- **Local and CPU-only:** no GPU, proprietary API, or hosted model required.
- **Published corpus:** full text on Hugging Face under mixed source licences;
  treat it as **non-commercial research data**.
- **Reproducible evaluation:** retrieval and topic-alignment metrics on the 505
  labelled documents are recorded in [`reports/evaluation.md`](reports/evaluation.md).

## Why this project

- A news classifier asks: *“Which of five categories does this article belong
  to?”* This project asks: *“Which articles are relevant to my query, and what
  topics exist in the corpus?”*
- No new labels were created. The 505 existing labels are agent-assisted
  draft/silver labels, kept only as metadata and evaluation data.
- The 250 local-publisher articles from the separate classification project are
  excluded because they lack written publisher permission.

## Quick links

| Resource | Link |
|---|---|
| 🤗 **Published corpus (full text)** | [abdrihman/somali-news-explorer](https://huggingface.co/datasets/abdrihman/somali-news-explorer) |
| 📊 Evaluation report | [`reports/evaluation.md`](reports/evaluation.md) |
| 📄 Project proposal | [`docs/proposal.md`](docs/proposal.md) |
| 💻 Local website | [http://127.0.0.1:8503](http://127.0.0.1:8503) after starting the app |
| 🐙 GitHub repository | [Abdrihman-Hussein/somali-news-explorer](https://github.com/Abdrihman-Hussein/somali-news-explorer) |

## Dataset

The prepared corpus contains **56,393 documents**:

| Dataset | Documents | Category labels | Licence / use |
|---|---:|---:|---|
| SomaliWeb v1 news-like subset | 55,888 | None | CC BY-SA 4.0 |
| XL-Sum / BBC Somali | 492 | 492 | CC BY-NC-SA 4.0 |
| VOA Somali | 13 | 13 | Public domain for VOA-produced text; attribution and third-party-content restrictions apply |
| **Total** | **56,393** | **505** | |

The 250 local-publisher articles from the separate classification project are
excluded because they have no written publisher permission. Corpus creation
keeps only `XL-Sum` and `VOA` rows from the labelled input file, so other
publisher rows are ignored.

### Published dataset

The same 56,393 records are published as two Parquet shards on Hugging Face at
[**`abdrihman/somali-news-explorer`**](https://huggingface.co/datasets/abdrihman/somali-news-explorer),
together with `corpus_stats.json` and a licence/attribution dataset card:

- `somali-news-corpus-00000-of-00002.parquet` — 28,197 rows
- `somali-news-corpus-00001-of-00002.parquet` — 28,196 rows

The GitHub repository contains the app, code, documentation, and aggregate
evaluation reports. It does **not** store the corpus or generated index files.

### Notes on the data

- SomaliWeb's `source` field describes upstream crawl sources
  (`hplt2-so`, `cc100-so`, `wikipedia-so`), not publishers.
- SomaliWeb has no publisher names or publication dates. XL-Sum/BBC has no
  publication dates in this prepared set; only the 13 VOA rows are dated.
- The 505 labels are **agent-assisted draft/silver labels**, not human-audited
  gold labels. A separate 25-row audit of the excluded publisher extension
  found 72.0% agreement and Cohen's κ = 0.650; that audit does not validate the
  505 labels used here.
- No new human relevance judgments were collected. The reported search metrics
  are exploratory checks, not a human relevance benchmark.

## How it works

```text
local source CSVs / published Parquet shards
                  │
                  ▼
          prepare_corpus.py ──► data/corpus.parquet
                                      │
                                      ▼
                               build_index.py
                               ├─ TF-IDF word/phrase matrix
                               ├─ 150-dimensional LSA vectors
                               └─ 15-topic MiniBatchNMF model
                                      │
                           ┌──────────┴──────────┐
                           ▼                     ▼
                      evaluate.py          Streamlit app
```

### Search modes

1. **Lexical (TF-IDF):** scores matching words and two-word phrases. The
   vectorizer uses 1–2 grams, sublinear term frequency, `min_df=3`, `max_df=0.5`,
   up to 60,000 features, and a Somali/web-boilerplate stopword list. Results
   are ranked by cosine similarity.
2. **Semantic (LSA):** projects TF-IDF vectors into 150 dimensions with
   `TruncatedSVD`, L2-normalises document vectors, and ranks by cosine
   similarity. This is a lightweight latent TF-IDF model, **not** a multilingual
   neural embedding.
3. **Hybrid:** combines the lexical and LSA rankings with reciprocal-rank
   fusion.

### Topic discovery

`MiniBatchNMF` learns 15 topics from a seeded 20,000-document sample and assigns
topic weights to all 56,393 documents. It is trained without category labels.
Topic numbers and top words are descriptive aids, not guaranteed
human-meaningful categories.

### Website

The Streamlit app has three tabs:

- **🔎 Search** — query box, lexical/semantic/hybrid mode selector, dataset,
  source and category filters, and highlighted snippets.
- **🧭 Topics** — top terms, document counts, and representative articles for
  each discovered topic.
- **ℹ️ About & limitations** — methods, data summary, evaluation outline, and
  known limitations.

The app is intended for local research and demonstration. Generated index files
remain local-only and should not be redistributed. See the Hugging Face dataset
card for corpus licence terms before reuse.

## Evaluation results

Evaluation is limited to the **505 labelled XL-Sum/VOA documents**. SomaliWeb is
unlabelled and is not included in category-based scoring.

### Title-as-query self-retrieval

| Search mode | Recall@1 | Recall@10 | MRR |
|---|---:|---:|---:|
| Lexical TF-IDF | 0.925 | 0.996 | 0.953 |
| Semantic LSA | 0.341 | 0.749 | 0.465 |
| Hybrid | 0.655 | 0.949 | 0.753 |

This is a **sanity check**, because title words also occur in article bodies; it
should not be read as a real-user relevance benchmark.

### Category-query precision@10 (hybrid)

| Category | Precision@10 |
|---|---:|
| Politics | 1.00 |
| Business | 0.70 |
| Sports | 1.00 |
| Technology | 1.00 |
| Education | 1.00 |
| **Macro average** | **0.940** |

These are five manually written Somali category queries evaluated against draft
labels, so they are indicative only.

### Unsupervised topic alignment

Comparing the dominant NMF topic with the five draft categories on the 505
labelled documents produced:

- **NMI:** 0.415
- **ARI:** 0.244
- **Purity:** 0.796

The topic model did not use labels during training. Purity is a simple
majority-category mapping and does not mean that 79.6% of topics are
human-validated or that the model is a classifier.

See [`reports/evaluation.md`](reports/evaluation.md) and
[`reports/evaluation.json`](reports/evaluation.json) for the recorded results.

## Quickstart

### Requirements

- Python 3.11 or newer (the pinned dependencies were verified in the project
  environment; other Python/package combinations have not been tested).
- About 2 GB of free disk space for the prepared corpus and generated indexes.
- A CPU is sufficient; index construction can take several minutes.
- Either the published Parquet shards from
  [Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer),
  or the source CSVs described below.

### 1. Clone and install

```bash
git clone https://github.com/Abdrihman-Hussein/somali-news-explorer.git
cd somali-news-explorer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Get the corpus

**Option A — download the published corpus (recommended for reproducing the demo).**

```bash
mkdir -p data
curl -L -o /tmp/somali-news-corpus-00000-of-00002.parquet \
  https://huggingface.co/datasets/abdrihman/somali-news-explorer/resolve/main/somali-news-corpus-00000-of-00002.parquet
curl -L -o /tmp/somali-news-corpus-00001-of-00002.parquet \
  https://huggingface.co/datasets/abdrihman/somali-news-explorer/resolve/main/somali-news-corpus-00001-of-00002.parquet
python - <<'PY'
import pandas as pd

parts = [
    pd.read_parquet("/tmp/somali-news-corpus-00000-of-00002.parquet"),
    pd.read_parquet("/tmp/somali-news-corpus-00001-of-00002.parquet"),
]
pd.concat(parts, ignore_index=True).to_parquet("data/corpus.parquet", index=False)
PY
```

**Option B — build from source CSVs (alternative).**

Place the authorized source CSVs anywhere on your machine. The preparation
script expects:

- **SomaliWeb news CSV**, with columns `doc_id`, `text`, `source`, `n_words`,
  `quality_score`, `lang_conf`, and `dataset`.
- **Labelled XL-Sum/VOA CSV**, with at least `article_id` and `dataset`; the
  normal project file also includes `title`, `text`, `source`, `category`,
  `published_date`, and `url`.

The labelled input must be handled under its source licence. The preparation
script retains only rows whose `dataset` is `XL-Sum` or `VOA`; it reports how
many other rows it ignores.

```bash
python src/prepare_corpus.py \
  --somaliweb-csv /path/to/somaliweb_news.csv \
  --labeled-csv /path/to/xlsum_voa.csv
```

This writes `data/corpus.parquet` and `data/corpus_stats.json`. Both are local
and git-ignored.

### 3. Build the search and topic indexes

```bash
python src/build_index.py
```

This creates `data/index/` with the TF-IDF matrix/vectorizer, LSA model and
vectors, NMF model and topic assignments, and index metadata. Index construction
uses seed 42 for its sampling/model initialization.

### 4. Evaluate

```bash
python src/evaluate.py
```

Evaluation writes `reports/evaluation.md` and `reports/evaluation.json`. These
reports contain aggregate metrics, not article text.

### 5. Run the website

```bash
python -m streamlit run app.py \
  --server.headless true \
  --server.port 8503 \
  --server.address 127.0.0.1
```

Open [http://127.0.0.1:8503](http://127.0.0.1:8503). In the **Search** tab, try
`doorashada Soomaaliya`, `kubadda cagta`, or `ganacsiga dhaqaalaha`. Use the
mode selector to compare lexical, semantic, and hybrid results. The **Topics**
tab shows the discovered topics and representative documents.

Stop the server with **Ctrl+C** in the terminal.

## Repository layout

```text
.
├── app.py                  # Streamlit search and topic explorer
├── src/
│   ├── prepare_corpus.py   # Build local corpus from authorized CSVs
│   ├── build_index.py      # Build TF-IDF, LSA, and NMF artifacts
│   ├── search.py           # Search, filtering, snippets, and topics
│   ├── evaluate.py         # Retrieval and topic-alignment checks
│   └── stopwords.py        # Somali and web-boilerplate stopwords
├── docs/
│   └── proposal.md         # Project proposal and research questions
├── reports/
│   ├── evaluation.md       # Aggregate evaluation report
│   └── evaluation.json     # Machine-readable evaluation metrics
├── requirements.txt
└── data/                   # Local-only; excluded from Git
```

## Limitations

- `src/build_index.py` fixes the sample/model seed at 42. Exact results can vary
  across Python, NumPy, SciPy, and scikit-learn versions.
- The 505 labelled documents are a small, source-skewed set (492 BBC/XL-Sum and
  13 VOA); the scores do not establish performance across all Somali news.
- LSA is based on word/phrase overlap patterns and may return weak results for
  English queries or Somali paraphrases with little vocabulary overlap.
- Topic count (15) is a design choice; no human topic-coherence study was run.
- No dates or publisher names are available for the SomaliWeb portion, so it
  cannot support publisher comparisons or temporal trend claims.
- The generated index files remain local-only. The corpus itself is published on
  [Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
  under mixed source licences; verify current dataset terms and attribution
  requirements before reuse or publication.

## Licences and attribution

The corpus is a **mixed-licence collection**; each row retains the licence of
its source dataset:

- **SomaliWeb v1** — [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
  dataset [khaledyusuf44/somaliweb-v1](https://huggingface.co/datasets/khaledyusuf44/somaliweb-v1);
  paper [arXiv:2605.18232](https://arxiv.org/abs/2605.18232).
- **XL-Sum / BBC Somali** — [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/);
  project [csebuetnlp/xl-sum](https://github.com/csebuetnlp/xl-sum);
  paper: Hasan et al. (2021), *XL-Sum: Large-Scale Multilingual Abstractive
  Summarization for 44 Languages*, Findings of ACL-IJCNLP 2021,
  [ACL Anthology](https://aclanthology.org/2021.findings-acl.377/).
- **VOA Somali** — public domain for VOA-produced text only; credit
  VOA / voanews.com and exclude wire-service or other third-party content.

Because the collection includes CC BY-NC-SA 4.0 material from XL-Sum/BBC Somali,
treat this dataset as **non-commercial research data**. For commercial use,
exclude the `XL-Sum` rows and independently verify the remaining source terms.

The data licences do not automatically license this project's source code. No
separate software licence has been selected for this repository. See the
[Hugging Face dataset card](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
for the full attribution and reuse notes.

## Related documentation

- [Project proposal](docs/proposal.md)
- [Evaluation report](reports/evaluation.md)
- [Published dataset on Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
- [GitHub repository](https://github.com/Abdrihman-Hussein/somali-news-explorer)
