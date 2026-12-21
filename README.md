# Somali News Explorer

**Somali News Explorer** is a local research project for searching Somali news
and exploring its topics. It combines lexical search, latent semantic analysis
(LSA), and unsupervised topic modelling in a small Streamlit website.

> **This is not a news classifier.** Category labels are only used as optional
> search metadata and for evaluation; they are not used to train the search or
> topic models.

## What it does

- Search a Somali news corpus with **TF-IDF lexical search**, **LSA semantic
  search**, or a **hybrid ranking** of both.
- Filter results by dataset, source, and (for the labelled subset) category.
- Browse 15 automatically discovered NMF topics, their terms, and representative
  articles.
- Run locally with Python; no hosted model API or GPU is required.

The app is intended for local research and demonstration. Search results may
show article snippets. The full corpus is published separately on
[**Hugging Face**](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
under mixed source licences (treat it as non-commercial research data; see its
dataset card). The generated index files remain local-only and must not be
redistributed.

## Project status and scope

The built corpus contains **56,393 documents**:

| Dataset | Documents | Category labels | Licence / use |
|---|---:|---:|---|
| SomaliWeb v1 news-like subset | 55,888 | None | CC BY-SA 4.0 |
| XL-Sum / BBC Somali | 492 | 492 | CC BY-NC-SA 4.0 |
| VOA Somali | 13 | 13 | Public domain for VOA-produced text; attribution and third-party-content restrictions apply |
| **Total** | **56,393** | **505** | |

The 250 local-publisher articles from the separate classification project are
excluded. They have no written publisher permission. Corpus creation also keeps
only `XL-Sum` and `VOA` rows from the labelled input file, so other publisher
rows are ignored.

**Published dataset:** the same 56,393 records are published as two Parquet
shards on
[**Hugging Face**](https://huggingface.co/datasets/abdrihman/somali-news-explorer),
with `corpus_stats.json` and a licence/attribution dataset card. The GitHub
repository does not store the corpus or generated index files.

SomaliWeb's `source` field describes upstream crawl sources, not publishers.
The SomaliWeb subset has no publication dates or publisher names. XL-Sum/BBC
does not provide dates in this prepared set.

### Research and privacy boundary

- Generated index files stay on the local machine and are excluded from Git by
  `.gitignore`. The corpus is not committed to this GitHub repository; it is
  published separately on
  [Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer).
- The Hugging Face dataset is a mixed-licence collection. Treat the full corpus
  as non-commercial research data because XL-Sum/BBC is CC BY-NC-SA 4.0; see the
  dataset card for attribution, share-alike, and VOA terms before reuse.
- The 505 category labels are agent-assisted draft/silver labels, not verified
  gold labels. A separate 25-row audit of the excluded publisher extension
  found 72.0% agreement and Cohen's κ = 0.650; that audit does not validate the
  505 labels used here.
- This project has no new human relevance judgments. Reported search metrics
  are exploratory checks, not a human relevance benchmark.

## How it works

```text
local source CSVs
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
   up to 60,000 features, and a Somali/web-boilerplate stopword list.
2. **Semantic (LSA):** projects the TF-IDF vectors into 150 dimensions with
   `TruncatedSVD`, then ranks documents by cosine similarity. This is a
   lightweight latent TF-IDF model, **not** a multilingual neural embedding.
3. **Hybrid:** combines the lexical and LSA rankings with reciprocal-rank
   fusion.

### Topic discovery

`MiniBatchNMF` learns 15 topics from a seeded 20,000-document sample and assigns
topic weights to all documents. It is trained without category labels. Topic
numbers and top words are descriptive aids, not guaranteed human-meaningful
categories.

## Evaluation results

Evaluation is limited to the **505 labelled XL-Sum/VOA documents**. SomaliWeb
is unlabelled and is not included in category-based scoring.

### Title-as-query self-retrieval

| Search mode | Recall@1 | Recall@10 | MRR |
|---|---:|---:|---:|
| Lexical TF-IDF | 0.925 | 0.996 | 0.953 |
| Semantic LSA | 0.341 | 0.749 | 0.465 |
| Hybrid | 0.655 | 0.949 | 0.753 |

This is a **sanity check**, because title words also occur in article bodies;
it should not be read as a real-user relevance benchmark.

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
labelled documents produced **NMI 0.415**, **ARI 0.244**, and **purity 0.796**.
The topic model did not use labels during training. Purity is a simple
majority-category mapping and does not mean that 79.6% of topics are
human-validated or that the model is a classifier.

See [`reports/evaluation.md`](reports/evaluation.md) and
[`reports/evaluation.json`](reports/evaluation.json) for the recorded results.

## Setup

### Requirements

- Python 3.11 or newer (the pinned dependencies were verified in the project
  environment; other Python/package combinations have not been tested).
- About 2 GB of free disk space for the prepared corpus and generated indexes.
- A CPU is sufficient; index construction can take several minutes.
- Either the published Parquet shards from
  [Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer),
  or the source CSVs described below.

### Install dependencies

```bash
git clone https://github.com/Abdrihman-Hussein/somali-news-explorer.git
cd somali-news-explorer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Use the published corpus (optional)

The corpus is published as two Parquet shards on
[**Hugging Face**](https://huggingface.co/datasets/abdrihman/somali-news-explorer).
To recreate `data/corpus.parquet` without building from source CSVs:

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

Then skip to **Build the search and topic indexes**. The generated index is not
included in the GitHub repository or the Hugging Face dataset.

### Build from source CSVs (alternative)

To build the corpus from authorized source CSVs instead, place them anywhere on
your machine. The corpus-preparation script expects:

- **SomaliWeb news CSV**, with columns `doc_id`, `text`, `source`, `n_words`,
  `quality_score`, `lang_conf`, and `dataset`.
- **Labelled XL-Sum/VOA CSV**, with at least `article_id` and `dataset`; the
  normal project file also includes `title`, `text`, `source`, `category`,
  `published_date`, and `url`.

The labelled input must be handled under its source licence. The preparation
script retains only rows whose `dataset` is `XL-Sum` or `VOA`; it reports how
many other rows it ignores.

Run corpus preparation with the paths to your local files:

```bash
python src/prepare_corpus.py \
  --somaliweb-csv /path/to/somaliweb_news.csv \
  --labeled-csv /path/to/xlsum_voa.csv
```

This writes `data/corpus.parquet` and `data/corpus_stats.json`. The files are
local and git-ignored.

### Build the search and topic indexes

```bash
python src/build_index.py
```

This creates `data/index/` with the TF-IDF matrix/vectorizer, LSA model and
vectors, NMF model and topic assignments, and index metadata. Index construction
uses seed 42 for its sampling/model initialization.

### Evaluate

```bash
python src/evaluate.py
```

Evaluation writes `reports/evaluation.md` and `reports/evaluation.json`. These
reports contain aggregate metrics, not article text.

### Run the website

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

## Reproducibility and limitations

- `src/build_index.py` fixes the sample/model seed at 42. Exact results can vary
  across Python, NumPy, SciPy, and scikit-learn versions.
- The 505 labelled documents are a small, source-skewed set (492 BBC/XL-Sum and
  13 VOA); the scores do not establish performance across all Somali news.
- LSA is based on word/phrase overlap patterns and may return weak results for
  English queries or Somali paraphrases with little vocabulary overlap.
- Topic count (15) is a design choice; no human topic-coherence study was run.
- No dates or publisher names are available for the SomaliWeb portion, so it
  cannot support publisher comparisons or temporal trend claims.
- The generated index files remain local-only. The corpus itself is published
  on [Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
  under mixed source licences; verify current dataset terms and attribution
  requirements before reuse or publication.

## Data sources and attribution

- **Published corpus (Hugging Face):**
  [abdrihman/somali-news-explorer](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
  (two Parquet shards; mixed licences described in its dataset card).
- **SomaliWeb v1:** dataset
  [repository](https://huggingface.co/datasets/khaledyusuf44/somaliweb-v1);
  paper [arXiv:2605.18232](https://arxiv.org/abs/2605.18232);
  CC BY-SA 4.0.
- **XL-Sum:** [project repository](https://github.com/csebuetnlp/xl-sum);
  Somali summaries used under CC BY-NC-SA 4.0.
- **VOA Somali:** only VOA-produced text is treated as public domain; credit
  VOA and exclude wire-service or other third-party content.

The data licences do not automatically license this project's source code. No
separate software licence has been selected for this repository.

## Related documentation

- [Project proposal](docs/proposal.md)
- [Evaluation report](reports/evaluation.md)
- [Published dataset on Hugging Face](https://huggingface.co/datasets/abdrihman/somali-news-explorer)
