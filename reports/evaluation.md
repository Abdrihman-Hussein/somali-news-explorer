# Evaluation — Somali News Explorer

All evaluation uses the **505 XL-Sum/VOA labelled documents**; the 55,888
SomaliWeb documents are unlabelled, so they are used for search/topic
discovery but cannot be scored for category accuracy.

Corpus: **56,393 documents** (505 labelled).

## 1. Title-as-query self-retrieval (sanity check)

| Mode | Recall@1 | Recall@10 | MRR |
|---|---:|---:|---:|
| lexical | 0.925 | 0.996 | 0.953 |
| semantic | 0.341 | 0.749 | 0.465 |
| hybrid | 0.655 | 0.949 | 0.753 |

The title words also occur in the article body, so high lexical scores are
expected. LSA (semantic) is expected to be lower because it compresses the
vocabulary; hybrid search combines both. Treat this as a sanity check, not
a human relevance benchmark.

## 2. Category-query precision@10 (hybrid, 505 labelled docs)

| Category | Query | Precision@10 |
|---|---|---:|
| Politics | siyaasadda doorashada dowladda baarlamaanka madaxweynaha | 1.00 |
| Business | ganacsiga dhaqaalaha suuqa shirkadaha bangiyada | 0.70 |
| Sports | ciyaaraha kubadda cagta kooxda ciyaartoyda horyaalada | 1.00 |
| Technology | tignoolajiyada internet isgaarsiinta shabakadaha | 1.00 |
| Education | waxbarashada jaamacadaha ardayda dugsiyada imtixaanka | 1.00 |
| **Macro** | | **0.940** |

## 3. Topic alignment (NMF 15 topics vs 5 categories, 505 labelled docs)

- NMI: **0.415**
- ARI: **0.244**
- Purity (topic majority → category): **0.796**

NMF topics are unsupervised and can split a category into several topics
(for example Politics/World or Business/Technology), so NMI/ARI are expected
to be moderate. Purity measures how often a document's dominant topic maps
to its labelled category and is easier to interpret.

## 4. Limitations

- Only 505 of 56,393 documents have category labels; retrieval and topic
  metrics describe that labelled subset, not the full corpus.
- The 505 labels are agent-assisted drafts; the 25-row audit gate failed
  (72.0% agreement, kappa 0.650). They are used as evaluation metadata, not
  as gold ground truth.
- LSA is a latent TF-IDF model; it is not a multilingual neural embedding.
  Somali queries work better than English ones.
- No new human relevance judgments were collected.
