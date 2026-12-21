#!/usr/bin/env python3
"""Evaluate retrieval and topic discovery without new human labels.

1. Title-as-query self-retrieval on the 505 labelled XL-Sum/VOA documents:
   Recall@1, Recall@10, MRR for lexical, semantic (LSA) and hybrid search.
   This is a sanity check, not a semantic gold benchmark: the title words
   also appear in the body, so lexical scores are expected to be high.
2. Category-query precision@10 on the 505 labelled documents.
3. NMF topic alignment with the five human categories on the 505 labelled
   documents: NMI, ARI, purity.

Writes reports/evaluation.md and reports/evaluation.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from search import NewsSearchIndex

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

CATEGORY_QUERIES = {
    "Politics": "siyaasadda doorashada dowladda baarlamaanka madaxweynaha",
    "Business": "ganacsiga dhaqaalaha suuqa shirkadaha bangiyada",
    "Sports": "ciyaaraha kubadda cagta kooxda ciyaartoyda horyaalada",
    "Technology": "tignoolajiyada internet isgaarsiinta shabakadaha",
    "Education": "waxbarashada jaamacadaha ardayda dugsiyada imtixaanka",
}


def retrieval_metrics(index: NewsSearchIndex) -> dict:
    labelled = index.frame[index.labeled]
    queries = list(zip(labelled["title"].astype(str), labelled["doc_id"].astype(str)))
    results = {}
    for mode in ("lexical", "semantic", "hybrid"):
        recall1 = recall10 = 0
        reciprocal = 0.0
        for title, doc_id in queries:
            hits = index.search(title, mode=mode, top_k=10, labeled_only=True)
            ids = [hit["doc_id"] for hit in hits]
            if doc_id in ids:
                rank = ids.index(doc_id) + 1
                recall10 += 1
                recall1 += int(rank == 1)
                reciprocal += 1.0 / rank
        n = len(queries)
        results[mode] = {
            "n": n,
            "recall@1": round(recall1 / n, 4),
            "recall@10": round(recall10 / n, 4),
            "mrr": round(reciprocal / n, 4),
        }
    return results


def category_precision(index: NewsSearchIndex) -> dict:
    out = {}
    for category, query in CATEGORY_QUERIES.items():
        hits = index.search(query, mode="hybrid", top_k=10, labeled_only=True)
        precision = (
            sum(1 for hit in hits if hit["category"] == category) / len(hits)
            if hits
            else 0.0
        )
        out[category] = {
            "query": query,
            "precision@10": round(precision, 4),
            "n_returned": len(hits),
            "categories_returned": [hit["category"] for hit in hits],
        }
    out["macro_precision@10"] = round(
        sum(out[category]["precision@10"] for category in CATEGORY_QUERIES)
        / len(CATEGORY_QUERIES),
        4,
    )
    return out


def topic_alignment(index: NewsSearchIndex) -> dict:
    labelled = index.labeled
    categories = index.frame.loc[labelled, "category"].astype(str).to_numpy()
    topics = index.doc_topic_argmax[labelled]
    nmi = normalized_mutual_info_score(categories, topics)
    ari = adjusted_rand_score(categories, topics)
    table = pd.crosstab(pd.Series(categories, name="category"), pd.Series(topics, name="topic"))
    purity = float(table.max(axis=1).sum() / table.to_numpy().sum())
    return {
        "n": int(len(categories)),
        "nmi": round(float(nmi), 4),
        "ari": round(float(ari), 4),
        "topic_to_category_purity": round(purity, 4),
        "cross_tab_categories_rows_topics_cols": table.to_dict(),
    }


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    index = NewsSearchIndex()
    stats = index.stats()
    print("Stats:", stats)

    retrieval = retrieval_metrics(index)
    print("\nTitle-as-query self-retrieval (505 labelled docs):")
    for mode, values in retrieval.items():
        print(f"  {mode:8} R@1={values['recall@1']:.3f} R@10={values['recall@10']:.3f} MRR={values['mrr']:.3f}")

    category = category_precision(index)
    print("\nCategory-query precision@10 (hybrid):")
    for cat in CATEGORY_QUERIES:
        print(f"  {cat:12} {category[cat]['precision@10']:.2f}")
    print(f"  macro        {category['macro_precision@10']:.3f}")

    topics = topic_alignment(index)
    print("\nTopic alignment (NMF 15 topics vs 5 categories, 505 labelled docs):")
    print(f"  NMI={topics['nmi']:.3f} ARI={topics['ari']:.3f} purity={topics['topic_to_category_purity']:.3f}")

    payload = {
        "corpus": stats,
        "title_self_retrieval": retrieval,
        "category_query_precision": category,
        "topic_alignment": topics,
    }
    (REPORTS / "evaluation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Evaluation — Somali News Explorer",
        "",
        "All evaluation uses the **505 XL-Sum/VOA labelled documents**; the 55,888",
        "SomaliWeb documents are unlabelled, so they are used for search/topic",
        "discovery but cannot be scored for category accuracy.",
        "",
        f"Corpus: **{stats['docs']:,} documents** ({stats['labeled']} labelled).",
        "",
        "## 1. Title-as-query self-retrieval (sanity check)",
        "",
        "| Mode | Recall@1 | Recall@10 | MRR |",
        "|---|---:|---:|---:|",
    ]
    for mode, values in retrieval.items():
        lines.append(
            f"| {mode} | {values['recall@1']:.3f} | {values['recall@10']:.3f} | {values['mrr']:.3f} |"
        )
    lines += [
        "",
        "The title words also occur in the article body, so high lexical scores are",
        "expected. LSA (semantic) is expected to be lower because it compresses the",
        "vocabulary; hybrid search combines both. Treat this as a sanity check, not",
        "a human relevance benchmark.",
        "",
        "## 2. Category-query precision@10 (hybrid, 505 labelled docs)",
        "",
        "| Category | Query | Precision@10 |",
        "|---|---|---:|",
    ]
    for cat, query in CATEGORY_QUERIES.items():
        lines.append(f"| {cat} | {query} | {category[cat]['precision@10']:.2f} |")
    lines += [
        f"| **Macro** | | **{category['macro_precision@10']:.3f}** |",
        "",
        "## 3. Topic alignment (NMF 15 topics vs 5 categories, 505 labelled docs)",
        "",
        f"- NMI: **{topics['nmi']:.3f}**",
        f"- ARI: **{topics['ari']:.3f}**",
        f"- Purity (topic majority → category): **{topics['topic_to_category_purity']:.3f}**",
        "",
        "NMF topics are unsupervised and can split a category into several topics",
        "(for example Politics/World or Business/Technology), so NMI/ARI are expected",
        "to be moderate. Purity measures how often a document's dominant topic maps",
        "to its labelled category and is easier to interpret.",
        "",
        "## 4. Limitations",
        "",
        "- Only 505 of 56,393 documents have category labels; retrieval and topic",
        "  metrics describe that labelled subset, not the full corpus.",
        "- The 505 labels are agent-assisted drafts; the 25-row audit gate failed",
        "  (72.0% agreement, kappa 0.650). They are used as evaluation metadata, not",
        "  as gold ground truth.",
        "- LSA is a latent TF-IDF model; it is not a multilingual neural embedding.",
        "  Somali queries work better than English ones.",
        "- No new human relevance judgments were collected.",
        "",
    ]
    (REPORTS / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", REPORTS / "evaluation.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
